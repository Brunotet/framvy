"""
Turn a 'raw' job from n8n into a fully-resolved one:
  1. voiceover.script  -> narration (Kokoro or Chatterbox), word timestamps, scene start/end from the audio
  1b. music.synth       -> an original track for this video, following each scene's mood
  2. word/offset cues  -> absolute times for pop-ups and sound effects
  3. image prompts     -> generated in one go (only if the channel uses images)
"""
from __future__ import annotations
import re
from pathlib import Path

from .config import resolve_format
from .images import generate_images
from .schema import Job, Word
from .util import Ctx, probe_duration

_N = re.compile(r"[^\w']")


def _n(s: str) -> str:
    return _N.sub("", s or "").lower()


def _make_music(job: Job, scenes, assets: Path, ctx: Ctx) -> None:
    """music.synth: write an original track for this video that follows each scene's mood. Never fails the render: no track = no music."""
    try:
        from . import musicgen
        style = str(getattr(job.music, "style", None) or "pulse").lower()   # pulse (default: one plucked arpeggio + round bass + dark pad, steady 8th-note motion) | calm (slow pad + music box) | cine (drums and risers) | loops (plucked loops) | pads (old slow bed)
        loops = style != "pads"
        total = float(job.duration or 0)
        if total <= 0 and scenes and scenes[-1].start is not None:
            total = float(scenes[-1].start) + 6.0
        if total <= 0:
            ctx.warn("synth music skipped: the video length is not known")
            return
        spans = []
        for i, sc in enumerate(scenes):
            if sc.start is None:
                continue
            end = sc.end if sc.end is not None else total
            mood = sc.mood or musicgen.moods_from_text(sc.text, hook=bool((getattr(sc, "model_extra", None) or {}).get("hook")), last=(i == len(scenes) - 1))
            if loops and i < len(scenes) - 1 and float(sc.start) < 5.0:
                mood = "hook"                      # the opening seconds are the driving loop: the hook must never feel sleepy
            spans.append((float(sc.start), float(end), mood))
        seed = job.music.seed or job.job_id
        if style == "pulse":
            from . import pulsescore
            x, info = pulsescore.generate(total, spans, seed=seed)
        elif style == "calm":
            from . import calmscore
            x, info = calmscore.generate(total, spans, seed=seed)
        elif loops and style != "loops":
            from . import cinemusic
            x, info = cinemusic.generate(total, spans, seed=seed)
        elif loops:
            from . import loopmusic
            x, info = loopmusic.generate(total, spans, seed=seed)
        else:
            x, info = musicgen.generate(total, spans, seed=seed)
        assets.mkdir(parents=True, exist_ok=True)
        path = assets / "music_synth.wav"
        musicgen.write_wav(path, x)
        job.music.path = str(path)
        if loops:
            print(f"[prep] music ({style}): track for this video, {info['bpm']} bpm, root {info['root_hz']} Hz, loops "
                  + ", ".join(f"{k}@{a:.0f}-{b:.0f}s" for a, b, k in info["spans"]), flush=True)
        else:
            print(f"[prep] music: original track for this video, key root {info['root_hz']} Hz, moods "
                  + ", ".join(f"{k}@{a:.0f}-{b:.0f}s" for a, b, k in info["spans"]), flush=True)
    except Exception as ex:  # noqa
        ctx.warn(f"synth music skipped: {type(ex).__name__}: {ex}")
        print(f"[prep] synth music failed ({ex}); the video gets no music", flush=True)


def prepare(job: Job, profile: dict, workdir: Path, ctx: Ctx) -> None:
    vo, scenes = job.voiceover, job.scenes
    assets = workdir / "assets"

    # 1) narration ------------------------------------------------------------
    if vo and vo.script and not (vo.url or vo.path):
        from .voice import narrate
        print(f"[prep] narrating script (narrator engine: {getattr(vo, 'narrator_engine', 'chatterbox')})", flush=True)
        res = narrate(vo.script, [{"text": s.text} for s in scenes], vo, assets)
        vo.path = str(res["audio_path"])
        if res.get("timing_note"):
            ctx.warn(res["timing_note"])
        vo.words = [Word(**w) for w in res["words"]]
        for i, (s, b) in enumerate(zip(scenes, res["beats"])):
            s.start = 0.0 if i == 0 else float(b["start"])
        for i, s in enumerate(scenes):
            s.end = scenes[i + 1].start if i + 1 < len(scenes) else None
        job.duration = max(job.duration or 0, probe_duration(Path(vo.path)) + float(profile.get("tail_seconds", 0.6)))
    else:
        for i, s in enumerate(scenes):
            if s.start is None:
                raise ValueError("scene.start is required unless voiceover.script is provided")

    # 1b) on-demand music -------------------------------------------------------
    if job.music and job.music.synth and not (job.music.url or job.music.path):
        _make_music(job, scenes, assets, ctx)

    # 2) relative cues -> absolute times -----------------------------------------
    words = [w.model_dump() for w in vo.words] if (vo and vo.words) else []
    for s in scenes:
        end = s.end if s.end is not None else float("inf")
        sw = [w for w in words if s.start - 0.02 <= w["start"] < end]
        for item in [*s.popups, *s.sfx]:
            if item.at is None:
                at = None
                tok = _n(item.word) if item.word else ""
                if tok:
                    for w in sw:
                        if _n(w["w"]) == tok or tok in _n(w["w"]):
                            at = w["start"]
                            break
                item.at = at if at is not None else s.start + item.offset
        if isinstance(s.focus, dict) and s.focus.get("word") and s.focus.get("at") is None:
            ftok = _n(str(s.focus["word"]))
            fat = None
            for w in sw:
                if ftok and (_n(w["w"]) == ftok or ftok in _n(w["w"])):
                    fat = w["start"]
                    break
            if fat is not None:
                s.focus["at"] = fat
        _mk = (getattr(s, "model_extra", None) or {}).get("mark")      # the arrow / circle appears when its word is spoken
        if isinstance(_mk, dict) and _mk.get("word") and _mk.get("at") is None:
            mtok = _n(str(_mk["word"]))
            for w in sw:
                if mtok and (_n(w["w"]) == mtok or mtok in _n(w["w"])):
                    _mk["at"] = w["start"]
                    break

    # 3) images (credit-safe) ---------------------------------------------------
    feats = profile.get("features") or {}
    if feats.get("images", True):
        todo = [s for s in scenes if s.visual.type == "image" and s.visual.prompt
                and not (s.visual.url or s.visual.path)]
        if todo:
            fmt = resolve_format(profile.get("format"), job.format, job.aspect, job.resolution)
            key = lambda s: (s.visual.prompt, tuple(s.visual.characters or ()))
            got = generate_images([key(s) for s in todo], profile.get("image") or {}, workdir, ctx,
                                  (fmt["width"], fmt["height"]))
            for s in todo:
                p = got.get(key(s))
                if p:
                    s.visual.path = str(p)
    elif any(s.visual.type == "image" and s.visual.prompt for s in scenes):
        print("[prep] channel has images off: skipping image generation (no credits spent)", flush=True)
