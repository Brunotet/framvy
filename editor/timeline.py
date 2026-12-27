"""
Compile (job + channel profile) into:
  - timeline.json  : what the browser stage renders (visuals, popups, captions, look)
  - timeline["audio"]: voice / music / speech segments / placed sound effects. HyperFrames plays ALL audio
                     itself (hf_compose.py emits the <audio> tags).
  - sfx plan       : [{path, delay, ...}] ONLY for the legacy ffmpeg mixer (editor/audio.py), used when the old
                     built-in stage renderer is the fallback
Channels choose their own ingredients: images are OPTIONAL per channel and per scene.
A scene that asks for an image but can't have one (channel has images off, download
failed) quietly becomes a kinetic-text scene, so nothing ever breaks.
"""
from __future__ import annotations
import json, re, subprocess
from pathlib import Path
from typing import Optional

from .assets import fetch, valid_image
from .captions import build_chunks, words_from_scenes
from .config import ROOT, resolve_format
from .schema import Job
from . import sfxbank
from .sfxlib import SfxLibrary, level_clip, UNSAFE_WORDS

SFX_MAX_NUDGE = 0.6   # seconds a content sound may be pushed away from its cue to dodge a spoken word
from .util import Ctx, probe_duration

MOTIONS = ["zoom_in", "pan_left", "zoom_out", "pan_right", "push", "float"]


def _character(profile: dict, scene, ctx: Ctx) -> Optional[dict]:
    spec = scene.character
    name = profile.get("character")
    if not spec or not name:
        return None
    if spec is True:
        spec = {}
    elif isinstance(spec, str):
        spec = {"pose": spec}
    man_path = ROOT / "characters" / name / "manifest.json"
    if not man_path.exists():
        ctx.warn(f"character '{name}' has no manifest; skipped")
        return None
    man = json.loads(man_path.read_text(encoding="utf-8"))
    poses = man.get("poses", {})
    pose = spec.get("pose") or man.get("default_pose") or next(iter(poses), None)
    f = poses.get(pose)
    if not f or not (man_path.parent / f).exists():
        ctx.warn(f"character '{name}' pose '{pose}' image missing; skipped")
        return None
    return {"src": (man_path.parent / f).resolve().as_uri(),
            "side": spec.get("side", man.get("side", "left")),
            "action": spec.get("action", man.get("action", "bounce")),
            "scale": spec.get("scale", man.get("scale", 0.42))}


def compile_job(job: Job, profile: dict, workdir: Path, ctx: Ctx):
    fmt = resolve_format(profile.get("format"), job.format, job.aspect, job.resolution)
    W, H, FPS = fmt["width"], fmt["height"], fmt["fps"]
    assets_dir = workdir / "assets"

    # ---- audio inputs -------------------------------------------------
    voice_path = None
    if job.voiceover and (job.voiceover.url or job.voiceover.path):
        voice_path = fetch(job.voiceover.url, job.voiceover.path, assets_dir, ctx)
        if not voice_path:
            ctx.warn("voiceover could not be fetched; rendering without it")
    if voice_path:
        from .mastering import clean_voice
        from . import studio
        voice_path = clean_voice(Path(voice_path), Path(voice_path).with_name("voice_clean.wav"), studio=studio.STATE["used"])
    voice_dur = probe_duration(voice_path) if voice_path else 0.0

    music_cfg = {**(profile.get("music") or {})}
    if job.music:
        music_cfg.update({k: v for k, v in job.music.model_dump().items() if v is not None})
    music_path = fetch(music_cfg.get("url"), music_cfg.get("path"), assets_dir, ctx) if (
        music_cfg.get("url") or music_cfg.get("path")) else None
    if music_path and not _switch("music"):
        print("[audio] background music is switched off (editor/switches.json: music=false); rendering voice and sound effects only")
        music_path, music_cfg = None, {}
    if music_path:
        from .mastering import level_music
        music_path = level_music(Path(music_path), Path(music_path).with_name("music_leveled.wav"))

    # ---- scene timing -------------------------------------------------
    scenes = sorted(job.scenes, key=lambda s: s.start)
    last_end = max([s.end or 0 for s in scenes] + [scenes[-1].start + 2.0])
    total = max(job.duration or 0, voice_dur, last_end)
    for i, s in enumerate(scenes):
        if s.end is None:
            s.end = scenes[i + 1].start if i + 1 < len(scenes) else total
    scenes[-1].end = max(scenes[-1].end, total)

    feats = profile.get("features") or {}
    images_on = feats.get("images", True)
    popups_on = feats.get("popups", True)
    palette = profile.get("palette") or [["#0f0c29", "#302b63"]]
    mot_default = profile.get("motion_default", "auto")
    trans_default = profile.get("transition_default", "whip")
    trans_dur = float(profile.get("transition_duration", 0.28))

    # ---- maps: at most MAX_MAPS per video and never on the hook (the opening argument shows its two characters) ----------------
    def _x(sc, k):
        return (getattr(sc, "model_extra", None) or {}).get(k)
    flagged = {j for j, sc in enumerate(scenes) if _x(sc, "hook") or _x(sc, "speaker") in ("A", "B")}
    hook_idx = {j for j in flagged if j < 8} or {j for j in range(min(2, len(scenes)))}
    maps_left = int(feats.get("max_maps", 2))

    tl_scenes, sfx_cues = [], []
    sfx_cfg = profile.get("sfx") or {}
    sfx_on = sfx_cfg.get("enabled", True)
    auto = sfx_cfg.get("auto", True)
    sfx_gain = float(sfx_cfg.get("gain", 0.7))
    lively = bool(sfx_cfg.get("lively", False))   # upbeat storytelling sound design (bright short sounds, a whoosh on every scene change)
    n_trans, last_content = 0, -9
    sfxlib = None
    if sfx_on and sfx_cfg.get("library", True) and (ROOT / "sfx_library" / "index.json").exists():
        try:
            sfxlib = SfxLibrary(ctx, workdir / "sfx_cache")
        except Exception as ex:
            ctx.warn(f"sfx library unavailable: {ex}")

    for i, s in enumerate(scenes):
        sid = s.id or f"s{i + 1}"
        v = s.visual
        vis = {"type": "text", "text": v.text or s.text, "motion": "none"}
        if v.type == "image":
            img = None
            if images_on:
                p = fetch(v.url, v.path, assets_dir, ctx)
                if p and valid_image(p):
                    img = p
                elif v.url or v.path:
                    ctx.warn(f"scene {sid}: image unusable -> text fallback")
            if img:
                vis = {"type": "image", "src": img.resolve().as_uri(), "fit": v.fit}
        elif v.type == "none":
            vis = {"type": "none"}
        mp = None
        _mp = s.map if isinstance(s.map, dict) else {}
        _extra = getattr(s, "model_extra", None) or {}
        _cities_in = _mp.get("cities") or _extra.get("cities")          # list of city names from the builder
        _kind = str(_mp.get("place_kind") or _extra.get("place_kind") or "").lower()   # country | city | region
        if (_mp.get("place") or _cities_in) and feats.get("maps", True) and (i in hook_idx or maps_left <= 0):
            ctx.warn(f"scene {sid}: map skipped ({'hook scene' if i in hook_idx else 'video already has the maximum of maps'}); the picture is used")
        elif (_mp.get("place") or _cities_in) and feats.get("maps", True):
            from . import mapdata
            mi = mapdata.find(str(_mp["place"])) if _mp.get("place") else None
            cities = []
            if _kind not in ("country", "region"):
                cities = mapdata.cities_from_names(_cities_in if isinstance(_cities_in, list) else [_cities_in] if _cities_in else [])
                if not cities and _kind in ("", "city") and _mp:   # fallback: well-known city names in the narration
                    cities = mapdata.cities_in_text(s.text or "")
            if mi is None and cities:
                mi = mapdata.country_of_city(cities[0])
            if mi is not None or cities:
                mp = {"type": "map", "idx": mi, "place": str(_mp.get("place") or (cities[0]["name"] if cities else "")),
                      "flag": bool(_mp.get("flag", True)), "icons": [str(x) for x in (_mp.get("icons") or [])][:2]}
                if cities:
                    mp["cities"] = cities
                    mp["flag"] = bool(_mp.get("flag", False)) if "flag" in _mp else False   # a city pin replaces the country flag badge unless asked
        if mp:
            vis = mp
            maps_left -= 1
        motion = v.motion or (mot_default if mot_default != "auto" else MOTIONS[i % len(MOTIONS)])
        if vis["type"] == "image":
            vis["motion"] = motion
            _mk = (getattr(s, "model_extra", None) or {}).get("mark")
            if isinstance(_mk, dict) and isinstance(_mk.get("box"), (list, tuple)) and len(_mk["box"]) == 4:
                vis["mark"] = {"kind": str(_mk.get("kind") or "arrow"), "box": [float(x) for x in _mk["box"]], "blink": bool(_mk.get("blink"))}
                if _mk.get("at") is not None:
                    vis["mark"]["at"] = float(_mk["at"])
            if isinstance(s.focus, dict) and s.focus.get("at") is not None:
                vis["focus"] = {"at": float(s.focus["at"]), "x": float(s.focus.get("x", 50)), "y": float(s.focus.get("y", 55)),
                                "amount": float(s.focus.get("amount", 0.16))}
        elif vis["type"] == "text":
            vis["motion"] = "none"

        trans = (s.transition or trans_default) if i > 0 else "cut"
        if vis["type"] == "map" and tl_scenes and tl_scenes[-1]["visual"]["type"] == "map":
            trans = "cut"   # the camera keeps flying from the previous country
        popups = []
        if popups_on:
            for p in s.popups:
                p_at = p.at if p.at is not None else s.start + p.offset
                popups.append({**p.model_dump(), "at": p_at, "color": p.color or profile.get("accent", "#FFD400")})
        # sound design: a soft whoosh on every non-cut scene change + AT MOST ONE content sound per scene
        # (the planner's first usable cue, else a pop for the first pop-up)
        if sfx_on and (auto or lively) and i > 0 and trans != "cut":
            tq = sfxbank.LIVELY_TRANSITIONS[n_trans % len(sfxbank.LIVELY_TRANSITIONS)] if lively else sfx_cfg.get("transition_query", "whoosh")
            n_trans += 1
            sfx_cues.append({"kind": "transition", "query": tq,
                             "at": s.start, "scene": i, "until": s.end, "align": "peak", "gain": sfx_gain})
        if sfx_on:
            picked = None
            for c in s.sfx:
                hot = int(getattr(c, "hot", 0) or 0)           # 1 = big hook hit, 2 = medium hook hit (cinematic impact pool)
                if sfxlib is not None or sfxbank.resolve(c.id) or sfxbank.resolve(c.query):
                    c_at = c.at if c.at is not None else s.start + c.offset
                    picked = {"kind": "content", "name": None, "query": c.query or c.id, "id": c.id, "hot": hot, "at": c_at, "scene": i,
                              "until": s.end, "align": c.align, "gain": c.gain, "dur": c.dur, "vol": getattr(c, "vol", None)}
                    break
                ctx.warn(f"scene {sid}: no sound for '{c.query or c.id}': skipped")
            if not picked and auto and popups:
                picked = {"kind": "content", "name": "pop", "query": "pop", "at": popups[0]["at"], "scene": i,
                          "until": s.end, "align": "onset", "gain": sfx_gain}
            if not picked and auto:   # every scene gets one content sound (the hook always): keyword guess, else a gentle rotation
                nm = ("impact" if i == 0 else None) or sfxbank.guess_from_text(s.text) or sfxbank.FALLBACK_CYCLE[i % len(sfxbank.FALLBACK_CYCLE)]
                picked = {"kind": "content", "name": nm, "query": nm, "at": s.start + (0.05 if i == 0 else 0.12), "scene": i,
                          "until": s.end, "align": "onset", "gain": sfx_gain}
            if lively and not picked and i == 0:
                picked = {"kind": "content", "name": "hit_big", "query": "hit_big", "at": s.start, "scene": 0,
                          "until": s.end, "align": "onset", "gain": sfx_gain}     # the hook always opens with the big hit
            if lively and not picked and 0 < i <= 3 and i in hook_idx:
                nm = "thump" if i % 2 else "snap"                                 # every hook line change lands with a punch, never silence
                picked = {"kind": "content", "name": nm, "query": nm, "at": s.start + 0.02, "scene": i,
                          "until": s.end, "align": "onset", "gain": sfx_gain}
            if lively and not picked:
                # storytelling rhythm: a light bright sound on every second scene the Brain left silent, a payoff sound on the last scene
                if i == len(scenes) - 1 and i > 0:
                    nm = "level_up"
                elif i > 0 and i - last_content >= 2:
                    nm = sfxbank.LIVELY_FILL[i % len(sfxbank.LIVELY_FILL)]
                else:
                    nm = None
                if nm:
                    picked = {"kind": "content", "name": nm, "query": nm, "at": s.start + 0.12, "scene": i,
                              "until": s.end, "align": "onset", "gain": sfx_gain}
            if picked:
                sfx_cues.append(picked)
                last_content = i

        tl_scenes.append({
            "id": sid, "start": s.start, "end": s.end, "text": s.text,
            "bg": palette[i % len(palette)], "visual": vis,
            "transition": {"type": trans, "dur": trans_dur},
            "popups": popups, "character": _character(profile, s, ctx),
        })

    # ---- backdrops: a pale setting behind every picture scene (channel feature `backdrops`) -----------------------------------
    if feats.get("backdrops", False):
        from . import backdrop
        metas = [{"text": sc.text, "prompt": getattr(sc.visual, "prompt", None), "speaker": _x(sc, "speaker"), "bg": _x(sc, "bg")} for sc in scenes]
        kinds = backdrop.assign(metas, seed=job.job_id)
        for ts, kd in zip(tl_scenes, kinds):
            if ts["visual"]["type"] == "image":
                ts["visual"]["backdrop"] = kd
        print("[backdrop] " + " ".join(f"{ts['id']}:{kd}" for ts, kd in zip(tl_scenes, kinds)), flush=True)

    # ---- captions -----------------------------------------------------
    cap_cfg = {**(profile.get("captions") or {}), **((profile.get("captions_landscape") or {}) if W > H else {}),
               **(job.captions or {})}
    chunks = []
    if cap_cfg.get("style", "karaoke") != "none":
        words = [w.model_dump() for w in job.voiceover.words] if (job.voiceover and job.voiceover.words) else []
        if not words:
            words = words_from_scenes([{"text": s["text"], "start": s["start"], "end": s["end"]} for s in tl_scenes])
        chunks = build_chunks(words, int(cap_cfg.get("max_words", 3)), int(cap_cfg.get("max_chars", 22)))

    # ---- sound effects: vocabulary lookup + placement (no network; files live in assets/sfx) -------------
    words = [w.model_dump() for w in job.voiceover.words] if (job.voiceover and job.voiceover.words) else []
    plan, placed = [], []
    whoosh_end = {}                                   # scene index -> when its transition whoosh stops being audible
    if lively:
        # not busy: a scene that opens with its own content sound (within 0.5 s of the cut) does not also get the transition whoosh
        opens = {c["scene"] for c in sfx_cues if c["kind"] == "content" and float(c["at"]) - float(scenes[c["scene"]].start) < 0.5}
        sfx_cues = [c for c in sfx_cues if not (c["kind"] == "transition" and c["scene"] in opens)]
    for cue in sorted(sfx_cues, key=lambda c: (c["kind"] != "transition", c["at"])):   # whooshes first
        m = None
        hot = int(cue.get("hot") or 0)
        if cue["kind"] == "transition":
            nm0 = sfxbank.resolve(cue["query"])
            m = sfxbank.info(nm0) if nm0 else None
            name = nm0
        else:
            q0 = cue.get("query") or cue.get("id")
            if not hot and not (lively and cue["scene"] == 0) and q0 and (set(re.findall(r"[a-z0-9]+", str(q0).lower())) & (UNSAFE_WORDS - set(sfx_cfg.get("allow") or []))):
                print(f"[sfx] skipped '{q0}' (too harsh for this channel)", flush=True)
                continue
            exact = sfxbank.resolve(q0) if (q0 and " ".join(re.findall(r"[a-z0-9]+", str(q0).lower())).replace(" ", "_") in sfxbank.VOCAB) else None
            want_len = max(0.3, float(cue["until"]) - float(cue["at"])) if cue.get("until") else None
            if exact and not hot:
                m = sfxbank.info(exact)                                   # the curated, already levelled clips for the plain UI words
            if not m and sfxlib is not None:
                m = sfxlib.resolve(query=cue.get("query"), sfx_id=cue.get("id"), want_len=want_len, hot=hot)
            if not m:
                nm0 = sfxbank.resolve(cue.get("id")) or sfxbank.resolve(cue.get("query"))
                m = sfxbank.info(nm0) if nm0 else None
            name = m["name"] if m else None
        if lively and cue["kind"] == "content":
            # lively channels only use the bright vocabulary (no cinematic library clips): hook hits become a thump / bright pop
            nm1 = "thump" if (hot == 1 or (hot == 2 and cue["scene"] == 0)) else (("snap" if cue["scene"] % 2 else "pop_bright") if hot == 2 else None)
            if nm1 is None:
                nm1 = cue.get("name") or sfxbank.resolve(cue.get("id")) or sfxbank.resolve(cue.get("query"))
                keep = {"impact", "heartbeat", "riser"} if sfx_cfg.get("cinematic") else set()    # the cinematic channel plays the real tension sounds
                nm1 = (nm1 if nm1 in keep else sfxbank.LIVELY_SWAP.get(nm1, nm1)) if nm1 else None
                if nm1 == "pop_bright" and cue["scene"] % 3 == 2:
                    nm1 = "bubble"                                           # a little variety between the plain pops
            # the hook must hit: the very first moment is the big impact; the next hook lines get punchy hits, never a soft pop
            if cue["scene"] == 0:
                nm1 = "hit_big"
            elif cue["scene"] <= 3 and float(scenes[cue["scene"]].start) < 12.0 and nm1 in (None, "pop_bright", "bubble", "snap", "sparkle", "boing"):
                nm1 = "thump" if cue["scene"] % 2 else "snap"
            m = sfxbank.info(nm1) if nm1 else None
            name = nm1 if m else None
        if not m:
            continue
        at = float(cue["at"])
        if name == "hit_big":
            at = float(scenes[cue["scene"]].start)                       # exactly on the first word
        if cue["kind"] == "content":
            if not hot and name != "hit_big":
                at = max(at, whoosh_end.get(cue["scene"], 0.0))          # never stack on the transition whoosh
                wanted = at
                for _ in range(2):                                        # never land inside a spoken word
                    for w in words:
                        if w["start"] - 0.02 <= at < w["end"] - 0.05:
                            at = w["end"] + 0.03
                if at - wanted > SFX_MAX_NUDGE:   # continuous speech: the nudge cascades word by word to the next pause
                    at = wanted                   # keep the cue where it was asked for (hf_compose ducks it under speech)
        align = m["align"] if name in sfxbank.PEAK_ALIGNED else cue.get("align", "onset")
        anchor = {"peak": m["peak"], "end": m["active_end"]}.get(align, m["onset"])
        start = max(0.0, at - anchor)
        limit = float(cue["until"] or total) if cue["kind"] == "content" else total
        play = min(m["dur"], limit - start, total - start)
        if cue.get("dur"):
            play = min(play, float(cue["dur"]))
        if hot:                                                       # a hook hit may ring on into the next scene
            play = min(m["dur"], total - start, 1.9 if hot == 1 else 1.3)
        if name == "hit_big":
            play = min(m["dur"], total - start)
        if play < min(0.2, m["dur"]):
            ctx.warn(f"sfx '{name}' at {at:.2f}s dropped: not enough room before its scene/video ends")
            continue
        cut = play < m["dur"] - 1e-3
        if cue["kind"] == "transition":
            whoosh_end[cue["scene"]] = start + m["active_end"]
        src_path = m["path"]
        if m.get("library"):                                          # volume manager: every library clip is levelled to the same loudness
            lv = level_clip(Path(m["path"]), workdir / "sfx_leveled" / f"{len(placed) + 1:02d}.wav", play)
            if lv:
                src_path = lv
        vol = cue.get("vol") or ({1: 0.60, 2: 0.50}.get(hot))
        if name == "hit_big":
            vol = 1.0                                              # the hook hit is never turned down by a planner's "calm" setting
        elif lively and cue["scene"] in hook_idx and 0 < cue["scene"] <= 3 and cue["kind"] == "content":
            vol = max(float(vol or 0), 0.85)                       # the other hook lines punch too
        elif lively and cue["kind"] == "content":
            vol = max(float(vol or 0), 0.78)                       # story effects were set to 0.4-0.5 by the planner and could not be heard
        print(f"[sfx] {at:6.2f}s {cue['kind']:10s} {str(name)[:30]:30s} {m.get('id') or ''} vol={vol} play={play:.2f}", flush=True)
        placed.append({"name": name, "src": Path(src_path).resolve().as_uri(), "start": round(start, 3), "dur": round(play, 3),
                       "cut": cut, "scene": cue["scene"], "kind": cue["kind"], "vol": vol, "hot": hot})
        plan.append({"path": str(m["path"]), "delay": start, "trim": 0.0, "play": play,
                     "fade": min(0.14, play * 0.5) if cut else 0.03, "gain": float(cue["gain"])})
        ctx.credits.append({"at": round(at, 3), "id": m.get("id") or f"assets/sfx/{name}.mp3", "name": name, "source": m["source"],
                            "license": m["license"], "align": align, "played": round(play, 3), "cut": cut, "hot": hot})

    audio_tl = _audio_timeline(voice_path, music_path, music_cfg, job, words, total, placed, ctx)

    theme = {k: profile.get(k) for k in ("text_color", "accent", "font_family", "font_file", "font_google", "uppercase")}
    if theme.get("font_file"):
        fp = (ROOT / theme["font_file"]) if not Path(theme["font_file"]).is_absolute() else Path(theme["font_file"])
        theme["font_file"] = fp.resolve().as_uri() if fp.exists() else None
    timeline = {
        "width": W, "height": H, "fps": FPS, "duration": total,
        "theme": theme, "look": profile.get("look") or {},
        "layout": profile.get("layout") or {}, "header": profile.get("header") or {},
        "scenes": tl_scenes,
        "captions": {**cap_cfg, "chunks": chunks},
        "audio": audio_tl,
    }
    return timeline, plan, {"voice": voice_path, "music": music_path,
                            "voice_gain": job.voiceover.gain if job.voiceover else 1.0,
                            "music_gain": float(music_cfg.get("gain", 0.14))}


def _mean_db(path: Path, seconds: float = 90.0) -> Optional[float]:
    """Mean level in dBFS via ffmpeg volumedetect (None if ffmpeg is unavailable)."""
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-t", f"{seconds:.0f}", "-i", str(path), "-af", "volumedetect",
                            "-f", "null", "-"], capture_output=True, text=True, timeout=120)
        m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", r.stderr)
        return float(m.group(1)) if m else None
    except Exception:
        return None


def _speech_segments(voice_path, words: list, total: float) -> list:
    """[(start, end)] where someone is talking: from word timestamps, else ffmpeg silencedetect, else the whole video."""
    segs: list = []
    if words:
        for w in sorted(words, key=lambda w: w["start"]):
            if segs and w["start"] - segs[-1][1] < 0.45:          # short gaps inside a sentence stay one segment
                segs[-1][1] = max(segs[-1][1], w["end"])
            else:
                segs.append([float(w["start"]), float(w["end"])])
        return segs
    if voice_path:
        try:
            r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(voice_path), "-af", "silencedetect=noise=-38dB:d=0.45",
                                "-f", "null", "-"], capture_output=True, text=True, timeout=120)
            t, sil = 0.0, []
            for line in r.stderr.splitlines():
                a = re.search(r"silence_start: (-?[\d.]+)", line)
                b = re.search(r"silence_end: ([\d.]+)", line)
                if a:
                    sil.append([max(0.0, float(a.group(1))), None])
                if b and sil and sil[-1][1] is None:
                    sil[-1][1] = float(b.group(1))
            end = probe_duration(Path(voice_path))
            for a0, b0 in sil:
                if a0 > t:
                    segs.append([t, a0])
                t = b0 if b0 is not None else end
            if t < end:
                segs.append([t, end])
            return [x for x in segs if x[1] - x[0] > 0.05]
        except Exception:
            pass
    return [[0.0, total]] if voice_path else []


def _switch(name: str, default: bool = True) -> bool:
    """One-line on/off switches kept in editor/switches.json (env SWITCH_<NAME>=0/1 overrides the file)."""
    import os
    env = os.environ.get("SWITCH_" + name.upper())
    if env is not None and env != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    try:
        return bool(json.loads(Path(__file__).with_name("switches.json").read_text()).get(name, default))
    except Exception:
        return default


def _audio_timeline(voice_path, music_path, music_cfg: dict, job, words: list, total: float, placed: list, ctx: Ctx):
    """Everything HyperFrames needs to play the sound track itself. Volumes are applied in hf_compose.py."""
    if not (voice_path or music_path or placed):
        return None
    out = {"voice": None, "music": None, "speech": _speech_segments(voice_path, words, total), "sfx": placed,
           "voice_db": None, "music_db": None, "music_gain": None}
    if voice_path:
        out["voice"] = {"src": Path(voice_path).resolve().as_uri(), "gain": float(job.voiceover.gain if job.voiceover else 1.0),
                        "dur": probe_duration(Path(voice_path))}
        out["voice_db"] = _mean_db(Path(voice_path))
        from . import studio
        if studio.STATE["used"] and out["voice_db"] is not None:
            # the studio chain lifted the main voice; the music bed keeps following the level the voice had before that
            out["voice_db"] -= studio.STATE["ref_boost_db"]
    if music_path:
        out["music"] = {"src": Path(music_path).resolve().as_uri(), "dur": probe_duration(Path(music_path))}
        out["music_db"] = _mean_db(Path(music_path))
        if job.music and job.music.gain is not None:          # an explicit gain on the job wins over the automatic level
            out["music_gain"] = float(job.music.gain)
    return out


def timeline_end(scenes, total: float) -> float:
    return float(total)
