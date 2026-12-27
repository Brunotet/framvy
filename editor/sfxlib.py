"""
Sound-effect library lookup (restored): a few hundred CC0 / royalty-free clips in sfx_library/ (no voices, no glitch/radio/alarm sounds)
plus the live Freesound CC0 search as a second source. Order for every cue:
  1. exact id in the library index ("freesound:123", "sonniss:abc")
  2. tag / name match in the library (the closest fit for the planner's words, a little random so videos differ)
  3. live Freesound search (CC0 only) when FREESOUND_API_KEY(_2) is set; every find is kept in sfx_library/ for next time
  4. nothing -> the caller falls back to the 14 fixed clips in assets/sfx (editor/sfxbank.py)
`level_clip()` is the volume manager: every clip is brought to the same perceived level before the mixer sees it.
"""
from __future__ import annotations
import json, math, random, re, shutil
from pathlib import Path
from typing import Optional

from .config import ROOT
from .freesound import download_preview, key_from_env, search_cc0
from .sfxmeta import cached as _meta_cached, loudness, norm_gain_db
from .util import Ctx, run

SYNONYMS = {
    "whoosh": ["whoosh", "swoosh", "swish", "swipe", "transition", "sweep", "air"],
    "pop": ["pop", "click", "ui", "bubble", "tick", "blip"],
    "hit": ["hit", "impact", "boom", "thud", "punch", "slam", "braam", "smash"],
    "riser": ["riser", "rise", "build", "tension", "swell", "upward"],
    "ding": ["ding", "bell", "notification", "chime", "success"],
    "drop": ["drop", "downer", "downlifter", "fall", "bass"],
    "coin": ["coin", "coins", "cash", "money", "register"],
    "paper": ["paper", "page", "rustle", "scroll", "book"],
    "type": ["type", "typing", "typewriter", "keyboard", "keys"],
    "step": ["step", "steps", "footsteps", "footstep", "walk"],
    "door": ["door", "knock", "slam", "creak"],
    "camera": ["camera", "shutter", "photo", "flash"],
}
# never used: harsh / radio-like / glitchy sounds and anything with a human voice or an animal
BLOCK_TAGS = {"glitch", "static", "radio", "tv", "distortion", "distorted", "noise", "error", "buzz", "screech", "alarm", "siren",
              "voice", "voices", "vocal", "vocals", "male", "female", "gasp", "yell", "scream", "laugh", "laughter", "announcer",
              "breath", "breaths", "breathing", "grunt", "cough", "sneeze", "whisper", "crowd", "cheer", "applause", "clap",
              "child", "kid", "baby", "speech", "talking", "vox", "creature", "monster", "animal", "dog", "cat", "bird", "roar", "growl",
              # harsh or dramatic sounds that never suit a calm explainer (booms, explosions, punches, sub bass, braams, thunder ...)
              "explosion", "boom", "bomb", "gun", "punch", "braam", "braams", "bram", "distorted", "clipped", "horror", "scary", "weapon",
              "fight", "thunder", "rumble", "laser", "zap", "sub", "bass", "kick", "drum", "drums", "cinematic", "artillery", "missile", "metal", "metallic"}
# sound words the planner may ask for that are never played (too loud, dramatic or noisy); the cue is simply skipped
UNSAFE_WORDS = {"explosion", "explode", "exploding", "thunder", "lightning", "storm", "punch", "slap", "boing", "cork", "bass", "boom", "braam", "bang",
                "airplane", "plane", "jet", "suspense", "heartbeat", "cheer", "applause", "drum", "drums", "wind", "crackle", "fire", "bird", "birds",
                "chirp", "splash", "water", "brush", "flutter", "flag", "crowd", "gasp", "buzzer", "alarm", "siren", "horn", "slam", "impact", "hit",
                "thud", "stab", "kick", "roar", "scream", "glitch", "static", "noise", "sizzle", "foghorn", "cinematic", "dramatic", "epic", "stinger"}
BLOCK_IDS = {"freesound:534695"}
# hand-picked hook hits: SOFT and clean (pops, pings, sparkles, light swooshes). The old booms, explosions and punches were removed on purpose.
# Chosen by ear-free measurement (no clipping, no sub bass, no distortion) and by name; short, bright, friendly.
HOOK_BIG = ["freesound:19284", "sonniss:6fcc864ab4", "freesound:715067", "freesound:511485", "freesound:717771", "freesound:243701"]
HOOK_MID = ["freesound:401542", "freesound:245645", "sonniss:750a3fc964", "freesound:447910", "freesound:200469", "freesound:253168", "freesound:220212"]


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def _expand(tokens: set[str]) -> set[str]:
    out = set(tokens)
    for group in SYNONYMS.values():
        if tokens & set(group):
            out |= set(group)
    return out


class SfxLibrary:
    def __init__(self, ctx: Ctx, cache_dir: Path):
        self.ctx = ctx
        self.cache = cache_dir
        self.cache.mkdir(parents=True, exist_ok=True)
        self.local_dir = ROOT / "sfx_library"
        self.fs_key = key_from_env()
        self.rng = random.Random(ctx.job_id)
        self.used: dict[str, int] = {}
        self.index: list[dict] = []
        p = self.local_dir / "index.json"
        if p.exists():
            try:
                self.index = json.loads(p.read_text(encoding="utf-8"))
            except Exception as ex:
                ctx.warn(f"bad sfx library index: {ex}")

    def _file(self, e: dict) -> Optional[Path]:
        f = self.local_dir / "files" / e["file"]
        return f if f.exists() else None

    def _result(self, e: dict, f: Path) -> dict:
        meta = {k: e[k] for k in ("onset", "peak", "active_end", "duration") if k in e}
        if "onset" not in meta:
            meta = _meta_cached(f, self.cache / "meta")
        dur = float(meta.get("duration") or e.get("duration") or 0.0)
        self.used[e["id"]] = self.used.get(e["id"], 0) + 1
        return {"name": re.sub(r"[^a-z0-9]+", "_", (e.get("name") or e["id"]).lower()).strip("_")[:28] or "sfx", "id": e["id"], "path": f, "dur": dur,
                "onset": float(meta.get("onset", 0.0)), "peak": float(meta.get("peak", 0.0)),
                "active_end": float(meta.get("active_end", dur) or dur), "align": "onset",
                "license": e.get("license", "royalty-free"), "source": e.get("source", "library"), "library": True}

    def from_library(self, query: str, want_len: Optional[float] = None, max_dur: float = 6.0,
                     must_tags: Optional[set] = None) -> Optional[dict]:
        raw = _tokens(query)
        toks = _expand(raw)
        scored = []
        for e in self.index:
            tags = set(e.get("tags", []))
            if tags & BLOCK_TAGS or e.get("id") in BLOCK_IDS or (e.get("duration") or 0) > max_dur:
                continue
            if must_tags and not (tags & must_tags):
                continue
            name_t = _tokens(e.get("name", "")) | _tokens(e.get("category", "")) | _tokens(e.get("pack", ""))
            score = 3 * len(toks & tags) + 2 * len(toks & name_t) + 4 * len(raw & (tags | name_t))
            if len(raw) > 1 and raw <= (tags | name_t):
                score += 6
            if score < 3:
                continue
            if want_len:
                act = e.get("active_end") or e.get("duration") or 0
                if act and act <= want_len * 1.4:
                    score += 3
                elif act and act > want_len * 3:
                    score -= 2
            score -= 2 * self.used.get(e["id"], 0)            # a video does not repeat the same clip
            scored.append((score, e))
        if not scored:
            return None
        scored.sort(key=lambda x: -x[0])
        top = [e for sc, e in scored if sc >= scored[0][0] - 2][:5]
        self.rng.shuffle(top)
        for e in top:
            f = self._file(e)
            if f:
                return self._result(e, f)
        return None

    def by_id(self, sfx_id: str) -> Optional[dict]:
        for e in self.index:
            if e["id"] == sfx_id:
                f = self._file(e)
                if f:
                    return self._result(e, f)
        return None

    def _save(self, item: dict, f: Path, query: str, meta: dict) -> None:
        try:
            sid = f"freesound:{item['id']}"
            if any(e.get("id") == sid for e in self.index):
                return
            files_dir = self.local_dir / "files"
            files_dir.mkdir(parents=True, exist_ok=True)
            dest = files_dir / f"freesound_{item['id']}.mp3"
            if not dest.exists():
                shutil.copyfile(f, dest)
            tags: list[str] = []
            for t in list(item.get("tags") or []) + sorted(_tokens(query)):
                t = str(t).lower().strip()
                if t and t not in tags:
                    tags.append(t)
            dur = float(item.get("duration") or meta.get("duration") or 0)
            entry = {"id": sid, "file": dest.name, "name": item.get("name", ""), "tags": tags[:14], "category": "", "pack": "freesound",
                     "vendor": "", "duration": round(dur, 3), "onset": meta.get("onset", 0.0), "peak": meta.get("peak", 0.0),
                     "active_end": meta.get("active_end", round(dur, 3)), "source": "freesound", "license": "CC0"}
            self.index.append(entry)
            p = self.local_dir / "index.json"
            p.write_text(json.dumps(self.index, indent=1), encoding="utf-8")
        except Exception as ex:
            self.ctx.warn(f"could not keep freesound:{item.get('id')} in the sfx library: {ex}")

    def from_freesound(self, query: str, max_dur: float = 4.0) -> Optional[dict]:
        if not self.fs_key:
            return None
        try:
            results = [r for r in search_cc0(query, self.fs_key, max_dur=max_dur)[:12]
                       if not (set(str(t).lower() for t in (r.get("tags") or [])) & BLOCK_TAGS)][:5]
            self.rng.shuffle(results)
            for item in results:
                f = download_preview(item, self.cache / "freesound")
                if f:
                    meta = _meta_cached(f, self.cache / "meta")
                    self._save(item, f, query, meta)
                    dur = float(meta.get("duration") or item.get("duration") or 0.0)
                    return {"name": "fs_" + str(item["id"]), "id": f"freesound:{item['id']}", "path": f, "dur": dur,
                            "onset": float(meta.get("onset", 0.0)), "peak": float(meta.get("peak", 0.0)),
                            "active_end": float(meta.get("active_end", dur) or dur), "align": "onset",
                            "license": "CC0", "source": "freesound", "library": True}
        except Exception as ex:
            self.ctx.warn(f"freesound lookup failed for '{query}': {ex}")
        return None

    def resolve(self, query: Optional[str] = None, sfx_id: Optional[str] = None, want_len: Optional[float] = None,
                hot: bool = False) -> Optional[dict]:
        if sfx_id:
            r = self.by_id(sfx_id)
            if r:
                return r
        q = (query or "").strip()
        if not q and not hot:
            return None
        if hot:    # the hook hits come from the hand-picked pools (never the same clip twice in one video)
            pool = [i for i in (HOOK_BIG if hot == 1 else HOOK_MID) if self.used.get(i, 0) == 0] or (HOOK_BIG if hot == 1 else HOOK_MID)
            self.rng.shuffle(pool)
            for i in pool:
                r = self.by_id(i)
                if r:
                    return r
        return self.from_library(q, want_len=want_len) or self.from_freesound(q)


def level_clip(src: Path, out: Path, play: float, target_db: float = -13.5) -> Optional[Path]:
    """The volume manager: measure the part of the clip that will really play and bring it to the same perceived level
    (about -13.5 dB, like the fixed clips in assets/sfx: raised 4 dB because the effects could not be heard under the voice and music), longer sounds a little lower. Peaks stay under -1 dBFS (limiter)."""
    try:
        m = loudness(src, 0.0, max(0.1, play))
        if not m:
            return None
        dur_off = -min(6.0, 3.0 * math.log2(max(play, 0.5) / 0.5))
        g = norm_gain_db(m, target_db=target_db + dur_off, peak_ceiling_db=-1.0, lo=-24.0, hi=26.0)
        out.parent.mkdir(parents=True, exist_ok=True)
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-t", f"{play + 0.05:.3f}", "-af",
             f"aformat=sample_fmts=fltp:channel_layouts=mono,aresample=44100,volume={g:.2f}dB,alimiter=limit=0.89:attack=1:release=30:level=disabled",
             "-ar", "44100", "-ac", "1", str(out)])
        return out if out.exists() and out.stat().st_size > 400 else None
    except Exception:
        return None
