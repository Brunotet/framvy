"""
Timeline -> HyperFrames project (index.html with data-attributes + one paused GSAP timeline).
Everything is deterministic (no wall-clock animation), so HyperFrames can seek frame-exact.

Transitions: native GSAP ones (fade, whip, zoom, flash, cut) work for any pattern of cuts.
GPU-style shader transitions (HyperShader) are used when a scene's `transition` is a shader
name (e.g. "glitch", "light-leak", "cinematic-zoom"). HyperShader needs ONE contiguous run of
shader boundaries, so the longest run is used and the rest fall back to "flash".
"""
from __future__ import annotations
import html, json, math, shutil
from pathlib import Path
from urllib.parse import unquote, urlparse

from .config import ROOT
from . import backdrop, mapdata, maps_hf, marks

# ======================================================================================================
# AUDIO TUNING BLOCK: every volume of the sound track lives here. HyperFrames plays and mixes all audio
# (<audio> tags + data-volume + data-automation lanes + a master bus); nothing is premixed with ffmpeg.
# Sound effects sit ~4.5 dB above the old mix and music ~3.5 dB below it (sfx > music bed, both < voice).
# Linear volumes: 1.0 = unity, 0.5 = -6 dB, 0.25 = -12 dB, 0.1 = -20 dB.
# ======================================================================================================
VOICE_VOL = 1.0                  # voice-over (times the job's voiceover.gain)
MUSIC_OPEN_BELOW_VOICE_DB = -12.0  # music level in the pauses, relative to the voice's mean level (auto-leveled); was -14.5: the bed is now clearly there
MUSIC_DUCK_DB = 5.0              # extra dip while the voice speaks -> the bed sits about -15.5 dB under the voice: present but never competing
MUSIC_VOL_FALLBACK = 0.17        # data-volume of the bed when levels cannot be measured (no ffmpeg)
MUSIC_VOL_MIN, MUSIC_VOL_MAX = 0.055, 0.85
MUSIC_VOL_NO_VOICE = 0.31        # bed volume when the video has no voice-over at all
DUCK_ATTACK, DUCK_RELEASE = 0.12, 0.38   # seconds: music goes down just BEFORE a phrase and comes back right after it (follows the voice-over)
DUCK_MERGE_GAP = 0.45            # speech separated by less than this keeps the music ducked; a longer gap (end of a sentence) lets it breathe up
MUSIC_FADE_IN, MUSIC_FADE_OUT, MUSIC_LOOP_FADE = 0.6, 1.0, 0.15
END_RELEASE, END_OPEN = 2.2, 0.45   # after the LAST phrase the bed comes back slowly and only part of the way (no surge before the fade-out)
SFX_VOL = {                      # per-sound level (all clips are pre-leveled to about -16 dB mean in assets/sfx)
    "whoosh": 0.58, "impact": 0.78, "pop": 0.62, "click": 0.58, "ding": 0.58, "heartbeat": 0.62, "paper": 0.52,
    "coins": 0.52, "cash_register": 0.58, "shutter": 0.62, "crowd": 0.46, "riser": 0.42, "buzzer": 0.46, "cheer": 0.46,
    # upbeat kit (short clips measure quieter, so they get a little more)
    "swish": 0.52, "whoosh_fast": 0.52, "swipe_up": 0.56, "pop_bright": 0.66, "bubble": 0.58, "sparkle": 0.54,
    "thump": 0.66, "snap": 0.84, "level_up": 0.56, "boing": 0.58, "hit_big": 0.95,
}
SFX_VOL_DEFAULT = 0.52
SFX_UNDER_SPEECH = 0.92          # extra factor for a sound that starts while the voice is speaking
SFX_BOOST = 1.6                  # all sound effects +2.3 dB more (was 1.35, +4.7 dB in total vs the first mix): bright and clearly audible next to the voices
SFX_CUT_FADE = 0.08              # fade-out (s) for a sound that is cut short by its scene
MASTER_TRUEPEAK_DB = -1.0        # delivery ceiling (dBTP) of the master bus; lookahead/release below
MASTER_LOOKAHEAD_MS, MASTER_RELEASE_MS = 3, 80
# track indexes of the audio clips (the picture uses track 0)
TRACK_VOICE, TRACK_MUSIC, TRACK_SFX = 10, 11, 20

SHADERS = {"domain-warp", "ridged-burn", "whip-pan", "sdf-iris", "ripple-waves", "gravitational-lens",
           "cinematic-zoom", "chromatic-split", "swirl-vortex", "thermal-distortion",
           "flash-through-white", "cross-warp-morph", "light-leak", "glitch"}
NATIVE = {"cut", "fade", "whip", "zoom", "flash"}
GRADES = {"warm": "contrast(1.08) saturate(1.15) sepia(.10)", "cool": "contrast(1.08) saturate(1.05) hue-rotate(-8deg)",
          "punchy": "contrast(1.15) saturate(1.3)", "none": "none"}
VENDOR = {  # file -> source inside node_modules
    "gsap.min.js": "gsap/dist/gsap.min.js",
    "hyperframe.runtime.iife.js": "@hyperframes/core/dist/hyperframe.runtime.iife.js",
    "shader-transitions.js": "@hyperframes/shader-transitions/dist/index.global.js",
}


def available() -> bool:
    return all((ROOT / "node_modules" / src).exists() for src in VENDOR.values())


def _uri_to_path(uri: str) -> Path:
    return Path(unquote(urlparse(uri).path))


def _copy_asset(uri: str, assets: Path, seen: dict) -> str:
    if uri in seen:
        return seen[uri]
    src = _uri_to_path(uri)
    name = f"{len(seen):03d}_{src.name}"
    shutil.copy(src, assets / name)
    seen[uri] = f"assets/{name}"
    return seen[uri]


def _f(x: float) -> str:
    return f"{x:.3f}"


def _motion_js(sel: str, motion: str, st: float, dur: float, H: int, L: list, gentle: bool = False):
    """Camera move on a picture. `gentle` (framed pictures) keeps the WHOLE drawing visible: the move starts at scale 1 (nothing cropped)
    and never goes past about 1.09, so the picture is shown as it was drawn instead of a tight crop."""
    d = _f(dur)
    if gentle:
        if motion == "zoom_in":
            L.append(f'tl.fromTo("{sel}",{{scale:1.0}},{{scale:1.07,duration:{d},ease:"none"}},{_f(st)});')
        elif motion == "zoom_out":
            L.append(f'tl.fromTo("{sel}",{{scale:1.07}},{{scale:1.0,duration:{d},ease:"none"}},{_f(st)});')
        elif motion in ("pan_left", "pan_right"):
            a, b = (2.5, -2.5) if motion == "pan_left" else (-2.5, 2.5)
            L.append(f'tl.fromTo("{sel}",{{scale:1.06,xPercent:{a}}},{{xPercent:{b},duration:{d},ease:"sine.inOut"}},{_f(st)});')
        elif motion == "float":
            n = max(0, int(dur / 1.6) - 1)
            L.append(f'tl.fromTo("{sel}",{{scale:1.04,yPercent:-1.2}},{{yPercent:1.2,duration:1.6,ease:"sine.inOut",yoyo:true,repeat:{n}}},{_f(st)});')
        elif motion == "push":
            L.append(f'tl.fromTo("{sel}",{{scale:1.0}},{{scale:1.06,duration:0.55,ease:"expo.out"}},{_f(st)});')
            L.append(f'tl.to("{sel}",{{scale:1.09,duration:{_f(max(0.1, dur - 0.55))},ease:"none"}},{_f(st + 0.55)});')
        elif motion == "shake":
            L.append(f'tl.fromTo("{sel}",{{scale:1.06}},{{scale:1.09,duration:{d},ease:"none"}},{_f(st)});')
            for k in range(23):
                amp = 12 * math.exp(-k * 0.18) + 2
                dx, dy = math.sin(k * 2.1) * amp, math.cos(k * 1.7 + 0.8) * amp * 0.8
                L.append(f'tl.to("{sel}",{{x:{dx:.1f},y:{dy:.1f},duration:0.04,ease:"none"}},{_f(st + k * 0.04)});')
            L.append(f'tl.to("{sel}",{{x:0,y:0,duration:0.12,ease:"power2.out"}},{_f(st + 23 * 0.04)});')
        return
    d = _f(dur)
    if motion == "zoom_in":
        L.append(f'tl.fromTo("{sel}",{{scale:1.04}},{{scale:1.22,duration:{d},ease:"none"}},{_f(st)});')
    elif motion == "zoom_out":
        L.append(f'tl.fromTo("{sel}",{{scale:1.22}},{{scale:1.04,duration:{d},ease:"none"}},{_f(st)});')
    elif motion in ("pan_left", "pan_right"):
        a, b = (5, -5) if motion == "pan_left" else (-5, 5)
        L.append(f'tl.fromTo("{sel}",{{scale:1.16,xPercent:{a}}},{{xPercent:{b},duration:{d},ease:"sine.inOut"}},{_f(st)});')
    elif motion == "float":
        n = max(0, int(dur / 1.6) - 1)
        L.append(f'tl.fromTo("{sel}",{{scale:1.1,yPercent:-1.5}},{{yPercent:1.5,duration:1.6,ease:"sine.inOut",yoyo:true,repeat:{n}}},{_f(st)});')
    elif motion == "push":
        L.append(f'tl.fromTo("{sel}",{{scale:1.02}},{{scale:1.2,duration:0.55,ease:"expo.out"}},{_f(st)});')
        L.append(f'tl.to("{sel}",{{scale:1.27,duration:{_f(max(0.1, dur - 0.55))},ease:"none"}},{_f(st + 0.55)});')
    elif motion == "shake":
        L.append(f'tl.fromTo("{sel}",{{scale:1.12}},{{scale:1.22,duration:{d},ease:"none"}},{_f(st)});')
        for k in range(23):
            amp = 26 * math.exp(-k * 0.18) + 3
            dx, dy = math.sin(k * 2.1) * amp, math.cos(k * 1.7 + 0.8) * amp * 0.8
            L.append(f'tl.to("{sel}",{{x:{dx:.1f},y:{dy:.1f},duration:0.04,ease:"none"}},{_f(st + k * 0.04)});')
        L.append(f'tl.to("{sel}",{{x:0,y:0,duration:0.12,ease:"power2.out"}},{_f(st + 23 * 0.04)});')

# ---------------------------------------------------------------------------------- audio (HyperFrames mixes it)
def _attr(obj) -> str:
    return html.escape(json.dumps(obj, separators=(",", ":")), quote=True)


def _music_curve(speech: list, total: float, ducking: bool) -> list:
    """Global piecewise-linear gain of the music bed [(t, v)], v in 0..1 (1 = bed open, MUSIC_DUCK = voice speaking)."""
    duck = 10 ** (-MUSIC_DUCK_DB / 20)
    pts = [(0.0, 0.0), (min(MUSIC_FADE_IN, total / 4), 1.0)]
    if ducking:
        merged: list = []
        for a, b in sorted(speech):
            if merged and a - merged[-1][1] < DUCK_MERGE_GAP:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            if a >= total:
                break
            a0 = max(pts[-1][0] + 0.01, a - DUCK_ATTACK)
            pts += [(a0, 1.0 if pts[-1][1] >= 0.999 else pts[-1][1]), (max(a0 + 0.01, a), duck)]
            b = min(b, total)
            if (a, b) == tuple(merged[-1]):
                pts += [(b, duck), (min(total, b + END_RELEASE), max(duck, END_OPEN))]
            else:
                pts += [(b, duck), (min(total, b + DUCK_RELEASE), 1.0)]
    fo = max(0.0, total - MUSIC_FADE_OUT)
    pts = [(t, v) for t, v in pts if t < fo]
    pts += [(fo, _curve_at(pts, fo)), (total, 0.0)]
    return pts


def _curve_at(pts: list, t: float) -> float:
    if t <= pts[0][0]:
        return pts[0][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            return v0 if t1 == t0 else v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    return pts[-1][1]


def _lane(pts: list, a: float, b: float, fade_in: bool = False, fade_out: bool = False) -> dict:
    """data-automation volume lane for a clip covering global time a..b (t is clip-relative)."""
    inner = [(t, v) for t, v in pts if a < t < b]
    seq = [(a, _curve_at(pts, a))] + inner + [(b, _curve_at(pts, b))]
    if fade_in:
        seq[0] = (a, 0.0)
        seq.insert(1, (a + MUSIC_LOOP_FADE, _curve_at(pts, a + MUSIC_LOOP_FADE)))
    if fade_out:
        seq[-1] = (b, 0.0)
        seq.insert(len(seq) - 1, (b - MUSIC_LOOP_FADE, _curve_at(pts, b - MUSIC_LOOP_FADE)))
    return {"version": 1, "lanes": [{"target": "volume",
                                      "points": [{"t": round(t - a, 3), "v": round(v, 3)} for t, v in seq]}]}


def _audio_markup(timeline: dict, assets: Path, seen: dict) -> tuple[str, str]:
    """Returns (<audio> tags, extra attributes for the root = master bus). ("", "") when the timeline has no audio:
    old timelines without an "audio" key still render (silent video; the CLI then muxes the legacy mix)."""
    au = timeline.get("audio")
    if not au:
        return "", ""
    total = float(timeline["duration"])
    speech = [tuple(x) for x in (au.get("speech") or [])]
    out: list[str] = []

    voice = au.get("voice")
    if voice:
        vd = min(float(voice.get("dur") or total), total) or total
        out.append(f'<audio id="voiceover" src="{_copy_asset(voice["src"], assets, seen)}" data-start="0" '
                   f'data-duration="{_f(vd)}" data-track-index="{TRACK_VOICE}" '
                   f'data-volume="{_f(VOICE_VOL * float(voice.get("gain", 1.0)))}"></audio>')

    music = au.get("music")
    if music:
        if voice and au.get("voice_db") is not None and au.get("music_db") is not None:
            target = float(au["voice_db"]) + MUSIC_OPEN_BELOW_VOICE_DB
            base = 10 ** ((target - float(au["music_db"])) / 20)
            base = min(MUSIC_VOL_MAX, max(MUSIC_VOL_MIN, base))
        else:
            base = MUSIC_VOL_FALLBACK if voice else MUSIC_VOL_NO_VOICE
        if au.get("music_gain") is not None:
            # the gain a job asks for (the Brain's Music Patch sends 0.6) is only a CEILING: the measured level above decides, because 0.6 put the bed
            # about 15 dB under the voice while talking and 11 dB under it after the last phrase, far too present for a background bed
            base = min(base, float(au["music_gain"]))
        try:
            if voice and au.get("voice_db") is not None and au.get("music_db") is not None:
                open_db = 20 * math.log10(max(base, 1e-6)) + float(au["music_db"]) - float(au["voice_db"])
                print(f"[audio] music bed: volume {base:.3f} (job gain {au.get('music_gain')}), {open_db:.1f} dB vs the voice in pauses, "
                      f"{open_db - MUSIC_DUCK_DB:.1f} dB while the voice speaks")
        except Exception:
            pass
        # the bed also dips under the loud sound effects (hook hit, punches, impacts), so they are heard instead of being buried in the music
        hits = [(float(sx["start"]), float(sx["start"]) + 0.55) for sx in (au.get("sfx") or [])
                if sx.get("kind") != "transition" and (float(sx.get("vol") or 0) >= 0.8 or sx.get("name") in ("hit_big", "thump", "snap", "impact"))]
        pts = _music_curve(sorted(list(speech) + hits), total, bool(voice))
        src = _copy_asset(music["src"], assets, seen)
        md = float(music.get("dur") or 0) or total
        n = max(1, math.ceil(total / md - 1e-6))                  # a short track is repeated back to back
        for k in range(n):
            a = k * md
            b = min(total, a + md)
            lane = _lane(pts, a, b, fade_in=k > 0, fade_out=k < n - 1)
            out.append(f'<audio id="music{"" if k == 0 else f"-{k + 1}"}" src="{src}" data-start="{_f(a)}" '
                       f'data-duration="{_f(b - a)}" data-track-index="{TRACK_MUSIC}" data-volume="{_f(base)}" '
                       f'data-automation="{_attr(lane)}"></audio>')

    for k, sx in enumerate(au.get("sfx") or []):
        vol = float(sx.get("vol") or SFX_VOL.get(sx["name"], SFX_VOL_DEFAULT))
        if sx["kind"] != "transition" and any(a < sx["start"] + float(sx["dur"]) and sx["start"] < b for a, b in speech):
            vol *= SFX_UNDER_SPEECH
        vol = min(1.0, vol * SFX_BOOST)
        lane = ""
        if sx.get("cut"):
            d = float(sx["dur"])
            fd = min(SFX_CUT_FADE, d / 2)
            lane = f' data-automation="{_attr({"version": 1, "lanes": [{"target": "volume", "points": [{"t": 0, "v": 1}, {"t": round(d - fd, 3), "v": 1}, {"t": round(d, 3), "v": 0}]}]})}"'
        out.append(f'<audio id="sfx{k + 1}-{sx["name"]}" src="{_copy_asset(sx["src"], assets, seen)}" data-start="{_f(sx["start"])}" '
                   f'data-duration="{_f(sx["dur"])}" data-track-index="{TRACK_SFX + k}" data-volume="{_f(vol)}"{lane}></audio>')

    master = {"version": 1, "nodes": [{"type": "truepeak", "id": "m1", "label": "Delivery ceiling",
                                       "params": {"ceiling": MASTER_TRUEPEAK_DB, "lookahead": MASTER_LOOKAHEAD_MS,
                                                  "release": MASTER_RELEASE_MS}}]}
    return "\n".join(out), f' data-fx-chain="{_attr(master)}"'


def build(timeline: dict, project: Path) -> Path:
    W, H, total = timeline["width"], timeline["height"], timeline["duration"]
    theme, look = timeline.get("theme") or {}, timeline.get("look") or {}
    scenes, caps = timeline["scenes"], timeline.get("captions") or {}
    layout, header = timeline.get("layout") or {}, timeline.get("header") or {}
    framed = bool(layout.get("frame"))
    if project.exists():
        shutil.rmtree(project)
    assets = project / "assets"
    vendor = project / "vendor"
    assets.mkdir(parents=True)
    vendor.mkdir()
    for name, src in VENDOR.items():
        shutil.copy(ROOT / "node_modules" / src, vendor / name)
    seen: dict = {}

    # ---- transitions: split shader run vs native ------------------------
    bounds = []  # per scene i>0: resolved transition
    for i, sc in enumerate(scenes):
        t = (sc["transition"]["type"] if i > 0 else "cut")
        bounds.append(t if (t in NATIVE or t in SHADERS) else "flash")
    runs, cur = [], []
    for i, t in enumerate(bounds):
        if i > 0 and t in SHADERS:
            if cur and cur[-1] == i - 1:
                cur.append(i)
            else:
                if cur:
                    runs.append(cur)
                cur = [i]
    if cur:
        runs.append(cur)
    shader_run = max(runs, key=len) if runs else []
    for r in runs:
        if r is not shader_run:
            for i in r:
                bounds[i] = "flash"
    anchors = set()
    if shader_run:
        anchors = set(range(shader_run[0] - 1, shader_run[-1] + 1))

    # ---- HTML ----------------------------------------------------------
    uc = "uppercase" if theme.get("uppercase") else "none"
    fam = theme.get("font_family") or "'DejaVu Sans', Arial, sans-serif"
    head_fonts, font_face = "", ""
    if theme.get("font_google"):
        g = theme["font_google"].replace(" ", "+")
        head_fonts = f'<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family={g}&display=swap">'
    if theme.get("font_file"):
        font_face = f"@font-face{{font-family:'ChannelFont';src:url('{_copy_asset(theme['font_file'], assets, seen)}')}}"
        fam = f"'ChannelFont', {fam}"
    text_c, accent = theme.get("text_color") or "#fff", theme.get("accent") or "#FFD400"

    scene_html, popup_html, cap_html, L = [], [], [], []
    map_defs, map_last = "", None
    if any(sc["visual"]["type"] == "map" for sc in scenes) and mapdata.world():
        cs = mapdata.world()["countries"]
        map_defs = '<svg width="0" height="0" style="position:absolute"><defs>' + "".join(
            f'<path id="mc{k}" d="{c["d"]}"/>' for k, c in enumerate(cs)) + '</defs></svg>'
    aspect = W / H
    for i, sc in enumerate(scenes):
        sid = f"s{i + 1}"
        st, en = sc["start"], sc["end"]
        nxt_t = bounds[i + 1] if i + 1 < len(scenes) else "cut"
        ov = 0.0 if (nxt_t == "cut" or (i + 1) in shader_run or i + 1 >= len(scenes)) else float(scenes[i + 1]["transition"]["dur"])
        dur = (en - st) + ov
        style = "" if i == 0 else ' style="visibility:hidden;"'
        if i in anchors:
            style = ' style="opacity:0;"'
        vis = sc["visual"]
        inner = [f'<div class="bg" id="{sid}-bg" style="background:linear-gradient(160deg,{sc["bg"][0]},{sc["bg"][-1]})"></div>']
        content = []
        if vis["type"] == "image":
            rel = _copy_asset(vis["src"], assets, seen)
            mkh = None
            if framed:
                fz = vis.get("focus")
                mkh = None
                _focus_box = None
                if vis.get("mark"):
                    try:
                        fa = str(layout.get("frame_aspect", "16/9")).split("/")
                        _asp = float(fa[0]) / float(fa[1])
                        _mk = dict(vis["mark"])
                        _vb = marks.visible_box(_mk.get("box"), vis["src"], _asp) if _mk.get("box") else None
                        mkh = None
                        if _vb:
                            _mk["box"] = _vb
                            _focus_box = _vb
                            mkh = marks.build(sid, _mk, _asp, st, dur, _f, ink=marks.ink_grid(vis["src"], _asp))
                    except Exception as ex:   # an overlay problem never breaks the render
                        print(f"[warn] mark overlay skipped for {sid}: {ex}", flush=True)
                # the camera push-in goes to the circled / pointed object (centre of the mark's box) at the moment the mark appears
                if mkh and _focus_box:
                    _mat = vis["mark"].get("at")
                    fz = {"at": float(_mat) if _mat is not None else (fz["at"] if fz else st + 0.35),
                          "x": min(85.0, max(15.0, (_focus_box[0] + _focus_box[2]) * 50.0)),
                          "y": min(85.0, max(15.0, (_focus_box[1] + _focus_box[3]) * 50.0)),
                          "amount": 0.12}
                    vis["focus"] = fz
                fzs = f' style="transform-origin:{fz["x"]:.0f}% {fz["y"]:.0f}%"' if fz else ""
                bdk = vis.get("backdrop")
                bdh = f'<div class="bd bd-{bdk}"></div>' if bdk else ""
                content.append(f'<div class="frame"><div class="fz{" hasbd" if bdk else ""}" id="{sid}-fz"{fzs}>{bdh}<img class="vimg" id="{sid}-img" src="{rel}" style="object-fit:cover">{mkh["html"] if mkh else ""}</div></div>')
            else:
                content.append(f'<div class="vis"><img class="vimg" id="{sid}-img" src="{rel}" style="object-fit:{vis.get("fit", "cover")}"></div>'
                               + ('<div class="shade"></div>' if look.get("shade", True) else ''))
            _motion_js(f"#{sid}-img" + (f",#{sid}-ov" if (framed and mkh) else ""), vis.get("motion") or "zoom_in", st, dur, H, L, gentle=bool(framed))
            if framed and mkh:
                L.extend(mkh["js"])
            fz = vis.get("focus")
            if fz and framed:
                t0 = max(st, fz["at"] - 0.12)
                L.append(f'tl.fromTo("#{sid}-fz",{{scale:1}},{{scale:{1 + min(0.12, fz["amount"]):.3f},duration:{_f(min(0.9, max(0.4, st + dur - t0 - 0.05)))},ease:"power2.out"}},{_f(t0)});')
        elif vis["type"] == "map" and map_defs:
            cs = mapdata.world()["countries"]
            mh = maps_hf.render(sid=sid, vis=vis, idx=vis.get("idx"), cs=cs, W=W, H=H, layout=layout, framed=framed, st=st, dur=dur,
                                start_v=map_last, aspect=aspect, copy_asset=lambda u_: _copy_asset(u_, assets, seen), uc=uc)
            if mh:   # map inside the 16:9 frame (+ city pins); see editor/maps_hf.py
                content.extend(mh["html"])
                L.extend(mh["js"])
                map_last = mh["last"]
            else:    # legacy full-screen country map (unframed layouts without cities)
                idx = vis["idx"]
                tgt = mapdata.view_for(idx, aspect)
                start_v = map_last or mapdata.wide_view(aspect)
                drift = [tgt[0] + tgt[2] * 0.03, tgt[1] + tgt[3] * 0.03, tgt[2] * 0.94, tgt[3] * 0.94]
                vb = lambda v: " ".join(str(round(x, 1)) for x in v)
                uses = "".join(f'<use href="#mc{k}" class="land"/>' for k in range(len(cs)) if k != idx)
                content.append(f'<div class="vis"><svg class="mapsvg" id="{sid}-map" viewBox="{vb(start_v)}" preserveAspectRatio="xMidYMid slice">'
                               f'<rect x="-4000" y="-4000" width="10000" height="10000" fill="#a9cde4"/>{uses}'
                               f'<use href="#mc{idx}" class="hot" id="{sid}-hot"/></svg></div>')
                fly = min(1.15, max(0.5, dur * 0.55))
                L.append(f'tl.fromTo("#{sid}-map",{{attr:{{viewBox:"{vb(start_v)}"}}}},{{attr:{{viewBox:"{vb(tgt)}"}},duration:{_f(fly)},ease:"power3.inOut"}},{_f(st)});')
                if dur - fly > 0.2:
                    L.append(f'tl.to("#{sid}-map",{{attr:{{viewBox:"{vb(drift)}"}},duration:{_f(dur - fly)},ease:"none"}},{_f(st + fly)});')
                L.append(f'tl.fromTo("#{sid}-hot",{{fill:"#8fc77a"}},{{fill:"#e5383b",duration:0.5,ease:"power2.out"}},{_f(st + fly * 0.5)});')
                map_last = drift if dur - fly > 0.2 else tgt
                if vis.get("flag"):
                    ff = mapdata.flag_file(idx)
                    if ff:
                        rel = _copy_asset(ff.resolve().as_uri(), assets, seen)
                        nm = html.escape({"United States of America": "USA", "United Kingdom": "UK", "United Arab Emirates": "UAE"}.get(cs[idx]["n"], cs[idx]["n"]))
                        content.append(f'<div class="flagbadge" id="{sid}-flag"><img src="{rel}"><span>{nm}</span></div>')
                        L.append(f'tl.fromTo("#{sid}-flag",{{autoAlpha:0,scale:.4,y:30}},{{autoAlpha:1,scale:1,y:0,duration:.4,ease:"back.out(2.2)"}},{_f(st + fly * 0.6)});')
                for q, nm_ in enumerate(vis.get("icons") or []):
                    svg = mapdata.icon_svg(nm_)
                    if not svg:
                        continue
                    side = "l" if q % 2 == 0 else "r"
                    content.append(f'<div class="icobadge {side}" id="{sid}-ico{q}">{svg}</div>')
                    L.append(f'tl.fromTo("#{sid}-ico{q}",{{autoAlpha:0,scale:.2,rotation:-12}},{{autoAlpha:1,scale:1,rotation:0,duration:.45,ease:"back.out(2.4)"}},{_f(st + fly * 0.7 + q * 0.35)});')
                    L.append(f'tl.to("#{sid}-ico{q}",{{y:-14,duration:1.4,ease:"sine.inOut",yoyo:true,repeat:{max(0, int(dur / 1.4) - 1)}}},{_f(st + fly * 0.7 + q * 0.35 + 0.45)});')
        elif vis["type"] == "text":
            words = (vis.get("text") or "").split()
            n = len(" ".join(words))
            size = round(H * (0.085 if n <= 20 else 0.065 if n <= 50 else 0.05))
            spans = "".join(f'<span class="w">{html.escape(w)}</span> ' for w in words)
            content.append(f'<div class="vis"><div class="ktext" id="{sid}-txt" style="font-size:{size}px">{spans}</div></div>')
            L.append(f'tl.from("#{sid}-txt .w",{{y:60,autoAlpha:0,scale:.75,duration:.45,ease:"back.out(1.7)",stagger:.07}},{_f(st + .08)});')
            L.append(f'tl.fromTo("#{sid}-txt",{{yPercent:1.5}},{{yPercent:-1.5,duration:{_f(dur)},ease:"sine.inOut"}},{_f(st)});')
            L.append(f'tl.fromTo("#{sid}-bg",{{scale:1.05}},{{scale:1.18,duration:{_f(dur)},ease:"none"}},{_f(st)});')
        if vis["type"] != "map":
            map_last = None
        ch = sc.get("character")
        if ch:
            rel = _copy_asset(ch["src"], assets, seen)
            side = "right" if ch["side"] == "right" else "left"
            content.append(f'<div class="chwrap {side}"><img class="char" id="{sid}-ch" src="{rel}" style="height:{round(H * ch["scale"])}px"></div>')
            sgn = 1 if side == "right" else -1
            if ch["action"] in ("enter", "bounce"):
                L.append(f'tl.from("#{sid}-ch",{{xPercent:{sgn * 130},duration:.5,ease:"back.out(1.5)"}},{_f(st + .12)});')
            if ch["action"] == "bounce":
                n = max(0, int(dur / 0.3) - 2)
                L.append(f'tl.to("#{sid}-ch",{{y:{-round(H * 0.012)},duration:.3,ease:"sine.inOut",yoyo:true,repeat:{n}}},{_f(st + .6)});')
        scene_html.append(
            f'<div class="scene clip" id="{sid}" data-start="{_f(st)}" data-duration="{_f(dur)}" data-track-index="0"{style}>'
            f'<div class="scene-inner">{"".join(inner)}<div class="scene-content">{"".join(content)}</div></div></div>')

        # map badges (flag, icons, city pins) must vanish when their scene ends: GSAP sets visibility:visible on them,
        # which would keep them on screen over the next scene even though the scene itself is hidden.
        if vis["type"] == "map":
            L.append(f'tl.to("#{sid} .flagbadge, #{sid} .icobadge, #{sid} .pin, #{sid} .pinlbl",{{autoAlpha:0,duration:.12,ease:"none"}},{_f(max(st, en - 0.06))});')
            L.append(f'tl.set("#{sid} .flagbadge, #{sid} .icobadge, #{sid} .pin, #{sid} .pinlbl",{{autoAlpha:0}},{_f(en + 0.08)});')

        # visibility toggles (non-anchors) + entry transition
        if i not in anchors:
            if i > 0:
                L.append(f'tl.set("#{sid}",{{autoAlpha:1}},{_f(st)});')
            if i + 1 < len(scenes):
                L.append(f'tl.set("#{sid}",{{autoAlpha:0}},{_f(st + dur)});')
        elif i == shader_run[0] - 1 or True:
            pass
        if i > 0 and bounds[i] in NATIVE and bounds[i] != "cut":
            d, sel, t = _f(scenes[i]["transition"]["dur"]), f"#{sid} .scene-inner", bounds[i]
            if t == "fade":
                L.append(f'tl.from("{sel}",{{autoAlpha:0,duration:{d},ease:"power2.out"}},{_f(st)});')
            elif t == "whip":
                L.append(f'tl.from("{sel}",{{xPercent:100,duration:{d},ease:"power4.out"}},{_f(st)});')
                L.append(f'tl.fromTo("{sel}",{{filter:"blur(14px)"}},{{filter:"blur(0px)",duration:{d},ease:"power2.out"}},{_f(st)});')
            elif t == "zoom":
                L.append(f'tl.from("{sel}",{{scale:1.35,autoAlpha:0,duration:{d},ease:"power3.out"}},{_f(st)});')
            elif t == "flash":
                scene_html[-1] = scene_html[-1].replace("</div></div></div>", f'</div></div><div class="flash" id="{sid}-fl"></div></div>')
                L.append(f'tl.fromTo("#{sid}-fl",{{autoAlpha:1}},{{autoAlpha:0,duration:{_f(float(d) * 1.6)},ease:"power2.out"}},{_f(st)});')
                L.append(f'tl.from("{sel}",{{scale:1.12,duration:{d},ease:"power3.out"}},{_f(st)});')
        if i in anchors and i == shader_run[0] - 1:
            L.append(f'tl.set("#{sid}",{{opacity:1}},{_f(st)});')

        for j, p in enumerate(sc.get("popups", [])):
            pid = f"p{i + 1}_{j + 1}"
            top = {"top": "18%", "center": "44%", "bottom": "66%"}.get(p["position"], "44%")
            if framed and sc["visual"]["type"] == "map" and top == "44%":
                top = "21%"   # keep pop-ups (e.g. a year badge) off the map frame so they never cover pins
            popup_html.append(f'<div class="pwrap" style="top:{top}"><div class="popup" id="{pid}" style="background:{p["color"]}">{html.escape(p["text"])}</div></div>')
            at, pd = p["at"], p["duration"]
            if p["style"] == "stamp":
                L.append(f'tl.fromTo("#{pid}",{{autoAlpha:0,scale:2.4,rotation:-6}},{{autoAlpha:1,scale:1,rotation:-6,duration:.2,ease:"power4.out"}},{_f(at)});')
            elif p["style"] == "slide":
                L.append(f'tl.fromTo("#{pid}",{{autoAlpha:0,y:90}},{{autoAlpha:1,y:0,duration:.3,ease:"power3.out"}},{_f(at)});')
            else:
                L.append(f'tl.fromTo("#{pid}",{{autoAlpha:0,scale:.4}},{{autoAlpha:1,scale:1,duration:.3,ease:"back.out(2.2)"}},{_f(at)});')
            L.append(f'tl.to("#{pid}",{{autoAlpha:0,scale:.9,duration:.15,ease:"power2.in"}},{_f(at + pd - .15)});')

    # captions
    style = caps.get("style", "karaoke")
    for k, c in enumerate(caps.get("chunks", []) if style != "none" else []):
        cid = f"c{k}"
        spans = "".join(f'<span class="cw" id="{cid}w{m}">{html.escape(w["w"])}</span>' for m, w in enumerate(c["words"]))
        cap_html.append(f'<div class="cap{" word" if style == "word" else ""}" id="{cid}">{spans}</div>')
        if style == "word":
            # one word at a time. The word shows a hair BEFORE it is heard (lead), pops in quickly so it is readable at once,
            # and is HELD until the next word starts: in running speech the next word simply replaces it (no shrink-out, no blank frame,
            # so nothing flickers or looks cut off). It only pops out when there is a real pause after it.
            lead = float(caps.get("lead", 0.0))
            chs = caps.get("chunks", [])
            c0 = max(0.0, float(c["start"]) - lead)
            c_end = max(float(c["end"]), float(c["start"]) + 0.22)
            n0 = (float(chs[k + 1]["start"]) - lead) if k + 1 < len(chs) else None
            L.append(f'tl.set("#{cid}",{{autoAlpha:1}},{_f(c0)});')
            L.append(f'tl.fromTo("#{cid}",{{scale:.6,y:22,rotation:-2}},{{scale:1,y:0,rotation:0,duration:.16,ease:"back.out(2.2)",transformOrigin:"50% 60%"}},{_f(c0)});')
            if n0 is not None and n0 - c_end < 0.40:
                L.append(f'tl.set("#{cid}",{{autoAlpha:0}},{_f(max(c0 + 0.05, n0))});')      # hand over to the next word instantly
            else:
                c1 = c_end if n0 is None else min(c_end, n0)
                L.append(f'tl.to("#{cid}",{{scale:.8,y:-10,autoAlpha:0,duration:.12,ease:"power2.in"}},{_f(c1)});')
            continue
        L.append(f'tl.set("#{cid}",{{autoAlpha:1}},{_f(c["start"])});')
        L.append(f'tl.from("#{cid}",{{scale:.85,duration:.14,ease:"back.out(2)"}},{_f(c["start"])});')
        L.append(f'tl.set("#{cid}",{{autoAlpha:0}},{_f(c["end"])});')
        if style in ("karaoke", "pop"):
            for m, w in enumerate(c["words"]):
                col = f'color:"{accent}",' if style == "karaoke" else ""
                L.append(f'tl.set("#{cid}w{m}",{{{col}scale:1.14}},{_f(w["start"])});')
                L.append(f'tl.set("#{cid}w{m}",{{color:"{text_c}",scale:1}},{_f(w["end"])});')

    # persistent title above the picture (Shorts page layout)
    hdr_html = ""
    if header.get("text"):
        hdr_html = f'<div class="hdr" id="hdr">{html.escape(str(header["text"]))}</div>'
        L.append(f'tl.from("#hdr",{{y:-40,autoAlpha:0,scale:.9,duration:.55,ease:"back.out(1.8)"}},0.05);')

    # look overlays
    ov_html = ""
    if look.get("vignette"):
        ov_html += f'<div class="vig" style="background:radial-gradient(ellipse at center,transparent 55%,rgba(0,0,0,{look["vignette"]}) 100%)"></div>'
    if look.get("grain"):
        ov_html += f'<div class="grain" id="grain" style="opacity:{min(1, float(look["grain"]) * 3):.2f}"></div>'
        L.append(f'tl.fromTo("#grain",{{backgroundPosition:"0px 0px,1px 2px"}},{{backgroundPosition:"360px 240px,361px 242px",duration:{_f(total)},ease:"steps({max(2, int(total * 12))})"}},0);')
    if look.get("letterbox"):
        h = round(H * float(look["letterbox"]))
        ov_html += f'<div class="bar" style="top:0;height:{h}px"></div><div class="bar" style="bottom:0;height:{h}px"></div>'

    cap_pos = ("top:%s%%;" % layout.get("cap_top", 66)) if (framed and caps.get("style") == "word") else ("top:44%;" if caps.get("position") == "center" else ("bottom:9%;" if caps.get("style") == "word" else "bottom:24%;"))
    cap_size = caps.get("size") or round(H * float(caps.get("size_pct", 0.045)))
    shader_js = ""
    if shader_run:
        scene_ids = [f"s{i + 1}" for i in sorted(anchors)]
        trs = []
        for i in shader_run:
            tdur = max(0.3, float(scenes[i]["transition"]["dur"]))
            tdur = max(tdur, 0.5)
            trs.append(f'{{time:{_f(scenes[i]["start"] - tdur / 2)},shader:"{bounds[i]}",duration:{_f(tdur)}}}')
        shader_js = (f'window.HyperShader.init({{bgColor:"#000",scenes:{json.dumps(scene_ids)},timeline:tl,'
                     f'transitions:[{",".join(trs)}]}});')
    grade = GRADES.get(look.get("grade", "none"), "none")
    audio_html, master_attr = _audio_markup(timeline, assets, seen)

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width={W}, height={H}">
<script src="vendor/gsap.min.js"></script>
<script src="vendor/hyperframe.runtime.iife.js"></script>
{'<script src="vendor/shader-transitions.js"></script>' if shader_run else ''}
{head_fonts}
<style>
{font_face}
*{{margin:0;padding:0;box-sizing:border-box}}
html,body{{width:{W}px;height:{H}px;overflow:hidden;background:#000;font-family:{fam};color:{text_c}}}
.scene{{position:absolute;top:0;left:0;width:{W}px;height:{H}px;overflow:hidden}}
.scene-inner{{position:absolute;inset:0;filter:{grade}}}
.bg{{position:absolute;inset:-6%}}
.scene-content{{position:absolute;inset:0}}
.vis{{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;overflow:hidden}}
.vimg{{width:100%;height:100%}}
.mapsvg{{width:100%;height:100%;display:block}}
.land{{fill:#bfe3a0;stroke:#ffffff;stroke-width:1.4;vector-effect:non-scaling-stroke;stroke-linejoin:round}}
.hot{{fill:#8fc77a;stroke:#ffffff;stroke-width:2.6;vector-effect:non-scaling-stroke;stroke-linejoin:round}}
.flagbadge{{position:absolute;left:0;right:0;top:21%;margin:auto;width:max-content;display:flex;align-items:center;gap:.5em;padding:.25em .7em .25em .3em;background:#fff;border:4px solid #111;border-radius:999px;box-shadow:0 8px 0 #111;font-weight:900;font-size:{round(H * 0.03)}px;color:#111;text-transform:{uc};visibility:hidden;z-index:30}}
.flagbadge img{{height:1.7em;width:auto;border-radius:.25em;border:2px solid #111;display:block}}
.icobadge{{position:absolute;top:46%;width:{round(H * 0.095)}px;height:{round(H * 0.095)}px;padding:{round(H * 0.018)}px;background:#fff;border:4px solid #111;border-radius:50%;box-shadow:0 8px 0 #111;color:#111;visibility:hidden;z-index:30}}
.icobadge.l{{left:8%}} .icobadge.r{{right:8%}}
.shade{{position:absolute;inset:0;background:linear-gradient(to bottom,rgba(0,0,0,.18),rgba(0,0,0,0) 35%,rgba(0,0,0,.35))}}
.ktext{{width:84%;text-align:center;font-weight:900;line-height:1.08;text-transform:{uc};text-shadow:0 6px 24px rgba(0,0,0,.55)}}
.w{{display:inline-block}}
.chwrap{{position:absolute;bottom:0;display:flex}} .chwrap.left{{left:3%}} .chwrap.right{{right:3%}}
.char{{display:block}}
.flash{{position:absolute;inset:0;background:#fff;visibility:hidden}}
.pwrap{{position:absolute;left:0;right:0;display:flex;justify-content:center;z-index:40}}
.popup{{font-size:{round(H * 0.062)}px;font-weight:900;color:#111;white-space:nowrap;padding:.18em .5em;border-radius:.3em;
 box-shadow:0 10px 30px rgba(0,0,0,.45);text-transform:{uc};visibility:hidden}}
.cap{{position:absolute;left:6%;right:6%;{cap_pos}display:flex;justify-content:center;flex-wrap:wrap;z-index:45;visibility:hidden;font-size:{cap_size}px}}
.cw{{display:inline-block;margin:0 .14em;font-weight:900;color:{text_c};text-transform:{uc};
 -webkit-text-stroke:{round(cap_size * 0.11)}px #000;paint-order:stroke fill;text-shadow:0 5px 18px rgba(0,0,0,.6)}}
.frame{{position:absolute;left:{(100 - float(layout.get("frame_w", 96))) / 2}%;width:{layout.get("frame_w", 96)}%;top:{layout.get("frame_top", 33)}%;aspect-ratio:{layout.get("frame_aspect", "16/9")};overflow:hidden;border-radius:28px;border:4px solid #111;box-shadow:0 10px 0 #111;background:#fff}}
.frame .vimg{{width:100%;height:100%;display:block}}
.fz{{width:100%;height:100%;position:relative}}
.ov{{position:absolute;inset:0;pointer-events:none}}
.ov svg{{width:100%;height:100%;display:block;overflow:visible}}
{maps_hf.css(H, layout)}
{backdrop.css()}
.hdr{{position:absolute;left:6%;right:6%;top:{layout.get("header_top", 9)}%;text-align:center;font-weight:900;line-height:1.14;font-size:{round(H * float(header.get("size_pct", 0.034)))}px;color:#111;z-index:44}}
.cap.word .cw{{background:none;color:#111;-webkit-text-stroke:0;paint-order:normal;padding:0 .14em;text-shadow:none;box-shadow:none;border:none}}
.vig,.grain,.bar{{position:absolute;pointer-events:none;z-index:50}}
.vig{{inset:0}}
.grain{{inset:0;mix-blend-mode:overlay;background-image:radial-gradient(rgba(255,255,255,.08) 1px,transparent 1.2px),radial-gradient(rgba(0,0,0,.18) 1px,transparent 1.2px);background-size:3px 3px,5px 5px}}
.bar{{left:0;right:0;background:#000;z-index:60}}
</style></head>
<body>
{map_defs}
<div id="main" data-composition-id="main" data-width="{W}" data-height="{H}" data-start="0" data-duration="{_f(total)}"{master_attr}>
{"".join(scene_html)}
{hdr_html}
{"".join(popup_html)}
{"".join(cap_html)}
{ov_html}
{audio_html}
</div>
<script>
window.__timelines = window.__timelines || {{}};
var tl = gsap.timeline({{ paused: true }});
{chr(10).join(L)}
{shader_js}
window.__timelines["main"] = tl;
</script>
</body></html>"""
    (project / "index.html").write_text(doc, encoding="utf-8")
    return project
