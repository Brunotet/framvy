"""Cinematic story score, synthesized on demand (no samples, no library, no licence).

What the older "loops" engine lacked: weight. A story short sounds cinematic when there is ALWAYS something low under the voice (a drone
and a pulsing bass that follows the chords), when the percussion is deep (taiko / low toms, a heartbeat in the tense parts, not hi-hats),
when the music BUILDS into a reveal (riser + rolling drums) and lands on it (impact), and when a bright pluck / bell line on top
keeps the curiosity going. This engine writes exactly that, scene by scene, in sync with the cuts.

Layers
  drone     a sustained root note: sine + saturated saw, so it has harmonics at 100-400 Hz that a PHONE speaker can reproduce (a pure sub
            bass cannot be heard on a phone). It follows the chords and swells slowly.
  pulse     a muted synth-bass ostinato on the root / fifth (8th notes or a tresillo), the "forward motion" of documentary scores
  drums     taiko / low toms on the downbeat, a kick that is a short thump, a lub-dub heartbeat for tension, a clap for the hook
  spic      staccato "string" ostinato (detuned saws, short decay): the dense driving figure of the hook and the finale
  bells     bright plucks / bells in a sparse figure: the curiosity layer
  riser     noise + rising tone + a drum roll that gets denser, ends in a short silence
  impact    a boom with a metallic bloom, on the first beat of a reveal and on the turn from the hook into the story

Loop types (one per mood; the loop starts exactly on the scene cut)
  hook     drone + 8th-note bass + taiko + kick + clap + staccato ostinato              (the hook: loud and driving)
  curious  drone + tresillo bass + bell arpeggio + soft kick + shaker                    (telling the story)
  tense    drone with a swell + heartbeat + sparse high plucks + off-beat low staccato   ("but here is the problem")
  reveal   impact + drone + half-time bass + bell shimmer + taiko                        (the answer)
  calm     drone + slow bass + sparse bells + a very soft pulse                          (a fair / quiet turn, never a pad bed)
  finale   major key, bass 8ths + taiko + staccato + bell arpeggio                       (the last scene)

usage:  generate(total_seconds, spans=[(t0, t1, "curious"), ...], seed="episode-id") -> (float32 (2, n) at SR, info)
"""
from __future__ import annotations
import math
import numpy as np
from scipy import signal

from .musicgen import MINOR, MAJOR, SR, lp
from . import loopmusic as lm
from .loopmusic import _rng, _put, _bandpass, _noise, pluck, kick, clap, rim, hat, note_hz, chord_notes

TARGET_DB = -23.0
TAIL = 0.35
MIN_LOOP = 1.6
MAX_RUN = 7.5

MOOD_TYPE = {"hook": "hook", "drive": "hook", "curious": "curious", "upbeat": "finale", "tense": "tense", "reveal": "reveal",
             "wonder": "reveal", "calm": "calm", "fair": "calm"}
ALT = {"curious": "calm", "calm": "curious", "tense": "curious", "reveal": "curious", "hook": "curious", "finale": "curious"}

MINOR_PROGS = [[0, 5, 2, 6], [0, 6, 5, 6], [0, 3, 5, 4], [0, 2, 5, 6]]
MAJOR_PROGS = [[0, 4, 5, 3], [0, 5, 3, 4], [0, 3, 4, 3]]

_C: dict = {}


# ------------------------------------------------------------------ sounds
def _saw(f: float, t: np.ndarray, phase: float = 0.0) -> np.ndarray:
    return (2.0 * ((f * t + phase) % 1.0) - 1.0).astype(np.float32)


def drone(f: float, dur: float) -> np.ndarray:
    """Sustained low note with harmonics: sine + saturated saw (lowpassed), a slow swell, soft edges."""
    key = ("dr", round(f, 2), round(dur, 2))
    if key in _C:
        return _C[key]
    n = int(SR * (dur + 0.4))
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f * t) * 0.9
    x += 0.55 * lp(_saw(f, t) + _saw(f * 1.004, t, 0.3), 520, 2)
    x += 0.30 * np.sin(2 * np.pi * 2 * f * t + 0.4)
    x = np.tanh(1.7 * x) * 0.62                                   # saturation: audible harmonics at 100-400 Hz
    swell = 0.82 + 0.18 * np.sin(2 * np.pi * t / max(1.2, dur * 1.0) - 1.2)
    env = np.minimum(t / 0.08, 1) * np.clip((dur + 0.35 - t) / 0.3, 0, 1) * swell
    _C[key] = (x * env).astype(np.float32)
    return _C[key]


def bnote(f: float, dur: float, bright: float = 1.0) -> np.ndarray:
    """Muted synth-bass note: saw + sine through a closing lowpass, plus saturation (carries on small speakers)."""
    key = ("bn", round(f, 2), round(dur, 3), round(bright, 2))
    if key in _C:
        return _C[key]
    n = int(SR * (dur + 0.08))
    t = np.arange(n) / SR
    saw = _saw(f, t) + 0.8 * _saw(f * 1.006, t, 0.2)
    open_ = lp(saw, 900 * bright, 2)
    shut = lp(saw, 260, 2)
    mix = np.exp(-t / 0.10)
    body = open_ * mix + shut * (1 - mix)
    x = np.sin(2 * np.pi * f * t) * 0.8 + body * 0.55
    x = np.tanh(1.5 * x) * 0.62
    env = np.exp(-t / (dur * 0.85 + 0.03)) * np.minimum(t / 0.004, 1) * np.clip((dur + 0.08 - t) / 0.06, 0, 1)
    _C[key] = (x * env).astype(np.float32)
    return _C[key]


def spic(f: float, dur: float = 0.18) -> np.ndarray:
    """Staccato string-like note: 3 detuned saws, lowpass, short decay."""
    key = ("sp", round(f, 2), round(dur, 3))
    if key in _C:
        return _C[key]
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = _saw(f * 0.997, t) + _saw(f, t, 0.37) + _saw(f * 1.003, t, 0.71)
    x = lp(x, 2600, 2) * 0.22
    env = np.exp(-t / 0.062) * np.minimum(t / 0.003, 1) * np.clip((dur - t) / 0.02, 0, 1)
    _C[key] = (x * env).astype(np.float32)
    return _C[key]


def taiko(f0: float = 62.0) -> np.ndarray:
    key = ("tk", round(f0, 1))
    if key not in _C:
        n = int(SR * 0.9)
        t = np.arange(n) / SR
        ph = 2 * np.pi * np.cumsum(f0 + 95 * np.exp(-t / 0.055)) / SR
        body = (np.sin(ph) + 0.35 * np.sin(2 * ph + 0.3)) * np.exp(-t / 0.30)
        skin = lp(_noise(n, 31), 1800, 2) * np.exp(-t / 0.035)
        x = np.tanh(1.4 * body) * 0.85 + 0.35 * skin
        _C[key] = (x * np.minimum(t / 0.0015, 1) * 0.9).astype(np.float32)
    return _C[key]


def thump(f0: float = 58.0) -> np.ndarray:
    key = ("th", round(f0, 1))
    if key not in _C:
        n = int(SR * 0.26)
        t = np.arange(n) / SR
        ph = 2 * np.pi * np.cumsum(f0 + 80 * np.exp(-t / 0.03)) / SR
        x = (np.sin(ph) + 0.4 * np.sin(2 * ph)) * np.exp(-t / 0.085)
        _C[key] = (np.tanh(1.5 * x) * 0.8 * np.minimum(t / 0.001, 1)).astype(np.float32)
    return _C[key]


def impact(f0: float = 62.0) -> np.ndarray:
    """Boom + metallic bloom + a short noise crack (about 1.8 s)."""
    key = ("im", round(f0, 1))
    if key not in _C:
        n = int(SR * 1.9)
        t = np.arange(n) / SR
        ph = 2 * np.pi * np.cumsum(f0 * 0.62 + 90 * np.exp(-t / 0.12)) / SR
        boom = np.sin(ph) * np.exp(-t / 0.55) + 0.4 * np.sin(2 * ph) * np.exp(-t / 0.18)
        boom = np.tanh(1.6 * boom)
        ring = sum(np.sin(2 * np.pi * f0 * k * t + k) * np.exp(-t / (0.9 / (1 + 0.2 * i)))
                   for i, k in enumerate((2.0, 3.01, 4.07, 5.9))) * 0.12
        crack = lp(_noise(n, 41), 5200, 2) * np.exp(-t / 0.05)
        bloom = signal.sosfilt(_bandpass(1200, 7000), _noise(n, 43)).astype(np.float32) * np.exp(-t / 0.55) * 0.20
        x = boom * 0.9 + ring + crack * 0.45 + bloom
        _C[key] = (x * np.minimum(t / 0.0012, 1) * 0.85).astype(np.float32)
    return _C[key]


def riser(dur: float) -> np.ndarray:
    """Noise + a tone that climbs; the last 80 ms are silent so the impact that follows is clean."""
    key = ("ri", round(dur, 2))
    if key not in _C:
        n = int(SR * dur)
        t = np.arange(n) / SR
        g = np.clip(t / max(dur, 0.1), 0, 1)
        ramp = g ** 2.0
        nz = signal.sosfilt(signal.butter(2, 900, btype="highpass", fs=SR, output="sos"), _noise(n, 51)).astype(np.float32)
        tone_f = 180 * 2 ** (3.2 * g)
        tone = np.sin(2 * np.pi * np.cumsum(tone_f) / SR) * 0.35
        trem = 0.65 + 0.35 * np.sin(2 * np.pi * np.cumsum(6 + 16 * g) / SR)
        x = (nz * 0.5 + tone) * ramp * trem
        x *= np.clip((dur - 0.08 - t) / 0.03, 0, 1)
        _C[key] = (x * 0.55).astype(np.float32)
    return _C[key]


def shaker() -> np.ndarray:
    if "sk" not in _C:
        n = int(SR * 0.07)
        t = np.arange(n) / SR
        nz = signal.sosfilt(_bandpass(4500, 9500), _noise(n, 61)).astype(np.float32)
        _C["sk"] = (nz * np.exp(-t / 0.022) * np.minimum(t / 0.004, 1) * 0.35).astype(np.float32)
    return _C["sk"]


# ------------------------------------------------------------------ one loop
def render_loop(kind: str, dur: float, beat: float, root_hz: float, variant: int, seed, rise: float = 0.0,
                after_hook: bool = False, accent_start: bool = True) -> np.ndarray:
    n = int(SR * (dur + TAIL + 0.8))
    out = np.zeros((2, n), np.float32)
    r = _rng((seed, "cine", kind, variant))
    step = beat / 4.0
    bar = beat * 4
    mode = "major" if kind == "finale" else "minor"
    prog = (MAJOR_PROGS if mode == "major" else MINOR_PROGS)[variant % (3 if mode == "major" else 4)]
    nbars = int(math.ceil(dur / bar)) + 1
    end = dur - 0.02
    rise_start = dur - rise if rise > 0.3 else None
    low = root_hz / 2.0                                       # 49-73 Hz: the drone's fundamental

    def ok(ts):
        return ts <= end and not (rise_start is not None and ts >= rise_start - 1e-6)

    for b in range(nbars):
        tb = b * bar
        if tb > end:
            break
        deg = prog[b % len(prog)]
        bhz = note_hz(root_hz, mode, deg)                      # bass root of this bar (98-200 Hz)
        ch = chord_notes(root_hz, mode, deg)
        v = (variant + b // 2) % 3
        first = b == 0
        # ---- drone on every loop type: THE low end
        dl = bar if kind in ("hook", "curious", "finale") else bar * 2 if kind == "calm" else bar
        if kind != "calm" or b % 2 == 0:
            if ok(tb):
                f_dr = bhz / 2.0
                g = {"hook": 0.55, "curious": 0.50, "tense": 0.62, "reveal": 0.66, "calm": 0.52, "finale": 0.58}[kind]
                _put(out, drone(f_dr, min(dl, max(0.4, end - tb))), tb, g, 0.5)

        if kind == "hook":
            for s in range(0, 16, 2):
                if ok(tb + s * step):
                    acc = (1.0 if s % 8 == 0 else 0.82 if s % 4 == 0 else 0.62)
                    f = bhz * (1.5 if (b % 2 and s >= 12) else 1.0)
                    _put(out, bnote(f, step * 1.7, 1.2), tb + s * step, 0.78 * acc, 0.5)
            for s, g in ((0, 1.0), (8, 0.85), (10 if b % 2 else 11, 0.5)):
                if ok(tb + s * step):
                    _put(out, kick(), tb + s * step, 0.75 * g, 0.5)
            if b % 2 == 0 and ok(tb):
                _put(out, taiko(root_hz * 0.62), tb, 0.95 if first and accent_start else 0.75, 0.5)
            for s in (4, 12):
                if ok(tb + s * step):
                    _put(out, clap(), tb + s * step, 0.55, 0.52)
            pat = lm.DRIVE_NOTES[v % len(lm.DRIVE_NOTES)]
            for s in range(16):
                ts = tb + s * step
                if ok(ts):
                    _put(out, spic(ch[pat[s]], 0.16), ts, 0.50 * lm.DRIVE_ACC[s], 0.5 + 0.2 * math.sin(s * 0.9))
            for s in range(2, 16, 4):
                if ok(tb + s * step):
                    _put(out, hat(), tb + s * step, 0.55, 0.62)

        elif kind == "curious":
            for s in (0, 3, 6, 8, 11, 14):
                if ok(tb + s * step):
                    f = bhz * (1.5 if s == 14 and b % 2 else 1.0)
                    _put(out, bnote(f, step * 2.2, 0.9), tb + s * step, 0.72 * (1.0 if s in (0, 8) else 0.72), 0.5)
            pat = lm.ARP_NOTES[v % len(lm.ARP_NOTES)]
            for s in range(0, 16, 2):
                ni = pat[s]
                ts = tb + s * step
                if ni < 0 or not ok(ts):
                    continue
                _put(out, pluck(ch[ni], 0.30, 0.85, 0.7), ts, 0.78 * (1.0 if s % 4 == 0 else 0.7), 0.5 + (0.22 if (s // 2) % 2 else -0.22))
            for s in (0, 8):
                if ok(tb + s * step):
                    _put(out, thump(root_hz * 0.6), tb + s * step, 0.60, 0.5)
            if b % 4 == 0 and ok(tb):
                _put(out, taiko(root_hz * 0.62), tb, 0.55, 0.5)
            for s in range(2, 16, 4):
                if ok(tb + s * step):
                    _put(out, shaker(), tb + s * step, 0.8, 0.62)

        elif kind == "tense":
            for s0 in (0, 8):
                for s, g in ((s0, 1.0), (s0 + 3, 0.62)):
                    if ok(tb + s * step):
                        _put(out, thump(root_hz * 0.55), tb + s * step, 0.85 * g, 0.5)
            for s in (2, 10):
                if ok(tb + s * step):
                    _put(out, spic(ch[0] * 0.5, 0.2), tb + s * step, 0.55, 0.45)
                    _put(out, bnote(bhz, step * 1.6, 0.8), tb + s * step, 0.55, 0.5)
            for s, ci in ((6, 3), (14, 2)):
                if ok(tb + s * step):
                    _put(out, pluck(ch[ci] * 2, 0.55, 0.95, 1.0), tb + s * step, 0.36, 0.30 if s == 6 else 0.72)
            if b % 2 == 0 and ok(tb):
                _put(out, bnote(bhz, bar * 0.9, 0.7), tb, 0.62, 0.5)

        elif kind == "reveal":
            if first and ok(0.0):
                _put(out, impact(root_hz * 0.62), 0.0, 0.95, 0.5)
            for s in (0, 8, 12):
                if ok(tb + s * step):
                    _put(out, bnote(bhz, step * 3.4, 1.0), tb + s * step, 0.78 if s != 12 else 0.55, 0.5)
            pat = lm.SHIM_NOTES[v % len(lm.SHIM_NOTES)]
            for s in range(16):
                ts = tb + s * step
                if ok(ts):
                    _put(out, pluck(ch[pat[s] % 5] * 2, 0.34, 1.0, 0.8), ts, 0.50 * (1.0 if s % 2 == 0 else 0.7), 0.15 + 0.7 * ((s % 4) / 3.0))
            for s in (0, 8):
                ts = tb + s * step
                if ok(ts):
                    for ci in (0, 2):
                        _put(out, pluck(ch[ci], 1.0, 0.6, 1.8), ts, 0.34, 0.5 + 0.2 * (ci - 1))
            for s in (0, 8):
                if ok(tb + s * step) and not (first and s == 0):
                    _put(out, taiko(root_hz * 0.62), tb + s * step, 0.62 if s == 0 else 0.45, 0.5)
            for s in (4, 12):
                if ok(tb + s * step):
                    _put(out, thump(root_hz * 0.6), tb + s * step, 0.45, 0.5)

        elif kind == "calm":
            for s, g in ((0, 1.0), (10, 0.7)):
                if ok(tb + s * step):
                    _put(out, bnote(bhz, step * 7, 0.8), tb + s * step, 0.62 * g, 0.5)
            for s in (4, 12):
                if ok(tb + s * step):
                    _put(out, bnote(bhz, step * 1.8, 0.8), tb + s * step, 0.30, 0.5)
            pat = lm.ARP_NOTES[v % len(lm.ARP_NOTES)]
            for s in range(0, 16, 4):
                ni = pat[s]
                if ni >= 0 and ok(tb + s * step) and not (s and r.random() < 0.4):
                    _put(out, pluck(ch[ni] * 2, 0.7, 0.8, 1.2), tb + s * step, 0.50, 0.5 + (0.25 if (s // 4) % 2 else -0.25))
            for s in (0, 8):
                if ok(tb + s * step):
                    _put(out, thump(root_hz * 0.55), tb + s * step, 0.36, 0.5)

        elif kind == "finale":
            for s in range(0, 16, 2):
                if ok(tb + s * step):
                    acc = 1.0 if s % 8 == 0 else 0.8 if s % 4 == 0 else 0.6
                    _put(out, bnote(bhz, step * 1.7, 1.1), tb + s * step, 0.74 * acc, 0.5)
            for s in (0, 8):
                if ok(tb + s * step):
                    _put(out, taiko(root_hz * 0.62), tb + s * step, 0.80 if s == 0 else 0.55, 0.5)
                    _put(out, kick(), tb + s * step, 0.55, 0.5)
            for s in (4, 12):
                if ok(tb + s * step):
                    _put(out, clap(), tb + s * step, 0.45, 0.52)
            pat = lm.DRIVE_NOTES[v % len(lm.DRIVE_NOTES)]
            for s in range(0, 16, 2):
                if ok(tb + s * step):
                    _put(out, spic(ch[pat[s]], 0.17), tb + s * step, 0.50, 0.5 + 0.2 * math.sin(s))
            apat = lm.ARP_NOTES[v % len(lm.ARP_NOTES)]
            for s in range(0, 16, 2):
                ni = apat[s]
                if ni >= 0 and ok(tb + s * step):
                    _put(out, pluck(ch[ni] * 2, 0.34, 0.95, 0.8), tb + s * step, 0.55, 0.5 + (0.25 if (s // 2) % 2 else -0.25))

    # the turn from the hook into the story lands on a small impact
    if after_hook and kind != "reveal":
        _put(out, impact(root_hz * 0.62), 0.0, 0.62, 0.5)
    if kind == "finale" and accent_start is False:
        pass
    # build-up into the next loop (reveal): rolling drums that get denser + riser noise
    if rise_start is not None and rise > 0.3:
        rs = riser(rise)
        _put(out, rs, rise_start, 0.95, 0.5)
        k = max(4, int(round(rise / (step))))
        for i in range(k):
            ts = rise_start + i * (rise - 0.1) / k
            g = 0.25 + 0.65 * (i / k)
            _put(out, rim() if i % 2 else clap(), ts, 0.45 * g, 0.5 + 0.25 * math.sin(i * 1.7))
        _put(out, thump(root_hz * 0.6), rise_start, 0.7, 0.5)
        _put(out, thump(root_hz * 0.6), rise_start + rise * 0.5, 0.8, 0.5)

    t = np.arange(n) / SR
    env = np.clip(1 - (t - dur) / TAIL, 0, 1) ** 1.4
    env = np.where(t <= dur, 1.0, env).astype(np.float32)
    env *= np.minimum(t / 0.003, 1).astype(np.float32)
    return out * env


# ------------------------------------------------------------------ plan / generate
def plan(total: float, spans, bpm: float):
    spans = lm._norm_spans(spans, total)
    segs = []
    for a, b, k in spans:
        kind = MOOD_TYPE.get(k, "curious")
        if segs and segs[-1][2] == kind and (b - segs[-1][0]) > MAX_RUN and kind != "finale":
            kind = ALT.get(kind, "curious")
        if segs and segs[-1][2] == kind:
            segs[-1][1] = b
        else:
            segs.append([a, b, kind, len(segs)])
    merged = []
    for s in segs:
        if merged and (s[1] - s[0] < MIN_LOOP):
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    if len(merged) > 1 and merged[0][1] - merged[0][0] < MIN_LOOP:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    beat = 60.0 / bpm
    out = []
    for j, (a, b, kind, idx) in enumerate(merged):
        nxt = merged[j + 1][2] if j + 1 < len(merged) else None
        rise = 0.0
        if nxt == "reveal" and (b - a) >= 2.2:
            rise = min(3 * beat, (b - a) * 0.5)
        elif j == 0 and kind == "hook" and nxt and (b - a) >= 3.0:
            rise = min(beat * 1.5, (b - a) * 0.3)              # the hook builds a little into the story
        prev = merged[j - 1][2] if j > 0 else None
        out.append((a, b, kind, j, rise, prev == "hook"))
    return out


LOW_GAIN, MID_GAIN, AIR_GAIN = 0.42, 2.3, 2.2     # tone balance of the finished bed (see generate)


def _balance(x: np.ndarray) -> np.ndarray:
    """Tone balance: the low end stays (it is what makes it cinematic) but never buries the plucks and the staccato figures, which are
    what a phone speaker actually plays: low < 220 Hz is lowered, 500-5000 Hz is lifted, the top gets a little air."""
    lo = signal.butter(4, 220, btype="lowpass", fs=SR, output="sos")
    mid = _bandpass(500, 5000)
    air = signal.butter(2, 5000, btype="highpass", fs=SR, output="sos")
    y = x.copy()
    for c in range(2):
        y[c] = x[c] + (LOW_GAIN - 1) * signal.sosfilt(lo, x[c]) + (MID_GAIN - 1) * signal.sosfilt(mid, x[c]) + (AIR_GAIN - 1) * signal.sosfilt(air, x[c])
    return y.astype(np.float32)


def generate(total: float, spans=None, seed="video", bpm_scale: float = 1.0):
    total = max(float(total), 4.0)
    r = _rng(("key", seed))
    semis = int(r.choice([-2, -1, 0, 2, 3, 5]))
    root_hz = 110.0 * 2 ** (semis / 12.0)
    bpm = float(_rng(("tempo", seed)).choice([104, 108, 112, 116])) * float(bpm_scale)
    beat = 60.0 / bpm
    loops = plan(total, spans or [(0.0, total, "curious")], bpm)
    n = int(SR * total)
    mix = np.zeros((2, n), np.float32)
    for a, b, kind, j, rise, after_hook in loops:
        dur = b - a
        buf = render_loop(kind, dur, beat, root_hz, variant=j + int(r.integers(0, 3)), seed=seed, rise=rise,
                          after_hook=after_hook, accent_start=(a < 0.5 or j == 0))
        act = buf[:, :max(1, int(dur * SR))]
        rms = math.sqrt(float(np.mean(np.square(act, dtype=np.float64)))) + 1e-9
        buf *= 0.10 / rms
        i0 = int(a * SR)
        m = min(buf.shape[1], n - i0)
        if m > 0:
            mix[:, i0:i0 + m] += buf[:, :m]
    mix = lm._room(mix, rt60=1.1, wet=0.20)
    mix = _balance(mix)
    mix = lm._voice_pocket(mix)
    mix = lm._flatten_level(mix, lo=0.7, hi=1.4)
    fade_n = int(SR * 1.4)
    mix[:, -fade_n:] *= np.linspace(1, 0, fade_n, dtype=np.float32) ** 1.4
    rms = math.sqrt(float(np.mean(np.square(mix, dtype=np.float64)))) + 1e-12
    mix = (mix * (10 ** (TARGET_DB / 20) / rms)).astype(np.float32)
    mix = np.tanh(mix * 1.6) / 1.6                      # soft ceiling: transients are rounded, not clipped
    pk = float(np.abs(mix).max())
    if pk > 0.85:
        mix *= 0.85 / pk
    info = dict(seconds=round(total, 2), root_hz=round(root_hz, 2), semitones=semis, bpm=round(bpm, 1),
                loops=[(round(a, 2), round(b, 2), k, round(rs, 2)) for a, b, k, _, rs, _ in loops],
                spans=[(round(a, 2), round(b, 2), k) for a, b, k, _, _, _ in loops])
    return mix, info
