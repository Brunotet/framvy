"""Short-loop background music, synthesized on demand (no samples, no library, no licence): the "storytelling loops" sound.

Modelled on what a numbers-only analysis of a popular short-story reel showed (tempo ~120 bpm, minor keys, a NEW texture every 2-8 s,
bright plucked / marimba ostinatos with real presence up to 4-6 kHz, no sustained pad bed, light percussion). Nothing is copied: the
notes, patterns and sounds are written here from scratch, and every video gets its own key, tempo and pattern choices from its seed.

How it works
  * every scene has a MOOD; a mood picks a LOOP TYPE (below). The loop STARTS EXACTLY ON THE SCENE CUT (so a change of picture is a
    change of music, in sync with the voice-over), runs on its own beat grid and rings out for ~0.3 s into the next scene.
  * neighbouring scenes with the same loop type are one loop; a loop that runs long changes its pattern every 2 bars and its chords
    every bar (or two), so nothing sits on one texture.
  * before a loop that "reveals" something (a shimmer), the last beat or two of the previous loop are a rising staccato pluck run.
  * the first loop (the hook) is the driving one: 16th-note muted pluck ostinato, kick, bass, clap and hats, with a downbeat accent.

Loop types
  drive    dense 16th-note muted pluck ostinato + kick + bass + clap + hats  (hook, tension build)
  arp      8th-note bright pluck arpeggio with held notes + bass + tick       (curious / origin / telling the story)
  stab     sparse chord stabs with long decay + a bass pulse + rim            (tense / "but here is the problem")
  shimmer  bright high 16th-note arpeggio, ping-pong stereo + soft kick       (reveal / wonder)
  soft     the arpeggio at lower density and brightness, no kick              (a calm, fair turn; never a pad bed)
  finale   major arpeggio with drive, ends on a ring-out                      (last scene)

usage:  generate(total_seconds, spans=[(t0, t1, "curious"), ...], seed="episode-id") -> (float32 (2, n) at SR, info)
"""
from __future__ import annotations
import hashlib, math
import numpy as np
from scipy import signal

from .musicgen import MINOR, MAJOR, SR, lp, write_wav   # same scales, sample rate and wav writer as the old engine

TARGET_DB = -24.0         # rms of the finished bed; the renderer levels it against the voice anyway
TAIL = 0.30               # seconds a loop rings on into the next scene
MIN_LOOP = 1.6            # a loop shorter than this joins the loop before it
MAX_RUN = 6.5             # a loop type never runs longer than this over several scenes; the next scene cut changes the loop

MOOD_TYPE = {
    "hook": "drive", "drive": "drive", "curious": "arp", "upbeat": "finale", "tense": "stab", "reveal": "shimmer", "wonder": "shimmer",
    "calm": "soft", "fair": "soft",
}
# two ways to play every type; the scene index picks one so neighbouring loops of one type still differ
MINOR_PROGS = [[0, 5, 2, 6], [0, 6, 5, 6], [0, 3, 5, 4], [0, 2, 5, 6]]
MAJOR_PROGS = [[0, 4, 5, 3], [0, 5, 3, 4], [0, 3, 4, 3]]

# 16-step bar patterns. Notes are indices into [root, third, fifth, octave-root] of the bar's chord, -1 = rest
DRIVE_NOTES = [
    [0, 2, 1, 2, 0, 2, 3, 2, 1, 3, 2, 3, 1, 2, 0, 2],
    [0, 1, 2, 1, 3, 2, 1, 2, 0, 1, 2, 3, 2, 1, 2, 1],
    [2, 0, 1, 0, 2, 3, 2, 1, 2, 0, 1, 2, 3, 2, 1, 0],
]
DRIVE_ACC = [1.0, .45, .55, .85, .50, .55, .90, .45, .60, .50, .90, .45, .55, .80, .50, .55]   # syncopated accents like the reference
ARP_NOTES = [
    [0, -1, 1, -1, 2, -1, 3, 2, 1, -1, 2, -1, 1, -1, 0, 1],
    [0, 1, 2, 1, 3, -1, 2, 1, 0, 2, 1, -1, 3, 2, 1, -1],
    [0, -1, 2, 1, -1, 3, 2, -1, 1, 0, -1, 2, 3, -1, 2, 1],
]
SHIM_NOTES = [
    [0, 1, 2, 3, 2, 1, 2, 3, 1, 2, 3, 4, 3, 2, 1, 2],
    [2, 3, 4, 3, 2, 3, 1, 2, 0, 1, 2, 3, 4, 3, 2, 1],
]
STAB_STEPS = [(0, 1.0), (3, 0.6), (10, 0.85)]


def _rng(seed) -> np.random.Generator:
    h = hashlib.sha256(str(seed).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "big"))


# ------------------------------------------------------------------ sounds (cached: the same note is rendered once)

_CACHE: dict = {}
_BP = {}


def _bandpass(lo, hi):
    k = (lo, hi)
    if k not in _BP:
        _BP[k] = signal.butter(2, [lo, hi], btype="bandpass", fs=SR, output="sos")
    return _BP[k]


def _noise(n, seed):
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def pluck(f: float, tau: float, bright: float, dur: float) -> np.ndarray:
    """A plucked / marimba-like tone: harmonics that die faster the higher they are, plus a tiny pick click."""
    key = ("p", round(f, 2), round(tau, 3), round(bright, 2), round(dur, 3))
    if key in _CACHE:
        return _CACHE[key]
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for h in range(1, 10):
        fh = f * h
        if fh > 7500:
            break
        a = (h ** -1.05) * (bright ** (h - 1))
        if a < 0.01:
            continue
        x += (a * np.sin(2 * np.pi * fh * t) * np.exp(-t / (tau / (1 + 0.55 * (h - 1))))).astype(np.float32)
    x *= np.minimum(t / 0.0015, 1).astype(np.float32)
    click_n = min(n, int(SR * 0.02))
    ck = signal.sosfilt(_bandpass(2200, 6500), _noise(click_n, int(f))).astype(np.float32) * np.exp(-np.arange(click_n) / (SR * 0.004))
    x[:click_n] += 0.10 * bright * ck
    x *= np.clip((n - np.arange(n)) / (SR * 0.02), 0, 1).astype(np.float32)
    x = (lp(x, 6800, 2) * 0.5).astype(np.float32)
    _CACHE[key] = x
    return x


def bass(f: float, dur: float) -> np.ndarray:
    key = ("b", round(f, 2), round(dur, 3))
    if key in _CACHE:
        return _CACHE[key]
    n = int(SR * (dur + 0.05))
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f * t) + 0.38 * np.sin(4 * np.pi * f * t) * np.exp(-t / 0.30) + 0.16 * np.sin(6 * np.pi * f * t) * np.exp(-t / 0.15)
    env = np.exp(-t / (dur * 0.9)) * np.minimum(t / 0.006, 1) * np.clip((dur + 0.05 - t) / 0.05, 0, 1)
    x = (x * env * 0.55).astype(np.float32)
    _CACHE[key] = x
    return x


def kick() -> np.ndarray:
    if "k" not in _CACHE:
        n = int(SR * 0.30)
        t = np.arange(n) / SR
        ph = 2 * np.pi * np.cumsum(52 + 150 * np.exp(-t / 0.030)) / SR
        x = (np.sin(ph) * np.exp(-t / 0.11) + 0.30 * np.sin(2 * ph) * np.exp(-t / 0.03)) * np.minimum(t / 0.0015, 1)
        click = signal.sosfilt(_bandpass(1500, 5000), _noise(n, 7)).astype(np.float32) * np.exp(-t / 0.004)
        _CACHE["k"] = (x * 0.60 + 0.16 * click).astype(np.float32)
    return _CACHE["k"]


def clap() -> np.ndarray:
    if "c" not in _CACHE:
        n = int(SR * 0.16)
        t = np.arange(n) / SR
        nz = signal.sosfilt(_bandpass(1200, 6500), _noise(n, 11)).astype(np.float32)
        env = np.exp(-t / 0.055) + 0.6 * np.exp(-np.clip(t - 0.011, 0, None) / 0.05) * (t > 0.011) + 0.4 * np.exp(-np.clip(t - 0.022, 0, None) / 0.05) * (t > 0.022)
        body = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05) * 0.5
        _CACHE["c"] = ((nz * env * 0.55 + body) * np.minimum(t / 0.0008, 1)).astype(np.float32)
    return _CACHE["c"]


def rim() -> np.ndarray:
    if "r" not in _CACHE:
        n = int(SR * 0.09)
        t = np.arange(n) / SR
        x = (np.sin(2 * np.pi * 820 * t) + 0.6 * np.sin(2 * np.pi * 1640 * t)) * np.exp(-t / 0.018)
        nz = signal.sosfilt(_bandpass(2500, 7000), _noise(n, 13)).astype(np.float32) * np.exp(-t / 0.008)
        _CACHE["r"] = ((x * 0.45 + nz * 0.5) * np.minimum(t / 0.0006, 1)).astype(np.float32)
    return _CACHE["r"]


def hat(open_: bool = False) -> np.ndarray:
    k = "ho" if open_ else "h"
    if k not in _CACHE:
        n = int(SR * (0.14 if open_ else 0.045))
        t = np.arange(n) / SR
        nz = signal.sosfilt(signal.butter(3, 7000, btype="highpass", fs=SR, output="sos"), _noise(n, 17 if open_ else 19)).astype(np.float32)
        _CACHE[k] = (nz * np.exp(-t / (0.05 if open_ else 0.012)) * np.minimum(t / 0.0008, 1) * 0.30).astype(np.float32)
    return _CACHE[k]


def _put(out, snd, t, gain=1.0, pan=0.5):
    i = int(round(t * SR))
    if i < 0 or i >= out.shape[1]:
        return
    m = min(len(snd), out.shape[1] - i)
    out[0, i:i + m] += snd[:m] * (gain * math.cos(pan * math.pi / 2))
    out[1, i:i + m] += snd[:m] * (gain * math.sin(pan * math.pi / 2))


# ------------------------------------------------------------------ harmony

def note_hz(root_hz: float, mode: str, degree: int) -> float:
    scale = MINOR if mode == "minor" else MAJOR
    octave, d = divmod(int(degree), 7)
    return root_hz * 2 ** ((scale[d] + 12 * octave) / 12.0)


def chord_notes(root_hz: float, mode: str, degree: int):
    """-> chord tones [root, third, fifth, octave-root, tenth] one octave above the bass root."""
    return [note_hz(root_hz, mode, degree + k) * 2 for k in (0, 2, 4, 7, 9)]


# ------------------------------------------------------------------ one loop

def render_loop(kind: str, dur: float, beat: float, root_hz: float, variant: int, seed, rise: float = 0.0,
                accent_start: bool = True, major_flip: bool = False) -> np.ndarray:
    """Render one loop that starts at its own t=0 and has `dur` seconds of notes (+TAIL of ring). -> (2, n) float32."""
    n = int(SR * (dur + TAIL + 0.6))
    out = np.zeros((2, n), np.float32)
    r = _rng((seed, kind, variant))
    step = beat / 4.0                                   # a 16th note
    bar = beat * 4
    mode = "major" if (kind == "finale" or kind == "shimmer" and major_flip) else "minor"
    prog = (MAJOR_PROGS if mode == "major" else MINOR_PROGS)[variant % (3 if mode == "major" else 4)]
    bars_per_chord = 2 if kind in ("stab", "soft") else 1
    nbars = int(math.ceil(dur / bar)) + 1
    end_notes = dur - 0.02                              # nothing new starts after the cut (the tail rings on)
    rise_start = dur - rise if rise > 0 else None

    def chord_at(b):
        return chord_notes(root_hz, mode, prog[(b // bars_per_chord) % len(prog)]), prog[(b // bars_per_chord) % len(prog)]

    for b in range(nbars):
        tb = b * bar
        if tb > end_notes:
            break
        ch, deg = chord_at(b)
        bhz = note_hz(root_hz, mode, deg)
        v = (variant + b // 2) % 3                       # the pattern changes every 2 bars
        first = (b == 0)

        def ok(ts):
            return ts <= end_notes and not (rise_start is not None and ts >= rise_start - 1e-6)

        if kind == "drive":
            pat = DRIVE_NOTES[v % len(DRIVE_NOTES)]
            for s in range(16):
                ts = tb + s * step
                if not ok(ts):
                    continue
                ni = pat[s]
                f = ch[ni]
                acc = DRIVE_ACC[s] * (1.18 if (first and s == 0 and accent_start) else 1.0)
                _put(out, pluck(f, 0.115, 0.78, 0.45), ts, 0.95 * acc, 0.5 + 0.18 * math.sin(s * 0.9))
            for s, g in ((0, 1.0), (8, 0.9), (11, 0.45) if b % 2 else (10, 0.35)):
                if ok(tb + s * step):
                    _put(out, kick(), tb + s * step, 0.80 * g, 0.5)
            for s in (4, 12):
                if ok(tb + s * step):
                    _put(out, clap(), tb + s * step, 0.50, 0.52)
            for s in (2, 6, 10, 14):
                if ok(tb + s * step):
                    _put(out, hat(), tb + s * step, 0.8, 0.62)
            if ok(tb + 15 * step) and b % 2:
                _put(out, hat(True), tb + 15 * step, 0.7, 0.38)
            for s, g in ((0, 1.0), (6, 0.7), (8, 0.9), (11, 0.7)):
                if ok(tb + s * step):
                    _put(out, bass(bhz, step * 2.2), tb + s * step, 0.60 * g, 0.5)

        elif kind in ("arp", "soft", "finale"):
            soft = kind == "soft"
            pat = ARP_NOTES[v % len(ARP_NOTES)]
            br = 0.55 if soft else (0.9 if kind == "finale" else 0.82)
            tau = 0.30 if soft else 0.34
            for s in range(0, 16, 2):
                ts = tb + s * step
                ni = pat[s]
                if ni < 0 or not ok(ts):
                    continue
                if soft and (s // 2) % 2 and r.random() < 0.45:
                    continue
                f = ch[ni]
                _put(out, pluck(f, tau, br, 0.8), ts, (0.85 if soft else 1.05) * (1.0 if s % 4 == 0 else 0.78), 0.5 + (0.22 if (s // 2) % 2 else -0.22))
                if not soft and s in (4, 12):
                    _put(out, pluck(f * 2, 0.16, 0.7, 0.4), ts + step * 1.0, 0.22, 0.5 + (0.3 if s == 4 else -0.3))
            for s in (0, 8):
                if ok(tb + s * step):
                    _put(out, bass(bhz, step * 7.2), tb + s * step, 0.55 if soft else 0.65, 0.5)
            if not soft:
                for s in (6, 14):
                    if ok(tb + s * step):
                        _put(out, bass(bhz * (1.5 if s == 6 else 1.0), step * 1.8), tb + s * step, 0.42, 0.5)
            for s in range(2, 16, 4):
                if ok(tb + s * step):
                    _put(out, hat(), tb + s * step, 0.50 if soft else 0.9, 0.6)
            if kind == "finale":
                for s in (0, 8):
                    if ok(tb + s * step):
                        _put(out, kick(), tb + s * step, 0.7, 0.5)
                for s in (4, 12):
                    if ok(tb + s * step):
                        _put(out, clap(), tb + s * step, 0.42, 0.52)
            elif not soft and b % 2 == 0 and ok(tb):
                _put(out, kick(), tb, 0.55, 0.5)

        elif kind == "stab":
            for s, g in STAB_STEPS:
                ts = tb + s * step
                if not ok(ts):
                    continue
                for ci in (0, 1, 2):
                    _put(out, pluck(ch[ci], 0.55, 0.85, 1.2), ts, 0.70 * g, 0.5 + 0.22 * (ci - 1))
            for s in (0, 4, 8, 12):
                ts = tb + s * step
                if ok(ts):
                    f = bhz * (2 if (s == 12 and b % 2) else 1)
                    _put(out, bass(f, step * 3.2), ts, 0.70 if s in (0, 8) else 0.52, 0.5)
            for s in (4, 12):
                if ok(tb + s * step):
                    _put(out, rim(), tb + s * step, 0.65, 0.58)
            if ok(tb):
                _put(out, kick(), tb, 0.6, 0.5)
            if ok(tb + 8 * step):
                _put(out, kick(), tb + 8 * step, 0.4, 0.5)
            for s in (7, 15):
                if ok(tb + s * step):
                    _put(out, pluck(ch[3] if s == 7 else ch[2], 0.16, 0.7, 0.5), tb + s * step, 0.36, 0.5 + (0.28 if s == 7 else -0.28))

        elif kind == "shimmer":
            pat = SHIM_NOTES[v % len(SHIM_NOTES)]
            for s in range(16):
                ts = tb + s * step
                if not ok(ts):
                    continue
                f = ch[pat[s] % 5] * 2
                _put(out, pluck(f, 0.30, 1.0, 0.7), ts, 0.75 * (1.0 if s % 2 == 0 else 0.7), 0.15 + 0.7 * ((s % 4) / 3.0))
            for s in (0, 8):
                ts = tb + s * step
                if ok(ts):
                    for ci in (0, 2):
                        _put(out, pluck(ch[ci], 0.9, 0.6, 1.6), ts, 0.30, 0.5 + 0.2 * (ci - 1))
                    _put(out, kick(), ts, 0.55, 0.5)
                    _put(out, bass(bhz, step * 7.2), ts, 0.58, 0.5)
            for s in (4, 12):
                if ok(tb + s * step):
                    _put(out, clap(), tb + s * step, 0.30, 0.55)
            for s in range(0, 16, 2):
                if ok(tb + s * step):
                    _put(out, hat(), tb + s * step, 0.55, 0.6)

    if rise_start is not None and rise > 0.12:
        # rising staccato pluck run: 16th notes up the scale (about 1.5 octaves), louder as it climbs
        k = max(4, int(round(rise / step)))
        ch0, deg0 = chord_at(int(rise_start // bar))
        for i in range(k):
            ts = rise_start + i * (rise / k)
            f = note_hz(root_hz, mode, deg0 + 7 + (i * 9) // k) * 2 * (1 + 0.0 * i)
            _put(out, pluck(f, 0.075, 0.75 + 0.2 * i / k, 0.25), ts, 0.30 + 0.55 * (i / k), 0.35 + 0.3 * (i / k))
        if k >= 6:
            for i in range(0, k, 2):
                _put(out, hat(), rise_start + i * (rise / k), 0.4 + 0.5 * i / k, 0.6)

    # the loop ends at the cut: a short fade over the tail so it never clicks, and rings softly under the next loop
    t = np.arange(n) / SR
    env = np.clip(1 - (t - dur) / TAIL, 0, 1) ** 1.5
    env = np.where(t <= dur, 1.0, env).astype(np.float32)
    env *= np.minimum(t / 0.004, 1).astype(np.float32)
    return out * env


# ------------------------------------------------------------------ plan

def _norm_spans(spans, total: float):
    """[(t0, t1, mood)] -> sorted, gap-free, clipped to [0, total]; an unknown mood becomes 'curious' (never a sleepy default)."""
    clean = []
    for a, b, k in sorted(spans or [], key=lambda s: s[0]):
        k = k if k in MOOD_TYPE else "curious"
        a, b = max(0.0, float(a)), min(float(total), float(b))
        if b - a > 0.05:
            clean.append([a, b, k])
    if not clean:
        return [(0.0, float(total), "curious")]
    out, cur = [], 0.0
    for a, b, k in clean:
        a = max(a, cur)
        if a > cur + 0.01 and out:
            out[-1][1] = a            # close a gap by letting the previous scene run on
        elif a > cur + 0.01:
            a = 0.0
        out.append([a, b, k])
        cur = b
    out[0][0] = 0.0
    if cur < total - 0.01:
        out[-1][1] = float(total)
    return [tuple(x) for x in out]


def plan(total: float, spans, bpm: float):
    """[(t0, t1, mood)] -> [(t0, t1, loop_type, variant, rise)]. Same-type neighbours are one loop; tiny loops join the previous one."""
    spans = _norm_spans(spans, total)
    segs = []
    ALT = {"soft": "arp", "arp": "soft", "stab": "arp", "shimmer": "arp", "drive": "arp", "finale": "arp"}
    for i, (a, b, k) in enumerate(spans):
        kind = MOOD_TYPE.get(k, "arp")
        # no texture runs longer than about 6 s: a long stretch of one mood changes loop at the next scene cut (never a sleepy bed)
        if segs and segs[-1][2] == kind and (b - segs[-1][0]) > MAX_RUN and k != "upbeat" and kind != "finale":
            kind = ALT.get(kind, "arp")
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
    # a loop that is too short as a first loop: it grows into the next one
    if len(merged) > 1 and merged[0][1] - merged[0][0] < MIN_LOOP:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    beat = 60.0 / bpm
    out = []
    for j, (a, b, kind, idx) in enumerate(merged):
        nxt = merged[j + 1][2] if j + 1 < len(merged) else None
        rise = 0.0
        if nxt == "shimmer" and (b - a) >= 2.2:
            rise = min(2 * beat, (b - a) * 0.4)
        out.append((a, b, kind, j, rise))
    return out


def generate(total: float, spans=None, seed="video", bpm_scale: float = 1.0):
    """-> (stereo float32 (2, n) at SR, info). `spans` = [(t0, t1, mood)]; moods: hook calm curious tense reveal wonder upbeat."""
    total = max(float(total), 4.0)
    r = _rng(("key", seed))
    semis = int(r.choice([-2, -1, 0, 2, 3, 5]))             # root between about 98 and 147 Hz (B minor is semis=2)
    root_hz = 110.0 * 2 ** (semis / 12.0)
    bpm = float(_rng(("tempo", seed)).choice([112, 116, 120, 124])) * float(bpm_scale)
    beat = 60.0 / bpm
    loops = plan(total, spans or [(0.0, total, "curious")], bpm)
    n = int(SR * total)
    mix = np.zeros((2, n), np.float32)
    for a, b, kind, j, rise in loops:
        dur = b - a
        buf = render_loop(kind, dur, beat, root_hz, variant=j + int(r.integers(0, 3)), seed=seed, rise=rise,
                          accent_start=(a < 0.5 or j == 0), major_flip=(j % 2 == 1))
        # every loop at the same level, so a change of loop is a change of texture, never of volume
        act = buf[:, :max(1, int(dur * SR))]
        rms = math.sqrt(float(np.mean(np.square(act, dtype=np.float64)))) + 1e-9
        buf *= 0.10 / rms
        i0 = int(a * SR)
        m = min(buf.shape[1], n - i0)
        if m > 0:
            mix[:, i0:i0 + m] += buf[:, :m]
    mix = _room(mix)
    mix = _voice_pocket(mix)
    mix = _flatten_level(mix)
    fade_n = int(SR * 1.2)
    mix[:, -fade_n:] *= np.linspace(1, 0, fade_n, dtype=np.float32) ** 1.5
    rms = math.sqrt(float(np.mean(np.square(mix, dtype=np.float64)))) + 1e-12
    mix = (mix * (10 ** (TARGET_DB / 20) / rms)).astype(np.float32)
    pk = float(np.abs(mix).max())
    if pk > 0.8:
        mix *= 0.8 / pk
    info = dict(seconds=round(total, 2), root_hz=round(root_hz, 2), semitones=semis, bpm=round(bpm, 1),
                loops=[(round(a, 2), round(b, 2), k, round(rs, 2)) for a, b, k, _, rs in loops],
                spans=[(round(a, 2), round(b, 2), k) for a, b, k, _, _ in loops])
    return mix, info


def _room(x: np.ndarray, rt60=0.9, wet=0.16) -> np.ndarray:
    """A short, tight room (the old engine's 2.4 s hall made everything wash together)."""
    n = x.shape[1]
    out = np.zeros_like(x)
    for c in range(2):
        rr = np.random.default_rng(2000 + c)
        m = int(SR * rt60 * 1.1)
        t = np.arange(m) / SR
        tail = lp(rr.standard_normal(m).astype(np.float32), 6000, 2) * np.exp(-6.91 * t / rt60)
        ir = np.concatenate([np.zeros(int((0.006 + 0.003 * c) * SR), np.float32), tail])
        ir /= math.sqrt(float(np.sum(ir.astype(np.float64) ** 2)))
        out[c] = (1 - wet) * x[c] + wet * signal.fftconvolve(x[c], ir)[:n].astype(np.float32)
    return out


def _voice_pocket(x: np.ndarray) -> np.ndarray:
    """Dip the 1-3.2 kHz band by about 3 dB so the narrator's consonants stay clear on top of the plucks."""
    sos = _bandpass(1000, 3200)
    band = np.stack([signal.sosfilt(sos, x[0]), signal.sosfilt(sos, x[1])]).astype(np.float32)
    return (x - 0.18 * band).astype(np.float32)


def _flatten_level(x: np.ndarray, win=1.0, hop=0.25, smooth=2.0, lo=0.65, hi=1.5) -> np.ndarray:
    """A slow gain curve that evens out the short-term level of the whole bed."""
    n = x.shape[1]
    hl, hp = int(win * SR), int(hop * SR)
    if n < hl * 3:
        return x
    mono = x.mean(axis=0).astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(mono ** 2)])
    starts = np.arange(0, n - hl, hp)
    rms = np.sqrt((cs[starts + hl] - cs[starts]) / hl) + 1e-9
    g = np.clip(np.median(rms) / rms, lo, hi)
    w = np.hanning(max(int(smooth / hop) | 1, 3))
    w = (w / w.sum())
    g = np.convolve(np.pad(g, (len(w), len(w)), mode="edge"), w, mode="same")[len(w):-len(w)].astype(np.float32)
    centres = (starts + hl / 2) / SR
    return (x * np.interp(np.arange(n) / SR, centres, g).astype(np.float32)).astype(np.float32)
