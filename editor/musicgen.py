"""On-demand background music: an original track synthesized for EACH video (no samples, no library, no GPU, no licence).

Pure numpy + scipy and deterministic for a given seed, so a video gets its own track that is the same every time it is re-rendered.

The sound is the one the channel already liked (slow detuned pads on a chord loop, soft sub, sparse bells, a roomy reverb). What this
version adds is MOVEMENT, so the bed never sits on one sleepy texture:

  * ARRANGEMENT: the track is built in sections of 4 bars. The instruments that play change from section to section (kalimba and
    bells -> electric piano -> strings + marimba -> piano + marimba + bells ...) and every instrument fades in or out over ~3.6 s, so an
    instrument never starts or stops abruptly: it grows out of the previous texture. All instruments play the SAME chord, so they blend.
  * DRIVE: one tempo per video (92-108 bpm), a moving bass line, a soft kick on beats 1 and 3 that also "breathes" the pads
    (gentle side-chain) and a faint off-beat tick. Quiet enough to sit under a voice, steady enough to carry the pace.
  * MOOD: each scene can carry a MOOD (calm / curious / tense / reveal / wonder / upbeat). A mood changes harmony, density and
    brightness, never the tempo. Mood changes are snapped to the nearest bar line and cross-faded over 1.5 s.
  * LEVEL: the finished bed is levelled so the volume stays the same while instruments come and go.
  * No hiss: every filter is a Butterworth section and the only noise sources are the reverb impulse (low-passed) and a very
    short band-passed tick.

usage:  generate(total_seconds, spans=[(t0, t1, "curious"), ...], seed="episode-id") -> (float32 array (2, n) at SR, info)
        write_wav(path, x)
"""
from __future__ import annotations
import hashlib, math, wave
import numpy as np
from scipy import signal

SR = 44100
MINOR = [0, 2, 3, 5, 7, 8, 10]
MAJOR = [0, 2, 4, 5, 7, 9, 11]
PENTA_DEG = {"minor": [0, 2, 3, 4, 6], "major": [0, 1, 2, 4, 5]}      # scale degrees of the pentatonic subset

BEATS_PER_CHORD = 8          # a chord lasts two bars
SECTION_BEATS = 16           # instruments change every four bars
IX = 3.6                     # seconds an instrument takes to fade in / out
ENV_SR = 100                 # sample rate of the instrument-presence curves
XFADE = 1.5                  # seconds of cross-fade between two moods
TARGET_DB = -24.0            # rms of the finished bed; the renderer levels it against the voice anyway

# Each mood: scale, chord loop (scale degrees), pad level + brightness, notes per beat of the arpeggios and the chance each plays,
# bell level + spacing in beats, sub level, kick and tick strength, arpeggio pattern (chord-tone index, 3 = root an octave up),
# bass pattern (8th-note step in a bar, 0 = root / 1 = fifth).
MOODS = {
    "calm":    dict(mode="minor", prog=[0, 5, 2, 6], pad=1.00, bright=4200, rate=1, p=0.80, bell=0.90, gap=(2, 3, 4, 5), sub=0.60, kick=0.55, tick=0.30,
                    arp=(0, 1, 2, 1), bass=((0, 0), (4, 1))),
    "curious": dict(mode="minor", prog=[0, 5, 2, 6], pad=0.80, bright=5200, rate=2, p=0.85, bell=0.45, gap=(4, 6, 8), sub=0.55, kick=0.70, tick=0.60,
                    arp=(0, 1, 2, 1, 0, 2, 1, 3), bass=((0, 0), (3, 0), (4, 1), (6, 0))),
    "tense":   dict(mode="minor", prog=[0, 0, 5, 4], pad=0.95, bright=2600, rate=1, p=0.90, bell=0.30, gap=(6, 8, 10), sub=0.95, kick=1.00, tick=0.00,
                    arp=(0, 2, 1, 2), bass=((0, 0), (4, 0))),
    "reveal":  dict(mode="major", prog=[2, 6, 5, 0], pad=1.00, bright=6200, rate=2, p=0.80, bell=1.10, gap=(2, 2, 3, 4), sub=0.60, kick=0.65, tick=0.45,
                    arp=(0, 1, 2, 3, 2, 1, 0, 1), bass=((0, 0), (3, 1), (4, 0), (6, 1))),
    "wonder":  dict(mode="major", prog=[0, 4, 5, 3], pad=1.00, bright=6800, rate=2, p=0.70, bell=1.25, gap=(2, 3, 3, 4), sub=0.55, kick=0.55, tick=0.30,
                    arp=(0, 2, 1, 3), bass=((0, 0), (4, 1))),
    "upbeat":  dict(mode="major", prog=[0, 4, 5, 3], pad=0.80, bright=6500, rate=2, p=0.92, bell=0.55, gap=(4, 6, 8), sub=0.65, kick=0.95, tick=1.00,
                    arp=(0, 1, 2, 1, 2, 3, 2, 1), bass=((0, 0), (2, 0), (3, 1), (4, 0), (6, 1), (7, 0))),
}
DEFAULT_MOOD = "calm"

INSTR = ("pad", "strings", "epiano", "kalimba", "marimba", "bell", "bass", "kick", "tick")
# how loud each instrument is against the others (linear, measured with calibrate() so the textures sit at similar levels)
LEVEL = dict(pad=0.60, strings=1.30, epiano=1.20, kalimba=1.30, marimba=1.60, bell=1.70, bass=1.15, kick=1.70, tick=0.30)

ARR_INTRO = ("pad", "kalimba", "bell", "bass")
ARR_OUTRO = ("pad", "strings", "bell")
ARR_MID = [
    ("pad", "kalimba", "epiano", "bass"),
    ("pad", "epiano", "strings", "bass", "kick"),
    ("pad", "marimba", "strings", "bass", "kick", "tick"),
    ("pad", "epiano", "marimba", "bell", "bass", "kick", "tick"),
    ("pad", "strings", "kalimba", "bell", "bass", "kick"),
    ("pad", "marimba", "epiano", "strings", "bass", "kick", "tick", "bell"),
]


def _rng(seed) -> np.random.Generator:
    h = hashlib.sha256(str(seed).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "big"))


def _sos(kind, fc, order):
    return signal.butter(order, fc, btype=kind, fs=SR, output="sos")


def lp(x, fc, order=2):
    return signal.sosfilt(_sos("lowpass", fc, order), x).astype(np.float32)


def note_freq(root_hz: float, mode: str, degree: int) -> float:
    """Frequency of scale degree `degree` (may exceed 6 or be negative: octaves wrap) above `root_hz`."""
    scale = MINOR if mode == "minor" else MAJOR
    octave, d = divmod(int(degree), 7)
    return root_hz * 2 ** ((scale[d] + 12 * octave) / 12.0)


def chord_freqs(root_hz: float, mode: str, degree: int):
    """-> (bass note, [three chord tones one octave up])"""
    bass = note_freq(root_hz, mode, degree)
    tones = [note_freq(root_hz, mode, degree + k) * 2 for k in (0, 2, 4)]
    return bass, tones


# ---------------------------------------------------------------- instruments (every one returns a float32 mono note)

def _pad(r, f, dur, bright):
    n = int(SR * (dur + 2.4))
    t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for cents in (-5, 5):
        fc = f * 2 ** (cents / 1200)
        ph = r.uniform(0, 6.28)
        for h, a in enumerate((1.0, 0.45, 0.22, 0.10, 0.05), 1):
            if fc * h < bright * 1.5:
                x += (a * np.sin(2 * np.pi * fc * h * t + ph * h)).astype(np.float32)
    env = np.minimum(t / 1.8, 1) * np.minimum((dur + 2.4 - t) / 2.2, 1).clip(0)
    return x * np.sin(np.pi / 2 * env) ** 2 * 0.2


def _strings(r, f, dur, bright):
    """Ensemble strings: three detuned voices of a band-limited saw, slow attack, slow shimmer."""
    n = int(SR * (dur + 2.8))
    t = np.arange(n) / SR
    cut = min(bright * 0.6, 2600.0)
    x = np.zeros(n, np.float32)
    for cents in (-9, 0, 9):
        fc = f * 2 ** (cents / 1200)
        ph = r.uniform(0, 6.28)
        lfo = (1 + 0.10 * np.sin(2 * np.pi * (0.13 + 0.04 * r.random()) * t + r.uniform(0, 6.28))).astype(np.float32)
        v = np.zeros(n, np.float32)
        for h in range(1, max(1, int(cut / fc)) + 1):
            v += (np.sin(2 * np.pi * fc * h * t + ph * h) / h ** 1.15).astype(np.float32)
        x += v * lfo
    env = np.clip(np.minimum(t / 1.0, 1) * np.clip((dur + 2.8 - t) / 1.8, 0, 1), 0, 1)
    return (x * np.sin(np.pi / 2 * env) ** 2 * 0.045).astype(np.float32)


def _bell(f, vel):
    n = int(SR * 4.0)
    t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for h, a in enumerate((1.0, 0.42, 0.2, 0.09), 1):
        x += (a * np.sin(2 * np.pi * f * h * (1 + 0.0004 * h * h) * t) * np.exp(-t / (1.5 / (1 + 0.6 * (h - 1))))).astype(np.float32)
    return x * np.minimum(t / 0.004, 1) * vel * 0.5


def _pluck(f, vel):
    """Kalimba: sine + a little 2nd/3rd harmonic with a fast decay."""
    n = int(SR * 0.9)
    t = np.arange(n) / SR
    x = (np.sin(2 * np.pi * f * t) + 0.30 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.12) + 0.10 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t / 0.06))
    x = x * np.exp(-t / 0.22) * np.minimum(t / 0.003, 1)
    return (lp(x.astype(np.float32), 3600, 2) * vel * 0.42).astype(np.float32)


def _epiano(f, vel):
    """Soft electric piano: a 1:1 FM tine that mellows as it decays, a little body and a slow tremolo."""
    n = int(SR * 1.5)
    t = np.arange(n) / SR
    idx = 0.35 + 1.4 * vel * np.exp(-t / 0.22)
    car = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t)) + 0.25 * np.sin(2 * np.pi * f * t)
    x = car * np.exp(-t / 0.65) * (1 + 0.10 * np.sin(2 * np.pi * 4.6 * t)) * np.minimum(t / 0.003, 1)
    return (lp(x.astype(np.float32), 3000, 2) * vel * 0.30).astype(np.float32)


def _marimba(f, vel):
    n = int(SR * 0.8)
    t = np.arange(n) / SR
    x = (np.sin(2 * np.pi * f * t) * np.exp(-t / 0.26) + 0.30 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t / 0.045)
         + 0.10 * np.sin(2 * np.pi * 10 * f * t) * np.exp(-t / 0.015)) * np.minimum(t / 0.002, 1)
    return (lp(x.astype(np.float32), 3000, 2) * vel * 0.40).astype(np.float32)


def _bassnote(f, vel, dur):
    n = int(SR * (dur + 0.1))
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f * t) + 0.30 * np.sin(4 * np.pi * f * t) * np.exp(-t / 0.25) + 0.12 * np.sin(6 * np.pi * f * t) * np.exp(-t / 0.12)
    env = np.exp(-t / (dur * 0.55)) * np.minimum(t / 0.008, 1) * np.clip((dur + 0.1 - t) / 0.08, 0, 1)
    return (x * env * vel * 0.55).astype(np.float32)


def _kick(vel):
    """Soft kick: a sine that falls from ~160 Hz to ~48 Hz (the upper part is what a phone speaker can play)."""
    n = int(SR * 0.32)
    t = np.arange(n) / SR
    ph = 2 * np.pi * np.cumsum(48 + 110 * np.exp(-t / 0.028)) / SR
    x = (np.sin(ph) * np.exp(-t / 0.10) + 0.25 * np.sin(2 * ph) * np.exp(-t / 0.03)) * np.minimum(t / 0.002, 1)
    return (x * vel * 0.8).astype(np.float32)


_TICK_SOS = None


def _tick(r):
    global _TICK_SOS
    if _TICK_SOS is None:
        _TICK_SOS = _sos("bandpass", [2500, 6000], 2)
    n = int(SR * 0.05)
    t = np.arange(n) / SR
    x = signal.sosfilt(_TICK_SOS, r.standard_normal(n)).astype(np.float32)
    return (x * np.exp(-t / 0.010) * np.minimum(t / 0.0008, 1) * 0.5).astype(np.float32)


def _place(out, snd, t, pan):
    i = int(t * SR)
    if i < 0 or i >= out.shape[1]:
        return
    m = min(len(snd), out.shape[1] - i)
    out[0, i:i + m] += snd[:m] * math.cos(pan * math.pi / 2)
    out[1, i:i + m] += snd[:m] * math.sin(pan * math.pi / 2)


# ---------------------------------------------------------------- arrangement

def _smooth(x, width):
    w = np.hanning(max(int(width) | 1, 3))
    w = (w / w.sum()).astype(np.float32)
    pad = len(w)
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, w, mode="same")[pad:-pad]


def arrangement(total: float, beat: float, seed):
    """-> (env, sets, section_seconds). env[name] = presence 0..1 of each instrument at ENV_SR, with soft IX-second fades."""
    sec = SECTION_BEATS * beat
    nt = int(total * ENV_SR) + 2
    n_sec = max(1, int(round(total / sec)))
    r = _rng(("arrangement", seed))
    start = int(r.integers(0, len(ARR_MID)))
    sets = []
    for i in range(n_sec):
        if i == 0:
            sets.append(ARR_INTRO)
        elif i == n_sec - 1:
            sets.append(ARR_OUTRO)
        else:
            sets.append(ARR_MID[(start + i - 1) % len(ARR_MID)])
    env = {}
    for name in INSTR:
        ind = np.zeros(nt, np.float32)
        for i, s in enumerate(sets):
            if name in s:
                ind[int(i * sec * ENV_SR):(nt if i == n_sec - 1 else int((i + 1) * sec * ENV_SR))] = 1.0
        env[name] = np.clip(_smooth(ind, IX * ENV_SR), 0, 1).astype(np.float32)
    return env, sets, sec


# ---------------------------------------------------------------- one mood played over its windows

def layer(total: float, mood: str, root_hz: float, seed, beat: float, env: dict, wins) -> np.ndarray:
    """One mood played over the windows `wins` = [(t0, t1)] (events outside are skipped): (2, n) float32, dry."""
    m = MOODS.get(mood) or MOODS[DEFAULT_MOOD]
    r = _rng((seed, mood))
    n = int(SR * total)
    mode, bar = m["mode"], BEATS_PER_CHORD * beat
    step = beat / 2.0
    tg = np.arange(len(env["pad"])) / ENV_SR

    def e(name, t):
        return float(np.interp(t, tg, env[name]))

    def emax(name, a, b):
        i0, i1 = max(int(a * ENV_SR), 0), max(int(b * ENV_SR), 1)
        seg = env[name][i0:i1]
        return float(seg.max()) if len(seg) else 0.0

    def live(a, b):
        return any(a < w1 and b > w0 for w0, w1 in wins)

    out = np.zeros((2, n), np.float32)
    pad_arr = np.zeros((2, n), np.float32)
    str_arr = np.zeros((2, n), np.float32)
    penta = [note_freq(root_hz, mode, d + 7 * o) * 2 for o in (0, 1) for d in PENTA_DEG[mode]]
    kal_prev = 0
    nb = int(total / bar) + 1
    for b in range(nb):
        t0 = b * bar
        if t0 >= total:
            break
        if not live(t0 - 2.8, t0 + bar + 2.8):
            continue
        deg = m["prog"][b % len(m["prog"])]
        bass, tones = chord_freqs(root_hz, mode, deg)
        fifth = note_freq(root_hz, mode, deg + 4)
        s = int(t0 * SR)
        voices = [_pad(r, f, bar, m["bright"]) for f in tones] + [_pad(r, bass, bar, m["bright"]) * 0.9 * m["sub"] / 0.6]
        for i, v in enumerate(voices):
            k = min(len(v), n - s)
            p = (i + 0.7) / (len(voices) + 0.4)
            pad_arr[0, s:s + k] += v[:k] * math.cos(p * math.pi / 2) * m["pad"]
            pad_arr[1, s:s + k] += v[:k] * math.sin(p * math.pi / 2) * m["pad"]
        if emax("strings", t0 - 1, t0 + bar + 3) > 0.02:
            for i, f in enumerate(tones):
                v = _strings(r, f, bar, m["bright"])
                k = min(len(v), n - s)
                p = (i + 0.9) / (len(tones) + 0.8)
                str_arr[0, s:s + k] += v[:k] * math.cos(p * math.pi / 2)
                str_arr[1, s:s + k] += v[:k] * math.sin(p * math.pi / 2)
        # ---- eighth-note grid of this chord (16 steps)
        arp = m["arp"]
        arp_notes = [tones[0], tones[1], tones[2], tones[0] * 2]
        for st in range(BEATS_PER_CHORD * 2):
            t = t0 + st * step
            if t >= total - 0.3:
                break
            if not live(t - 0.2, t + 0.2):
                continue
            jit = float(r.uniform(-0.006, 0.006))
            on_beat = st % 2 == 0
            bar_step = st % 8
            # electric piano arpeggio
            ge = e("epiano", t)
            if ge > 0.03 and (m["rate"] == 2 or on_beat) and r.random() < m["p"]:
                vel = (0.90 if st % 4 == 0 else 0.55 + 0.2 * float(r.random())) * ge
                _place(out, _epiano(arp_notes[arp[(st // (1 if m["rate"] == 2 else 2)) % len(arp)]], vel) * LEVEL["epiano"], t + jit, float(r.uniform(0.35, 0.65)))
            # kalimba: sparse random walk on the pentatonic scale
            gk = e("kalimba", t)
            if gk > 0.03 and (m["rate"] == 2 or on_beat) and r.random() < 0.6 * m["p"]:
                kal_prev = int(np.clip(kal_prev + r.choice([-2, -1, 0, 1, 1, 2]), 0, len(penta) - 1))
                _place(out, _pluck(penta[kal_prev], float(r.uniform(0.45, 0.95)) * gk) * LEVEL["kalimba"], t + jit, float(r.uniform(0.3, 0.7)))
            # marimba: a short syncopated figure, a different one every other bar
            gm = e("marimba", t)
            fig = (0, 3, 5) if (st // 8) % 2 == 0 else (0, 2, 5, 7)
            if gm > 0.03 and bar_step in fig:
                note = (tones[0], tones[2], tones[1], tones[2])[fig.index(bar_step) % 4]
                _place(out, _marimba(note, (0.9 if bar_step == 0 else 0.65) * gm) * LEVEL["marimba"], t + jit, float(r.uniform(0.3, 0.7)))
            # bass line
            gb = e("bass", t)
            if gb > 0.03:
                for bs, which in m["bass"]:
                    if bs == bar_step:
                        nxt = [x for x, _ in m["bass"] if x > bs]
                        dur = ((nxt[0] if nxt else 8) - bs) * step
                        _place(out, _bassnote(bass if which == 0 else fifth, (0.95 if bs == 0 else 0.7) * gb, min(dur, 1.6)) * LEVEL["bass"], t, 0.5)
            # kick on beats 1 and 3 of every bar
            gc = e("kick", t)
            if gc > 0.03 and bar_step in (0, 4):
                _place(out, _kick((1.0 if bar_step == 0 else 0.8) * gc * m["kick"]) * LEVEL["kick"], t, 0.5)
            # faint off-beat tick
            gt = e("tick", t)
            if gt > 0.03 and m["tick"] > 0 and not on_beat:
                _place(out, _tick(r) * gt * m["tick"] * (0.6 + 0.3 * float(r.random())) * LEVEL["tick"], t, float(r.uniform(0.4, 0.6)))
    # ---- bells: sparse notes on the pentatonic scale
    if m["bell"] > 0:
        t = 1.5 + float(r.uniform(0, 1.5))
        while t < total - 2.5:
            if live(t - 0.2, t + 0.2):
                gbell = e("bell", t)
                f = float(r.choice(penta))
                vel = float(r.uniform(0.25, 0.8))
                pan = float(r.uniform(0.25, 0.75))
                if gbell > 0.03:
                    _place(out, _bell(f, vel * gbell) * m["bell"] * LEVEL["bell"], t, pan)
            t += beat * float(r.choice(m["gap"]))
    # ---- sustained layers: pads and strings follow their presence curves; a gentle side-chain on the kick makes them breathe
    tt = np.arange(n) / SR
    pump = 1.0 - 0.20 * m["kick"] * np.interp(tt, tg, env["kick"]) * np.exp(-(tt % (2 * beat)) / 0.16)
    str_env = np.interp(tt, tg, env["strings"]).astype(np.float32)
    out += (pad_arr * LEVEL["pad"] + str_arr * str_env * LEVEL["strings"]) * pump.astype(np.float32)
    return out


def reverb(x: np.ndarray, rt60=2.4, wet=0.33, damp=5000) -> np.ndarray:
    """Stereo room: dry + wet (two decorrelated, low-passed impulse responses)."""
    n = x.shape[1]
    out = np.zeros_like(x)
    for c in range(2):
        r = np.random.default_rng(1000 + c)
        m = int(SR * rt60 * 1.1)
        t = np.arange(m) / SR
        tail = lp(r.standard_normal(m).astype(np.float32), damp, 2) * np.exp(-6.91 * t / rt60)
        tail += lp(r.standard_normal(m).astype(np.float32), 900, 2) * np.exp(-6.91 * t / (rt60 * 1.4)) * 0.6
        ir = np.concatenate([np.zeros(int((0.010 + 0.004 * c) * SR), np.float32), tail])
        ir /= math.sqrt(float(np.sum(ir.astype(np.float64) ** 2)))
        out[c] = (1 - wet) * x[c] + wet * signal.fftconvolve(x[c], ir)[:n].astype(np.float32)
    return out


def _curve(n: int, spans, mood: str) -> np.ndarray:
    """0..1 weight of `mood` at every sample: 1 inside its spans, smoothed over XFADE so neighbouring moods cross-fade."""
    c = np.zeros(n, np.float32)
    for a, b, k in spans:
        if k == mood:
            c[int(max(a, 0) * SR):min(int(b * SR), n)] = 1.0
    w = np.hanning(max(int(XFADE * SR) | 1, 3))
    return np.clip(signal.fftconvolve(c, w / w.sum(), mode="same"), 0, 1).astype(np.float32)


def normalise_spans(spans, total: float):
    """[(t0, t1, mood)] -> sorted, gap-free, clipped to [0, total]; unknown/missing moods become the default."""
    clean = []
    for a, b, k in sorted(spans or [], key=lambda s: s[0]):
        k = k if k in MOODS else DEFAULT_MOOD
        a, b = max(0.0, float(a)), min(float(total), float(b))
        if b - a > 0.05:
            clean.append((a, b, k))
    if not clean:
        return [(0.0, float(total), DEFAULT_MOOD)]
    out, cur = [], 0.0
    for a, b, k in clean:
        if a > cur + 0.01:
            out.append((cur, a, out[-1][2] if out else k))
        out.append((max(a, cur), b, k))
        cur = b
    if cur < total - 0.01:
        out.append((cur, float(total), out[-1][2]))
    merged = [out[0]]
    for a, b, k in out[1:]:
        if k == merged[-1][2]:
            merged[-1] = (merged[-1][0], b, k)
        else:
            merged.append((a, b, k))
    return merged


def snap_spans(spans, total: float, grid: float):
    """Move every mood change to the nearest bar line (when that is within about half a bar), so changes land on the beat."""
    if len(spans) < 2:
        return spans
    edges = [0.0]
    for a, b, k in spans[:-1]:
        s = round(b / grid) * grid
        edges.append(s if (abs(s - b) <= 0.55 * grid and 0 < s < total) else b)
    edges.append(float(total))
    out = [(edges[i], edges[i + 1], k) for i, (a, b, k) in enumerate(spans) if edges[i + 1] - edges[i] > 0.3]
    return normalise_spans(out, total)


def _flatten(x: np.ndarray, win=1.2, hop=0.2, smooth=3.0, lo=0.6, hi=1.7) -> np.ndarray:
    """Even out the short-term level (a slow gain curve), so the bed keeps one volume while instruments come and go."""
    n = x.shape[1]
    hl, hp = int(win * SR), int(hop * SR)
    if n < hl * 3:
        return x
    mono = x.mean(axis=0).astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(mono ** 2)])
    starts = np.arange(0, n - hl, hp)
    rms = np.sqrt((cs[starts + hl] - cs[starts]) / hl) + 1e-9
    g = np.clip(np.median(rms) / rms, lo, hi)
    g = _smooth(g.astype(np.float32), max(3, int(smooth / hop)))
    centres = (starts + hl / 2) / SR
    return (x * np.interp(np.arange(n) / SR, centres, g).astype(np.float32)).astype(np.float32)


def generate(total: float, spans=None, seed="video", bpm_scale: float = 1.0):
    """-> (stereo float32 (2, n) at SR, info dict). `spans` = [(t0, t1, mood)]; no spans = the calm bed for the whole length."""
    total = max(float(total), 4.0)
    r = _rng(("key", seed))
    semis = int(r.choice([-3, -2, 0, 2, 3, 4]))                 # root between about 92 and 139 Hz
    root_hz = 110.0 * 2 ** (semis / 12.0)
    bpm = float(_rng(("tempo", seed)).choice([92, 96, 100, 104, 108])) * float(bpm_scale)
    beat = 60.0 / bpm
    spans = snap_spans(normalise_spans(spans, total), total, 4 * beat)
    env, sets, sec = arrangement(total, beat, seed)
    n = int(SR * total)
    moods = sorted({k for _, _, k in spans})
    mix = np.zeros((2, n), np.float32)
    for k in moods:
        w = np.ones(n, np.float32) if len(moods) == 1 else _curve(n, spans, k)
        if not w.any():
            continue
        wins = [(a - XFADE - 0.5, b + XFADE + 2.5) for a, b, kk in spans if kk == k]
        lay = layer(total, k, root_hz, seed, beat, env, wins)
        act = w > 0.3
        rms = math.sqrt(float(np.mean(np.square(lay[:, act], dtype=np.float64)))) if act.any() else 0.0
        lay *= 1.0 / (rms + 1e-9)                              # every mood at the same level, so a change of mood is not a change of volume
        mix += lay * w
    mix = reverb(mix)
    mix = _flatten(mix)
    fade = np.minimum(np.arange(n) / (2.0 * SR), 1) * np.minimum((n - np.arange(n)) / (2.5 * SR), 1)
    mix *= fade.astype(np.float32)
    rms = math.sqrt(float(np.mean(np.square(mix, dtype=np.float64)))) + 1e-12
    mix = (mix * (10 ** (TARGET_DB / 20) / rms)).astype(np.float32)
    pk = float(np.abs(mix).max())
    if pk > 0.7:                                                # a kick or bell on top of a pad swell: keep the bed well under full scale
        mix *= 0.7 / pk
    info = dict(seconds=round(total, 2), root_hz=round(root_hz, 2), semitones=semis, bpm=round(bpm, 1),
                spans=[(round(a, 2), round(b, 2), k) for a, b, k in spans],
                sections=[(round(i * sec, 1), list(s)) for i, s in enumerate(sets)])
    return mix, info


def write_wav(path, x: np.ndarray) -> None:
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[0])
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x.T * 32767).astype(np.int16).tobytes())


def moods_from_text(text: str, hook: bool = False, last: bool = False) -> str:
    """Cheap, deterministic mood for one scene from what is being said. The planner may also set `mood` itself; that wins."""
    import re
    t = (text or "").lower()
    if last:
        return "upbeat"
    if re.search(r"\b(secret|truth|actually|turns out|really|real reason|nobody told|hidden|discover|invented|first|began|started|born|origin)\b", t):
        return "reveal"
    if re.search(r"\b(myth|lie|lied|wrong|fake|trick|danger|harm|fear|scared|worse|died|death|war|poison|toxic|risk|never)\b", t):
        return "tense"
    if re.search(r"\b(wonder|amazing|incredible|imagine|beautiful|universe|brain|dream|magic|surpris)\w*", t):
        return "wonder"
    if hook:
        return "curious"
    return "calm"
