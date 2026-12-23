"""On-demand background music: an original track synthesized for EACH video (no samples, no library, no GPU, no licence).

Pure numpy + scipy and deterministic for a given seed, so a video gets its own track that is the same every time it is re-rendered.
The structure follows the synth that sounds good in the story channel (slow detuned pads on a chord loop, a soft sub, sparse bell
notes, a roomy reverb) and adds what this channel needs:

  * every video gets its own KEY and TEMPO (from the seed), so no two tracks are alike;
  * the music follows the story: each scene can carry a MOOD (calm / curious / tense / reveal / wonder / upbeat) and the track
    changes harmony, pace and brightness with it, cross-fading over ~1.5 s so a change is felt, not heard as a cut;
  * every filter is a proper Butterworth section and the only noise source is the reverb impulse (low-passed), so there is no hiss.

usage:  generate(total_seconds, spans=[(t0, t1, "curious"), ...], seed="episode-id") -> float32 array (2, n) at SR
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

# Each mood: scale, chord loop (scale degrees), seconds per chord, pad level, pad brightness (Hz low-pass), plucked-note pattern
# (level, notes per beat, chance a note is played), bell level and spacing in beats, sub level, soft low pulse level, tempo in bpm.
MOODS = {
    "calm":    dict(mode="minor", prog=[0, 5, 2, 6], chord=8.0, pad=1.00, bright=4200, pluck=0.00, rate=1, p=0.0, bell=0.90, gap=(2, 3, 3, 4, 5), sub=0.60, pulse=0.00, bpm=60),
    "curious": dict(mode="minor", prog=[0, 5, 2, 6], chord=6.0, pad=0.75, bright=5200, pluck=0.80, rate=2, p=0.62, bell=0.35, gap=(4, 6, 8), sub=0.55, pulse=0.00, bpm=84),
    "tense":   dict(mode="minor", prog=[0, 0, 5, 4], chord=8.0, pad=0.95, bright=2300, pluck=0.00, rate=1, p=0.0, bell=0.30, gap=(6, 8, 10), sub=0.95, pulse=0.55, bpm=62),
    "reveal":  dict(mode="major", prog=[2, 6, 5, 0], chord=6.0, pad=1.00, bright=6200, pluck=0.55, rate=2, p=0.50, bell=1.10, gap=(2, 2, 3, 4), sub=0.60, pulse=0.00, bpm=76),
    "wonder":  dict(mode="major", prog=[0, 4, 5, 3], chord=7.0, pad=1.00, bright=6800, pluck=0.40, rate=1, p=0.55, bell=1.25, gap=(2, 3, 3, 4), sub=0.55, pulse=0.00, bpm=72),
    "upbeat":  dict(mode="major", prog=[0, 4, 5, 3], chord=4.0, pad=0.80, bright=6500, pluck=0.95, rate=2, p=0.70, bell=0.55, gap=(4, 6, 8), sub=0.65, pulse=0.35, bpm=104),
}
DEFAULT_MOOD = "calm"
XFADE = 1.5                  # seconds of cross-fade between two moods
TARGET_DB = -24.0            # rms of the finished bed; the renderer levels it against the voice anyway


def _rng(seed) -> np.random.Generator:
    h = hashlib.sha256(str(seed).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "big"))


def _sos(kind, fc, order):
    return signal.butter(order, fc, btype=kind, fs=SR, output="sos")


def lp(x, fc, order=2):
    return signal.sosfilt(_sos("lowpass", fc, order), x).astype(np.float32)


def _noise(r, n):
    return r.standard_normal(n).astype(np.float32)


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


def _bell(f, vel):
    n = int(SR * 4.0)
    t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for h, a in enumerate((1.0, 0.42, 0.2, 0.09), 1):
        x += (a * np.sin(2 * np.pi * f * h * (1 + 0.0004 * h * h) * t) * np.exp(-t / (1.5 / (1 + 0.6 * (h - 1))))).astype(np.float32)
    return x * np.minimum(t / 0.004, 1) * vel * 0.5


def _pluck(f, vel):
    """Soft plucked note: sine + a little 2nd/3rd harmonic with a fast decay (a muted marimba / kalimba)."""
    n = int(SR * 0.9)
    t = np.arange(n) / SR
    x = (np.sin(2 * np.pi * f * t) + 0.30 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.12) + 0.10 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t / 0.06))
    x = x * np.exp(-t / 0.22) * np.minimum(t / 0.003, 1)
    return (lp(x.astype(np.float32), 4200, 2) * vel * 0.42).astype(np.float32)


def _thump(root_hz, vel):
    """Soft low pulse: a sine falling a little in pitch, 0.35 s."""
    n = int(SR * 0.35)
    t = np.arange(n) / SR
    f = root_hz / 2 * (1 + 0.25 * np.exp(-t / 0.05))
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.11) * np.minimum(t / 0.006, 1) * vel * 0.55).astype(np.float32)


def _place(out, snd, t, pan):
    i = int(t * SR)
    if i < 0 or i >= out.shape[1]:
        return
    m = min(len(snd), out.shape[1] - i)
    out[0, i:i + m] += snd[:m] * math.cos(pan * math.pi / 2)
    out[1, i:i + m] += snd[:m] * math.sin(pan * math.pi / 2)


def layer(total: float, mood: str, root_hz: float, seed) -> np.ndarray:
    """One mood played over the whole length: (2, n) float32, dry."""
    m = MOODS.get(mood) or MOODS[DEFAULT_MOOD]
    r = _rng((seed, mood))
    n = int(SR * total)
    out = np.zeros((2, n), np.float32)
    mode, bar = m["mode"], m["chord"]
    beat = 60.0 / m["bpm"]
    for b in range(int(total / bar) + 1):
        s = int(b * bar * SR)
        if s >= n:
            break
        bass, tones = chord_freqs(root_hz, mode, m["prog"][b % len(m["prog"])])
        voices = [_pad(r, f, bar, m["bright"]) for f in tones] + [_pad(r, bass, bar, m["bright"]) * 0.9 * m["sub"] / 0.6]
        for i, v in enumerate(voices):
            k = min(len(v), n - s)
            p = (i + 0.7) / (len(voices) + 0.4)
            out[0, s:s + k] += v[:k] * math.cos(p * math.pi / 2) * m["pad"]
            out[1, s:s + k] += v[:k] * math.sin(p * math.pi / 2) * m["pad"]
    penta = [note_freq(root_hz, mode, d + 7 * o) * 2 for o in (0, 1) for d in PENTA_DEG[mode]]
    if m["bell"] > 0:
        t = 1.5 + float(r.uniform(0, 1.5))
        while t < total - 2.5:
            f = float(r.choice(penta))
            _place(out, _bell(f, float(r.uniform(0.25, 0.8))) * m["bell"], t, float(r.uniform(0.25, 0.75)))
            t += beat * float(r.choice(m["gap"]))
    if m["pluck"] > 0:
        step = beat / m["rate"]
        t, k, prev = 0.8, 0, 0
        while t < total - 1.0:
            if r.random() < m["p"]:
                prev = int(np.clip(prev + r.choice([-2, -1, 0, 1, 1, 2]), 0, len(penta) - 1))
                _place(out, _pluck(penta[prev], float(r.uniform(0.45, 0.95))) * m["pluck"], t, float(r.uniform(0.3, 0.7)))
            t += step
            k += 1
    if m["pulse"] > 0:
        t = 1.0
        while t < total - 1.0:
            _place(out, _thump(root_hz, 1.0) * m["pulse"], t, 0.5)
            t += beat * 2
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


def _curve(n: int, spans, mood: str, total: float) -> np.ndarray:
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


def generate(total: float, spans=None, seed="video", bpm_scale: float = 1.0):
    """-> (stereo float32 (2, n) at SR, info dict). `spans` = [(t0, t1, mood)]; no spans = the calm bed for the whole length."""
    total = max(float(total), 4.0)
    spans = normalise_spans(spans, total)
    r = _rng(("key", seed))
    semis = int(r.choice([-3, -2, 0, 2, 3, 4]))                 # root between about 92 and 139 Hz
    root_hz = 110.0 * 2 ** (semis / 12.0)
    n = int(SR * total)
    moods = sorted({k for _, _, k in spans})
    mix = np.zeros((2, n), np.float32)
    for k in moods:
        w = 1.0 if len(moods) == 1 else _curve(n, spans, k, total)
        if len(moods) > 1 and not w.any():
            continue
        lay = layer(total, k, root_hz, seed)
        lay *= 1.0 / (math.sqrt(float(np.mean(np.square(lay, dtype=np.float64)))) + 1e-9)       # every mood at the same level, so a change of mood is not a change of volume
        mix += lay * w
    # cross-fading two different harmonies sums to about the same level, so no extra gain compensation is needed
    mix = reverb(mix)
    fade = np.minimum(np.arange(n) / (2.0 * SR), 1) * np.minimum((n - np.arange(n)) / (2.5 * SR), 1)
    mix *= fade.astype(np.float32)
    rms = math.sqrt(float(np.mean(np.square(mix, dtype=np.float64)))) + 1e-12
    mix = (mix * (10 ** (TARGET_DB / 20) / rms)).astype(np.float32)
    pk = float(np.abs(mix).max())
    if pk > 0.7:                                                # a bell on top of a pad swell: keep the bed well under full scale
        mix *= 0.7 / pk
    info = dict(seconds=round(total, 2), root_hz=round(root_hz, 2), semitones=semis, spans=[(round(a, 2), round(b, 2), k) for a, b, k in spans])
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
