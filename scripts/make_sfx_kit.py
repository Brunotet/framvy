"""Synthesizes the upbeat sound-effect kit in assets/sfx (numpy + ffmpeg only; original sounds, CC0).

Run:  python3 -I scripts/make_sfx_kit.py
Every clip is mono 44.1 kHz mp3, levelled like the older clips (about -16 dB mean, peak <= -3 dBFS), so the per-sound
volumes in editor/hf_compose.py work for all of them.  Prints name, length, onset, peak, active end for editor/sfxbank.py.
"""
from __future__ import annotations
import subprocess, tempfile, wave
from pathlib import Path
import numpy as np

SR = 44100
OUT = Path(__file__).resolve().parent.parent / "assets" / "sfx"
RNG = np.random.default_rng(7)


def t_(d):
    return np.arange(int(SR * d)) / SR


def env_ad(n, a, d_tau):
    t = np.arange(n) / SR
    e = np.minimum(1.0, t / max(a, 1e-4)) * np.exp(-t / d_tau)
    return e


def bandnoise(n, lo, hi):
    """white noise band-limited in the frequency domain"""
    x = RNG.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, n)


def sweep_noise(d, f0, f1, width=0.6, peak=0.5, shape=2.2):
    """noise whose band centre glides f0 -> f1 (a whoosh), bell-shaped loudness peaking at `peak` (fraction of d)"""
    n = int(SR * d)
    out = np.zeros(n)
    hop = 256
    win = np.hanning(hop * 2)
    for i in range(0, n - hop * 2, hop):
        u = i / n
        fc = f0 * (f1 / f0) ** u
        seg = bandnoise(hop * 2, fc * (1 - width / 2), fc * (1 + width / 2)) * win
        out[i:i + hop * 2] += seg
    u = np.linspace(0, 1, n)
    a = np.exp(-((u - peak) ** 2) / (2 * (0.16 if u[-1] else 1) ** 2))
    a = np.where(u < peak, np.sin(0.5 * np.pi * np.clip(u / peak, 0, 1)) ** shape, np.exp(-((u - peak) / 0.22) ** 2 * 1.6))
    return out * a


def sine_glide(d, f0, f1, curve="exp"):
    t = t_(d)
    k = t / d
    f = f0 * (f1 / f0) ** k if curve == "exp" else f0 + (f1 - f0) * k
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def bell(freq, d, tau, a=0.002, partials=((1, 1.0), (2.0, 0.35), (3.01, 0.12))):
    t = t_(d)
    x = sum(g * np.sin(2 * np.pi * freq * m * t) for m, g in partials)
    return x * env_ad(len(t), a, tau)


def place(buf, x, at):
    i = int(at * SR)
    buf[i:i + len(x)] += x[:max(0, len(buf) - i)]


def swish():
    x = sweep_noise(0.55, 500, 4800, width=0.9, peak=0.52)
    return x


def whoosh_fast():
    return sweep_noise(0.36, 1200, 8500, width=1.0, peak=0.55, shape=1.6)


def swipe_up():
    d = 0.5
    t = t_(d)
    g = sine_glide(d, 380, 1900) * np.sin(np.pi * np.clip(t / d, 0, 1)) ** 1.5
    n = sweep_noise(d, 900, 6000, width=0.8, peak=0.6) * 0.35
    return g * 0.7 + n / (np.abs(n).max() + 1e-9) * 0.3


def pop_bright():
    d = 0.22
    t = t_(d)
    body = sine_glide(d, 1500, 380) * np.exp(-t / 0.035)
    tick = bandnoise(len(t), 2500, 9000) * np.exp(-t / 0.004) * 0.5
    return body + tick


def bubble():
    d = 0.3
    t = t_(d)
    f = 420 * np.exp(t * 7.5) if False else 420 + 1100 * (1 - np.exp(-t / 0.045))
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.07)
    return x + 0.25 * np.sin(2 * np.pi * np.cumsum(f * 2) / SR) * np.exp(-t / 0.04)


def sparkle():
    d = 1.0
    buf = np.zeros(int(SR * d))
    notes = [1046.5, 1318.5, 1568.0, 2093.0, 2637.0]     # C6 E6 G6 C7 E7
    for k, fr in enumerate(notes):
        place(buf, bell(fr, 0.6, 0.16 + 0.03 * k) * (0.8 + 0.05 * k), 0.065 * k)
    place(buf, bell(3136.0, 0.5, 0.12) * 0.5, 0.065 * 5)
    return buf


def thump():
    d = 0.5
    t = t_(d)
    f = 48 + 110 * np.exp(-t / 0.035)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.13)
    click = bandnoise(len(t), 800, 5000) * np.exp(-t / 0.006) * 0.55
    sub = np.sin(2 * np.pi * 62 * t) * np.exp(-t / 0.2) * 0.35
    return np.tanh(1.6 * (body + sub)) + click


def snap():
    d = 0.22
    t = t_(d)
    burst = bandnoise(len(t), 1800, 7000) * np.exp(-t / 0.012)
    ring = np.sin(2 * np.pi * 2100 * t) * np.exp(-t / 0.02) * 0.35
    body = np.sin(2 * np.pi * 420 * t) * np.exp(-t / 0.018) * 0.3
    return burst + ring + body


def level_up():
    d = 1.1
    buf = np.zeros(int(SR * d))
    seq = [(523.25, 0.00, 0.10), (659.25, 0.09, 0.10), (783.99, 0.18, 0.10), (1046.5, 0.27, 0.55)]
    for fr, at, ln in seq:
        t = t_(ln + 0.35)
        tone = (np.sign(np.sin(2 * np.pi * fr * t)) * 0.35 + np.sin(2 * np.pi * fr * t)) * env_ad(len(t), 0.004, 0.09 if ln < 0.2 else 0.28)
        place(buf, tone, at)
    place(buf, bell(2093.0, 0.8, 0.25) * 0.55, 0.27)
    return buf


def boing():
    d = 0.6
    t = t_(d)
    f = 170 + 90 * np.sin(2 * np.pi * 7.5 * t) * np.exp(-t / 0.25) + 330 * np.exp(-t / 0.08)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.4 * np.sin(2 * np.pi * np.cumsum(f * 2) / SR)
    return x * np.exp(-t / 0.22) * np.minimum(1, t / 0.004)


def hit_big():
    """The hook hit v2. v1 was mostly sub boom (a phone speaker cannot play below ~120 Hz) and sat as quietly as the voice, so it was never heard.
    This one is a SLAM: a sharp broadband crack, a mid-range body (150 Hz - 2.5 kHz) and a pitched thud that a small speaker reproduces, a short
    metallic ring and a little sub underneath, all pushed into a saturator so the whole 1.3 s is dense and loud (mean about -9 dB)."""
    d = 1.3
    t = t_(d)
    n = len(t)
    crack = bandnoise(n, 800, 11000) * np.exp(-t / 0.020)
    slam = bandnoise(n, 150, 2500) * np.exp(-t / 0.13) * np.minimum(1, t / 0.002)
    f = 95 + 170 * np.exp(-t / 0.045)
    thud = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.22)
    thud += 0.5 * np.sin(2 * np.pi * np.cumsum(f * 2) / SR) * np.exp(-t / 0.10)
    sub = np.sin(2 * np.pi * np.cumsum(40 + 80 * np.exp(-t / 0.08)) / SR) * np.exp(-t / 0.45) * 0.5
    ring = sum(g * np.sin(2 * np.pi * 410 * m * t) for m, g in ((1.0, 0.28), (2.76, 0.20), (5.4, 0.10), (8.9, 0.05))) * np.exp(-t / 0.45)
    bloom = bandnoise(n, 1800, 10000) * np.exp(-t / 0.35) * np.minimum(1, t / 0.02) * 0.22
    x = crack * 0.9 + slam * 1.0 + thud * 1.1 + sub * 0.55 + ring * 0.5 + bloom
    x = np.tanh(2.6 * x)                                  # density: transients rounded, tail lifted
    return x


KIT = {"swish": swish, "whoosh_fast": whoosh_fast, "swipe_up": swipe_up, "pop_bright": pop_bright, "bubble": bubble,
       "sparkle": sparkle, "thump": thump, "snap": snap, "level_up": level_up, "boing": boing, "hit_big": hit_big}


HOT = {"hit_big": (-9.5, -2.0)}           # name -> (mean dB, peak dBFS): hot clips that must cut through the voice (others: -16 / -3)


def finish(x: np.ndarray, name: str = "") -> np.ndarray:
    x = x - x.mean()
    n = len(x)
    x[:int(0.002 * SR)] *= np.linspace(0, 1, int(0.002 * SR))
    f = int(0.02 * SR)
    x[-f:] *= np.linspace(1, 0, f)
    peak = np.abs(x).max() + 1e-9
    act = np.abs(x) > peak * 0.03
    rms = np.sqrt(np.mean(x[act] ** 2)) if act.any() else 1.0
    # mean level of the whole clip near -16 dB like the old clips, but never above -3 dBFS peak
    mean_db = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
    tm, tp = HOT.get(name, (-16.0, -3.0))
    g = 10 ** ((tm - mean_db) / 20)
    g = min(g, 10 ** (tp / 20) / peak)
    return x * g


def stats(x):
    peak = np.abs(x).max()
    thr = peak * 0.1
    idx = np.where(np.abs(x) > thr)[0]
    onset = idx[0] / SR if len(idx) else 0.0
    end = idx[-1] / SR if len(idx) else len(x) / SR
    pk = int(np.argmax(np.abs(x))) / SR
    return len(x) / SR, onset, pk, end


def main():
    import sys
    only = set(sys.argv[1:])                               # e.g. `make_sfx_kit.py hit_big` rewrites only that clip
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in KIT.items():
        if only and name not in only:
            fn()                                           # keeps the random stream identical, so the other clips would come out the same
            continue
        x = finish(np.asarray(fn(), dtype=np.float64), name)
        wav = Path(tempfile.mkdtemp()) / f"{name}.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "128k",
                        str(OUT / f"{name}.mp3")], check=True)
        d, on, pk, en = stats(x)
        print(f'"{name}": ("{name}.mp3", {d:.2f}, {on:.2f}, {pk:.2f}, {en:.2f})')


if __name__ == "__main__":
    main()
