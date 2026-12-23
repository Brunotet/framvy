"""Studio polish for the two voices, ffmpeg only (nothing extra to install).

Both voices are synthetic and come out at 24 kHz, so they are clean but dull: no energy above 12 kHz, no room tone,
uneven weight. What makes a close-miked studio recording sound the way it does is the tone and the dynamics, so that is
what this module does, per voice, before the two are joined:

  low-end control (boom out, box out)  ->  presence for clarity  ->  de-ess
  ->  compression (the "compressed air" of a treated booth)  ->  re-sample to 48 kHz  ->  harmonic exciter + high shelf
  so the top octave exists again  ->  level match  ->  true limiter.

Voice A (Kokoro) is kept at exactly the level it had before (the person who set this up likes it): only its tone changes.
The main voice (Chatterbox on Modal, or the Kokoro narrator "N") is brought up by MAIN_GAIN_DB on top of that. Every step falls back to a plain
48 kHz copy if ffmpeg is missing or fails, so a render is never lost to polish.
"""
from __future__ import annotations
import os, subprocess
import numpy as np

SR_IN, SR_OUT = 24000, 48000
MAIN_GAIN_DB = float(os.environ.get("MAIN_VOICE_GAIN_DB", "2.0"))   # main voice vs. voice A, on top of the old balance
CEILING = 0.89

# state read by timeline.py (same process): was the studio chain used, and how far did the main boost lift the track mean?
STATE = {"used": False, "ref_boost_db": 0.0, "main_gain_db": 0.0, "report": []}

# what both voices always had (denoise, body, clarity, de-ess, compression): the sound that is already liked
_BASE = ("highpass=f=80,afftdn=nr=9:nf=-48:tn=0,"
         "equalizer=f=250:t=q:w=1.2:g=-1.5,equalizer=f=3200:t=q:w=1:g=2,"
         "deesser=i=0.35:m=0.5:f=0.5:s=o,")
# the whole old voice chain, used only to measure the level each run used to have (so voice A and the sound effects keep their balance)
OLD_CHAIN = _BASE + "acompressor=threshold=-22dB:ratio=2.6:attack=8:release=140:makeup=2.5,alimiter=limit=0.93"
CHAINS = {
    # Kokoro: already crisp and light, so only a touch of warmth and air; its level and balance stay as they were
    "A": (_BASE + "acompressor=threshold=-22dB:ratio=2.6:attack=8:release=140:makeup=2.5,"
          "equalizer=f=140:t=q:w=0.9:g=0.5,"
          "aresample=48000,aexciter=level_in=1:level_out=1:amount=0.8:drive=8.5:blend=0:freq=7500:ceil=16000,"
          "treble=g=1.0:f=9000"),
    # Chatterbox: deep and chesty (its 160-320 Hz band sits ~7 dB above Kokoro's), so the boom is taken out instead of
    # adding warmth; firmer compression; the missing top octave is rebuilt
    # Kokoro narrator (deep, warm baritone, voice bm_fable): the chain of the story channel's narrator - warmth shelf, presence, a little box
    # removed, a softened top, gentle 2.2:1 compression - on top of the base clean-up. No exciter: the warm, close sound is the point.
    "N": ("highpass=f=70,afftdn=nr=6:nf=-50:tn=0,"
          "bass=g=2.5:f=180:t=s:w=0.7,equalizer=f=420:t=q:w=1.0:g=-1.5,equalizer=f=3200:t=q:w=0.9:g=2,"
          "deesser=i=0.3:m=0.5:f=0.5:s=o,"
          "treble=g=-2:f=9500:t=s:w=0.7,"
          "acompressor=threshold=-27dB:ratio=2.2:attack=50:release=200:makeup=2.5:knee=4,"
          "aresample=48000"),
    "main": (_BASE + "equalizer=f=190:t=q:w=0.8:g=-4,equalizer=f=130:t=q:w=1.0:g=-1.0,equalizer=f=420:t=q:w=1.0:g=-1.0,"
             "acompressor=threshold=-24dB:ratio=3:attack=5:release=120:makeup=3:knee=3,"
             "aresample=48000,aexciter=level_in=1:level_out=1:amount=1.2:drive=8.5:blend=0:freq=7000:ceil=16000,"
             "treble=g=1.0:f=9000"),
}


def _ffmpeg(raw: np.ndarray, sr: int, af: str, out_sr: int) -> np.ndarray:
    p = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-af", af,
                        "-f", "f32le", "-ar", str(out_sr), "-ac", "1", "-"],
                       input=np.ascontiguousarray(raw, dtype=np.float32).tobytes(), capture_output=True, timeout=300)
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError(p.stderr.decode(errors="ignore")[-200:])
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.concatenate([y, np.zeros(n - len(y), dtype=np.float32)])


def _plain48(x: np.ndarray) -> np.ndarray:
    return np.interp(np.arange(len(x) * 2) / 2.0, np.arange(len(x)), x).astype(np.float32)


def limit(y: np.ndarray, ceiling: float = CEILING) -> np.ndarray:
    """Lookahead limiter with auto-level switched OFF (the ffmpeg default re-amplifies the signal by 1/limit)."""
    try:
        z = _ffmpeg(y, SR_OUT, f"alimiter=limit={ceiling}:level=disabled:attack=3:release=60", SR_OUT)
        return _fit(z, len(y))
    except Exception:
        pk = float(np.max(np.abs(y))) if len(y) else 0.0
        return (y * (ceiling / pk) if pk > ceiling else y).astype(np.float32)


def polish(x: np.ndarray, kind: str) -> np.ndarray:
    """24 kHz mono float32 -> 48 kHz mono float32 of exactly twice the length, same RMS the old chain gave it."""
    n = len(x) * 2
    if len(x) < 480 or _rms(x) <= 0:
        return _plain48(x)
    try:
        y = _fit(_ffmpeg(x, SR_IN, CHAINS[kind], SR_OUT), n)
        r = _rms(y)
        if r <= 0:
            return _plain48(x)
        try:
            target = _rms(_ffmpeg(x, SR_IN, OLD_CHAIN, SR_IN))      # the loudness this run had with the old chain
        except Exception:
            target = 0.0
        y = y * ((target if target > 0 else _rms(x)) / r)
        return limit(y)
    except Exception as ex:  # noqa
        print(f"[studio] {kind} polish skipped: {ex}", flush=True)
        return _plain48(x)


def boost(y: np.ndarray, db: float) -> np.ndarray:
    if abs(db) < 0.05:
        return y
    return limit(y * (10 ** (db / 20)))


def spectrum_note(x: np.ndarray, sr: int, label: str) -> str:
    """One-line tonal fingerprint for the render log: share of energy above 4 kHz and above 10 kHz, and the peak."""
    if len(x) < 2048:
        return f"{label}: too short"
    s = np.abs(np.fft.rfft(x[: (len(x) // 2048) * 2048].reshape(-1, 2048) * np.hanning(2048), axis=1)) ** 2
    p = s.sum(axis=0)
    f = np.fft.rfftfreq(2048, 1 / sr)
    tot = float(p.sum()) or 1.0
    return "%s: rms %.1f dBFS, peak %.1f dBFS, >4k %.1f%%, >10k %.2f%%" % (
        label, 20 * np.log10(max(_rms(x), 1e-9)), 20 * np.log10(max(float(np.max(np.abs(x))), 1e-9)),
        100 * float(p[f > 4000].sum()) / tot, 100 * float(p[f > 10000].sum()) / tot)
