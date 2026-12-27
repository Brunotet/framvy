"""Pulse score: ONE small ensemble for the whole video, with a steady forward motion (never sleepy, never a game).

The calm score (a slow pad, sparse notes at 64-72 bpm) was called "sleepy". This one keeps its single ensemble and keeps the low voice-friendly
colour, but it MOVES: a plucked arpeggio runs on every eighth note from the first second to the last, over a bass that walks the chord roots
on a syncopated pattern, with a dark pad only as warmth underneath. Think documentary / true-story underscore: a ticking pluck, a deep pulse,
a minor mystery.

  pluck  a soft, round plucked string / marimba-like note (sine + 2nd/3rd harmonic + a tiny dark transient, 0.45 s decay). The same timbre
         for the whole video. It plays ONE 8-note arpeggio shape chosen for this video over the current chord, every bar, ping-ponging in stereo.
  bass   a round plucked bass (sine + triangle + harmonics through light saturation, so a phone speaker plays the harmonics, headphones the
         fundamental): a driving pattern in the hook / tense / reveal, a lighter one in the calm parts, never silent for more than a bar.
  pad    one dark chord pad, very low in the mix. It is only the glue.

The story only changes HOW MUCH each part plays (loudness, brightness, how many bass hits): never the instruments. No drum kit, no risers, no
impacts (the hook hit and the story effects come from the sound-effects track).

usage:  generate(total_seconds, spans=[(t0, t1, "curious"), ...], seed="episode-id") -> (float32 (2, n) at SR, info)
"""
from __future__ import annotations
import math
import numpy as np

from .musicgen import MINOR, SR, lp
from . import loopmusic as lm
from .loopmusic import _rng, _put

TARGET_DB = -22.0
MOOD_TYPE = {"hook": "hook", "drive": "hook", "curious": "curious", "upbeat": "curious", "tense": "tense", "reveal": "reveal",
             "wonder": "reveal", "calm": "calm", "fair": "calm"}
# per part of the story: pluck level, pluck brightness (low-pass Hz), bass pattern name, bass level, pad level
FEEL = {
    "hook":    dict(pluck=1.00, cut=4200, bass="drive", bl=1.00, pad=0.70),
    "curious": dict(pluck=0.90, cut=3400, bass="walk",  bl=0.95, pad=0.80),
    "tense":   dict(pluck=0.85, cut=2300, bass="drive", bl=1.05, pad=0.90),
    "reveal":  dict(pluck=1.05, cut=4600, bass="drive", bl=1.05, pad=1.00),
    "calm":    dict(pluck=0.80, cut=2800, bass="walk",  bl=0.90, pad=0.85),
}
# bass patterns on the 8th-note grid of one 4/4 bar (8 slots): 1 = a note (slot 0 is the chord root, 5 is the fifth below)
BASS = {
    "drive": [(0, 1.00, "r"), (2, 0.70, "r"), (3, 0.85, "r"), (4, 0.95, "r"), (6, 0.75, "f"), (7, 0.60, "r")],
    "walk":  [(0, 1.00, "r"), (3, 0.75, "r"), (4, 0.90, "r"), (6, 0.65, "f")],
}
PROGS = [[0, 5, 2, 6], [0, 3, 5, 6], [0, 5, 3, 4], [0, 6, 5, 3], [0, 2, 5, 6]]       # minor-key loops (i VI III VII ...): dark, never bright
SHAPES = [[0, 1, 2, 1, 0, 1, 3, 2], [0, 2, 1, 2, 3, 2, 1, 2], [0, 1, 2, 3, 2, 1, 2, 1], [0, 2, 3, 2, 0, 2, 1, 2]]   # arpeggio shapes over 4 chord tones
ACCENT = [1.00, 0.55, 0.75, 0.55, 0.90, 0.55, 0.80, 0.60]                            # which of the 8 notes lean forward (a gentle syncopated lilt)
_C: dict = {}


def _deg_hz(root: float, deg: int) -> float:
    o, d = divmod(int(deg), 7)
    return root * 2 ** ((MINOR[d] + 12 * o) / 12.0)


def _saw(f, t, ph=0.0):
    return (2.0 * ((f * t + ph) % 1.0) - 1.0).astype(np.float32)


def pad_chord(freqs, dur: float) -> np.ndarray:
    """Dark chord pad: detuned saws + a sine per voice, low-passed at 700 Hz, slow attack, long release (the chords overlap)."""
    key = ("pad", tuple(round(f, 1) for f in freqs), round(dur, 2))
    if key in _C:
        return _C[key]
    atk, rel = 0.9, 1.4
    n = int(SR * (dur + rel))
    t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for k, f in enumerate(freqs):
        v = 0.5 * (_saw(f * 0.997, t, 0.1 * k) + _saw(f * 1.003, t, 0.37 + 0.1 * k)) + 0.7 * np.sin(2 * np.pi * f * t + k)
        x += v.astype(np.float32) / (1.0 + 0.15 * k)
    x = lp(x, 700, 2)
    env = np.minimum(t / atk, 1.0) * np.clip((dur + rel - t) / rel, 0, 1)
    _C[key] = (x * env * 0.16).astype(np.float32)
    return _C[key]


def bass_note(f: float, dur: float) -> np.ndarray:
    """Round plucked bass: sine + triangle + 2nd and 3rd harmonic through light saturation, a short soft attack, a body that rings ~0.4 s."""
    key = ("bass", round(f, 2), round(dur, 3))
    if key in _C:
        return _C[key]
    n = int(SR * (dur + 0.12))
    t = np.arange(n) / SR
    tri = 2.0 / np.pi * np.arcsin(np.sin(2 * np.pi * f * t))
    x = 0.75 * np.sin(2 * np.pi * f * t) + 0.25 * tri + 0.60 * np.sin(2 * np.pi * 2 * f * t + 0.3) * np.exp(-t / 0.30) \
        + 0.35 * np.sin(2 * np.pi * 3 * f * t + 0.8) * np.exp(-t / 0.18)
    x = np.tanh(1.6 * x) * 0.7
    env = np.minimum(t / 0.012, 1.0) * np.exp(-t / 0.42) * np.clip((dur + 0.12 - t) / 0.1, 0, 1)
    _C[key] = (x * env).astype(np.float32)
    return _C[key]


def pluck_note(f: float, cut: float) -> np.ndarray:
    """Round plucked string / marimba-like note: sine + decaying 2nd and 3rd harmonic, a tiny dark pick transient, 0.45 s decay."""
    key = ("pluck", round(f, 2), int(cut // 200))
    if key in _C:
        return _C[key]
    dur = 1.1
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f * t) + 0.55 * np.sin(2 * np.pi * 2 * f * t + 0.4) * np.exp(-t / 0.22) \
        + 0.28 * np.sin(2 * np.pi * 3 * f * t + 0.9) * np.exp(-t / 0.12) + 0.10 * np.sin(2 * np.pi * 4.02 * f * t) * np.exp(-t / 0.06)
    env = np.minimum(t / 0.003, 1.0) * np.exp(-t / 0.28) * np.clip((dur - t) / 0.15, 0, 1)
    _C[key] = (lp(x.astype(np.float32), cut, 2) * env * 0.6).astype(np.float32)
    return _C[key]


def _feel_at(spans, t: float) -> dict:
    for a, b, k in spans:
        if a - 1e-6 <= t < b:
            return FEEL[MOOD_TYPE.get(str(k), "curious")]
    return FEEL["curious"]


def _echo(x: np.ndarray, delay: float, fb: float = 0.35, mix: float = 0.22, taps: int = 3) -> np.ndarray:
    out = x.copy()
    d = int(delay * SR)
    for i in range(1, taps + 1):
        s = d * i
        if s < x.shape[1]:
            g = mix * fb ** (i - 1)
            out[0, s:] += g * x[1, :x.shape[1] - s]       # ping-pong between the ears
            out[1, s:] += g * x[0, :x.shape[1] - s]
    return out


def generate(total: float, spans=None, seed="video", bpm_scale: float = 1.0):
    total = max(float(total), 4.0)
    spans = [(float(a), float(b), str(k)) for a, b, k in (spans or [(0.0, total, "curious")])]
    r = _rng(("pulse", seed))
    semis = int(r.choice([-3, -2, 0, 2, 3, 5]))
    root = 110.0 * 2 ** (semis / 12.0)                       # A2-ish: the bass sits an octave below, the pluck two octaves above
    bpm = float(r.choice([96, 100, 104, 108])) * float(bpm_scale)
    beat = 60.0 / bpm
    step = beat / 2.0                                         # the 8th note
    bar = 8 * step
    prog = PROGS[int(r.integers(0, len(PROGS)))]
    shape = SHAPES[int(r.integers(0, len(SHAPES)))]           # ONE arpeggio shape for the whole video
    n = int(SR * total)
    pad = np.zeros((2, n), np.float32)
    bass = np.zeros((2, n), np.float32)
    pl = np.zeros((2, n), np.float32)

    nbars = int(total / bar) + 2
    for b in range(nbars):
        tb = b * bar
        if tb >= total:
            break
        d = prog[(b // 2) % len(prog)]                        # a new chord every two bars (the bass and the pluck follow it)
        fl = _feel_at(spans, tb + 0.15)

        if b % 2 == 0:                                        # pad: one chord per two bars, overlapping
            tones = [_deg_hz(root * 2, d + o) for o in (0, 2, 4)] + [_deg_hz(root * 2, d + 6)]
            _put(pad, pad_chord(tones, 2 * bar + 0.3), tb, gain=fl["pad"], pan=0.5)

        f_root = _deg_hz(root * 0.5, d)
        f_fifth = _deg_hz(root * 0.5, d + 4)
        for slot, vel, kind in BASS[fl["bass"]]:
            tt = tb + slot * step
            if tt >= total - 0.2:
                continue
            f = f_root if kind == "r" else f_fifth
            nxt = [s for s, _, _ in BASS[fl["bass"]] if s > slot]
            ln = ((nxt[0] if nxt else 8) - slot) * step
            _put(bass, bass_note(f, ln * 0.95), tt, gain=fl["bl"] * vel, pan=0.5)

        tones4 = [_deg_hz(root * 4, d + o) for o in (0, 2, 4, 7)]     # root, third, fifth, octave: the arpeggio's four tones (two octaves above the bass note's octave)
        for k in range(8):
            tt = tb + k * step
            if tt >= total - 0.2:
                continue
            f = tones4[shape[k]]
            _put(pl, pluck_note(f, fl["cut"]), tt, gain=fl["pluck"] * ACCENT[k], pan=0.30 + 0.40 * (k % 2))
    pl = _echo(pl, delay=step * 1.5, fb=0.4, mix=0.20, taps=2)

    def rms(x):
        return math.sqrt(float(np.mean(np.square(x, dtype=np.float64)))) + 1e-9
    mix = pad * (0.060 / rms(pad)) + bass * (0.125 / rms(bass)) + pl * (0.110 / rms(pl))
    mix = lm._room(mix, rt60=1.2, wet=0.20)
    mix = lm._voice_pocket(mix)
    mix = lm._flatten_level(mix, lo=0.8, hi=1.25)
    fade_n = int(SR * 1.6)
    mix[:, -fade_n:] *= np.linspace(1, 0, fade_n, dtype=np.float32) ** 1.4
    mix[:, :int(SR * 0.35)] *= np.linspace(0.5, 1, int(SR * 0.35), dtype=np.float32)
    mix = (mix * (10 ** (TARGET_DB / 20) / rms(mix))).astype(np.float32)
    mix = np.tanh(mix * 1.3) / 1.3
    pk = float(np.abs(mix).max())
    if pk > 0.85:
        mix *= 0.85 / pk
    info = dict(seconds=round(total, 2), root_hz=round(root, 2), semitones=semis, bpm=round(bpm, 1), shape=shape, prog=prog,
                spans=[(round(a, 2), round(b, 2), k) for a, b, k in spans])
    return mix, info
