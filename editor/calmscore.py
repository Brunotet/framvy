"""Calm story score: ONE small ensemble for the whole video (a warm pad, a soft bass, a music-box / felt-bell motif).

Why: a story short or an explainer needs a bed the viewer stops noticing, with a low voice under it and a mysterious colour. The earlier
"cinematic" engine changed instruments every few seconds (drums, staccato strings, risers) and sounded like a game. This one never
changes instruments. What follows the story is only HOW MUCH they play:

  pad    a slow chord pad (two detuned saws + a sine through a low-pass), chords change every two bars and overlap, so it never stops.
  bass   one soft low note per half bar (sine + triangle, lightly saturated so a phone speaker can play its harmonics). The hook and the
         reveal give it a quiet quarter-note pulse, the calm parts let it ring.
  motif  a music-box pluck (sine + soft 2nd/3rd harmonic, 1.4 s decay) that plays ONE four-note phrase chosen for this video, over and over,
         with more notes in the hook / reveal and fewer in the calm and tense parts. A tiny echo gives the mystery.

The drums, the risers and the impacts are gone on purpose: the hit on the hook and the story effects come from the sound-effects track.

usage:  generate(total_seconds, spans=[(t0, t1, "curious"), ...], seed="episode-id") -> (float32 (2, n) at SR, info)
"""
from __future__ import annotations
import math
import numpy as np

from .musicgen import MINOR, SR, lp
from . import loopmusic as lm
from .loopmusic import _rng, _put

TARGET_DB = -23.0
MOOD_TYPE = {"hook": "hook", "drive": "hook", "curious": "curious", "upbeat": "curious", "tense": "tense", "reveal": "reveal",
             "wonder": "reveal", "calm": "calm", "fair": "calm"}
# how much each part of the story plays (same instruments everywhere): pad level, pad brightness (Hz), bass pulse, motif notes per bar
FEEL = {
    "hook":    dict(pad=0.80, cut=760, pulse=True,  notes=4, bass=1.00),
    "curious": dict(pad=0.85, cut=640, pulse=False, notes=3, bass=0.90),
    "tense":   dict(pad=0.90, cut=460, pulse=True,  notes=2, bass=1.00),
    "reveal":  dict(pad=1.00, cut=900, pulse=True,  notes=5, bass=1.00),
    "calm":    dict(pad=0.85, cut=520, pulse=False, notes=2, bass=0.85),
}
PROGS = [[0, 5, 2, 6], [0, 3, 5, 6], [0, 5, 3, 4], [0, 6, 5, 3]]     # i  VI  III  VII style loops in natural minor (mysterious, never bright)
_C: dict = {}


def _deg_hz(root: float, deg: int) -> float:
    o, d = divmod(int(deg), 7)
    return root * 2 ** ((MINOR[d] + 12 * o) / 12.0)


def _saw(f, t, ph=0.0):
    return (2.0 * ((f * t + ph) % 1.0) - 1.0).astype(np.float32)


def pad_chord(freqs, dur: float, cut: float) -> np.ndarray:
    """A pad chord: every voice = two detuned saws + a sine, low-passed, slow attack and a long release (chords overlap)."""
    key = ("pad", tuple(round(f, 1) for f in freqs), round(dur, 2), int(cut))
    if key in _C:
        return _C[key]
    atk, rel = 1.3, 1.8
    n = int(SR * (dur + rel))
    t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for k, f in enumerate(freqs):
        v = 0.5 * (_saw(f * 0.997, t, 0.1 * k) + _saw(f * 1.003, t, 0.37 + 0.1 * k)) + 0.7 * np.sin(2 * np.pi * f * t + k)
        x += v.astype(np.float32) / (1.0 + 0.15 * k)
    x = lp(x, cut * 1.5, 2)
    env = np.minimum(t / atk, 1.0) * np.clip((dur + rel - t) / rel, 0, 1)
    _C[key] = (x * env * 0.16).astype(np.float32)
    return _C[key]


def bass_note(f: float, dur: float, pulse: bool) -> np.ndarray:
    """Soft low note: sine + triangle + a little 2nd harmonic through light saturation (audible on a phone), gentle attack, natural decay."""
    key = ("bass", round(f, 2), round(dur, 3), pulse)
    if key in _C:
        return _C[key]
    n = int(SR * (dur + 0.1))
    t = np.arange(n) / SR
    tri = 2.0 / np.pi * np.arcsin(np.sin(2 * np.pi * f * t))
    x = 0.7 * np.sin(2 * np.pi * f * t) + 0.30 * tri + 0.55 * np.sin(2 * np.pi * 2 * f * t + 0.3) + 0.30 * np.sin(2 * np.pi * 3 * f * t)
    x = np.tanh(1.5 * x) * 0.7
    decay = np.exp(-t / (0.55 if pulse else 1.6))
    env = np.minimum(t / (0.05 if pulse else 0.18), 1.0) * np.clip((dur + 0.1 - t) / 0.12, 0, 1) * (0.35 + 0.65 * decay)
    _C[key] = (x * env).astype(np.float32)
    return _C[key]


def box_note(f: float, dur: float = 1.5) -> np.ndarray:
    """Music-box / felt-bell pluck: soft attack, sine + weak 2nd and 3rd harmonic, 1.4 s exponential decay, a touch of inharmonic shimmer."""
    key = ("box", round(f, 2), round(dur, 2))
    if key in _C:
        return _C[key]
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f * t) + 0.38 * np.sin(2 * np.pi * 2 * f * t + 0.5) * np.exp(-t / 0.55) \
        + 0.20 * np.sin(2 * np.pi * 3.01 * f * t) * np.exp(-t / 0.30) + 0.07 * np.sin(2 * np.pi * 5.4 * f * t) * np.exp(-t / 0.18)
    env = np.minimum(t / 0.006, 1.0) * np.exp(-t / 0.62) * np.clip((dur - t) / 0.2, 0, 1)
    _C[key] = (lp(x.astype(np.float32), 3600, 2) * env * 0.55).astype(np.float32)
    return _C[key]


def _feel_at(spans, t: float) -> dict:
    for a, b, k in spans:
        if a - 1e-6 <= t < b:
            return FEEL[MOOD_TYPE.get(str(k), "curious")]
    return FEEL["curious"]


def _echo(x: np.ndarray, delay: float, fb: float = 0.35, mix: float = 0.28, taps: int = 3) -> np.ndarray:
    out = x.copy()
    d = int(delay * SR)
    for i in range(1, taps + 1):
        s = d * i
        if s < x.shape[1]:
            g = mix * fb ** (i - 1)
            out[0, s:] += g * x[1, :x.shape[1] - s]       # ping-pong between the ears: the echo drifts across the stereo field
            out[1, s:] += g * x[0, :x.shape[1] - s]
    return out


def generate(total: float, spans=None, seed="video", bpm_scale: float = 1.0):
    total = max(float(total), 4.0)
    spans = [(float(a), float(b), str(k)) for a, b, k in (spans or [(0.0, total, "curious")])]
    r = _rng(("calm", seed))
    semis = int(r.choice([-3, -2, 0, 2, 3, 5]))
    root = 110.0 * 2 ** (semis / 12.0)                       # A2-ish: bass an octave below, motif two octaves above
    bpm = float(r.choice([64, 68, 72])) * float(bpm_scale)
    beat = 60.0 / bpm
    bar = 4 * beat
    prog = PROGS[int(r.integers(0, len(PROGS)))]
    motif = [int(x) for x in r.choice([[0, 2, 4, 2], [0, 4, 2, 1], [0, 2, 1, 4], [4, 2, 0, 1], [0, 1, 2, 4]], 1)[0]]   # ONE phrase for the whole video
    n = int(SR * total)
    pad = np.zeros((2, n), np.float32)
    bass = np.zeros((2, n), np.float32)
    box = np.zeros((2, n), np.float32)

    # chords: two bars each, overlapping through the release of the previous chord
    chord_len = 2 * bar
    nchords = int(total / chord_len) + 2
    for c in range(nchords):
        t0 = c * chord_len
        if t0 >= total:
            break
        d = prog[c % len(prog)]
        fl = _feel_at(spans, t0 + 0.5)
        tones = [_deg_hz(root * 2, d + o) for o in (0, 2, 4)] + [_deg_hz(root * 4, d + 1)]         # root, third, fifth and a ninth above: the open, mysterious colour
        buf = pad_chord(tones[:4], chord_len + 0.4, fl["cut"])
        _put(pad, buf, t0, gain=fl["pad"], pan=0.5)

    # bass: a soft note every half bar (or a quarter-note pulse in the driving parts); the root of the current chord, an octave below the pad
    t = 0.0
    step = 0
    while t < total:
        c = int(t // chord_len)
        d = prog[c % len(prog)]
        fl = _feel_at(spans, t)
        f0 = _deg_hz(root * 0.5, d)
        if fl["pulse"]:
            for q in range(2):
                tt = t + q * beat
                if tt < total:
                    _put(bass, bass_note(f0, beat * 0.9, True), tt, gain=fl["bass"] * (1.0 if q == 0 else 0.7), pan=0.5)
            t += 2 * beat
        else:
            _put(bass, bass_note(f0, 2 * beat * 0.98, False), t, gain=fl["bass"], pan=0.5)
            t += 2 * beat
        step += 1

    # motif: the same four notes, placed on the 8th grid; the mood decides how many of the bar's slots are played
    slots = [0, 3, 6, 8, 11, 14, 5, 13]                      # 16th-grid positions in preference order (spread out, never a drum-like grid)
    nb = int(total / bar) + 1
    k_idx = 0
    for b in range(nb):
        tb = b * bar
        if tb >= total:
            break
        c = int(tb // chord_len)
        d = prog[c % len(prog)]
        fl = _feel_at(spans, tb + 0.2)
        cnt = fl["notes"]
        pick = sorted(slots[:cnt]) if b % 2 == 0 else sorted(slots[1:cnt + 1]) if cnt < len(slots) else sorted(slots[:cnt])
        for s in pick:
            tt = tb + s * (bar / 16.0)
            if tt >= total - 0.3:
                continue
            deg = d + motif[k_idx % 4] + 14                   # three octaves above the bass (440-1000 Hz, plays on a phone), follows the chord
            f = _deg_hz(root, deg)
            _put(box, box_note(f), tt, gain=0.9 if s in (0, 8) else 0.7, pan=0.35 + 0.3 * ((k_idx % 3) / 2.0))
            k_idx += 1
    box = _echo(box, delay=beat * 0.75, fb=0.4, mix=0.30)

    def rms(x):
        return math.sqrt(float(np.mean(np.square(x, dtype=np.float64)))) + 1e-9
    mix = pad * (0.085 / rms(pad)) + bass * (0.11 / rms(bass)) + box * (0.14 / rms(box))
    mix = lm._room(mix, rt60=1.7, wet=0.26)
    mix = lm._voice_pocket(mix)
    mix = lm._flatten_level(mix, lo=0.75, hi=1.3)
    fade_n = int(SR * 1.8)
    mix[:, -fade_n:] *= np.linspace(1, 0, fade_n, dtype=np.float32) ** 1.4
    mix[:, :int(SR * 0.4)] *= np.linspace(0.4, 1, int(SR * 0.4), dtype=np.float32)       # the bed starts under the first word, not on top of it
    mix = (mix * (10 ** (TARGET_DB / 20) / rms(mix))).astype(np.float32)
    mix = np.tanh(mix * 1.4) / 1.4
    pk = float(np.abs(mix).max())
    if pk > 0.85:
        mix *= 0.85 / pk
    info = dict(seconds=round(total, 2), root_hz=round(root, 2), semitones=semis, bpm=round(bpm, 1), motif=motif, prog=prog,
                spans=[(round(a, 2), round(b, 2), k) for a, b, k in spans])
    return mix, info
