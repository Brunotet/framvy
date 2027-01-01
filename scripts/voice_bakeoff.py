#!/usr/bin/env python3
"""Voice bake-off: the SAME lines through several CPU-only TTS engines, sentence by sentence (like the real pipeline),
levelled identically, written as mp3 so they can be compared by ear.

usage: python scripts/voice_bakeoff.py ENGINE OUTDIR
ENGINE: kokoro | pocket | phonon | edge | kitten
Self-contained on purpose (numpy + the engine's own package only) so every engine can live in its own venv.
"""
import asyncio
import json
import os
import re
import subprocess
import sys
import time
import traceback
import wave
from pathlib import Path

import numpy as np

# ---- the lines (diet soda pair from voice-audition + one longer story paragraph in the channel's style)
DIALOGUE = [
    ("A", "I drink diet soda to lose weight."),
    ("B", "Diet soda was invented for diabetics in nineteen fifty two."),
    ("A", "My doctor said it helps with calories."),
    ("B", "Then why did they sell it to healthy women?"),
    ("main", "In nineteen fifty two, a small New York company made a sugar free soda for hospital patients. But then the owners noticed something. Healthy women were buying it too. So the ads changed overnight, and a medicine became a diet."),
    ("A", "So it was never about weight?"),
    ("B", "It was about sales."),
]
NARRATION = ("Everyone knows Napoleon was tiny. Short, angry, and always stuck in the wrong room. But here is the strange part. "
             "When he died in eighteen twenty one, the doctor measured him at five feet two. In French inches. "
             "That is about five foot six and a half in ours, taller than most men of his day. So where did the joke come from? "
             "From a British cartoonist, who drew him as a toddler in a uniform. And the lie outlived the man.")

PAUSE = {".": 0.40, "?": 0.46, "!": 0.34, "\u2026": 0.55, ";": 0.28, ":": 0.28}
PAUSE_DEFAULT = 0.32
TURN_GAP = 0.20
TURN = re.compile(r"^(but|then|until|yet|and yet|today|now|instead|so|because|here|and then|suddenly|that is|that was)\b", re.I)
SPLIT = re.compile(r"(?<=[.!?\u2026])[\"\u201d')\]]*\s+")

# voices per engine: A = believer, B = skeptic, N = narrator ("main" lines use N). The menu is the extra voices rendered on the narration paragraph.
PLAN = {
    "kokoro": dict(A="am_puck", B="bm_daniel", N="bm_daniel", menu=["bm_daniel", "am_michael", "af_heart", "bf_emma"]),
    "pocket": dict(A="marius", B="javert", N="jean", menu=["jean", "javert", "marius", "alba", "eponine"]),
    "phonon": dict(A="Toby", B="Zoey", N="Toby", menu=["Toby", "Zoey", "Juniper", "Harper", "Freya"]),
    "phonon2": dict(A="Easton", B="Edwin", N="Edwin",
                    more=[dict(A="Micah", B="Miles", N="Miles"), dict(A="Russell", B="Preston", N="Preston")],
                    menu=["Miles", "Sterling", "Preston", "Trevor", "Edwin", "Teddy", "Hugh", "Spencer", "Alfie", "Toby"]),
    "edge": dict(A="en-US-AndrewMultilingualNeural", B="en-US-AvaMultilingualNeural", N="en-GB-RyanNeural",
                 menu=["en-GB-RyanNeural", "en-US-AndrewMultilingualNeural", "en-US-BrianMultilingualNeural", "en-US-GuyNeural", "en-GB-ThomasNeural"]),
    "kitten": dict(A="Jasper", B="Bella", N="Hugo", menu=["Hugo", "Jasper", "Leo", "Bruno", "Luna"]),
}


def sentences(text):
    out = [q.strip() for q in SPLIT.split(text.strip()) if q.strip()]
    return out or [text.strip()]


def prep(sent):
    t = re.sub(r"\s*[\u2014\u2013]\s*|\s+-\s+", ", ", sent).replace("...", "\u2026")
    t = t.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'").replace("\u2018", "'")
    t = re.sub(r"[*_#]+", "", t)
    return re.sub(r"\s+", " ", t).strip()


def trim(x, sr, thr_db=-46.0, keep_ms=40):
    if len(x) == 0:
        return x
    thr = 10 ** (thr_db / 20.0)
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx) == 0:
        return x[:0]
    k = int(sr * keep_ms / 1000)
    return x[max(0, idx[0] - k): min(len(x), idx[-1] + k)]


def write_wav(path, x, sr):
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def decode(raw: bytes, sr=24000):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
                         input=raw, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


# ------------------------------------------------------------------ engines: synth(text, voice, speed) -> (float32 mono, sr)
class Kokoro:
    def __init__(self):
        from kokoro_onnx import Kokoro as K
        d = Path(os.environ.get("KOKORO_DIR") or (Path.home() / ".cache" / "kokoro"))
        self.k = K(str(d / "kokoro-v1.0.onnx"), str(d / "voices-v1.0.bin"))

    def synth(self, text, voice, speed=1.0):
        lang = "en-gb" if voice.startswith("b") else "en-us"
        x, sr = self.k.create(text, voice=voice, speed=speed, lang=lang)
        return np.asarray(x, dtype=np.float32), sr


class Pocket:
    def __init__(self):
        from pocket_tts import TTSModel
        self.m = TTSModel.load_model()
        self.states = {}

    def synth(self, text, voice, speed=1.0):
        if voice not in self.states:
            self.states[voice] = self.m.get_state_for_audio_prompt(voice)
        a = self.m.generate_audio(self.states[voice], text)
        return a.detach().cpu().numpy().astype(np.float32).reshape(-1), int(self.m.sample_rate)


class Phonon:
    def __init__(self):
        import ptts
        self.ptts = ptts
        print("[phonon] ptts", getattr(ptts, "__version__", "?"), [n for n in dir(ptts) if not n.startswith("_")])
        try:
            print("[phonon] TTS doc:", (ptts.TTS.__doc__ or "")[:1500])
        except Exception:
            pass
        self.tts = ptts.TTS(lang="en")
        print("[phonon] TTS methods:", [n for n in dir(self.tts) if not n.startswith("_")])
        for n in ("synth", "save", "stream", "add_voice"):
            try:
                print(f"[phonon] {n} doc:", (getattr(self.tts, n).__doc__ or "")[:600])
            except Exception:
                pass
        self.mode = None

    def synth(self, text, voice, speed=1.0):
        attempts = [lambda: self.tts.synth(text, voice=voice), lambda: self.tts.synth(text, voice_name=voice),
                    lambda: self.tts.synth(text, voice)]
        if self.mode is not None:
            x = attempts[self.mode]()
        else:
            x = None
            for i, f in enumerate(attempts):
                try:
                    x = f()
                    self.mode = i
                    print(f"[phonon] voice selection works via call style {i}")
                    break
                except Exception as ex:  # noqa
                    print(f"[phonon] call style {i} failed: {type(ex).__name__}: {ex}")
            if x is None:                                  # last resort: the CLI, which is documented to take --voice
                return self.cli(text, voice)
        return np.asarray(x, dtype=np.float32).reshape(-1), 24000

    def cli(self, text, voice):
        import tempfile
        exe = str(Path(sys.executable).parent / "ptts")
        with tempfile.TemporaryDirectory() as td:
            o = Path(td) / "o.wav"
            subprocess.run([exe, "--lang", "en", "--voice", voice, text, "-o", str(o)], check=True)
            return decode(o.read_bytes(), 24000), 24000


class Edge:
    def __init__(self):
        import edge_tts
        self.e = edge_tts
        self.loop = asyncio.new_event_loop()

    async def _one(self, text, voice, rate):
        c = self.e.Communicate(text, voice, rate=rate)
        buf = b""
        async for ch in c.stream():
            if ch["type"] == "audio":
                buf += ch["data"]
        if not buf:
            raise RuntimeError("edge-tts returned no audio")
        return buf

    def synth(self, text, voice, speed=1.0):
        rate = f"{int(round((speed - 1.0) * 100)):+d}%"
        last = None
        for attempt in range(3):
            try:
                raw = self.loop.run_until_complete(self._one(text, voice, rate))
                return decode(raw, 24000), 24000
            except Exception as ex:  # noqa
                last = ex
                time.sleep(2 * (attempt + 1))
        raise last


class Kitten:
    def __init__(self):
        from kittentts import KittenTTS
        self.m = KittenTTS("KittenML/kitten-tts-mini-0.8")
        print("[kitten] voices:", getattr(self.m, "available_voices", "?"))

    def synth(self, text, voice, speed=1.0):
        x = self.m.generate(text, voice=voice, speed=speed)
        return np.asarray(x, dtype=np.float32).reshape(-1), 24000


ENGINES = {"kokoro": Kokoro, "pocket": Pocket, "phonon": Phonon, "phonon2": Phonon, "edge": Edge, "kitten": Kitten}


# ------------------------------------------------------------------ rendering like the pipeline: one sentence at a time, pauses from punctuation
def render(eng, segs, voices, speed, stats):
    parts, sr_out = [], None
    prev_spk = None
    for spk, text in segs:
        v = voices["N" if spk == "main" else spk]
        sents = sentences(text)
        if prev_spk is not None and prev_spk != spk:
            parts.append(("gap", TURN_GAP))
        for i, s in enumerate(sents):
            t0 = time.time()
            x, sr = eng.synth(prep(s), v, speed if spk != "main" else speed * 0.97)
            dt = time.time() - t0
            x = trim(np.asarray(x, dtype=np.float32), sr)
            if len(x) == 0:
                continue
            sr_out = sr_out or sr
            stats["synth_s"] += dt
            stats["audio_s"] += len(x) / sr
            parts.append(("x", x))
            if i < len(sents) - 1:
                gap = PAUSE.get(s.rstrip("\"\u201d')]")[-1:], PAUSE_DEFAULT)
                if TURN.match(sents[i + 1].strip()):
                    gap += 0.16
                parts.append(("gap", gap))
        prev_spk = spk
    out = []
    for k, v in parts:
        out.append(v if k == "x" else np.zeros(int(sr_out * v), dtype=np.float32))
    return np.concatenate(out), sr_out


def to_mp3(x, sr, path: Path):
    wav = path.with_suffix(".wav")
    write_wav(wav, x, sr)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-af", "loudnorm=I=-16:TP=-1.5:LRA=9",
                    "-ar", "44100", "-ac", "1", "-b:a", "160k", str(path)], check=True)
    wav.unlink()


def main():
    name, outdir = sys.argv[1], Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    plan = PLAN[name]
    report = {"engine": name, "files": [], "errors": []}
    t0 = time.time()
    try:
        eng = ENGINES[name]()
    except Exception:
        report["errors"].append("load: " + traceback.format_exc()[-1500:])
        print(report["errors"][-1])
        (outdir / f"{name}.json").write_text(json.dumps(report, indent=1))
        sys.exit(0)
    report["load_s"] = round(time.time() - t0, 1)
    voices = {"A": plan["A"], "B": plan["B"], "N": plan["N"]}
    jobs = [(f"{name}__dialogue__A-{plan['A']}_B-{plan['B']}_N-{plan['N']}", DIALOGUE, voices)]
    for m in plan.get("more", []):
        jobs.append((f"{name}__dialogue__A-{m['A']}_B-{m['B']}_N-{m['N']}", DIALOGUE, dict(m)))
    for v in plan["menu"]:
        jobs.append((f"{name}__narrator__{v}", [("main", NARRATION)], {"A": v, "B": v, "N": v}))
    for fname, segs, vv in jobs:
        stats = {"synth_s": 0.0, "audio_s": 0.0}
        try:
            x, sr = render(eng, segs, vv, 1.0, stats)
            p = outdir / (re.sub(r"[^A-Za-z0-9_.+-]", "", fname) + ".mp3")
            to_mp3(x, sr, p)
            report["files"].append({"file": p.name, "audio_s": round(stats["audio_s"], 1), "synth_s": round(stats["synth_s"], 1),
                                    "rtf": round(stats["synth_s"] / max(stats["audio_s"], 1e-6), 3), "peak": round(float(np.max(np.abs(x))), 3)})
            print("OK", report["files"][-1], flush=True)
        except Exception:
            report["errors"].append(f"{fname}: " + traceback.format_exc()[-1200:])
            print("FAIL", report["errors"][-1], flush=True)
    (outdir / f"{name}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
