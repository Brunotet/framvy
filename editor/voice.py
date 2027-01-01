"""
Narration via your Chatterbox TTS on Modal. This is the SAME get_tts / get_tts_safe / assign_timing logic
as your proven pipelines (render_pipeline.py / chatterbox_modal.py), ported so every channel shares one
implementation. Subtitles use the TTS word timestamps directly, so they stay in sync with the audio.
"""
from __future__ import annotations
import base64, difflib, os, re, time
from pathlib import Path
from typing import Optional
import requests

DEFAULT_TTS_URL = "https://simonmood123--chatterbox-tts-chatterboxservice-tts.modal.run"
_PUNCT_RE = re.compile(r"[^\w']")


def _tts_url() -> str:
    return os.environ.get("MODAL_TTS_URL") or DEFAULT_TTS_URL


def _norm_tok(tok: str) -> str:
    return _PUNCT_RE.sub("", tok).lower()


def get_tts(text, out_path: Path, voice=None, exaggeration=0.5, repetition_penalty=1.5, speed=1.0,
            exaggerations=None, pause_after_ms=None, strict_short_sentences=False) -> dict:
    payload = {"text": text, "exaggeration": exaggeration, "repetition_penalty": repetition_penalty}
    if voice:
        payload["voice"] = voice
    if speed and speed != 1.0:
        payload["speed"] = speed
    if exaggerations:
        payload["exaggerations"] = exaggerations
    if pause_after_ms:
        payload["pause_after_ms"] = pause_after_ms
    if strict_short_sentences:
        payload["strict_short_sentences"] = True
    last = None
    for attempt in range(3):  # Modal cold starts can time out once
        try:
            resp = requests.post(_tts_url(), json=payload, timeout=300)
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                raise ValueError(f"Chatterbox TTS error: {data['error']}")
            break
        except Exception as ex:  # noqa
            last = ex
            print(f"[tts] attempt {attempt + 1} failed: {ex}", flush=True)
            time.sleep(4 * (attempt + 1))
    else:
        raise RuntimeError(f"TTS failed after retries: {last}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base64.b64decode(data["audio_base64"]))
    words = data.get("words", [])
    return {"audio_path": out_path, "words": words, "duration": words[-1]["end"] if words else 10.0}


def _detect_repetition(script_text: str, words: list, min_ngram: int = 4) -> bool:
    expected = [_norm_tok(t) for t in script_text.split() if _norm_tok(t)]
    actual = [_norm_tok(w["word"]) for w in words]

    def ngrams(seq, n):
        return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]

    exp_c, act_c = {}, {}
    for g in ngrams(expected, min_ngram):
        exp_c[g] = exp_c.get(g, 0) + 1
    for g in ngrams(actual, min_ngram):
        act_c[g] = act_c.get(g, 0) + 1
    return any(c > exp_c.get(g, 0) for g, c in act_c.items())


def get_tts_safe(text, out_path: Path, max_retries: int = 2, **kw) -> dict:
    result = None
    for attempt in range(max_retries + 1):
        result = get_tts(text, out_path, **kw)
        if not _detect_repetition(text, result["words"]):
            return result
        print(f"[tts] repetition artifact on attempt {attempt + 1}, retrying...", flush=True)
    print("[tts] repetition still present after retries - using last attempt", flush=True)
    return result


def assign_timing(segments: list, words: list, debug: bool = False) -> list:
    """difflib alignment of the flat word list onto segment (beat) boundaries. Unchanged from render_pipeline.py."""
    expected_tokens = []
    for seg in segments:
        for tok in seg["text"].split():
            n = _norm_tok(tok)
            if n:
                expected_tokens.append(n)
    actual_tokens = [_norm_tok(w["word"]) for w in words]
    sm = difflib.SequenceMatcher(None, expected_tokens, actual_tokens, autojunk=False)
    e2a = [None] * len(expected_tokens)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                e2a[i1 + k] = j1 + k
        elif tag == "replace":
            span_e, span_a = i2 - i1, j2 - j1
            if span_a == 0:
                continue
            for k in range(span_e):
                e2a[i1 + k] = j1 + min(k * span_a // span_e, span_a - 1)
    seg_ranges, cursor = [], 0
    for seg in segments:
        n = len([t for t in seg["text"].split() if _norm_tok(t)])
        seg_ranges.append((cursor, cursor + n - 1) if n else (cursor, cursor - 1))
        cursor += n
    result, last_end = [], 0.0
    for i, seg in enumerate(segments):
        lo, hi = seg_ranges[i]
        idxs = [e2a[k] for k in range(lo, hi + 1) if hi >= lo and e2a[k] is not None]
        if idxs:
            start, end = words[min(idxs)]["start"], words[max(idxs)]["end"]
            start = max(start, last_end)
            if end < start:
                end = start + 0.4
        else:
            start, end = last_end, last_end + 0.4
            if debug:
                print(f"[timing] beat{i} '{seg['text'][:40]}' -> no match, fallback {start:.2f}-{end:.2f}")
        result.append({**seg, "start": start, "end": end})
        last_end = end
    return result


def _whisper_times(audio_path: Path) -> Optional[list]:
    """Word times measured from the finished audio itself (faster-whisper on CPU). None when unavailable."""
    try:
        from faster_whisper import WhisperModel
    except Exception as ex:  # noqa
        print(f"[timing] faster-whisper unavailable ({ex}); using the TTS timestamps", flush=True)
        return None
    try:
        model = WhisperModel("base.en", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(audio_path), language="en", word_timestamps=True, beam_size=1,
                                       vad_filter=False, condition_on_previous_text=False)
        heard = [{"word": w.word.strip(), "start": float(w.start), "end": float(w.end)}
                 for seg in segments for w in (seg.words or [])]
        return heard or None
    except Exception as ex:  # noqa
        print(f"[timing] audio measurement failed ({ex}); using the TTS timestamps", flush=True)
        return None


def retime_words(tts_words: list, heard: list):
    """Compare the TTS word times with the times measured in the real audio. Returns (words_to_use, note).
    Captions keep the TTS word text; only start/end change, and only when the two clearly disagree
    (median gap over 0.10 s or any gap over 0.35 s). Words that cannot be matched are interpolated."""
    a = [_norm_tok(w["word"]) for w in tts_words]
    b = [_norm_tok(w["word"]) for w in heard]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    st = [None] * len(a)
    en = [None] * len(a)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                st[i1 + k] = heard[j1 + k]["start"]
                en[i1 + k] = heard[j1 + k]["end"]
    idx = [i for i in range(len(a)) if st[i] is not None]
    if len(idx) < 0.7 * len(a):
        return tts_words, f"timing check skipped: only {len(idx)} of {len(a)} words matched the audio"
    signed = sorted(st[i] - float(tts_words[i]["start"]) for i in idx)
    gaps = sorted(abs(g) for g in signed)
    median, worst, mid = gaps[len(gaps) // 2], gaps[-1], signed[len(signed) // 2]
    note = f"timing check: voice timestamps vs real audio, median {mid:+.2f}s, worst {worst:.2f}s over {len(idx)} words"
    if median <= 0.10 and worst <= 0.35:
        return tts_words, note + " (in sync, kept)"
    for i in range(len(a)):
        if st[i] is not None:
            continue
        prev = max((j for j in idx if j < i), default=None)
        nxt = min((j for j in idx if j > i), default=None)
        if prev is not None and nxt is not None:
            f = (i - prev) / (nxt - prev)
            st[i] = st[prev] + (st[nxt] - st[prev]) * f
            en[i] = en[prev] + (en[nxt] - en[prev]) * f
        elif prev is not None:
            st[i] = float(tts_words[i]["start"]) + (st[prev] - float(tts_words[prev]["start"]))
            en[i] = float(tts_words[i]["end"]) + (st[prev] - float(tts_words[prev]["start"]))
        else:
            st[i] = float(tts_words[i]["start"]) + (st[nxt] - float(tts_words[nxt]["start"]))
            en[i] = float(tts_words[i]["end"]) + (st[nxt] - float(tts_words[nxt]["start"]))
    fixed, last_start = [], 0.0
    for i, w in enumerate(tts_words):
        s = max(st[i], last_start)
        e = max(en[i], s + 0.03)
        fixed.append({**w, "start": s, "end": e})
        last_start = s
    return fixed, note + " -> corrected from the audio"


def refine_word_times(words: list, audio, sr: int, window: float = 0.14, min_rise_db: float = 5.0):
    """Snap every word start to the real onset in the finished voice track: within +-`window` seconds of the measured time, the steepest
    rise of the 16 ms level (at least `min_rise_db` over 24 ms) is where the word really begins. Words with no clear rise keep their time.
    Word ends close up to the next start when the gap is short. Returns (words, note)."""
    import numpy as np
    n = len(audio)
    if not words or n < sr:
        return words, "word times kept (no audio to refine against)"
    hop, win = max(1, int(sr * 0.004)), int(sr * 0.016)
    cs = np.concatenate([[0.0], np.cumsum(np.asarray(audio, dtype=np.float64) ** 2)])
    pos = np.arange(0, n - win, hop)
    db = 20 * np.log10(np.sqrt((cs[pos + win] - cs[pos]) / win) + 1e-6)
    ht = hop / sr
    rk = max(2, int(0.024 / ht))
    out, shifts, last = [], [], 0.0
    for w in words:
        t = float(w["start"])
        a, b = max(int((t - window) / ht), rk), min(int((t + window) / ht), len(db) - 1)
        s = t
        if b > a + 2:
            seg = db[a - rk:b + 1]
            rise = seg[rk:] - seg[:-rk]
            j = int(np.argmax(rise))
            if rise[j] >= min_rise_db:
                s = (a + j - rk) * ht + 0.004
        s = max(s, last + 0.02)
        shifts.append(s - t)
        out.append({**w, "start": s})
        last = s
    for i, w in enumerate(out):
        nxt = out[i + 1]["start"] if i + 1 < len(out) else None
        e = float(w["end"])
        if nxt is not None and nxt - e < 0.25:
            e = nxt
        w["end"] = max(e, w["start"] + 0.05)
    moved = [x for x in shifts if abs(x) > 0.01]
    note = (f"word times snapped to the audio: {len(moved)} of {len(words)} moved, median {float(np.median(moved)) * 1000:+.0f} ms, "
            f"largest {max(abs(x) for x in moved) * 1000:.0f} ms") if moved else "word times already on the audio onsets"
    return out, note


SR = 24000
KOKORO_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
KOKORO_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
_KOKORO = None


def _main_tts(text: str, out_path: Path, vo) -> dict:
    """Chatterbox on Modal for `text`, with the real-audio timing check. Returns {audio_path, words(tts keys), note}."""
    tts = get_tts_safe(
        text, out_path, voice=vo.voice, exaggeration=vo.exaggeration,
        repetition_penalty=vo.repetition_penalty, speed=vo.speed, exaggerations=vo.exaggerations,
        pause_after_ms=vo.pause_after_ms, strict_short_sentences=vo.strict_short_sentences)
    if not tts["words"]:
        raise ValueError("Chatterbox returned no word timestamps")
    words, note = tts["words"], None
    try:
        heard = _whisper_times(tts["audio_path"])
        if heard:
            words, note = retime_words(words, heard)
            print(f"[timing] {note}", flush=True)
    except Exception as ex:  # noqa
        print(f"[timing] re-timing skipped: {ex}", flush=True)
    return {"audio_path": tts["audio_path"], "words": words, "note": note}


def narrate(script: str, beats: list[dict], vo, out_dir: Path) -> dict:
    """ONE TTS call for the whole script (natural prosody, cheapest), then time every beat against it.
    With voiceover.segments set, two voices are used (see narrate_two_voices)."""
    if getattr(vo, "segments", None):
        return narrate_two_voices(script, beats, vo, out_dir)
    if str(getattr(vo, "narrator_engine", "chatterbox")).lower() == "kokoro":
        vo.segments = [{"speaker": "main", "text": script}]          # one voice, but through the same Kokoro + studio path
        return narrate_two_voices(script, beats, vo, out_dir)
    r = _main_tts(script, out_dir / "voice.wav", vo)
    timed = assign_timing(beats, r["words"], debug=os.environ.get("DEBUG_TIMING") == "1")
    words = [{"w": w["word"], "start": float(w["start"]), "end": float(w["end"])} for w in r["words"]]
    return {"audio_path": r["audio_path"], "words": words, "beats": timed, "timing_note": r["note"]}


# ---------------------------------------------------------------- second voice: Kokoro (free, open source) -----
# Phonon 31M (Gradium, Apache-2.0, 64 MB, CPU only): scores above Kokoro in listener ratings and ran about twice as fast on the runner.
# Selected with env VOICE_ENGINE=phonon (or voiceover.voice_engine). It has no speed setting, so the pace is applied afterwards with a
# pitch-preserving time stretch. Voice names may be Kokoro names (mapped to a Phonon voice) or Phonon names (Miles, Easton, Edwin...).
PHONON_FOR_KOKORO = {"am_puck": "Easton", "am_michael": "Micah", "am_adam": "Russell", "am_eric": "Trevor", "bm_daniel": "Miles",
                     "bm_george": "Hugh", "bm_lewis": "Spencer", "bm_fable": "Edwin"}
PHONON_A, PHONON_N = "Easton", "Miles"
_PHONON = None


class _PhononEngine:
    """Same call as kokoro_onnx.Kokoro.create -> (float32 samples, sample rate), so the narrator code does not care which engine it has."""
    SR = 24000

    def __init__(self):
        import ptts
        self.tts = ptts.TTS(lang="en")
        self.bad = set()

    def _voice(self, voice: str) -> str:
        v = str(voice or "")
        if v in PHONON_FOR_KOKORO:
            return PHONON_FOR_KOKORO[v]
        if "_" in v and len(v) <= 12 and v[:2] in ("am", "af", "bm", "bf"):       # another Kokoro voice: keep the accent/gender family
            return "Miles" if v.startswith(("am", "bm")) else ("Harper" if v.startswith("af") else "Imogen")
        return v[:1].upper() + v[1:] if v else PHONON_N

    @staticmethod
    def _stretch(x, speed: float, sr: int = 24000):
        import subprocess
        import numpy as np
        sp = max(0.5, min(2.0, float(speed)))
        raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                              "-af", f"atempo={sp:.4f}", "-f", "f32le", "-ar", str(sr), "-ac", "1", "pipe:1"],
                             input=np.asarray(x, dtype=np.float32).tobytes(), capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()

    def create(self, text, voice=None, speed=1.0, lang=None):
        import numpy as np
        name = self._voice(voice)
        try:
            x = self.tts.synth(text, voice=name)
        except Exception as ex:  # noqa
            if name in self.bad or name == PHONON_N:
                raise
            self.bad.add(name)
            print(f"[phonon] voice {name!r} failed ({str(ex)[:100]}); using {PHONON_N}", flush=True)
            x = self.tts.synth(text, voice=PHONON_N)
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if abs(float(speed) - 1.0) > 0.01:
            x = self._stretch(x, speed, self.SR)
        return x, self.SR


def _kokoro_engine():
    """The voice engine behind the narrator and voice A: Kokoro-82M through kokoro-onnx (CPU, no GPU, no API key; model files come from
    the project's GitHub release), or Phonon when VOICE_ENGINE=phonon (falls back to Kokoro if it cannot load)."""
    global _KOKORO, _PHONON
    if str(os.environ.get("VOICE_ENGINE", "kokoro")).lower() == "phonon":
        if _PHONON is None:
            try:
                _PHONON = _PhononEngine()
                print("[voice] engine: Phonon 31M", flush=True)
            except Exception as ex:  # noqa
                print(f"[voice] Phonon unavailable ({str(ex)[:120]}); using Kokoro", flush=True)
                _PHONON = False
        if _PHONON:
            return _PHONON
    if _KOKORO is not None:
        return _KOKORO
    from kokoro_onnx import Kokoro
    d = Path(os.environ.get("KOKORO_DIR") or (Path.home() / ".cache" / "kokoro"))
    d.mkdir(parents=True, exist_ok=True)
    for fn in KOKORO_FILES:
        f = d / fn
        if f.exists() and f.stat().st_size > 1_000_000:
            continue
        last = None
        for attempt in range(3):
            try:
                print(f"[kokoro] downloading {fn}", flush=True)
                with requests.get(KOKORO_BASE + fn, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(f, "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
                break
            except Exception as ex:  # noqa
                last = ex
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError(f"could not download {fn}: {last}")
    _KOKORO = Kokoro(str(d / KOKORO_FILES[0]), str(d / KOKORO_FILES[1]))
    return _KOKORO


def _write_wav(path: Path, x, sr: int = SR) -> None:
    import wave
    import numpy as np
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _read_audio(path: Path):
    """Any audio file -> mono float32 at 24 kHz (via ffmpeg)."""
    import subprocess
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def _trim(x, thr_db: float = -46.0, keep_ms: int = 50):
    """Cut silence at both ends (Kokoro leaves a little), keeping a few ms so nothing is clipped.
    Returns (trimmed, seconds_removed_at_the_start)."""
    import numpy as np
    if len(x) == 0:
        return x, 0.0
    thr = 10 ** (thr_db / 20)
    idx = np.nonzero(np.abs(x) > thr)[0]
    if len(idx) == 0:
        return x, 0.0
    k = int(SR * keep_ms / 1000)
    a = max(0, int(idx[0]) - k)
    return x[a: min(len(x), int(idx[-1]) + k)], a / SR


def _rms(x) -> float:
    import numpy as np
    if len(x) == 0:
        return 0.0
    a = np.abs(x)
    live = x[a > 10 ** (-40 / 20)]
    return float(np.sqrt(np.mean(live ** 2))) if len(live) else 0.0


def _proportional_words(text: str, duration: float) -> list:
    toks = text.split()
    wts = [len(t) + 2 + (3 if t[-1:] in ".,!?;:" else 0) for t in toks]
    tot, t0, out = float(sum(wts)) or 1.0, 0.0, []
    for t, wt in zip(toks, wts):
        d = duration * wt / tot
        out.append({"word": t, "start": t0, "end": t0 + d})
        t0 += d
    return out


def _kokoro_lang(voice: str) -> str:
    return "en-gb" if str(voice).startswith("b") else "en-us"


# pauses after a sentence, by its closing mark (seconds). Cinematic pace: a full stop really ends the thought, a question hangs.
NARRATOR_PAUSE = {".": 0.40, "?": 0.46, "!": 0.34, "\u2026": 0.55, ";": 0.28, ":": 0.28}
NARRATOR_PAUSE_DEFAULT = 0.32
# a sentence that turns the story ("But ...", "Then ...", "Today ...") gets a longer breath before it; so does the very last one
_TURN = re.compile(r"^(but|then|until|yet|and yet|today|now|instead|so|because|here|and then|suddenly|that is|that was)\b", re.I)
TURN_EXTRA, LAST_EXTRA = 0.16, 0.24
_SENT_SPLIT = re.compile(r"(?<=[.!?\u2026])[\"\u201d')\]]*\s+")


def _sentences(text: str) -> list:
    out = [q.strip() for q in _SENT_SPLIT.split(text.strip()) if q.strip()]
    return out or [text.strip()]


def _prep_tts_text(sent: str) -> str:
    """Punctuation Kokoro reads naturally: dashes become a comma breath (it would skip or mumble them), curly quotes go straight,
    stage marks and doubled marks are removed. The words themselves are never changed (word times depend on them)."""
    t = re.sub(r"\s*[\u2014\u2013]\s*|\s+-\s+", ", ", sent).replace("...", "\u2026")
    t = t.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'").replace("\u2018", "'")
    t = re.sub(r"[*_#]+", "", t)
    t = re.sub(r"([!?.])\1{1,}", r"\1", t)
    t = re.sub(r"\s+([,.!?\u2026])", r"\1", t)
    t = re.sub(r"\s*,\s*,", ",", t)
    return re.sub(r"\s+", " ", t).strip()


def _sentence_speed(sent: str, base: float, idx: int, n: int, dialogue: bool) -> float:
    """Delivery of one sentence. A flat speed sounds like reading; real speech changes pace with what the sentence does:
    a one or two word verdict ("Wrong.") lands slowly, an exclamation is pushed a little, a trailing "..." drags, a question keeps
    its pace so the voice can rise, a sentence that turns the story takes a breath, and the final line of the story is weighty."""
    sp = base
    body = sent.strip().rstrip("\"\u201d')]")
    end = body[-1:]
    nwords = len(body.split())
    if nwords <= 2:
        sp *= 0.90                                   # short verdict: slow, heavy
    elif nwords <= 4 and end == ".":
        sp *= 0.94
    if end == "!":
        sp *= 1.05 if dialogue else 1.02
    elif end == "\u2026" or body.endswith("..."):
        sp *= 0.92
    elif end == "?":
        sp *= 0.99
    if not dialogue:
        if _TURN.match(body):
            sp *= 0.97
        if n >= 4 and idx == n - 1:
            sp *= 0.94
    return max(0.78, min(1.25, sp))


def kokoro_narrator_run(text: str, out_path: Path, voice: str, speed: float, pause_scale: float = 1.0, dialogue: bool = False, tone: dict | None = None) -> dict:
    """The main narrator in Kokoro: one sentence at a time (each keeps its own natural intonation), joined with pauses that follow the
    punctuation, never a fixed gap. Word times are exact per sentence (its real start in the joined audio), then checked against the audio
    itself like every other voice. Returns {"audio": float32 24 kHz, "words": [{word,start,end}]}."""
    import numpy as np
    eng = _kokoro_engine()
    lang = _kokoro_lang(voice)
    parts, words, t = [], [], 0.0
    sents = _sentences(text)
    tn = tone or NO_TONE
    speed = float(speed) * float(tn.get("speed", 1.0))
    pause_scale = float(pause_scale) * float(tn.get("pause", 1.0))
    for i, sent in enumerate(sents):
        samples, sr = eng.create(_prep_tts_text(sent), voice=voice, speed=_sentence_speed(sent, speed, i, len(sents), dialogue), lang=lang)
        x = np.asarray(samples, dtype=np.float32)
        if sr != SR:
            idx = np.linspace(0, len(x) - 1, int(len(x) * SR / sr))
            x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
        x, _ = _trim(x, keep_ms=30)
        if len(x) == 0:
            continue
        for q in _proportional_words(sent, len(x) / SR):
            words.append({"word": q["word"], "start": t + q["start"], "end": t + q["end"]})
        parts.append(x)
        t += len(x) / SR
        if i < len(sents) - 1:
            gap = NARRATOR_PAUSE.get(sent.rstrip("\"\u201d')]")[-1:], NARRATOR_PAUSE_DEFAULT)
            if _TURN.match(sents[i + 1].strip()):
                gap += TURN_EXTRA
            if i + 1 == len(sents) - 1 and len(sents) >= 4:
                gap += LAST_EXTRA
            gap *= max(0.0, pause_scale)
            parts.append(np.zeros(int(SR * gap), dtype=np.float32))
            t += gap
    if not parts:
        raise ValueError("Kokoro produced no audio for the narration")
    x = np.concatenate(parts)
    pk = float(np.max(np.abs(x))) if len(x) else 0.0
    if pk > 0.97:                          # Kokoro can overshoot full scale on a loud syllable: scale the line down instead of clipping it
        x = (x * (0.97 / pk)).astype(np.float32)
    _write_wav(out_path, x)
    try:
        heard = _whisper_times(out_path)
        if heard:
            words, note = retime_words(words, heard)
            print(f"[kokoro-narrator] {note}", flush=True)
    except Exception as ex:  # noqa
        print(f"[kokoro-narrator] measuring skipped: {ex}", flush=True)
    return {"audio": x, "words": words}


def kokoro_line(text: str, out_path: Path, voice: str, speed: float = 1.0) -> dict:
    """One Kokoro line -> trimmed 24 kHz wav + word times (measured from the audio itself, proportional as the fallback)."""
    eng = _kokoro_engine()
    samples, sr = eng.create(text, voice=voice, speed=speed, lang=_kokoro_lang(voice))
    import numpy as np
    x = np.asarray(samples, dtype=np.float32)
    if sr != SR:  # Kokoro is 24 kHz; resample defensively
        idx = np.linspace(0, len(x) - 1, int(len(x) * SR / sr))
        x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    x, _ = _trim(x)
    _write_wav(out_path, x)
    words = _proportional_words(text, len(x) / SR)
    try:
        heard = _whisper_times(out_path)
        if heard:
            words, note = retime_words(words, heard)
            print(f"[kokoro] {note}", flush=True)
    except Exception as ex:  # noqa
        print(f"[kokoro] measuring skipped: {ex}", flush=True)
    return {"audio": x, "words": words}


# HOW A LINE IS SAID. Real people do not read every line the same way: a proud claim is steady, a defensive comeback jumps in fast, a shocked
# reaction waits a beat and slows down, a dry remark lands slowly after a pause. Each tone changes the pace, the pauses inside the line, the
# silence before it (negative = it cuts in quickly) and its level. The tone comes from the job (Job Tweaks derives it from who speaks and
# where the line sits in the argument); a line without a tone is read as before.
TONES = {
    "proud":     dict(speed=1.02, pause=0.90, pre=0.00,  gain_db=0.5),
    "excited":   dict(speed=1.08, pause=0.70, pre=-0.04, gain_db=1.0),
    "defensive": dict(speed=1.08, pause=0.60, pre=-0.08, gain_db=0.8),
    "annoyed":   dict(speed=1.05, pause=0.70, pre=-0.04, gain_db=0.5),
    "doubtful":  dict(speed=0.94, pause=1.15, pre=0.10,  gain_db=-0.5),
    "shocked":   dict(speed=0.90, pause=1.30, pre=0.30,  gain_db=-0.3),
    "amused":    dict(speed=1.00, pause=1.00, pre=0.04,  gain_db=0.0),
    "calm":      dict(speed=0.98, pause=1.00, pre=0.04,  gain_db=0.0),
    "serious":   dict(speed=0.94, pause=1.10, pre=0.06,  gain_db=0.0),
    "dry":       dict(speed=0.93, pause=1.15, pre=0.16,  gain_db=-0.5),
    "gentle":    dict(speed=0.95, pause=1.10, pre=0.08,  gain_db=-1.0),
}
NO_TONE = dict(speed=1.0, pause=1.0, pre=0.0, gain_db=0.0)


def tone_of(seg) -> dict:
    return TONES.get(str((seg or {}).get("tone", "") or "").strip().lower(), NO_TONE)


def _clean_segments(segments: list) -> list:
    """Normalise to [{speaker, text}] and merge neighbours with the same speaker (one TTS call per run)."""
    out = []
    for s in segments:
        t = " ".join(str(s.get("text", "")).split())
        if not t:
            continue
        _sp = str(s.get("speaker", "main")).strip().upper()
        sp = "A" if _sp in ("A", "KOKORO", "CHARACTER_A") else ("B" if _sp in ("B", "CHARACTER_B") else "main")
        tone = str(s.get("tone", "") or "").strip().lower()
        if out and out[-1]["speaker"] == sp and (not tone or not out[-1].get("tone") or tone == out[-1].get("tone")):
            out[-1]["text"] += " " + t
            out[-1]["tone"] = out[-1].get("tone") or tone
        else:
            out.append({"speaker": sp, "text": t, "tone": tone})
    return out


def _studio_join(parts, kinds, out_dir: Path, vo):
    """Polish every voice run on its own (see editor/studio.py), lift the main voice, join at 48 kHz.
    Word times need no change: every polished run keeps exactly 2x its 24 kHz sample count."""
    import numpy as np
    from . import studio
    main_db = float(getattr(vo, "main_gain_db", None) if getattr(vo, "main_gain_db", None) is not None else studio.MAIN_GAIN_DB)
    base, final, rep = [], [], []
    for x, k in zip(parts, kinds):
        if k == "gap":
            z = np.zeros(len(x) * 2, dtype=np.float32)
            base.append(z)
            final.append(z)
            continue
        y = studio.polish(x, k)
        base.append(y)
        final.append(studio.boost(y, main_db) if k in ("main", "N") else y)
    ref, fin = np.concatenate(base), np.concatenate(final)
    rr, rf = studio._rms(ref), studio._rms(fin)
    studio.STATE.update(used=True, main_gain_db=main_db, ref_boost_db=float(20 * np.log10(rf / rr)) if rr > 0 and rf > 0 else 0.0)
    for k in ("A", "N", "main"):
        raw = [x for x, kk in zip(parts, kinds) if kk == k]
        pol = [y for y, kk in zip(final, kinds) if kk == k]
        if raw:
            rep.append(studio.spectrum_note(np.concatenate(raw), 24000, f"{k} before"))
            rep.append(studio.spectrum_note(np.concatenate(pol), 48000, f"{k} after"))
    studio.STATE["report"] = rep
    print(f"[studio] main voice +{main_db:.1f} dB, whole track +{studio.STATE['ref_boost_db']:.2f} dB (music follows the old level)", flush=True)
    for line in rep:
        print("[studio] " + line, flush=True)
    if os.environ.get("STEMS") == "1":                           # test renders: keep the raw and the polished voices for analysis
        for name, arr, sr in (("voice_raw.wav", np.concatenate(parts), 24000), ("voice_polished.wav", fin, 48000)):
            _write_wav(out_dir / name, arr, sr)
    return fin


def _turn_gap(prev: str, cur: str, default: float) -> float:
    """Silence between two runs, like a scene in a film: the argument is a quick back-and-forth, the step from the argument into the story
    and from the story back to the characters get a real beat of silence."""
    pair = (prev, cur)
    if pair in (("A", "B"), ("B", "A")):
        return float(os.environ.get("GAP_TURN", "0.20"))
    if prev == "B" and cur == "main":
        return float(os.environ.get("GAP_INTO_STORY", "0.60"))
    if prev == "main" and cur == "A":
        return float(os.environ.get("GAP_OUT_OF_STORY", "0.50"))
    return default


def narrate_two_voices(script: str, beats: list[dict], vo, out_dir: Path) -> dict:
    """Main voice (Chatterbox/Modal) + a second voice (Kokoro). Each run of lines is voiced on its own, the audio is
    joined with a short gap, and every word time is shifted to its place in the joined track. The scenes' text still
    equals `script`, so scene timing is aligned exactly as with one voice."""
    import numpy as np
    segs = _clean_segments(vo.segments)
    if not segs:
        raise ValueError("voiceover.segments is empty")
    if getattr(vo, "voice_engine", None):
        os.environ["VOICE_ENGINE"] = str(vo.voice_engine).lower()
    _ph = str(os.environ.get("VOICE_ENGINE", "kokoro")).lower() == "phonon"
    kvoice = vo.kokoro_voice or os.environ.get("KOKORO_VOICE") or ("am_puck" if not _ph else PHONON_A)
    kokoro_main = str(getattr(vo, "narrator_engine", "chatterbox")).lower() == "kokoro"
    nvoice = vo.narrator_voice or os.environ.get("NARRATOR_VOICE") or ("bm_daniel" if not _ph else PHONON_N)
    gap = np.zeros(int(SR * max(0, int(vo.gap_ms)) / 1000), dtype=np.float32)
    notes, parts, words, t = [], [], [], 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    main_rms = None
    pending_a = []                         # Kokoro audio is levelled against the main voice once that is known
    kinds = []                             # 'gap' | 'A' | 'N' (Kokoro narrator) | 'main' (Chatterbox), parallel to parts (the studio polish treats the voices differently)
    tone_db = {}                           # part index -> level change of its tone (applied after the voices are levelled to each other)
    for i, sg in enumerate(segs):
        used_kokoro = False
        if sg["speaker"] == "A":
            try:
                try:
                    r = kokoro_narrator_run(sg["text"], out_dir / f"seg{i}_a.wav", kvoice, float(vo.kokoro_speed), 0.6, dialogue=True, tone=tone_of(sg))
                except Exception as ex2:  # noqa
                    print(f"[kokoro] sentence delivery failed ({ex2}); whole line at once", flush=True)
                    r = kokoro_line(sg["text"], out_dir / f"seg{i}_a.wav", kvoice, vo.kokoro_speed)
                x, w = r["audio"], r["words"]
                used_kokoro = True
            except Exception as ex:  # noqa
                notes.append(f"Kokoro unavailable ({str(ex)[:120]}); line {i} was voiced by the main voice")
                print(f"[kokoro] {ex} -> main voice for this line", flush=True)
        used_narrator = False
        if sg["speaker"] != "A" and kokoro_main:
            try:
                _dlg = sg["speaker"] == "B"      # a line of the argument: quicker and tighter than the story narration
                r = kokoro_narrator_run(sg["text"], out_dir / f"seg{i}_n.wav", nvoice,
                                        float(vo.narrator_speed) * (1.06 if _dlg else 1.0),
                                        float(vo.narrator_pause_scale) * (0.6 if _dlg else 1.0), dialogue=_dlg, tone=tone_of(sg))
                x, w = r["audio"], r["words"]
                used_narrator = True
            except Exception as ex:  # noqa
                notes.append(f"Kokoro narrator unavailable ({str(ex)[:120]}); line {i} was voiced by Chatterbox")
                print(f"[kokoro-narrator] {ex} -> Chatterbox for this line", flush=True)
        if not used_kokoro and not used_narrator:
            r = _main_tts(sg["text"], out_dir / f"seg{i}_main.wav", vo)
            x, lead = _trim(_read_audio(r["audio_path"]))
            # the lead-in silence was cut: move the word times with it
            w = [{**q, "start": max(0.0, float(q["start"]) - lead), "end": max(0.0, float(q["end"]) - lead)}
                 for q in r["words"]]
            if r.get("note"):
                notes.append(r["note"])
        if main_rms is None and not used_kokoro:
            main_rms = _rms(x)
        if parts:
            g_s = max(0.05, _turn_gap(segs[i - 1]["speaker"], sg["speaker"], max(0, int(vo.gap_ms)) / 1000.0) + float(tone_of(sg).get("pre", 0.0)))
            gap_i = np.zeros(int(SR * g_s), dtype=np.float32)
            parts.append(gap_i)
            kinds.append("gap")
            t += len(gap_i) / SR
        for q in w:
            words.append({"word": q["word"], "start": t + float(q["start"]), "end": t + float(q["end"])})
        if used_kokoro:
            pending_a.append(len(parts))
        if (used_kokoro or used_narrator) and abs(float(tone_of(sg).get("gain_db", 0.0))) > 1e-6:
            tone_db[len(parts)] = float(tone_of(sg)["gain_db"])
        parts.append(x)
        kinds.append("A" if used_kokoro else ("N" if used_narrator else "main"))
        t += len(x) / SR
    # level Kokoro lines to the main voice (same perceived loudness), never boost more than x3 or clip
    if main_rms:
        for pi in pending_a:
            r_a = _rms(parts[pi])
            if r_a > 0:
                g = min(3.0, max(0.33, main_rms / r_a))
                parts[pi] = np.clip(parts[pi] * g, -0.98, 0.98).astype(np.float32)
    kg = float(getattr(vo, "kokoro_gain", 1.0) or 1.0)
    if abs(kg - 1.0) > 1e-3:                                   # character A a little louder than the main voice
        for pi in pending_a:
            xa = parts[pi] * kg
            pk = float(np.max(np.abs(xa))) if len(xa) else 0.0
            if pk > 0.95:                                      # soft ceiling instead of hard clipping
                xa = xa * (0.95 / pk)
            parts[pi] = xa.astype(np.float32)
    for pi, db in tone_db.items():                              # a shocked line a touch softer, an excited one a touch bolder (soft ceiling, never clipped)
        xt = parts[pi] * float(10 ** (db / 20.0))
        pk = float(np.max(np.abs(xt))) if len(xt) else 0.0
        if pk > 0.95:
            xt = xt * (0.95 / pk)
        parts[pi] = xt.astype(np.float32)
    out = out_dir / "voice.wav"
    audio, out_sr = None, SR
    if parts and os.environ.get("STUDIO_VOICE", "1") != "0" and getattr(vo, "studio", True) is not False:
        try:
            audio, out_sr = _studio_join(parts, kinds, out_dir, vo), 48000
        except Exception as ex:  # noqa
            print(f"[studio] skipped, plain voices used: {ex}", flush=True)
            audio, out_sr = None, SR
    if audio is None:
        audio = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
    flat = [{"word": q["word"], "start": q["start"], "end": q["end"]} for q in words]
    try:
        if os.environ.get("REFINE_WORD_TIMES", "1") != "0":
            flat, rnote = refine_word_times(flat, audio, out_sr)
            print(f"[captions] {rnote}", flush=True)
            notes.append(rnote)
    except Exception as ex:  # noqa
        print(f"[captions] word-time refine skipped: {ex}", flush=True)
    # COLD OPEN: a beat of silence before the first word, so the hook's impact hit plays ALONE and is heard (it used to sit under the voice)
    lead = float(getattr(vo, "lead_in", 0.0) or 0.0)
    if lead > 0:
        audio = np.concatenate([np.zeros(int(out_sr * lead), dtype=np.float32), np.asarray(audio, dtype=np.float32)])
        flat = [{"word": q["word"], "start": float(q["start"]) + lead, "end": float(q["end"]) + lead} for q in flat]
    _write_wav(out, audio, out_sr)
    timed = assign_timing(beats, flat, debug=os.environ.get("DEBUG_TIMING") == "1")
    outw = [{"w": q["word"], "start": float(q["start"]), "end": float(q["end"])} for q in flat]
    n_nar = sum(1 for k in kinds if k == "N")
    note = (f"two voices: {len(segs)} runs ({sum(1 for s in segs if s['speaker'] == 'A')} Kokoro {kvoice}"
            + (f", {n_nar} Kokoro narrator {nvoice} @ {vo.narrator_speed}" if n_nar else "") + "); " + "; ".join(notes))
    print(f"[voice] {note}", flush=True)
    return {"audio_path": out, "words": outw, "beats": timed, "timing_note": note}
