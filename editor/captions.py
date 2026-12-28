"""Word timestamps -> short caption chunks (Shorts style: 1-3 words at a time)."""
from __future__ import annotations
import re


def words_from_scenes(scenes: list[dict]) -> list[dict]:
    """Fallback when the voiceover has no word timings: spread each scene's text evenly."""
    out = []
    for s in scenes:
        toks = (s.get("text") or "").split()
        if not toks:
            continue
        dur = max(0.2, s["end"] - s["start"])
        step = dur / len(toks)
        for i, t in enumerate(toks):
            out.append({"w": t, "start": s["start"] + i * step, "end": s["start"] + (i + 1) * step})
    return out


def _clean(w: str) -> str:
    """Caption text without punctuation: keep letters, digits, $ % and apostrophes inside a word."""
    t = re.sub(r"[^\w$%'\u2019]", "", w or "")
    return t.strip("'\u2019")


def build_chunks(words: list[dict], max_words: int = 3, max_chars: int = 22, gap: float = 0.45, min_hold: float = 0.16) -> list[dict]:
    chunks, cur = [], []
    stop = False                         # the last raw word ended a sentence or a clause: never merge across it

    def flush():
        nonlocal cur
        if cur:
            chunks.append({"start": cur[0]["start"], "end": cur[-1]["end"], "words": cur, "stop": stop})
            cur = []

    for w in words:
        shown = _clean(w["w"])
        if not shown:
            continue
        if cur:
            too_long = len(" ".join(x["w"] for x in cur + [{"w": shown}])) > max_chars
            if len(cur) >= max_words or too_long or (w["start"] - cur[-1]["end"]) > gap:
                flush()
        cur.append({"w": shown, "start": float(w["start"]), "end": float(w["end"])})
        stop = bool(re.search(r"[.!?,;:]$", w["w"]))
        if stop:
            flush()
    flush()
    # a word the voice says in a blink (he / was / of) would flash for a few frames and pile up with its neighbours: show it together with the next word
    i = 0
    while i < len(chunks) - 1:
        a, b = chunks[i], chunks[i + 1]
        merged = a["words"] + b["words"]
        if (b["start"] - a["start"]) < min_hold and not a.get("stop") and len(merged) <= max(2, max_words) and len(" ".join(x["w"] for x in merged)) <= max_chars + 6:
            chunks[i] = {"start": a["start"], "end": b["end"], "words": merged, "stop": b.get("stop", False)}
            del chunks[i + 1]
            continue
        i += 1
    # whatever is still faster than min_hold borrows a little time from the word that follows (a caption a hair late is invisible, a flash is not)
    for i in range(1, len(chunks)):
        floor = chunks[i - 1]["start"] + min_hold
        if chunks[i]["start"] < floor:
            chunks[i]["start"] = max(chunks[i]["start"], min(floor, chunks[i]["end"] - 0.08))
            chunks[i]["words"] = [dict(w, start=max(w["start"], chunks[i]["start"])) for w in chunks[i]["words"]]
    # hold each chunk until the next one starts (no flicker), capped at +0.35s
    for i, c in enumerate(chunks):
        nxt = chunks[i + 1]["start"] if i + 1 < len(chunks) else c["end"] + 0.35
        c["end"] = min(nxt, c["end"] + 0.35)
    return chunks
