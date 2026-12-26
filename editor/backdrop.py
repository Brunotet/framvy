"""Soft scene backdrops for picture scenes.

The doodle pictures come with a plain white background. A backdrop is a pale, code-drawn setting (a wall and a floor, a sky and
a street, ...) that sits behind the picture; the picture is multiplied over it, so white turns into the backdrop colour and the
drawn lines stay as they are. Each backdrop uses two or three pale colours at most: enough to feel like a place, never flashy.

Rules (one video):
  * the two arguing characters (scenes with speaker A / B, the opening argument and the closing exchange) ALWAYS share ONE
    backdrop, the place where the belief happens (kitchen for food, office for work, ...), so they stay "in one room";
  * every other scene takes the backdrop that fits what that scene says; a scene that says nothing about a place keeps the
    backdrop of the story scene before it, so some scenes shift and some do not;
  * a planner may force a backdrop with `bg` on the scene; unknown names are ignored.
"""
from __future__ import annotations
import re

# name -> (css background for the .bd layer). Hard colour stops draw a wall / floor line; the last layer is a very light edge shade.
_SHADE = "radial-gradient(ellipse at 50% 46%,rgba(0,0,0,0) 58%,rgba(60,40,10,.06) 100%)"


def _wf(wall: str, floor: str, line: str, at: int = 68) -> str:
    """wall above, a thin baseboard line, floor below (hard colour stops)"""
    return f"linear-gradient(180deg,{wall} 0,{wall} {at}%,{line} {at}%,{line} {at + 1.6}%,{floor} {at + 1.6}%,{floor} 100%)"


def _bd(*layers: str) -> str:
    return ",".join((_SHADE,) + layers)


BACKDROPS = {
    "home":    _bd(_wf("#fbefd9", "#edd6ad", "#dcbf8c")),
    "kitchen": _bd("repeating-linear-gradient(90deg,rgba(120,150,120,.10) 0 2px,transparent 2px 64px)",
                   "repeating-linear-gradient(0deg,rgba(120,150,120,.10) 0 2px,transparent 2px 64px)",
                   _wf("#eaf5e8", "#e6dcc6", "#cfc3a5", 72)),
    "office":  _bd(_wf("#eef0f6", "#ddd2c2", "#c9bba6")),
    "lab":     _bd("repeating-linear-gradient(90deg,rgba(100,140,180,.09) 0 2px,transparent 2px 72px)",
                   _wf("#e6f0f8", "#d3dee8", "#bccbd8", 70)),
    "street":  _bd(_wf("#e2f0fa", "#dfe1e6", "#c6c9d0", 66)),
    "nature":  _bd("radial-gradient(ellipse 70% 22% at 30% 66%,#cfe8bf 0,#cfe8bf 99%,transparent 100%)",
                   _wf("#e4f3fb", "#d6ebc6", "#c3dfae", 70)),
    "history": "radial-gradient(ellipse at 50% 50%,#f8edd3 0,#f1e2bd 70%,#e6d3a5 100%)",
    "school":  _bd(_wf("#f6f1de", "#e4d6b8", "#d1bf99", 70)),
    "night":   _bd(_wf("#e9e8f6", "#d7d5ea", "#c4c1df", 70)),
    "neutral": "radial-gradient(ellipse at 50% 45%,#fff7ee 0,#fbeedd 65%,#f4e2cb 100%)",
}

# keyword -> backdrop. The scene's own words and its picture description are both searched.
_KW = [
    ("kitchen", r"\b(kitchen|cook\w*|bak(e|ed|ing)|oven|recipe|soda|cola|drink\w*|juice|milk|coffee|tea|bread|cookie|cake|candy|sugar|salt|food|eat\w*|meal|dinner|lunch|breakfast|cereal|snack|restaurant|chef|fridge|diet|calorie\w*|vitamin|fruit|vegetable|meat|egg\w*|bottle|can of)\b"),
    ("lab", r"\b(lab|laborator\w*|scientist\w*|experiment\w*|research\w*|study|studies|doctor\w*|hospital|clinic|medic\w*|patient\w*|diabet\w*|brain|neuro\w*|psycholog\w*|therap\w*|pill\w*|drug\w*|test(ed|s)?|chemi\w*|bacteria|virus|sleep|dream\w*)\b"),
    ("office", r"\b(office|work(er|ers|place|ing)?|job|boss|company|business|market\w*|sales?|sell\w*|sold|advert\w*|brand|ads?|desk|meeting|manager|money|price|cost|bank|invest\w*|profit|customer\w*|factory|machine)\b"),
    ("school", r"\b(school|teacher\w*|student\w*|class\w*|learn\w*|lesson|homework|university|college|textbook|exam)\b"),
    ("street", r"\b(street|city|town|road|car|cars|bus|train|taxi|traffic|shop|store|mall|market square|crowd|people on|brooklyn|new york|london|paris|tokyo|subway|airport|plane|ship|harbou?r|bridge)\b"),
    ("nature", r"\b(forest|tree\w*|garden|farm\w*|field|park|river|lake|sea|ocean|beach|mountain\w*|hill\w*|grass|animal\w*|bird\w*|dog|cat|horse|cow|wild|nature|sun|rain|weather|summer|winter)\b"),
    ("history", r"\b(history|histor\w+|ancient|century|centuries|king|queen|emperor|empire|war|soldier\w*|castle|medieval|roman|greek|egypt\w*|victorian|old days|long ago|invented|invention|inventor|patent\w*|\b1[0-9]{3}\b|\b1[0-9]{2}0s\b)\b"),
    ("home", r"\b(home|house|room|bed|bedroom|sofa|couch|living room|family|mother|mom|dad|father|parents?|kids?|child\w*|baby|friend\w*|wife|husband|neighbou?r)\b"),
    ("night", r"\b(night|dark|midnight|moon|ghost|scary|fear|haunted|nightmare)\b"),
]
_KW = [(k, re.compile(p, re.I)) for k, p in _KW]


def _score(text: str) -> dict:
    out = {}
    for k, rx in _KW:
        n = len(rx.findall(text or ""))
        if n:
            out[k] = n
    return out


def _best(text: str, avoid=()):
    sc = _score(text)
    for a in avoid:
        sc.pop(a, None)
    if not sc:
        return None
    return max(sc.items(), key=lambda kv: (kv[1], -[k for k, _ in _KW].index(kv[0])))[0]


def assign(metas: list[dict], seed: str = "") -> list[str]:
    """metas: [{text, prompt, speaker ('A'|'B'|None), bg (planner's choice or None)}] in scene order -> one backdrop name per scene."""
    # the arguing characters' room: only what THEY say counts (their lines name the thing the belief is about); a real place
    # needs two hits, otherwise they argue at home. Never a history / night set.
    dlg_text = " ".join(str(m.get("text") or "") for m in metas if m.get("speaker") in ("A", "B"))
    sc = _score(dlg_text)
    for k in ("history", "night", "street", "nature"):
        sc.pop(k, None)
    top = max(sc.items(), key=lambda kv: kv[1]) if sc else None
    dialog = top[0] if top and top[1] >= 2 else "home"
    if not any(m.get("speaker") in ("A", "B") for m in metas):
        dialog = None
    # a planner's explicit choice for any dialogue scene is the dialogue room for all of them
    for m in metas:
        if m.get("speaker") in ("A", "B") and m.get("bg") in BACKDROPS:
            dialog = m["bg"]
            break
    out, prev = [], dialog or "neutral"
    for i, m in enumerate(metas):
        if m.get("speaker") in ("A", "B"):
            out.append(dialog or "home")
            continue
        if m.get("bg") in BACKDROPS:
            kind = m["bg"]
        else:
            kind = _best(f"{m.get('prompt') or ''} {m.get('text') or ''}") or prev
        out.append(kind)
        prev = kind
    return out


def css() -> str:
    rules = "".join(f".bd-{k}{{background:{v}}}" for k, v in BACKDROPS.items())
    return (".bd{position:absolute;inset:0;z-index:0}" + rules +
            ".fz.hasbd{isolation:isolate}.fz.hasbd .vimg{mix-blend-mode:multiply;position:relative;z-index:1}")
