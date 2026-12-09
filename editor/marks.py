"""Our own pointing marks (arrow / circle), drawn as SVG on top of a scene's picture. They are NOT made by the image model: n8n finds
the box of the main object with a vision model and sends it as scene.mark = {kind, box:[x0,y0,x1,y1] (0..1 of the picture), blink}.
The overlay sits inside the picture box, so it follows the zoom/pan of the picture and always points at what it was measured on."""
from __future__ import annotations
import math

VBW = 1000.0
RED, INK = "#ff2d2d", "#111111"


def _f(x: float) -> str:
    return f"{x:.2f}"


def _circle_points(cx, cy, rx, ry, steps=72):
    a0 = -2.35
    pts = []
    for k in range(steps + 1):
        t = k / steps
        a = a0 + t * 2 * math.pi * 1.07              # a little more than one turn: the end overlaps the start like a quick pen stroke
        wob = 1 + 0.03 * math.sin(3 * a + 1.0) + 0.045 * t
        pts.append((cx + rx * wob * math.cos(a), cy + ry * wob * math.sin(a)))
    return pts


def _path(pts):
    return "M" + " L".join(f"{_f(x)} {_f(y)}" for x, y in pts)


def build(sid: str, mk: dict, aspect: float, st: float, dur: float, tf) -> dict | None:
    """aspect = picture width / height. Returns {"html": str, "js": [gsap lines]} or None. tf formats a time value."""
    box = mk.get("box")
    if not (isinstance(box, (list, tuple)) and len(box) == 4):
        return None
    VBH = VBW / aspect
    x0, y0, x1, y1 = (max(0.0, min(1.0, float(v))) for v in box)
    if x1 - x0 < 0.02 or y1 - y0 < 0.02:
        return None
    bx0, bx1, by0, by1 = x0 * VBW, x1 * VBW, y0 * VBH, y1 * VBH
    cx, cy, bw, bh = (bx0 + bx1) / 2, (by0 + by1) / 2, bx1 - bx0, by1 - by0
    kind = str(mk.get("kind") or "arrow")
    blink = bool(mk.get("blink"))
    t0 = st + 0.22
    end = st + dur - 0.08
    parts, js = [], []

    if kind in ("circle", "both"):
        rx = min(470.0, cx - 14, VBW - cx - 14, max(80.0, bw / 2 * 1.22 + 22))
        ry = min(VBH / 2 - 14, cy - 14, VBH - cy - 14, max(70.0, bh / 2 * 1.22 + 22))
        rx, ry = max(rx, 40.0), max(ry, 36.0)
        d = _path(_circle_points(cx, cy, rx, ry))
        for k, (col, w) in enumerate(((INK, 22), (RED, 13))):
            parts.append(f'<path id="{sid}-c{k}" d="{d}" pathLength="1" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round" '
                         f'stroke-linejoin="round" stroke-dasharray="1" stroke-dashoffset="1"/>')
            js.append(f'tl.fromTo("#{sid}-c{k}",{{attr:{{"stroke-dashoffset":1}}}},{{attr:{{"stroke-dashoffset":0}},duration:0.42,ease:"power2.out"}},{tf(t0)});')

    if kind in ("arrow", "both"):
        space = {"left": bx0, "right": VBW - bx1, "top": by0, "bottom": VBH - by1}
        if kind == "both":                               # next to the circle the arrow comes from a corner direction
            space = {k: v - 40 for k, v in space.items()}
        horiz = {k: v for k, v in space.items() if k in ("left", "right") and v >= 190}
        side = max(horiz, key=horiz.get) if horiz else max(space, key=space.get)   # sideways arrows look natural and rarely cross the subject
        gap = 16 + (26 if kind == "both" else 0)
        length = max(150.0, min(300.0, space[side] - 30))
        lat = 70.0 if side in ("left", "right") else 90.0
        if side == "left":
            tip = (bx0 - gap, cy); tail = (tip[0] - length, cy - lat)
        elif side == "right":
            tip = (bx1 + gap, cy); tail = (tip[0] + length, cy - lat)
        elif side == "top":
            tip = (cx, by0 - gap); tail = (cx - lat, tip[1] - length)
        else:
            tip = (cx, by1 + gap); tail = (cx + lat, tip[1] + length)
        # keep the whole arrow inside the picture
        tail = (max(40.0, min(VBW - 40.0, tail[0])), max(40.0, min(VBH - 40.0, tail[1])))
        tip = (max(30.0, min(VBW - 30.0, tip[0])), max(30.0, min(VBH - 30.0, tip[1])))
        dx, dy = tip[0] - tail[0], tip[1] - tail[1]
        ln = math.hypot(dx, dy) or 1.0
        ux, uy = dx / ln, dy / ln
        nx, ny = -uy, ux
        ctrl = ((tail[0] + tip[0]) / 2 + nx * 0.14 * ln, (tail[1] + tip[1]) / 2 + ny * 0.14 * ln)
        hl = 64.0
        ang = math.radians(27)
        def head(sign):
            c, s = math.cos(ang), math.sin(ang)
            vx, vy = -ux, -uy                            # from the tip back along the shaft
            return (tip[0] + hl * (vx * c - sign * vy * s), tip[1] + hl * (sign * vx * s + vy * c))
        h1, h2 = head(1), head(-1)
        shaft = f"M{_f(tail[0])} {_f(tail[1])} Q{_f(ctrl[0])} {_f(ctrl[1])} {_f(tip[0])} {_f(tip[1])}"
        hd = f"M{_f(h1[0])} {_f(h1[1])} L{_f(tip[0])} {_f(tip[1])} L{_f(h2[0])} {_f(h2[1])}"
        g = ""
        for col, w in ((INK, 30), (RED, 18)):
            g += (f'<path d="{shaft}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>'
                  f'<path d="{hd}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>')
        parts.append(f'<g id="{sid}-ar" style="opacity:0">{g}</g>')
        off = 46.0
        js.append(f'tl.fromTo("#{sid}-ar",{{opacity:0,x:{_f(-ux * off)},y:{_f(-uy * off)}}},{{opacity:1,x:0,y:0,duration:0.34,ease:"back.out(1.8)"}},{tf(t0 + (0.2 if kind == "both" else 0))});')
        if blink:
            tb = t0 + 0.75
            k = int((end - tb) / 0.34)
            if k >= 1:
                js.append(f'tl.to("#{sid}-ar",{{opacity:0.1,duration:0.17,ease:"none",yoyo:true,repeat:{2 * k - 1}}},{tf(tb)});')
        else:                                            # a gentle nudge towards the target so the arrow never feels frozen
            js.append(f'tl.to("#{sid}-ar",{{x:{_f(ux * 14)},y:{_f(uy * 14)},duration:0.45,ease:"sine.inOut",yoyo:true,repeat:{max(1, int((end - t0 - 0.5) / 0.45) | 1)}}},{tf(t0 + 0.4)});')

    if not parts:
        return None
    html = f'<div class="ov" id="{sid}-ov"><svg viewBox="0 0 {int(VBW)} {_f(VBH)}" preserveAspectRatio="none">{"".join(parts)}</svg></div>'
    return {"html": html, "js": js}
