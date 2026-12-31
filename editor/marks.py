"""Our own pointing marks (arrow / circle), drawn as SVG on top of a scene's picture. They are NOT made by the image model: n8n finds
the box of the main object with a vision model and sends it as scene.mark = {kind, box:[x0,y0,x1,y1] (0..1 of the picture), blink}.
The overlay sits inside the picture box, so it follows the zoom/pan of the picture and always points at what it was measured on.

Arrow placement looks at the picture itself (ink_grid): the arrow is searched in all directions around the target and only a
position whose shaft and head sit on the clean background (no drawing under them) is accepted, with the tip just outside the target.
When no clean spot exists the scene gets a circle instead of an arrow. The circle is drawn like a pen stroke (about one turn and a
little more, the end running into the start) and not simply faded in."""
from __future__ import annotations
import math
import zlib

VBW = 1000.0
RED, INK = "#ff2d2d", "#111111"
ARROW_HALF = 22.0          # half width of the arrow stroke incl. the black outline and some air
HEAD_LEN = 64.0
GRID_W = 100               # cells across the picture for the clean-background check


def _f(x: float) -> str:
    return f"{x:.2f}"


def _noise(sid: str, salt: str = "") -> float:
    """deterministic 0..1 per scene (the same video always looks the same, different scenes differ)"""
    return (zlib.crc32((sid + salt).encode()) % 10000) / 10000.0


# ---------------------------------------------------------------------------------------------------------------- picture analysis
def ink_grid(src, aspect: float, gw: int = GRID_W):
    """Where is the drawing? Returns (grid, fraction) or None. grid[row][col] is True where the picture has ink (anything that is not the
    plain background), grown by one cell so an arrow keeps a little air. The picture is cropped like object-fit:cover would."""
    try:
        from pathlib import Path
        from urllib.parse import urlparse
        from urllib.request import url2pathname
        import numpy as np
        from PIL import Image
        s = str(src)
        path = Path(url2pathname(urlparse(s).path)) if s.startswith("file:") else Path(s)
        im = Image.open(path).convert("RGB")
        w, h = im.size
        ia = w / h
        if ia > aspect + 1e-3:
            nw = int(round(h * aspect)); x0 = (w - nw) // 2; im = im.crop((x0, 0, x0 + nw, h))
        elif ia < aspect - 1e-3:
            nh = int(round(w / aspect)); y0 = (h - nh) // 2; im = im.crop((0, y0, w, y0 + nh))
        gh = max(8, int(round(gw / aspect)))
        S = 4
        arr = np.asarray(im.resize((gw * S, gh * S), Image.BILINEAR)).astype(np.int16)
        border = np.concatenate([arr[:3].reshape(-1, 3), arr[-3:].reshape(-1, 3), arr[:, :3].reshape(-1, 3), arr[:, -3:].reshape(-1, 3)])
        bg = np.median(border, axis=0)
        ink = np.abs(arr - bg).max(axis=2) > 38
        cell = ink.reshape(gh, S, gw, S).mean(axis=(1, 3)) >= 0.04
        frac = float(cell.mean())
        if frac >= 0.40:
            # a painted room (walls, floor, shading) differs from the border colour almost everywhere, so "any difference" says nothing.
            # What an arrow must not cross are the dark ink outlines of the figures and objects: look at those only.
            lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            dcell = (lum < 95).reshape(gh, S, gw, S).mean(axis=(1, 3)) >= 0.05
            dfrac = float(dcell.mean())
            if dfrac < 0.35:
                cell, frac = dcell, dfrac
        d = cell.copy()
        d[1:, :] |= cell[:-1, :]; d[:-1, :] |= cell[1:, :]; d[:, 1:] |= cell[:, :-1]; d[:, :-1] |= cell[:, 1:]
        return d.tolist(), frac
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------------------- circle
def _circle_points(cx, cy, rx, ry, sid: str, steps: int = 96):
    """One turn plus a little (the pen runs over its own start). The radius leaves the start radius, swells a bit and comes back to it,
    so the end runs into the start smoothly instead of ending in a visible step."""
    a0 = -math.pi * (0.55 + 0.9 * _noise(sid, "a"))        # where the pen touches down
    sweep = 2 * math.pi * 1.07
    ph = 6.28 * _noise(sid, "p")
    pts = []
    for k in range(steps + 1):
        t = k / steps
        a = a0 + t * sweep
        r = 1 + 0.035 * math.sin(math.pi * t) + 0.012 * math.sin(2 * a + ph)
        pts.append((cx + rx * r * math.cos(a), cy + ry * r * math.sin(a)))
    return pts


def _path(pts):
    return "M" + " L".join(f"{_f(x)} {_f(y)}" for x, y in pts)


# ---------------------------------------------------------------------------------------------------------------- arrow
def _quad(p0, c, p1, t):
    u = 1 - t
    return (u * u * p0[0] + 2 * u * t * c[0] + t * t * p1[0], u * u * p0[1] + 2 * u * t * c[1] + t * t * p1[1])


def _arrow_shape(tip, tail, curve):
    dx, dy = tip[0] - tail[0], tip[1] - tail[1]
    ln = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / ln, dx / ln
    ctrl = ((tail[0] + tip[0]) / 2 + nx * curve * ln, (tail[1] + tip[1]) / 2 + ny * curve * ln)
    tx, ty = tip[0] - ctrl[0], tip[1] - ctrl[1]           # direction of the shaft at the tip
    tl = math.hypot(tx, ty) or 1.0
    ux, uy = tx / tl, ty / tl
    ang = math.radians(27)
    c, s = math.cos(ang), math.sin(ang)
    vx, vy = -ux, -uy

    def head(sign):
        return (tip[0] + HEAD_LEN * (vx * c - sign * vy * s), tip[1] + HEAD_LEN * (sign * vx * s + vy * c))
    return ctrl, head(1), head(-1), (ux, uy)


def visible_box(box, src, aspect: float):
    """A box from the vision step is relative to the WHOLE picture, but the frame shows it cropped like object-fit:cover. Returns the box
    relative to what is visible (clamped to the frame), or None when most of the target is cropped away. Unreadable picture: unchanged."""
    try:
        from pathlib import Path
        from urllib.parse import urlparse
        from urllib.request import url2pathname
        from PIL import Image
        s = str(src)
        path = Path(url2pathname(urlparse(s).path)) if s.startswith("file:") else Path(s)
        with Image.open(path) as im:
            w, h = im.size
        x0, y0, x1, y1 = (float(v) for v in box)
        ia = w / h
        if ia > aspect + 1e-3:
            vw = aspect / ia; ox = (1 - vw) / 2
            nx0, nx1, ny0, ny1 = (x0 - ox) / vw, (x1 - ox) / vw, y0, y1
        elif ia < aspect - 1e-3:
            vh = ia / aspect; oy = (1 - vh) / 2
            nx0, nx1, ny0, ny1 = x0, x1, (y0 - oy) / vh, (y1 - oy) / vh
        else:
            return list(box)
        area = max(1e-6, (nx1 - nx0) * (ny1 - ny0))
        cx0, cx1, cy0, cy1 = (max(0.0, min(1.0, v)) for v in (nx0, nx1, ny0, ny1))
        if (cx1 - cx0) * (cy1 - cy0) < 0.6 * area:
            return None
        return [cx0, cy0, cx1, cy1]
    except Exception:
        return list(box)


def _circle_geom(cx, cy, bw, bh, VBH):
    """Centre and radii of the circle around a target. The whole stroke (swell and thick outline included) stays inside the frame:
    near an edge the circle is pushed inwards a little instead of running off the picture."""
    rx = min(470.0, max(80.0, bw / 2 * 1.22 + 22))
    ry = min(VBH / 2, max(70.0, bh / 2 * 1.22 + 22))
    rx = max(40.0, min(rx, (VBW - 46) / 2 / 1.05))
    ry = max(36.0, min(ry, (VBH - 46) / 2 / 1.05))
    ccx = min(max(cx, rx * 1.05 + 23), VBW - rx * 1.05 - 23)
    ccy = min(max(cy, ry * 1.05 + 23), VBH - ry * 1.05 - 23)
    return ccx, ccy, rx, ry


def _hit_factory(grid, VBH):
    gh, gw = len(grid), len(grid[0])

    def hit(x, y):
        if x < 0 or y < 0 or x >= VBW or y >= VBH:
            return True
        return grid[min(gh - 1, int(y / VBH * gh))][min(gw - 1, int(x / VBW * gw))]
    return hit


def _find_clean_arrow(sid, cx, cy, a, b, gap, excl, grid, VBH):
    """Search around the target for an arrow whose shaft and head lie on clean background. a, b = half width/height of the target.
    Returns (tip, tail, curve) or None."""
    hit = _hit_factory(grid, VBH)
    ex0, ey0, ex1, ey1 = excl
    best, best_cost = None, 1e9
    for deg in range(0, 360, 12):
        th = math.radians(deg)
        co, si = math.cos(th), math.sin(th)
        t_rect = min(a / abs(co) if abs(co) > 1e-6 else 1e9, b / abs(si) if abs(si) > 1e-6 else 1e9)
        t_ell = 1.0 / math.sqrt((co / a) ** 2 + (si / b) ** 2)
        r = 0.5 * (t_rect + t_ell)
        tip = (cx + co * (r + gap), cy + si * (r + gap))
        if not (40 <= tip[0] <= VBW - 40 and 40 <= tip[1] <= VBH - 40):
            continue
        for L, lpen in ((300.0, 0.0), (250.0, 2.0), (205.0, 5.0), (165.0, 9.0)):
            tail = (tip[0] + co * L, tip[1] + si * L)
            if not (60 <= tail[0] <= VBW - 60 and 60 <= tail[1] <= VBH - 60):
                continue
            for curve in (0.12, -0.12, 0.0):
                ctrl, h1, h2, _u = _arrow_shape(tip, tail, curve)
                # the whole arrow (curve and both head wings) stays inside the frame with air around its thick outline
                if any(not (34 <= px <= VBW - 34 and 34 <= py <= VBH - 34)
                       for px, py in [_quad(tail, ctrl, tip, k / 12) for k in range(13)] + [h1, h2]):
                    continue
                tot = bad = 0
                for k in range(0, 31):
                    px, py = _quad(tail, ctrl, tip, k / 30)
                    if ex0 <= px <= ex1 and ey0 <= py <= ey1:
                        continue
                    nx, ny = -(tip[1] - ctrl[1]), (tip[0] - ctrl[0])
                    nl = math.hypot(nx, ny) or 1.0
                    for off in (-ARROW_HALF, 0.0, ARROW_HALF):
                        qx, qy = px + nx / nl * off, py + ny / nl * off
                        if ex0 <= qx <= ex1 and ey0 <= qy <= ey1:
                            continue
                        tot += 1
                        bad += 1 if hit(qx, qy) else 0
                for hx, hy in (h1, h2):
                    for k in range(1, 8):
                        qx, qy = tip[0] + (hx - tip[0]) * k / 7, tip[1] + (hy - tip[1]) * k / 7
                        if ex0 <= qx <= ex1 and ey0 <= qy <= ey1:
                            continue
                        tot += 1
                        bad += 1 if hit(qx, qy) else 0
                if tot == 0:
                    continue
                overlap = bad / tot
                pen = lpen + (10.0 if si > 0.6 else 0.0) + (2.0 if (abs(co) < 0.3 and si < 0) else 0.0) + (3.0 if curve == 0.0 else 0.0)
                cost = 100.0 * overlap + pen + 2.0 * _noise(sid, f"{deg}{L}{curve}")
                if overlap > 0.0:
                    cost += 40.0                      # anything that touches a drawing loses against every clean spot
                if cost < best_cost:
                    best_cost, best = cost, (tip, tail, curve, overlap)
    if best and best[3] <= 0.03:
        return best[0], best[1], best[2]
    return None


def _arrow_heuristic(kind, bx0, bx1, by0, by1, cx, cy, VBH):
    """Fallback when the picture could not be analysed: the old rule (sideways when there is room)."""
    space = {"left": bx0, "right": VBW - bx1, "top": by0, "bottom": VBH - by1}
    if kind == "both":
        space = {k: v - 40 for k, v in space.items()}
    horiz = {k: v for k, v in space.items() if k in ("left", "right") and v >= 190}
    side = max(horiz, key=horiz.get) if horiz else max(space, key=space.get)
    # the subject of a line stands in the middle of the picture with a character on each side: an arrow coming from the side would run
    # across a character. From above (or below) the middle is free.
    if 0.30 * VBW <= cx <= 0.70 * VBW and (space["top"] >= 150 or space["bottom"] >= 150):
        side = "top" if space["top"] >= 150 else "bottom"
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
    tail = (max(40.0, min(VBW - 40.0, tail[0])), max(40.0, min(VBH - 40.0, tail[1])))
    tip = (max(30.0, min(VBW - 30.0, tip[0])), max(30.0, min(VBH - 30.0, tip[1])))
    return tip, tail, 0.14


def build(sid: str, mk: dict, aspect: float, st: float, dur: float, tf, ink=None) -> dict | None:
    """aspect = picture width / height. ink = result of ink_grid() (optional). Returns {"html": str, "js": [gsap lines], "kind": str} or None."""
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
    grid = None
    if ink and ink[0] and ink[1] < 0.5:                  # a picture that is mostly drawing has no clean background to search
        grid = ink[0]
    t0 = st + 0.22
    end = st + dur - 0.08
    cdur = max(0.45, min(0.8, dur - 0.55))              # short hook scenes (1.5 s): the pen stroke is a little quicker, never abrupt
    if mk.get("at") is not None:                         # synced: the pen starts when the narrator says the object's word (never later than the scene can hold)
        try:
            t0 = max(st + 0.08, min(float(mk["at"]) - 0.05, end - cdur - 0.1))
        except (TypeError, ValueError):
            pass
    parts, js = [], []
    rx = ry = None

    ccx = ccy = None
    if kind in ("circle", "both"):
        ccx, ccy, rx, ry = _circle_geom(cx, cy, bw, bh, VBH)

    arrow = None
    if kind in ("arrow", "both"):
        if grid:
            if kind == "both":
                a, b, gap = rx, ry, 14.0
                excl = (ccx - rx - 24, ccy - ry - 24, ccx + rx + 24, ccy + ry + 24)
                acx, acy = ccx, ccy
            else:
                a, b, gap = bw / 2, bh / 2, 14.0
                excl = (bx0 - 30, by0 - 30, bx1 + 30, by1 + 30)
                acx, acy = cx, cy
            arrow = _find_clean_arrow(sid, acx, acy, a, b, gap, excl, grid, VBH)
            if arrow is None:                            # no clean spot: a circle says it better than an arrow across the drawing
                if kind == "arrow":
                    kind = "circle"
                    ccx, ccy, rx, ry = _circle_geom(cx, cy, bw, bh, VBH)
                else:
                    kind = "circle"
        else:
            arrow = _arrow_heuristic(kind, bx0, bx1, by0, by1, cx, cy, VBH)

    if kind in ("circle", "both"):
        d = _path(_circle_points(ccx, ccy, rx, ry, sid))
        for k, (col, w) in enumerate(((INK, 22), (RED, 13))):
            parts.append(f'<path id="{sid}-c{k}" d="{d}" pathLength="1" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round" '
                         f'stroke-linejoin="round" stroke-dasharray="1" stroke-dashoffset="1"/>')
            js.append(f'tl.fromTo("#{sid}-c{k}",{{attr:{{"stroke-dashoffset":1}}}},{{attr:{{"stroke-dashoffset":0}},duration:{_f(cdur)},ease:"power1.inOut"}},{tf(t0)});')

    if kind in ("arrow", "both") and arrow:
        tip, tail, curve = arrow
        ctrl, h1, h2, (ux, uy) = _arrow_shape(tip, tail, curve)
        shaft = f"M{_f(tail[0])} {_f(tail[1])} Q{_f(ctrl[0])} {_f(ctrl[1])} {_f(tip[0])} {_f(tip[1])}"
        hd = f"M{_f(h1[0])} {_f(h1[1])} L{_f(tip[0])} {_f(tip[1])} L{_f(h2[0])} {_f(h2[1])}"
        g = ""
        for col, w in ((INK, 30), (RED, 18)):
            g += (f'<path d="{shaft}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>'
                  f'<path d="{hd}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>')
        parts.append(f'<g id="{sid}-ar" style="opacity:0">{g}</g>')
        off = 46.0
        ta = t0 + (min(0.55, cdur * 0.7) if kind == "both" else 0.0)      # with a circle the arrow arrives while the circle is closing
        js.append(f'tl.fromTo("#{sid}-ar",{{opacity:0,x:{_f(-ux * off)},y:{_f(-uy * off)}}},{{opacity:1,x:0,y:0,duration:0.34,ease:"back.out(1.8)"}},{tf(ta)});')
        if blink:
            tb = ta + 0.75
            k = int((end - tb) / 0.34)
            if k >= 1:
                js.append(f'tl.to("#{sid}-ar",{{opacity:0.1,duration:0.17,ease:"none",yoyo:true,repeat:{2 * k - 1}}},{tf(tb)});')
        else:                                            # a gentle nudge towards the target so the arrow never feels frozen
            js.append(f'tl.to("#{sid}-ar",{{x:{_f(ux * 14)},y:{_f(uy * 14)},duration:0.45,ease:"sine.inOut",yoyo:true,repeat:{max(1, int((end - ta - 0.5) / 0.45) | 1)}}},{tf(ta + 0.4)});')

    if not parts:
        return None
    html = f'<div class="ov" id="{sid}-ov"><svg viewBox="0 0 {int(VBW)} {_f(VBH)}" preserveAspectRatio="none">{"".join(parts)}</svg></div>'
    return {"html": html, "js": js, "kind": kind}
