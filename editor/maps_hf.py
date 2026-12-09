"""HyperFrames map scenes: the map sits inside the same 16:9 `.frame` box as image scenes (nothing cropped),
the country is highlighted, neighbouring land is muted, and named cities get animated pins with labels.

Used by hf_compose.build() through one hook: `render(...)` returns None when the legacy full-screen map should be used
(unframed layout and no cities), otherwise the html/js for the scene.
"""
from __future__ import annotations
import html as _html

from . import mapdata

FRAME_ASPECT = 16 / 9
OCEAN = "#a9cde4"
PIN = "#e5383b"


def css(H: int, layout: dict) -> str:
    ico = round(H * 0.075)
    return (
        f".mapframe{{background:{OCEAN}}}"
        ".mapsvg.fit{width:100%;height:100%;display:block}"
        ".mland{fill:#d3dec9;stroke:#ffffff;stroke-width:1.2;vector-effect:non-scaling-stroke;stroke-linejoin:round}"
        ".pin{visibility:hidden}"
        ".pinlbl{font-weight:900;fill:#fff;stroke:#111;stroke-linejoin:round;paint-order:stroke fill;font-family:inherit}"
        f".icobadge.fm{{width:{ico}px;height:{ico}px;padding:{round(ico * 0.2)}px;border-width:3px;box-shadow:0 6px 0 #111}}"
    )


def _place_labels(pts, fs, r, fw, fh):
    """pts: [(px, py, text)] in frame pixels. Returns [(anchor, dx, dy)] choosing a free side for each label."""
    pins = [(x - r * 1.3, y - r * 1.3, x + r * 1.3, y + r * 1.3) for x, y, _ in pts]
    boxes = []
    out = []

    def hit(b, me):
        return any(b[0] < o[2] and b[2] > o[0] and b[1] < o[3] and b[3] > o[1]
                   for o in boxes + [q for j, q in enumerate(pins) if j != me])

    for k, (x, y, t) in enumerate(pts):
        w, h = len(t) * fs * 0.6 + fs * 0.4, fs * 1.15
        gap = r * 1.6
        pref = ["r", "l"] if k % 2 == 0 else ["l", "r"]
        cands = []
        for side in pref + ["t", "b"]:
            if side == "r":
                cands.append((side, x + gap, y - h / 2, x + gap + w, y + h / 2))
            elif side == "l":
                cands.append((side, x - gap - w, y - h / 2, x - gap, y + h / 2))
            elif side == "t":
                cands.append((side, x - w / 2, y - gap - h, x + w / 2, y - gap))
            else:
                cands.append((side, x - w / 2, y + gap, x + w / 2, y + gap + h))
        pick = None
        for side, x0, y0, x1, y1 in cands:
            if x0 < fw * 0.02 or x1 > fw * 0.98 or y0 < fh * 0.02 or y1 > fh * 0.98:
                continue
            if not hit((x0, y0, x1, y1), k):
                pick = (side, x0, y0, x1, y1)
                break
        if pick is None:
            side, x0, y0, x1, y1 = cands[0]
            pick = (side, min(max(x0, 2), fw - 2 - w), min(max(y0, 2), fh - 2 - h), 0, 0)
            x1, y1 = pick[1] + w, pick[2] + h
            pick = (side, pick[1], pick[2], x1, y1)
        boxes.append(pick[1:])
        out.append(pick[0])
    return out


def render(*, sid, vis, idx, cs, W, H, layout, framed, st, dur, start_v, aspect, copy_asset, uc="none"):
    """Return {"html": [...], "js": [...], "last": viewBox} or None for the legacy full-screen map."""
    cities = mapdata.merge_close([c for c in (vis.get("cities") or []) if isinstance(c, dict) and "x" in c])
    if not framed and not cities:
        return None
    f = lambda x: f"{x:.3f}".rstrip("0").rstrip(".")
    vb = lambda v: " ".join(str(round(x, 2)) for x in v)
    frame_w = float(layout.get("frame_w", 96))
    frame_top = float(layout.get("frame_top", 33))
    if framed:
        try:
            _a = str(layout.get("frame_aspect", "16/9")).split("/")
            asp = float(_a[0]) / float(_a[1])
        except Exception:
            asp = FRAME_ASPECT
        fw = W * frame_w / 100.0 - 8
    else:
        asp, fw = aspect, float(W)
    fh = fw / asp

    # which countries are highlighted
    hot = []
    if idx is not None:
        hot.append(idx)
    for c in cities:
        ci = mapdata.country_of_city(c)
        if ci is not None and ci not in hot:
            hot.append(ci)
    if idx is None and not cities:
        return None
    tgt = mapdata.view_for_place(idx, cities, asp)
    wide = mapdata.wide_view(asp)
    if start_v and abs((start_v[2] / start_v[3]) / asp - 1) < 0.03:
        sv = start_v
    else:
        sv = wide
    drift = [tgt[0] + tgt[2] * 0.03, tgt[1] + tgt[3] * 0.03, tgt[2] * 0.94, tgt[3] * 0.94]
    fly = min(1.15, max(0.5, dur * 0.55))
    hot_c = "#f6bd60" if cities else "#e5383b"
    lands = "".join(f'<use href="#mc{k}" class="mland"/>' for k in range(len(cs)) if k not in hot)
    hots = "".join(f'<use href="#mc{k}" class="hot hot-{sid}"/>' for k in hot)

    s = fw / tgt[2]                    # frame px per map unit at the target camera
    r_px = max(6.0, fw * 0.016)
    fs_px = max(15.0, fw * 0.056)
    u = lambda px: px / s              # px -> map units
    pins, js = "", []
    if cities:
        pts = [((c["x"] - tgt[0]) * s, (c["y"] - tgt[1]) * s, c["name"]) for c in cities]
        sides = _place_labels(pts, fs_px, r_px, fw, fh)
        for k, (c, side) in enumerate(zip(cities, sides)):
            cx, cy = c["x"], c["y"]
            gap = u(r_px * 1.6)
            if side == "r":
                tx, ty, an = cx + gap, cy + u(fs_px * 0.34), "start"
            elif side == "l":
                tx, ty, an = cx - gap, cy + u(fs_px * 0.34), "end"
            elif side == "t":
                tx, ty, an = cx, cy - gap - u(fs_px * 0.2), "middle"
            else:
                tx, ty, an = cx, cy + gap + u(fs_px * 0.85), "middle"
            org = f"{f(cx)} {f(cy)}"
            pins += (f'<g class="pin" id="{sid}-pin{k}">'
                     f'<circle id="{sid}-ring{k}" cx="{f(cx)}" cy="{f(cy)}" r="{f(u(r_px))}" fill="none" stroke="{PIN}" stroke-width="{f(u(3))}"/>'
                     f'<g id="{sid}-dot{k}"><circle cx="{f(cx)}" cy="{f(cy)}" r="{f(u(r_px))}" fill="{PIN}" stroke="#fff" stroke-width="{f(u(r_px * 0.3))}"/>'
                     f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{f(u(r_px * 0.36))}" fill="#fff"/></g>'
                     f'<text id="{sid}-lbl{k}" class="pinlbl" x="{f(tx)}" y="{f(ty)}" text-anchor="{an}" font-size="{f(u(fs_px))}" '
                     f'stroke-width="{f(u(fs_px * 0.24))}">{_html.escape(c["name"])}</text></g>')
            t0 = st + fly * 0.8 + k * 0.32
            n = max(0, int((st + dur - t0 - 0.2) / 1.2) - 1)
            js.append(f'tl.fromTo("#{sid}-pin{k}",{{autoAlpha:0}},{{autoAlpha:1,duration:.12,ease:"none"}},{f(t0)});')
            js.append(f'tl.fromTo("#{sid}-dot{k}",{{scale:0,svgOrigin:"{org}"}},{{scale:1,svgOrigin:"{org}",duration:.42,ease:"back.out(2.6)"}},{f(t0)});')
            js.append(f'tl.fromTo("#{sid}-lbl{k}",{{opacity:0}},{{opacity:1,duration:.25,ease:"power2.out"}},{f(t0 + 0.12)});')
            js.append(f'tl.fromTo("#{sid}-ring{k}",{{scale:1,opacity:.85,svgOrigin:"{org}"}},{{scale:3.2,opacity:0,svgOrigin:"{org}",duration:1.1,ease:"power1.out",repeat:{n}}},{f(t0 + 0.3)});')

    sty = (f'<style>#{sid}-map .mland{{stroke-width:{f(u(1.4))}px}}#{sid}-map .hot{{stroke-width:{f(u(2.6))}px}}</style>')
    svg = (f'<svg class="mapsvg fit" id="{sid}-map" viewBox="{vb(sv)}" preserveAspectRatio="xMidYMid meet">'
           f'<rect x="-4000" y="-4000" width="10000" height="10000" fill="{OCEAN}"/>{sty}{lands}{hots}{pins}</svg>')
    html_out = []
    if framed:
        html_out.append(f'<div class="frame mapframe">{svg}</div>')
    else:
        html_out.append(f'<div class="vis">{svg}</div>')
    js.insert(0, f'tl.fromTo("#{sid}-map",{{attr:{{viewBox:"{vb(sv)}"}}}},{{attr:{{viewBox:"{vb(tgt)}"}},duration:{f(fly)},ease:"power3.inOut"}},{f(st)});')
    if dur - fly > 0.2:
        js.insert(1, f'tl.to("#{sid}-map",{{attr:{{viewBox:"{vb(drift)}"}},duration:{f(dur - fly)},ease:"none"}},{f(st + fly)});')
    js.append(f'tl.fromTo(".hot-{sid}",{{fill:"#8fc77a"}},{{fill:"{hot_c}",duration:0.5,ease:"power2.out"}},{f(st + fly * 0.5)});')

    # badges: flag straddles the frame's top edge, icons sit on its top corners, so neither covers pins
    top_flag = f"top:{frame_top - 2.6}%;" if framed else ""
    ff = mapdata.flag_file(hot[0]) if (vis.get("flag") and hot) else None
    if ff:
        rel = copy_asset(ff.resolve().as_uri())
        nm = _html.escape({"United States of America": "USA", "United Kingdom": "UK", "United Arab Emirates": "UAE"}.get(cs[hot[0]]["n"], cs[hot[0]]["n"]))
        html_out.append(f'<div class="flagbadge" id="{sid}-flag" style="{top_flag}"><img src="{rel}"><span>{nm}</span></div>')
        js.append(f'tl.fromTo("#{sid}-flag",{{autoAlpha:0,scale:.4,y:30}},{{autoAlpha:1,scale:1,y:0,duration:.4,ease:"back.out(2.2)"}},{f(st + fly * 0.6)});')
    for q, nm_ in enumerate(vis.get("icons") or []):
        svg_i = mapdata.icon_svg(nm_)
        if not svg_i:
            continue
        side = "l" if q % 2 == 0 else "r"
        pos = f"top:{frame_top - 3.2}%;{'left' if side == 'l' else 'right'}:{(100 - frame_w) / 2 + 1}%;" if framed else ""
        html_out.append(f'<div class="icobadge {side}{" fm" if framed else ""}" id="{sid}-ico{q}" style="{pos}">{svg_i}</div>')
        js.append(f'tl.fromTo("#{sid}-ico{q}",{{autoAlpha:0,scale:.2,rotation:-12}},{{autoAlpha:1,scale:1,rotation:0,duration:.45,ease:"back.out(2.4)"}},{f(st + fly * 0.7 + q * 0.35)});')
        js.append(f'tl.to("#{sid}-ico{q}",{{y:-14,duration:1.4,ease:"sine.inOut",yoyo:true,repeat:{max(0, int(dur / 1.4) - 1)}}},{f(st + fly * 0.7 + q * 0.35 + 0.45)});')
    return {"html": html_out, "js": js, "last": drift if dur - fly > 0.2 else tgt}
