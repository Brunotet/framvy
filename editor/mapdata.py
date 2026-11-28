"""Code-drawn world map helpers: country lookup, camera views, flag/icon files. Data comes from data/ (built by the build-world workflow)."""
from __future__ import annotations
import json, re
from functools import lru_cache
from pathlib import Path

from .config import ROOT

DATA = ROOT / "data"
ALIASES = {
    "usa": "united states of america", "us": "united states of america", "u s": "united states of america", "america": "united states of america",
    "united states": "united states of america", "uk": "united kingdom", "britain": "united kingdom", "great britain": "united kingdom",
    "england": "united kingdom", "scotland": "united kingdom", "wales": "united kingdom", "ussr": "russia", "soviet union": "russia",
    "holland": "netherlands", "czech republic": "czechia", "ivory coast": "ivory coast", "burma": "myanmar", "persia": "iran",
    "prussia": "germany", "west germany": "germany", "east germany": "germany", "the netherlands": "netherlands",
    "south korea": "south korea", "north korea": "north korea", "korea": "south korea", "uae": "united arab emirates",
    "turkiye": "turkey", "swaziland": "eswatini", "macedonia": "north macedonia", "siam": "thailand", "ceylon": "sri lanka",
}


def _n(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower().replace("-", " ")).strip()


@lru_cache(maxsize=1)
def world() -> dict | None:
    p = DATA / "world.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def find(place: str) -> int | None:
    w = world()
    if not w or not place:
        return None
    q = _n(place)
    q = ALIASES.get(q, q)
    cs = w["countries"]
    for i, c in enumerate(cs):
        if q in (_n(c["n"]), _n(c["long"]), _n(c["admin"])) or q == c["a2"]:
            return i
    for i, c in enumerate(cs):
        if len(q) > 3 and (_n(c["n"]).startswith(q) or q.startswith(_n(c["n"]))):
            return i
    return None


def view_for(idx: int, aspect: float, pad: float = 1.9, min_w: float = 150.0, max_w: float = 1700.0):
    """viewBox [x, y, w, h] that frames country idx for a viewport of width/height = aspect."""
    x0, y0, x1, y1 = world()["countries"][idx]["bb"]
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    vw = min(max(bw * pad, bh * pad * aspect, min_w), max_w)
    vh = vw / aspect
    return [round((x0 + x1) / 2 - vw / 2, 1), round((y0 + y1) / 2 - vh / 2, 1), round(vw, 1), round(vh, 1)]


def wide_view(aspect: float):
    vw = 1500.0
    vh = vw / aspect
    return [round(1000 - vw / 2, 1), round(640 - vh / 2, 1), vw, round(vh, 1)]


def flag_file(idx: int) -> Path | None:
    a2 = world()["countries"][idx]["a2"]
    p = DATA / "flags" / f"{a2}.svg"
    return p if a2 and p.exists() else None


ICON_ALIAS = {"gear": "settings", "door": "door-open", "magnifying-glass": "search", "ball": "circle", "bed": "bed", "sunrise": "sunrise",
              "line": "minus", "money": "banknote", "cash": "banknote", "dollar": "circle-dollar-sign", "worker": "hard-hat", "workers": "users",
              "law": "gavel", "court": "gavel", "doctor": "stethoscope", "medicine": "pill", "food": "utensils", "drink": "cup-soda",
              "car": "car", "money-bag": "wallet", "advert": "megaphone", "ad": "megaphone", "tv": "tv", "news": "newspaper"}


def _fetch_icon(name: str) -> str | None:
    """Fallback: ask the Iconify API (lucide set) for an icon that is not in data/icons, and cache it."""
    import json as _j, urllib.parse as _u, urllib.request as _r
    def get(url):
        return _r.urlopen(_r.Request(url, headers={"User-Agent": "framvy"}), timeout=15).read().decode("utf-8")
    cands = [name]
    try:
        q = name.replace("-", " ")
        res = _j.loads(get("https://api.iconify.design/search?prefix=lucide&limit=3&query=" + _u.quote(q)))
        cands += [i.split(":", 1)[1] for i in res.get("icons", []) if ":" in i]
    except Exception:
        pass
    for c in cands:
        try:
            svg = get(f"https://api.iconify.design/lucide/{c}.svg")
            if svg.lstrip().startswith("<svg"):
                try:
                    (DATA / "icons").mkdir(parents=True, exist_ok=True)
                    (DATA / "icons" / f"{name}.svg").write_text(svg, encoding="utf-8")
                except Exception:
                    pass
                return svg
        except Exception:
            continue
    return None


def icon_svg(name: str) -> str | None:
    name = re.sub(r"[^a-z0-9-]", "", (name or "").lower())
    if not name:
        return None
    p = DATA / "icons" / f"{name}.svg"
    if not p.exists() and name in ICON_ALIAS:
        p = DATA / "icons" / f"{ICON_ALIAS[name]}.svg"
    if p.exists():
        s = p.read_text(encoding="utf-8")
    else:
        s = _fetch_icon(name)
        if not s:
            return None
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r'\s(width|height)="[^"]*"', "", s, count=2)
    if "stroke=" not in s.split(">", 1)[0] and "currentColor" not in s:
        pass
    return s.replace("<svg", '<svg width="100%" height="100%"', 1).replace('stroke-width="2"', 'stroke-width="2.2"')


# ---------------------------------------------------------------------------------------------
# Cities (data/cities.json, built by editor/build_cities.py from Natural Earth populated places)
# ---------------------------------------------------------------------------------------------
import math as _math
import unicodedata as _ud

MAP_W = 2000.0  # same projection constant as scripts/build_world.py
CITY_STOP = {"mobile", "reading", "nice", "orange", "victoria", "jordan", "chester", "bath", "wells", "derby", "mars", "turkey", "sale", "mount"}


def proj(lon: float, lat: float) -> tuple[float, float]:
    """Same Web-Mercator-like projection as the country shapes in world.json (build_world.py)."""
    lat = max(min(lat, 83.0), -58.0)
    x = (lon + 180.0) / 360.0 * MAP_W
    y = (_math.pi - _math.log(_math.tan(_math.pi / 4 + _math.radians(lat) / 2))) / (2 * _math.pi) * MAP_W
    return x, y


def _nc(s: str) -> str:
    s = _ud.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not _ud.combining(ch)).lower().replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


@lru_cache(maxsize=1)
def _cities() -> dict | None:
    p = DATA / "cities.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    idx: dict[str, list] = {}
    for c in d["cities"]:   # sorted by population, so the first hit for a name is the biggest city of that name
        for k in {_nc(c[0]), _nc(c[1])}:
            idx.setdefault(k, c)
    d["idx"] = idx
    d["alias"] = {_nc(k): _nc(v) for k, v in d.get("aliases", {}).items()}
    d["extra"] = {_nc(x) for x in d.get("extra", [])}
    return d


def _city_dict(c: list, label: str | None = None) -> dict:
    x, y = proj(c[3], c[2])
    return {"name": label or c[0], "lat": c[2], "lon": c[3], "a2": c[4], "x": round(x, 2), "y": round(y, 2), "rank": c[5]}


def city_find(name: str, country: str | None = None) -> dict | None:
    """Look a city up by name (case-insensitive, accent-insensitive, aliases such as NYC/Brooklyn). `country` is an optional a2 hint."""
    d = _cities()
    if not d or not name:
        return None
    q = _nc(str(name))
    q = d["alias"].get(q, q)
    hit = d["idx"].get(q)
    if hit is None and "," in str(name):   # "Paris, France" -> Paris
        q = _nc(str(name).split(",")[0])
        q = d["alias"].get(q, q)
        hit = d["idx"].get(q)
    if hit is None:
        return None
    if country:
        for c in d["cities"]:
            if c[4] == country.lower() and q in (_nc(c[0]), _nc(c[1])):
                hit = c
                break
    return _city_dict(hit, hit[0].replace("Washington, D.C.", "Washington D.C."))


def cities_from_names(names, limit: int = 5) -> list[dict]:
    out, seen = [], set()
    for n in names or []:
        c = city_find(n if isinstance(n, str) else (n.get("name") if isinstance(n, dict) else ""))
        if c and (c["lat"], c["lon"]) not in seen:
            seen.add((c["lat"], c["lon"]))
            out.append(c)
    return out[:limit]


def cities_in_text(text: str, limit: int = 4) -> list[dict]:
    """Fallback detector: well-known (top ~600 + aliases + landmarks) capitalised city names in narration text, in order of appearance."""
    d = _cities()
    if not d or not text:
        return []
    words = re.findall(r"[A-Za-zÀ-ɏ][A-Za-zÀ-ɏ.'\-]*", text)
    out, seen, i = [], set(), 0
    while i < len(words):
        hit = None
        for n in (3, 2, 1):
            seg = words[i:i + n]
            if len(seg) < n or not all(w[0].isupper() for w in seg):
                continue
            k = _nc(" ".join(seg))
            k = k[:-2] if k.endswith(" s") else k
            kk = d["alias"].get(k, k)
            c = d["idx"].get(kk)
            if not c or k in CITY_STOP or (n == 1 and len(k) < 3 and k not in d["alias"]):
                continue
            if not (c[5] <= 1 or k in d["alias"] or kk in d["extra"]):
                continue
            ci = find(" ".join(seg))
            if ci is not None and _nc(world()["countries"][ci]["n"]) == k:
                continue    # a country name (Singapore, Monaco...), not a city
            hit = (n, seg)
            break
        if hit:
            c = city_find(" ".join(hit[1]))
            if c and (c["lat"], c["lon"]) not in seen:
                seen.add((c["lat"], c["lon"]))
                out.append(c)
            i += hit[0]
        else:
            i += 1
    return out[:limit]


def country_of_city(c: dict) -> int | None:
    w = world()
    if not w or not c.get("a2"):
        return None
    for i, k in enumerate(w["countries"]):
        if k["a2"] == c["a2"]:
            return i
    return None


def merge_close(cities: list[dict], dist: float = 1.0) -> list[dict]:
    """Merge pins closer than `dist` map units (~20 km per unit) into one pin labelled 'A & B' (Brooklyn + New York)."""
    out: list[dict] = []
    for c in cities:
        for o in out:
            if abs(o["x"] - c["x"]) < dist and abs(o["y"] - c["y"]) < dist:
                if c["name"].lower() not in o["name"].lower() and o["name"].lower() not in c["name"].lower():
                    o["name"] = f'{o["name"]} & {c["name"]}'
                break
        else:
            out.append(dict(c))
    return out


def view_for_points(pts: list[tuple[float, float]], aspect: float, pad: float = 1.7, min_w: float = 70.0, max_w: float = 1700.0):
    """viewBox [x, y, w, h] framing projected points (one point = a fixed regional zoom, several = padded bbox)."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = x1 - x0, y1 - y0
    vw = min(max(bw * pad, bh * pad * aspect, min_w), max_w)
    vh = vw / aspect
    return [round((x0 + x1) / 2 - vw / 2, 2), round((y0 + y1) / 2 - vh / 2, 2), round(vw, 2), round(vh, 2)]


def view_for_cities(cities: list[dict], aspect: float, single_w: float = 80.0, **kw):
    """Frame one city (regional zoom), or several (bbox + padding), with the same projection as the country shapes."""
    if len(cities) == 1:
        return view_for_points([(cities[0]["x"], cities[0]["y"])], aspect, min_w=single_w, **kw)
    return view_for_points([(c["x"], c["y"]) for c in cities], aspect, **kw)


def view_for_place(idx: int | None, cities: list[dict], aspect: float):
    """Unified camera: cities if any, else the country (existing view_for)."""
    if cities:
        return view_for_cities(cities, aspect)
    return view_for(idx, aspect)
