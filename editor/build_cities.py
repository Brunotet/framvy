"""Build data/cities.json from Natural Earth populated places (public domain).

Usage:  python -m editor.build_cities [path/to/ne_10m_populated_places_simple.geojson] [--max N]
Without a path the file is downloaded from the natural-earth-vector repo (needs internet).
Output: {"v":1,"cities":[[name, ascii, lat, lon, iso_a2, rank, pop_max], ...]} sorted by importance (rank 0 = most important).
"""
from __future__ import annotations
import json, sys, urllib.request
from pathlib import Path

NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_populated_places_simple.geojson"
OUT = Path(__file__).resolve().parent.parent / "data" / "cities.json"

# Well-known places that Natural Earth does not carry as separate populated places: (name, lat, lon, iso_a2, approx pop)
EXTRA = [
    ("Brooklyn", 40.650, -73.950, "us", 2600000), ("Manhattan", 40.783, -73.971, "us", 1600000), ("Queens", 40.728, -73.795, "us", 2300000),
    ("The Bronx", 40.845, -73.865, "us", 1400000), ("Staten Island", 40.579, -74.151, "us", 475000), ("Harlem", 40.811, -73.946, "us", 120000),
    ("Hollywood", 34.098, -118.329, "us", 160000), ("Beverly Hills", 34.073, -118.400, "us", 34000), ("Silicon Valley", 37.387, -122.057, "us", 300000),
    ("Wall Street", 40.706, -74.009, "us", 10000), ("Compton", 33.896, -118.220, "us", 95000), ("Long Island", 40.789, -73.135, "us", 100000),
    ("Soho", 51.513, -0.137, "gb", 10000), ("Manchester", 53.481, -2.243, "gb", 550000), ("Montmartre", 48.886, 2.343, "fr", 20000),
    ("Kowloon", 22.317, 114.170, "hk", 2100000), ("Shibuya", 35.659, 139.700, "jp", 230000), ("Chernobyl", 51.276, 30.222, "ua", 3000),
    ("Pripyat", 51.405, 30.057, "ua", 3000), ("Hiroshima", 34.385, 132.455, "jp", 1200000), ("Nagasaki", 32.750, 129.878, "jp", 410000),
    ("Auschwitz", 50.026, 19.204, "pl", 40000), ("Roswell", 33.394, -104.523, "us", 48000), ("Area 51", 37.235, -115.811, "us", 100),
    ("Alcatraz", 37.827, -122.423, "us", 100), ("Waterloo", 50.715, 4.399, "be", 30000), ("Stalingrad", 48.708, 44.514, "ru", 1000000),
    ("Constantinople", 41.008, 28.978, "tr", 15000000), ("Byzantium", 41.008, 28.978, "tr", 15000000),
    ("Mecca", 21.389, 39.858, "sa", 1700000), ("Vatican City", 41.903, 12.453, "va", 800),
]
# alias -> canonical city name (case-insensitive lookup; Brooklyn etc. have their own EXTRA pin above)
ALIASES = {
    "nyc": "New York", "new york city": "New York", "ny": "New York", "big apple": "New York", "la": "Los Angeles", "l a": "Los Angeles",
    "sf": "San Francisco", "frisco": "San Francisco", "dc": "Washington, D.C.", "washington dc": "Washington, D.C.", "washington d c": "Washington, D.C.",
    "washington": "Washington, D.C.", "vegas": "Las Vegas", "philly": "Philadelphia", "nola": "New Orleans", "chi town": "Chicago",
    "saint petersburg": "St. Petersburg", "leningrad": "St. Petersburg", "petrograd": "St. Petersburg", "peking": "Beijing", "canton": "Guangzhou",
    "bombay": "Mumbai", "calcutta": "Kolkata", "madras": "Chennai", "saigon": "Ho Chi Minh City", "ho chi minh": "Ho Chi Minh City",
    "rangoon": "Yangon", "istanbul": "Istanbul", "kiev": "Kyiv", "munich": "Munich", "cologne": "Cologne", "vienna": "Vienna", "rome": "Rome",
    "naples": "Naples", "venice": "Venice", "florence": "Florence", "prague": "Prague", "lisbon": "Lisbon", "moscow": "Moscow", "mexico city": "Mexico City",
    "cdmx": "Mexico City", "bsas": "Buenos Aires", "rio": "Rio de Janeiro", "sao paulo": "Sao Paulo", "hong kong": "Hong Kong", "tokyo": "Tokyo",
    "edo": "Tokyo", "new amsterdam": "New York", "danzig": "Gdansk", "breslau": "Wroclaw", "konigsberg": "Kaliningrad", "tsaritsyn": "Volgograd",
    "bethlehem": "Bethlehem", "the big easy": "New Orleans", "motor city": "Detroit", "windy city": "Chicago",
}


def main(argv):
    mx = 2400
    args = [a for a in argv if not a.startswith("--")]
    if "--max" in argv:
        mx = int(argv[argv.index("--max") + 1]); args = [a for a in args if a != str(mx)]
    if args:
        gj = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    else:
        gj = json.loads(urllib.request.urlopen(urllib.request.Request(NE, headers={"User-Agent": "framvy-build"}), timeout=120).read())
    rows, seen = [], set()
    for f in gj["features"]:
        p = f["properties"]
        pop = int(p.get("pop_max") or 0)
        cap = int(p.get("adm0cap") or 0) == 1 or int(p.get("worldcity") or 0) == 1 or int(p.get("megacity") or 0) == 1
        rows.append((cap, pop, p))
    # keep every capital / world city, then fill with the most populous places until the budget is reached
    rows.sort(key=lambda r: (not r[0], -r[1]))
    keep = []
    for cap, pop, p in rows:
        if len(keep) >= mx and not (cap and pop > 0):
            break
        keep.append((pop, p))
    out = []
    for pop, p in keep:
        out.append([" ".join(p["name"].split()), " ".join((p.get("nameascii") or p["name"]).split()), round(p["latitude"], 3), round(p["longitude"], 3),
                    (p.get("iso_a2") or "").lower().replace("-99", ""), 0, pop])
    names = {c[0].lower() for c in out}
    for n, la, lo, a2, pop in EXTRA:
        if n.lower() not in names:
            out.append([n, n, la, lo, a2, 0, pop])
    out.sort(key=lambda c: -c[6])
    for i, c in enumerate(out):
        c[5] = 0 if i < 150 else 1 if i < 600 else 2   # rank: 0 world city, 1 major, 2 regional
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"v": 1, "src": "Natural Earth populated places (public domain) + a few hand-added places",
                               "aliases": ALIASES, "extra": [e[0] for e in EXTRA], "cities": out}, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print("cities", len(out), OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1:])
