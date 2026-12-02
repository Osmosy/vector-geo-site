"""Вода 25 км вокруг точки: Overpass → water25.geojson рядом с пакетом (R7, V6).

Зачем отдельный файл: кольцо пакета — 8 км, а карте основных элементов нужен
крупный план 25 км, где видна река за кольцом (R1.1). Тайлы-подложки не
используются: только вектор воды из OSM и DTM пакета.
"""

from __future__ import annotations

import json
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

QUERY = """[out:json][timeout:180];
(
  way(around:{r},{lat},{lon})["waterway"~"^(river|canal|stream)$"];
  relation(around:{r},{lat},{lon})["waterway"="river"];
  way(around:{r},{lat},{lon})["natural"="water"];
  relation(around:{r},{lat},{lon})["natural"="water"];
);
out geom;"""


def fetch(lat: float, lon: float, radius_m: int) -> dict:
    body = urllib.parse.urlencode({"data": QUERY.format(r=radius_m, lat=lat, lon=lon)}).encode()
    req = urllib.request.Request("https://overpass-api.de/api/interpreter", data=body,
                                 headers={"User-Agent": "hermes-geo/1.0"})
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.loads(r.read().decode())


def to_geojson(raw: dict, lat: float, lon: float) -> dict:
    k = 111_320.0
    feats = []
    for e in raw.get("elements") or []:
        tags = e.get("tags") or {}
        way = tags.get("waterway")
        if e["type"] == "way":
            pts = e.get("geometry") or []
            if len(pts) < 2:
                continue
            kind = way or ("lake" if tags.get("natural") == "water" else "stream")
            hidden = bool(tags.get("tunnel") or tags.get("covered")
                          or (tags.get("layer") and tags["layer"].lstrip("-").isdigit()
                              and int(tags["layer"]) < 0))
            feats.append({
                "type": "Feature",
                "properties": {"id": f"osm-#{e['id']}-{kind}", "kind": kind,
                               "name": tags.get("name"),
                               "name_ru": tags.get("name:ru"),
                               "name_en": tags.get("name:en"),
                               "width": tags.get("width"),
                               "intermittent": tags.get("intermittent"),
                               "hidden_share": 1.0 if hidden else 0.0,
                               "source": "osm_way",
                               "tags": {k2: v for k2, v in tags.items()
                                        if k2 in ("waterway", "natural", "tunnel", "layer", "name",
                                                  "name:ru", "name:en", "width", "intermittent")}},
                "geometry": {"type": "LineString", "coordinates": [[c["lon"], c["lat"]] for c in pts]},
            })
        elif e["type"] == "relation" and tags.get("waterway") == "river":
            for m in e.get("members") or []:
                pts = m.get("geometry") or []
                if len(pts) < 2:
                    continue
                feats.append({
                    "type": "Feature",
                    "properties": {"id": f"osm-rel{e['id']}", "kind": "river",
                                   "name": tags.get("name"),
                                   "name_ru": tags.get("name:ru"),
                                   "name_en": tags.get("name:en"),
                                   "width": tags.get("width"),
                                   "hidden_share": 0.0,
                                   "source": "osm_relation",
                                   "tags": {"waterway": "river", "name": tags.get("name")}},
                    "geometry": {"type": "LineString",
                                 "coordinates": [[c["lon"], c["lat"]] for c in pts]},
                })
    return {"type": "FeatureCollection", "features": feats,
            "metadata": {"radius_m": None, "query": "waterway=river|canal|stream, natural=water",
                         "source": "OpenStreetMap via Overpass API", "licence": "ODbL 1.0"}}


def nile_distance(gj: dict, lat: float, lon: float) -> tuple[float, float, str] | None:
    """Расстояние до русла Нила — по линиям, а не «по объектам у реки» (R1.1)."""
    k = 111_320.0
    best = None
    for f in gj["features"]:
        name = (f["properties"].get("name") or "")
        if "النيل" not in name and "Nile" not in name:
            continue
        for line in [f["geometry"]["coordinates"]]:
            for a, b in zip(line, line[1:]):
                ax, ay = (a[0] - lon) * k * math.cos(math.radians(lat)), (a[1] - lat) * k
                bx, by = (b[0] - lon) * k * math.cos(math.radians(lat)), (b[1] - lat) * k
                dx, dy = bx - ax, by - ay
                L2 = dx * dx + dy * dy
                t = 0 if L2 == 0 else max(0.0, min(1.0, (-ax * dx - ay * dy) / L2))
                px, py = ax + t * dx, ay + t * dy
                d = math.hypot(px, py)
                if best is None or d < best[0]:
                    az = (math.degrees(math.atan2(px, py)) + 360.0) % 360.0
                    best = (d, az, name)
    return best


def main(argv: list[str]) -> int:
    pack_dir = Path(argv[1] if len(argv) > 1 else "out/giza-khufu-north")
    radius_m = int(argv[2]) if len(argv) > 2 else 25_000
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    lat, lon = pack["site"]["lat"], pack["site"]["lon"]
    cache = Path("/tmp/water25.json")
    raw = json.loads(cache.read_text()) if cache.exists() else fetch(lat, lon, radius_m)
    gj = to_geojson(raw, lat, lon)
    gj["metadata"]["radius_m"] = radius_m
    out = pack_dir / "water25.geojson"
    out.write_text(json.dumps(gj, ensure_ascii=False), encoding="utf-8")
    nile = nile_distance(gj, lat, lon)
    print(f"объектов: {len(gj['features'])} → {out}")
    if nile:
        print(f"Нил: {nile[0]/1000:.2f} км, азимут {nile[1]:.0f}°, имя «{nile[2]}»")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
