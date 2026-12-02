"""Крупные дороги в 16 км вокруг точки → roads25.geojson рядом с пакетом (R7).

Только motorway / trunk / primary: на ландшафтной карте мелкие классы не читаются
и превращают подложку в паутину. Overpass часто отвечает 502 — скрипт повторяет
запрос на втором зеркале и не падает, если оба заняты.

Про зеркала: `overpass.osm.ch` — экстракт **только Швейцарии** (Берн: 435 primary,
Гиза: 0), как запасной источник он не годится, хотя сам сайт osm.ch работает.
Если оба зеркала недоступны — `scripts/roads_from_pbf.py`, но помнить: PBF-фильтр
идёт по квадрату, Overpass `around` — по кругу, поэтому PBF даёт больше линий
(1586 против 1349 при радиусе 16 км).
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

QUERY = """[out:json][timeout:200];
way(around:{r},{lat},{lon})["highway"~"^(motorway|trunk|primary)$"];
out geom;"""

HOSTS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter")


def fetch(lat: float, lon: float, radius_m: int) -> dict | None:
    body = urllib.parse.urlencode({"data": QUERY.format(r=radius_m, lat=lat, lon=lon)}).encode()
    for host in HOSTS:
        req = urllib.request.Request(host, data=body,
                                     headers={"User-Agent": "hermes-geo/1.0",
                                              "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=260) as r:
                return json.loads(r.read().decode())
        except Exception as exc:                     # 502, таймаут, лимит — пробуем зеркало
            print(f"{host}: {type(exc).__name__}", file=sys.stderr)
    return None


def main(argv: list[str]) -> int:
    pack_dir = Path(argv[1] if len(argv) > 1 else "out/giza-khufu-north")
    radius_m = int(argv[2]) if len(argv) > 2 else 16_000
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    lat, lon = pack["site"]["lat"], pack["site"]["lon"]
    raw = fetch(lat, lon, radius_m)
    if raw is None:
        print("Overpass недоступен: дороги не собраны, roads25.geojson не записан", file=sys.stderr)
        return 1
    feats = []
    for e in raw.get("elements") or []:
        pts = e.get("geometry") or []
        if len(pts) < 2:
            continue
        tags = e.get("tags") or {}
        feats.append({"type": "Feature",
                      "properties": {"kind": "road", "class": tags.get("highway"),
                                     "name": tags.get("name")},
                      "geometry": {"type": "LineString",
                                   "coordinates": [[c["lon"], c["lat"]] for c in pts]}})
    out = pack_dir / "roads25.geojson"
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats,
                               "metadata": {"radius_m": radius_m,
                                            "query": "highway=motorway|trunk|primary",
                                            "source": "OpenStreetMap via Overpass API",
                                            "licence": "ODbL 1.0"}}, ensure_ascii=False), encoding="utf-8")
    print(f"дорог: {len(feats)} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
