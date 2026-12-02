"""Крупные дороги из PBF (Geofabrik) → roads25.geojson рядом с пакетом (R7).

Запасной путь, когда Overpass отвечает 502: скачивается страновой экстракт
(египетский ~171 МБ), из него берутся только motorway/trunk/primary в нужном
радиусе. Квадрат bbox шире круга `around`: при R = 16 км выходит 1586 линий
против 1349 у Overpass — это не расхождение данных, а разная форма области. Требует `osmium` (`uv pip install --python .venv/bin/python osmium`).
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import osmium

KEEP = {"motorway", "trunk", "primary"}


def main(argv: list[str]) -> int:
    pack_dir = Path(argv[1] if len(argv) > 1 else "out/giza-khufu-north")
    pbf = Path(argv[2] if len(argv) > 2 else "/tmp/egypt.osm.pbf")
    radius = float(argv[3]) if len(argv) > 3 else 16_000.0

    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    lat0, lon0 = pack["site"]["lat"], pack["site"]["lon"]
    dlat = radius / 111_320
    dlon = radius / (111_320 * math.cos(math.radians(lat0)))

    feats: list[dict] = []

    class Roads(osmium.SimpleHandler):
        def way(self, w):
            hw = w.tags.get("highway")
            if hw not in KEEP:
                return
            inside, coords = False, []
            for n in w.nodes:
                if not n.location.valid():
                    continue
                lon, lat = n.location.lon, n.location.lat
                if lat0 - dlat <= lat <= lat0 + dlat and lon0 - dlon <= lon <= lon0 + dlon:
                    inside = True
                coords.append([round(lon, 6), round(lat, 6)])
            if not inside or len(coords) < 2:
                return
            feats.append({"type": "Feature",
                          "properties": {"kind": "road", "class": hw,
                                         "name": w.tags.get("name"), "ref": w.tags.get("ref")},
                          "geometry": {"type": "LineString", "coordinates": coords}})

    Roads().apply_file(str(pbf), locations=True)
    out = pack_dir / "roads25.geojson"
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats,
                               "metadata": {"radius_m": int(radius),
                                            "query": "highway=motorway|trunk|primary",
                                            "source": f"OpenStreetMap via {pbf.name} (фильтр по bbox)",
                                            "licence": "ODbL 1.0"}}, ensure_ascii=False),
                   encoding="utf-8")
    kinds = collections.Counter(f["properties"]["class"] for f in feats)
    print(f"дорог: {len(feats)} {dict(kinds)} → {out} ({out.stat().st_size // 1024} КБ)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
