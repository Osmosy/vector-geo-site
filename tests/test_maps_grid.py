"""Карты и QGIS: местная сетка aeqd, охват растра, поправка сходимости (issue #86, ревью #88)."""

from __future__ import annotations

import json
import math

import pytest

from geosite import cartography, geo, gridframe, qgis_project


def _pack(tmp_path, *, lat=51.5138, lon=-0.0984, utm=32630, kind="aeqd", crs=None):
    crs = crs or "+proj=aeqd +lat_0=51.5138 +lon_0=-0.0984 +datum=WGS84 +units=m +no_defs"
    pack = {"schema": "site_pack/2",
            "site": {"lat": lat, "lon": lon, "elev_m": 26.3, "utm_epsg": utm,
                     "grid_crs": crs, "grid_crs_kind": kind},
            "orientation": {"facing_true_deg": 135.0},
            "files": {"dtm": {"source": "test", "kind": "dtm", "resolution_m": 90.0,
                              "source_resolution_m": 30.0}},
            "sectors": [{"mountain": "申", "from_deg": 232.5, "to_deg": 247.5,
                         "rings": [{"r_km": [0.0, 2.0], "max_rel_elev_m": 10.0}]}],
            "four_spirits": {}}
    (tmp_path / "site_pack.json").write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
    return pack


def test_map_relief_is_aeqd_and_cropped_to_frame(tmp_path, monkeypatch) -> None:
    """Ревью #88: карта всегда в aeqd (иначе Гиза повёрнута на 0,93°), и растр основной
    карты — ровно ±9 км, а не 25 км, сжатые в рамку 9 км; врезка — 25 км."""
    _pack(tmp_path, lat=29.979098, lon=31.134238, utm=32636, kind="utm", crs="EPSG:32636")
    calls = []

    def fake_grid(lat, lon, *, crs, radius_km, resolution_m=30.0):
        import numpy as np
        from affine import Affine

        from geosite.dem import DemGrid

        calls.append((str(crs), float(radius_km)))
        n = int(round(2 * radius_km * 1000 / resolution_m))
        data = np.zeros((n, n), dtype="float32")
        g = DemGrid(data, Affine(resolution_m, 0, -radius_km * 1000, 0, -resolution_m, radius_km * 1000),
                    str(crs), resolution_m)
        g.kind = "dtm"
        return g, {"source": "тест", "name": "тест", "kind": "dtm", "resolution_m": resolution_m}

    monkeypatch.setattr("geosite.dtm.grid", fake_grid)
    try:
        cartography.render(tmp_path, mode="landscape", out_svg=tmp_path / "m.svg")
    except SystemExit:
        pass
    assert calls and all(c.startswith("+proj=aeqd") for c, _ in calls)
    assert calls[0][1] == pytest.approx(9.0)          # основная карта — свой охват
    assert calls[1][1] == pytest.approx(25.0)         # врезка — 25 км


def test_qgis_crs_is_grid_crs(tmp_path) -> None:
    pack = _pack(tmp_path)
    crs = qgis_project._crs_of(pack)
    assert "aeqd" in crs.to_proj4()
    crs_giza = qgis_project._crs_of({"site": {"utm_epsg": 32636, "grid_crs": "EPSG:32636",
                                               "lat": 30.0, "lon": 31.0}})
    assert crs_giza.to_epsg() == 32636


def test_qgis_azimuth_point_subtracts_convergence() -> None:
    """Ревью #88, п. 3: в UTM истинный азимут 0° — это −γ в сетке (Гиза: γ ≈ −0,93°)."""
    conv = gridframe.convergence_deg(29.979098, 31.134238, "EPSG:32636")
    assert conv < -0.5
    x, y = qgis_project._azimuth_point(0.0, 0.0, 0.0, 1000.0, conv=conv)
    assert x == pytest.approx(-1000.0 * math.sin(math.radians(conv)), abs=1e-6)
    assert y == pytest.approx(1000.0 * math.cos(math.radians(conv)), abs=1e-6)


def test_sector_sides_follow_center_azimuth() -> None:
    """Ревью #88, п. 4: 丑 (30°) — СВ, а не С; 甲 (75°) — В; 壬 (345°) — С."""
    for name, side in (("丑", "СВ"), ("甲", "В"), ("辰", "ЮВ"), ("丙", "Ю"),
                       ("未", "ЮЗ"), ("庚", "З"), ("戌", "СЗ"), ("壬", "С")):
        assert geo.side8(geo.mountain_center(name)) == side, name


def test_relief_image_is_placed_at_true_scale(tmp_path, monkeypatch) -> None:
    """Ревью #88 (2-й заход): растр с запасом 2 % не сжимается в рамку — холм в 5 км
    стоит на 5 км по линейке (раньше 4,90). Проверяем по числам в самом SVG."""
    import math
    import re

    import numpy as np
    from affine import Affine
    from pyproj import Transformer

    from geosite import geo
    from geosite.dem import DemGrid

    lat0, lon0 = 29.979098, 31.134238
    crs = geo.AEQD.format(lat=lat0, lon=lon0)
    _pack(tmp_path, lat=lat0, lon=lon0, utm=32636, kind="aeqd", crs=crs)
    x0, y0 = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon0, lat0)

    def fake_grid(lat, lon, *, crs, radius_km, resolution_m=30.0):
        half = radius_km * 1000.0 * 1.02                      # запас 2 %, как в dtm.target_grid
        size = int(math.ceil(2.0 * half / resolution_m))
        tr = Affine(resolution_m, 0.0, x0 - size * resolution_m / 2.0,
                    0.0, -resolution_m, y0 + size * resolution_m / 2.0)
        data = np.zeros((size, size), dtype="float32")
        col, row = ~tr @ (x0 + 5000.0, y0)                   # холм в 5 км к востоку
        data[int(row), int(col)] = 50.0
        g = DemGrid(data, tr, str(crs), resolution_m)
        g.kind = "dtm"
        return g, {"source": "тест", "name": "тест", "kind": "dtm", "resolution_m": resolution_m}

    monkeypatch.setattr("geosite.dtm.grid", fake_grid)
    out = tmp_path / "map.svg"
    try:
        cartography.render(tmp_path, mode="landscape", out_svg=out)
    except SystemExit:
        pass
    svg = out.read_text(encoding="utf-8")
    m = re.search(r'<image x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"', svg)
    assert m, "нет растра в SVG"
    img_x, _, img_w, _ = map(float, m.groups())
    # размеры кадра — как в render(): pad_side=50, gap=26, врезка 30 % от (width-2*50-26)/1.30
    inner = 1040 - 2 * 50 - 26
    plot = inner - inner * 0.30 / 1.30
    hill_svg_x = img_x + (0.5 + 0.5) / 1.0                 # заполняется ниже
    # столбец холма: (x0+5000 − левая граница растра) / ячейка = (half + 5000)/res
    half = 9000.0 * 1.02
    cols = int(math.ceil(2.0 * half / 30.0))
    col = (half + 5000.0) / 30.0
    hill_svg_x = img_x + (col + 0.5) / cols * img_w
    expected = 50 + plot * (5000.0 + 9000.0) / 18000.0
    assert img_w > plot                                    # растр больше рамки, не сжат
    assert abs(hill_svg_x - expected) < 1.5, (hill_svg_x, expected)


def test_inset_caption_sums_lengths_by_river_name() -> None:
    """Ревью #88: подпись врезки — главная река по сумме длин всех кусков имени.

    В Гизе кусков Нила много (183), а рукав Дамьетта длиннее любого отдельного куска —
    если брать самый длинный кусок, под врезкой окажется «Дамьеттское русло».
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    water = cartography._features(root / "examples" / "giza-khufu", ("water25.geojson", "water.geojson"))
    assert cartography._inset_caption(water) == "Нил"


def test_vein_line_on_map_matches_pack_length(tmp_path) -> None:
    """Ревью #90: линия жилы на карте — путь из пакета, её длина совпадает с подписью (±2 %)."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "map.svg"
    cartography.render(root / "examples" / "giza-khufu", mode="landscape", radius_km=9.0,
                       out_svg=out, width=1040)
    svg = out.read_text(encoding="utf-8")
    m = re.search(r'<g id="layer-vein">\s*<path d="([^"]+)"', svg)
    assert m, "нет линии жилы"
    pts = [(float(a), float(b)) for a, b in re.findall(r"[ML](-?[\d.]+),(-?[\d.]+)", m.group(1))]
    px = sum(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]))
    clip = re.search(r'<clipPath id="plot[^"]*"><rect x="[\d.]+" y="[\d.]+" width="([\d.]+)"', svg)
    assert clip, "нет рамки карты"
    plot = float(clip.group(1))
    km = px * (2 * 9000.0 / plot) / 1000.0
    label = re.search(r"龍 ([\d,]+) км", svg)
    assert label, "нет подписи жилы"
    assert abs(km - float(label.group(1).replace(",", "."))) / 9.0 < 0.02, (km, label.group(1))
