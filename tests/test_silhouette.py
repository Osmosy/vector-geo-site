"""V6: силуэт воды — маска, SVG, острова, сводка. Без сети: покров синтетический."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from geosite import silhouette


def _cover_with_ring(*, radius_deg: float = 0.02, ring_m: float = 500.0, cell_m: float = 10.0,
                     width_m: float = 400.0) -> dict:
    """Покров 4326 вокруг (0, 0): вода кольцом `ring_m..ring_m + width_m`."""
    n = int(2 * radius_deg * 111320.0 / cell_m)
    arr = np.zeros((n, n), dtype="uint8")
    xs = (np.arange(n) + 0.5) * cell_m - n * cell_m / 2.0
    ys = n * cell_m / 2.0 - (np.arange(n) + 0.5) * cell_m
    dist = np.hypot(xs[None, :], ys[:, None])
    ring = (dist >= ring_m) & (dist <= ring_m + width_m)
    arr[ring] = 80                      # класс воды WorldCover
    arr[~ring & (dist < ring_m)] = 50   # застройка внутри — суша
    arr[(dist > ring_m + width_m)] = 50
    top = radius_deg
    left = -radius_deg
    transform = (cell_m / 111320.0, 0.0, left, 0.0, -cell_m / 111320.0, top)
    return {"array": arr, "transform": transform, "tile": "synthetic", "cached": True}


def test_water_mask_from_cover_marks_ring():
    """Кольцо 500–900 м в окне 10 км занимает малую долю — проверяем не долю, а место."""
    import numpy as np

    sem = silhouette.build(0.0, 0.0, 10.0, cover=_cover_with_ring(), offline=True)
    assert sem is not None
    share = sem.water.mean()
    assert 0.001 < share < 0.05, share
    half = sem.n // 2
    centre = (half, half)
    ring_cell = (half, half + int(700.0 / sem.cell_m))
    assert not sem.water[centre], "в центре кольца суша"
    assert sem.water[ring_cell], "на 700 м от центра — вода"


def test_island_inside_ring_is_found():
    sem = silhouette.build(0.0, 0.0, 10.0, cover=_cover_with_ring(), offline=True)
    assert sem.islands, "суша внутри кольца воды — остров"
    biggest = max(sem.islands, key=lambda i: i.area_km2)
    assert biggest.area_km2 > 0.3
    assert biggest.site_inside is True


def test_artifacts_are_written(tmp_path):
    sem = silhouette.build(0.0, 0.0, 10.0, cover=_cover_with_ring(), offline=True)
    summary = silhouette.write_all(sem, tmp_path, title="Синтетика")
    for name in ("water_mask.tif", "silhouette.svg", "islands.geojson", "silhouette.json"):
        assert (tmp_path / name).exists(), name
    # SVG обязан быть валидным XML: QGIS и браузер молча не откроют битый
    root = ET.parse(tmp_path / "silhouette.svg").getroot()
    assert root.tag.endswith("svg")
    geo = json.loads((tmp_path / "islands.geojson").read_text())
    assert geo["type"] == "FeatureCollection" and geo["features"]
    if summary["islands"]:
        import rasterio

        with rasterio.open(tmp_path / "water_mask.tif") as ds:
            assert ds.count == 1
            assert ds.crs is not None
            band = ds.read(1)
        assert set(np.unique(band)).issubset({0, 1})


def test_radius_must_be_from_list():
    with pytest.raises(ValueError):
        silhouette.build(0.0, 0.0, 15.0, cover=_cover_with_ring(), offline=True)


def test_single_source_says_unknown_agreement():
    sem = silhouette.build(0.0, 0.0, 10.0, cover=_cover_with_ring(), offline=True)
    assert sem.sources and sem.agree is None, "при одном источнике согласие — «нечем подтвердить»"


def _square(cx: float, cy: float, half: float) -> list[tuple[float, float]]:
    return [(cx - half, cy - half), (cx + half, cy - half),
            (cx + half, cy + half), (cx - half, cy + half), (cx - half, cy - half)]


def test_small_radii_are_allowed():
    """Окна 2 и 5 км — для формы 湖蕩聚砂 (окно текста 1,4 км)."""
    for radius in (2.0, 5.0):
        sem = silhouette.build(0.0, 0.0, radius, cover=_cover_with_ring(), offline=True)
        assert sem is not None and sem.radius_km == radius


def test_osm_holes_are_land():
    """Дыра мультиполигона — суша: остров внутри озера остаётся островом и в маске силуэта."""
    from geosite.water import Feature

    outer, inner = _square(0.0, 0.0, 0.01), _square(0.0, 0.0, 0.003)
    feature = Feature(1, "way", "Озеро с островом", "lake", {}, outer, True, "area",
                      holes=[inner])
    sem = silhouette.build(0.0, 0.0, 2.0, cell_m=30.0, features=[feature], offline=True)
    assert sem is not None and sem.primary == "osm" and sem.rule == "single_source"
    centre = sem.n // 2
    assert not sem.water[centre, centre], "в центре дыры — суша"
    assert sem.water[centre, centre + int(700.0 / sem.cell_m)], "в кольце озера — вода"


def test_cell_below_ten_takes_osm_as_primary():
    """Шаг < 10 м: WorldCover 10 м растягивается — решает OSM, WorldCover только проверка."""
    from geosite.water import Feature

    feature = Feature(2, "way", "Пруд", "lake", {}, _square(0.0, 0.004, 0.0005), True, "area")
    cover = _cover_with_ring()
    at10 = silhouette.build(0.0, 0.0, 2.0, cell_m=10.0, cover=cover, features=[feature],
                            offline=True)
    at5 = silhouette.build(0.0, 0.0, 2.0, cell_m=5.0, cover=cover, features=[feature],
                           offline=True)
    assert at10 is not None and at5 is not None
    assert at10.rule == "agree_half" and at10.primary == "agree"
    assert at5.rule == "osm_primary_worldcover_check" and at5.primary == "osm"
    assert at5.agree is not None and 0.0 < at5.agree < 1.0

    def water_at(sem, dist_m: float) -> bool:
        return bool(sem.water[sem.n // 2, sem.n // 2 + int(dist_m / sem.cell_m)])

    # кольцо WorldCover на 700 м: при 10 м оно вода, при 5 м решает OSM — там его нет
    assert water_at(at10, 700.0) is True
    assert water_at(at5, 700.0) is False


def test_sea_polygons_from_way_and_relation():
    """Море в OSM: замкнутый way natural=bay и отношение-мультиполигон собираются в площадь."""
    outer = _square(0.0, 0.0, 0.004)
    way_payload = {"elements": [{
        "type": "way", "id": 10, "tags": {"natural": "bay", "name": "Test Bay"},
        "geometry": [{"lon": x, "lat": y} for x, y in outer]}]}
    polys = silhouette.sea_polygons_from_payload(way_payload, lat=0.0, lon=0.0, radius_m=2000)
    assert len(polys) == 1 and len(polys[0][0]) == len(outer)

    a, b, c, d = (-0.004, -0.004), (0.004, -0.004), (0.004, 0.004), (-0.004, 0.004)
    relation = {"elements": [{
        "type": "relation", "id": 20,
        "tags": {"type": "multipolygon", "natural": "bay", "name": "Test Bay"},
        "members": [
            {"type": "way", "ref": 1, "role": "outer",
             "geometry": [{"lon": p[0], "lat": p[1]} for p in (a, b, c)]},
            {"type": "way", "ref": 2, "role": "outer",
             "geometry": [{"lon": p[0], "lat": p[1]} for p in (c, d, a)]},
        ]}]}
    rel_polys = silhouette.sea_polygons_from_payload(relation, lat=0.0, lon=0.0, radius_m=2000)
    assert rel_polys, "мультиполигон залива собирается в площадь"
    sem = silhouette.build(0.0, 0.0, 2.0, cell_m=30.0, sea_polygons=rel_polys, offline=True)
    assert sem is not None and bool(sem.water[sem.n // 2, sem.n // 2]) is True
