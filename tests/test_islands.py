"""V5: острова — синтетика и инвариант I-16.

Вода ставится прямоугольниками: так видно, что остров — это связная суша, чей периметр граничит
с водой, а не «дырка в данных». Проверяются случаи из приёмки: кольцо воды даёт остров,
полуостров — нет, две суши в кольце дают два острова, узкий канал помечает разрез, вытянутый
остров даёт elongation > 2.
"""

from __future__ import annotations

from geosite import islands as isl
from geosite.water import Feature

M_PER_DEG_LAT = 110574.0
M_PER_DEG_LON = 111320.0


def _band(x0: float, y0: float, x1: float, y1: float) -> Feature:
    """Полоса воды по метрам от точки (0, 0)."""
    lon0, lon1 = x0 / M_PER_DEG_LON, x1 / M_PER_DEG_LON
    lat0, lat1 = y0 / M_PER_DEG_LAT, y1 / M_PER_DEG_LAT
    return Feature(osm_id=1, osm_type="way", name=None, kind="lake", coords=[
        (lon0, lat0), (lon1, lat0), (lon1, lat1), (lon0, lat1), (lon0, lat0),
    ], closed=True, geom="area")


def _frame(gap_right: bool = False) -> list[Feature]:
    """Водяное кольцо: полосы 500–900 м по всем сторонам, внутри суша 1000 × 1000 м."""
    out = [_band(-900, 500, 900, 900), _band(-900, -900, 900, -500)]
    out.append(_band(-900, -900, -500, 900))
    if not gap_right:
        out.append(_band(500, -900, 900, 900))
    return out


def test_water_ring_makes_an_island():
    found = isl.islands(_frame(), lat=0.0, lon=0.0, crs=32631, radius_m=2000.0)
    assert len(found) == 1, [i.area_km2 for i in found]
    island = found[0]
    assert island.area_km2 > 0.8
    assert island.site_inside is True
    # в озере роли из V5 нет: ring_of говорит, какая вода вокруг
    assert island.role_hint in (None, "in_channel", "at_mouth", "offshore")


def test_peninsula_is_not_an_island():
    found = isl.islands(_frame(gap_right=True), lat=0.0, lon=0.0, crs=32631, radius_m=2000.0)
    assert found == [], "полуостров не должен считаться островом"


def test_two_islands_are_two():
    water = _frame()
    water.append(_band(-40, -900, 40, 900))          # перемычка воды поперёк суши
    found = isl.islands(water, lat=0.0, lon=0.0, crs=32631, radius_m=2000.0)
    assert len(found) == 2, [i.area_km2 for i in found]


def test_narrow_canal_marks_artificial_cut():
    """Канал уже 15 м на сетке 30 м не виден: для этого случая берём ячейку 10 м."""
    water = _frame()
    water.append(_band(-6, -900, 6, 900))            # канал около 12 м
    found = isl.islands(water, lat=0.0, lon=0.0, crs=32631, radius_m=2000.0, cell_m=10.0)
    assert len(found) == 2, [i.channel_width_m for i in found]
    cut = [i for i in found if i.artificial_cut]
    assert cut, [i.channel_width_m for i in found]
    assert cut[0].channel_width_m is not None and cut[0].channel_width_m <= 15.0


def test_elongation_of_long_island():
    water = [_band(-1700, 150, 1700, 900), _band(-1700, -900, 1700, -150),
             _band(-1700, -900, -1500, 900), _band(1500, -900, 1700, 900)]
    found = isl.islands(water, lat=0.0, lon=0.0, crs=32631, radius_m=2500.0)
    assert len(found) == 1, [i.area_km2 for i in found]
    assert found[0].elongation > 2.0, found[0].elongation
    assert 0.0 <= found[0].axis_azimuth_deg <= 180.0


def test_no_water_no_islands():
    assert isl.islands([], lat=0.0, lon=0.0, crs=32631, radius_m=1000.0) == []


def test_island_name_from_osm_place():
    found = isl.islands(_frame(), lat=0.0, lon=0.0, crs=32631, radius_m=2000.0,
                        names={"0.0,0.0": "Тестовый"})
    assert found and found[0].name == "Тестовый"
