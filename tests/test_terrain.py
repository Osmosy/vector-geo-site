"""Рельеф на синтетических сетках: уклон, экспозиция, горы, духи, жила."""

import math

import numpy as np
import pytest
from affine import Affine

from geosite import geo, terrain
from geosite.dem import DemGrid


def flat_grid(value: float = 100.0, n: int = 201, res: float = 100.0) -> DemGrid:
    data = np.full((n, n), value, dtype="float32")
    return DemGrid(data, Affine(res, 0, 0, 0, -res, n * res), "EPSG:32630", res)


def grid_from_height(fn, n: int = 201, res: float = 100.0) -> DemGrid:
    xs = (np.arange(n) + 0.5) * res
    ys = (n - np.arange(n) - 0.5) * res
    xx, yy = np.meshgrid(xs, ys)
    return DemGrid(fn(xx, yy).astype("float32"), Affine(res, 0, 0, 0, -res, n * res), "EPSG:32630", res)


def test_slope_and_aspect_on_plane_falling_south():
    # высота падает к югу (y уменьшается) → склон смотрит на юг, 180°
    g = grid_from_height(lambda x, y: 300 + 0.2 * y, n=41, res=100.0)
    slope, aspect = terrain.gradient(g)
    mid = (20, 20)
    assert slope[mid] == pytest.approx(math.degrees(math.atan(0.2)), abs=0.5)
    assert aspect[mid] == pytest.approx(180.0, abs=1.0)


def test_sector_picks_single_hill():
    res, n = 100.0, 401
    cx, cy = n * res / 2, n * res / 2
    g = grid_from_height(lambda x, y: 100 + 60 * np.exp(-((x - cx) ** 2 + (y - cy - 3000) ** 2) / (2 * 800 ** 2)),
                         n=n, res=res)
    frame = terrain.polar_frame(g, cx, cy)
    z0 = g.point_value(cx, cy)
    sectors = {s.name: s for s in terrain.mountain_sectors(g, frame, z0)}
    north = sectors["子"].rings[2]
    south = sectors["午"].rings[2]
    assert north["max_rel_elev_m"] > 50
    assert south["max_rel_elev_m"] < 2


def test_four_spirits_follow_axis_not_cardinal():
    res, n = 200.0, 401
    cx, cy = n * res / 2, n * res / 2
    # холм на востоке от точки
    g = grid_from_height(lambda x, y: 100 + 80 * np.exp(-((x - cx - 3000) ** 2 + (y - cy) ** 2) / (2 * 1000 ** 2)),
                         n=n, res=res)
    frame = terrain.polar_frame(g, cx, cy)
    z0 = g.point_value(cx, cy)
    # фасад на север: слева (запад) — дракон, справа (восток) — тигр
    sp = terrain.four_spirits(g, frame, z0, facing_deg=0.0, meso_km=8.0)
    assert sp["right"]["rel_elev_m"] > 50      # тигр справа = восток
    assert sp["left"]["rel_elev_m"] < 5      # дракон слева = запад, там плоско
    # фасад на юг: слева уже восток → дракон высокий
    sp2 = terrain.four_spirits(g, frame, z0, facing_deg=180.0, meso_km=8.0)
    assert sp2["left"]["rel_elev_m"] > 50
    assert sp2["left_vs_right"] > 40


def test_spirit_azimuth_points_to_hill():
    """Ревью #94: у стража пишется азимут САМОЙ ВЫСОКОЙ точки сектора, а не ось."""
    res, n = 200.0, 401
    cx, cy = n * res / 2, n * res / 2
    # холм в 30° от оси фасада (север): x = +sin30·3 км, y = +cos30·3 км
    hx, hy = cx + 3000 * np.sin(np.radians(30)), cy + 3000 * np.cos(np.radians(30))
    g = grid_from_height(lambda x, y: 100 + 80 * np.exp(-((x - hx) ** 2 + (y - hy) ** 2) / (2 * 1000 ** 2)),
                         n=n, res=res)
    frame = terrain.polar_frame(g, cx, cy)
    z0 = g.point_value(cx, cy)
    sp = terrain.four_spirits(g, frame, z0, facing_deg=0.0, meso_km=8.0)
    front = sp["front"]
    assert abs(front["rel_elev_m"]) > 50
    assert abs(front["azimuth_deg"] - 30.0) < 3.0, front
    assert abs(front["dist_km"] - 3.0) < 0.6, front
    # подпись ставится по азимуту (30°), а не по оси (0°)
    assert abs(front["azimuth_deg"]) > 20


def test_dragon_vein_climbs_cone_to_peak():
    res, n = 200.0, 401
    cx, cy = n * res / 2, n * res / 2
    peak_x, peak_y = cx + 6000, cy + 6000
    g = grid_from_height(lambda x, y: 100 + 150 * np.exp(-((x - peak_x) ** 2 + (y - peak_y) ** 2) / (2 * 3000 ** 2)),
                         n=n, res=res)
    z0 = g.point_value(cx, cy)
    vein = terrain.dragon_vein(g, cx, cy, z0, max_km=30)
    assert vein.length_km > 3
    assert vein.drop_m > 50
    px, py = vein.path[-1]
    assert math.hypot(px - peak_x, py - peak_y) < 3000     # пришёл в окрестность вершины


def test_dragon_vein_on_gentle_cone_goes_straight_to_peak():
    """Ревью: на пологом конусе длина равна расстоянию до вершины, изгибов нет."""
    res, n = 200.0, 401
    cx, cy = n * res / 2, n * res / 2
    peak_x, peak_y = cx + 3000, cy
    g = grid_from_height(lambda x, y: 100 + 40 * np.exp(-((x - peak_x) ** 2 + (y - peak_y) ** 2) / (2 * 2500 ** 2)),
                         n=n, res=res)
    z0 = g.point_value(cx, cy)
    vein = terrain.dragon_vein(g, cx, cy, z0, max_km=30)
    px, py = vein.path[-1]
    dist_km = math.hypot(px - cx, py - cy) / 1000.0
    assert vein.bends == 0
    assert abs(vein.length_km - dist_km) < 0.25 * max(dist_km, 1.0)
    assert math.hypot(px - peak_x, py - peak_y) < 1000


def test_dragon_vein_does_not_overshoot_and_turn_back():
    """Ревью #94: вершина на 1500 м — шаг 2 км не перелетает её (Лондон: 8,5, не 9,5 км)."""
    res, n = 100.0, 401
    cx, cy = n * res / 2, n * res / 2
    px, py = cx + 1500, cy
    g = grid_from_height(lambda x, y: 100 + 80 * np.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * 700 ** 2))
                         + 0.002 * (x - cx), n=n, res=res)
    z0 = g.point_value(cx, cy)
    vein = terrain.dragon_vein(g, cx, cy, z0, max_km=30)
    ex, ey = vein.path[-1]
    assert abs(ex - px) < 60 and abs(ey - py) < 60, vein.path
    assert abs(vein.length_km - 1.5) < 0.08, vein.length_km
    # без дробления было бы 2 км на север-восток и 0,5 назад (2,5 км) — см. историю
    assert vein.length_km < 1.8


def test_dragon_vein_does_not_wander_on_flat():
    g = flat_grid(50.0, n=201, res=100.0)
    vein = terrain.dragon_vein(g, 10_000, 10_000, 50.0, max_km=10)
    assert vein.length_km == 0.0          # вверх некуда — пути нет
    assert vein.drop_m == 0.0


def test_point_description_shapes():
    g = grid_from_height(lambda x, y: 100 + 0.0005 * x, n=201, res=100.0)
    d = terrain.point_description(g, 10_000, 10_000)
    assert d["slope_deg"] is not None
    assert d["shape"] in {"склон", "гребень", "низина", "плоско / уступ"}


def test_sectors_are_deterministic():
    g = grid_from_height(lambda x, y: 100 + 40 * np.sin(x / 2000) * np.cos(y / 3000), n=401, res=100.0)
    cx = cy = 20_000
    runs = []
    for _ in range(2):
        frame = terrain.polar_frame(g, cx, cy)
        z0 = g.point_value(cx, cy)
        runs.append([(s.name, r["max_rel_elev_m"]) for s in terrain.mountain_sectors(g, frame, z0) for r in s.rings])
    assert runs[0] == runs[1]


def test_curvature_drop_values():
    """E-064: поправка на кривизну с преломлением — 4 м на 8 км, 61 м на 30, 171 м на 50."""
    assert geo.curvature_drop_m(0.0) == 0.0
    assert geo.curvature_drop_m(8_000.0) == pytest.approx(4.4, abs=0.1)
    assert geo.curvature_drop_m(30_000.0) == pytest.approx(61.5, abs=0.5)
    assert geo.curvature_drop_m(50_000.0) == pytest.approx(170.7, abs=0.5)


def test_far_mountain_horizon_accounts_for_curvature():
    """Гора 500 м в 49 км видна под 0,39°, а не 0,58°; её отметка не меняется."""
    res, n = 1000.0, 121
    g = flat_grid(0.0, n=n, res=res)
    mid = n // 2
    g.data[mid - 49, mid] = 500.0            # 49 км к северу: внутри кольца 8–50 км
    x0 = y0 = (mid + 0.5) * res
    frame = terrain.polar_frame(g, x0, y0, offset_deg=0.0)
    ring = terrain.mountain_sectors(g, frame, 0.0)[0].rings[3]
    dist = 49_000.0
    expected = math.degrees(math.atan((500.0 - terrain.EYE_M - geo.curvature_drop_m(dist)) / dist))
    assert ring["horizon_deg"] == pytest.approx(expected, abs=0.01)
    assert 0.35 < ring["horizon_deg"] < 0.42
    assert ring["max_rel_elev_m"] == 500.0, "разность отметок кривизной не правится"
