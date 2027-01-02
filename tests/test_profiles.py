"""Профили по осям 坐向 и 龍虎 (блок А): синтетический рельеф и пороги."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from geosite import dem, profiles

REPO = Path(__file__).resolve().parents[1]
LAT, LON = 30.0, 31.0
from pyproj import Transformer as _Tr  # noqa: E402

X0, Y0 = _Tr.from_crs("EPSG:4326", "EPSG:32636", always_xy=True).transform(LON, LAT)


def make_grid(slope_x: float = 0.0, slope_y: float = 0.0, *, half_km: float = 2.0,
              res: float = 30.0) -> dem.DemGrid:
    n = int(2 * half_km * 1000 / res) + 2
    ys, xs = np.mgrid[0:n, 0:n]
    x = X0 - half_km * 1000 + (xs + 0.5) * res      # центры ячеек
    y = Y0 + half_km * 1000 - (ys + 0.5) * res
    data = (x - X0) * slope_x + (y - Y0) * slope_y + 50.0
    transform = Affine(res, 0.0, X0 - half_km * 1000, 0.0, -res, Y0 + half_km * 1000)
    return dem.DemGrid(data=data, transform=transform, crs="EPSG:32636", resolution_m=res)


def make_pack(tmp: Path, *, facing: float | None, grid_kw: dict | None = None,
              source_res: float = 30.0, built: float = 0.0,
              four_spirits: float | None = None) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    pack = {
        "schema": "site_pack/2",
        "site": {"lat": LAT, "lon": LON, "elev_m": 50.0, "utm_epsg": 32636,
                 "grid_crs_kind": "utm", "convergence_deg": 0.0},
        "orientation": {"facing_true_deg": facing, "facing_mountain": "子" if facing == 0 else None,
                        "sitting_mountain": "午" if facing == 0 else None,
                        "source": "user_compass", "confidence": "high"},
        "files": {"dtm": {"source": "gedtm30", "kind": "dtm", "resolution_m": 90.0,
                          "source_resolution_m": source_res,
                          "license": "CC BY 4.0", "vertical_datum": "EGM2008"}},
        "land_cover": {"built": built},
        "four_spirits": {"back": {"rel_elev_m": four_spirits or 0.0, "dist_km": 1.0, "continuity": 1.0}},
        "sectors": [],
    }
    (tmp / "site_pack.json").write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
    return tmp


def test_facing_south_back_rises_front_falls(tmp_path: Path) -> None:
    """Склон: гора на севере. Фасад 180° (юг) → сзади выше, спереди ниже."""
    pack = make_pack(tmp_path, facing=180.0, grid_kw={})
    grid = make_grid(slope_y=0.1)                # к северу выше
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert axis["back_max"]["rel_m"] > 0, "сзади (север) должно быть выше точки"
    assert axis["front_min"]["rel_m"] < 0, "спереди (юг) должно быть ниже точки"
    assert axis["within_noise"] is False


def test_facing_north_signs_flip(tmp_path: Path) -> None:
    pack = make_pack(tmp_path, facing=0.0, grid_kw={})
    grid = make_grid(slope_y=0.1)
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert axis["back_max"]["rel_m"] < 0
    assert axis["front_min"]["rel_m"] > 0


def test_dragon_is_east_for_north_facing(tmp_path: Path) -> None:
    pack = make_pack(tmp_path, facing=180.0)
    specs, _ = profiles.axis_specs(json.loads((pack / "site_pack.json").read_text()))
    dt = next(s for s in specs if s["id"] == "dragon_tiger")
    assert (round(dt["from_deg"]), round(dt["to_deg"])) == (90, 270), "Дракон — восток, Тигр — запад"


def test_dragon_tiger_for_facing_135(tmp_path: Path) -> None:
    pack = make_pack(tmp_path, facing=135.0)
    specs, _ = profiles.axis_specs(json.loads((pack / "site_pack.json").read_text()))
    dt = next(s for s in specs if s["id"] == "dragon_tiger")
    assert (round(dt["from_deg"]), round(dt["to_deg"])) == (45, 225)


def test_flat_surface_is_within_noise(tmp_path: Path) -> None:
    pack = make_pack(tmp_path, facing=180.0)
    grid = make_grid(0.0, 0.0)
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert axis["relief_m"] < block["noise_threshold_m"]
    assert axis["within_noise"] is True


def test_convergence_shifts_sampling_by_its_value(tmp_path: Path) -> None:
    """Сходимость меридианов: сетка берёт азимут true − convergence, не больше 0.1°."""
    pack = make_pack(tmp_path, facing=180.0)
    data = json.loads((pack / "site_pack.json").read_text())
    # наклон на восток: рельеф зависит только от x
    grid = make_grid(slope_x=1.0)
    true_az = 90.0
    conv = 3.0
    prof = profiles.sample_axis(grid, X0, Y0, 50.0, true_az, conv, 1.0, 30.0)
    d = 900.0
    rel = next(r for dist, r in prof if abs(dist - d) < 1e-6)
    assert rel is not None
    # ожидаемое: d·sin(87°) — наклон только по x, сетка берёт азимут true − conv
    expect = d * math.sin(math.radians(true_az - conv))
    assert abs(rel - expect) <= max(2.0, abs(expect) * 0.002), (rel, expect)


def test_thresholds_lidar_and_built(tmp_path: Path) -> None:
    lidar = make_pack(tmp_path / "l", facing=180.0, source_res=1.0)
    t, _ = profiles.noise_threshold(json.loads((lidar / "site_pack.json").read_text()))
    assert t == 0.5
    built_dir = tmp_path / "b"
    built_dir.mkdir()
    built = make_pack(built_dir, facing=180.0, built=0.5)
    t, reason = profiles.noise_threshold(json.loads((built / "site_pack.json").read_text()))
    assert t == 8.0 and "застройк" in reason


def test_profile_sign_agrees_with_guardian(tmp_path: Path) -> None:
    """R1.2: знак профиля сзади и знак стражи 玄武 не противоречат друг другу."""
    pack = make_pack(tmp_path, facing=180.0, four_spirits=40.0)
    grid = make_grid(slope_y=0.1)
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert axis["back_max"]["rel_m"] > 0
    assert json.loads((pack / "site_pack.json").read_text())["four_spirits"]["back"]["rel_elev_m"] > 0


def test_report_prints_noise_caveat(tmp_path: Path) -> None:
    from geosite import report

    pack = make_pack(tmp_path, facing=180.0)
    grid = make_grid(0.0, 0.0)
    block = profiles.build_block(pack, grid, halves=(2.0,))
    (pack / "profiles.json").write_text(json.dumps(block, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out"
    report.build(pack, out, figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "в пределах точности модели, вывода о форме не делать" in html
    assert "3.6. Профили по осям" in html


# ---- правки по ревью #84


def test_tiger_can_be_higher_than_dragon(tmp_path: Path) -> None:
    """Обе стороны сравниваются по максимуму: Тигр может быть выше Дракона."""
    pack = make_pack(tmp_path, facing=180.0)
    grid = make_grid(slope_x=-0.1)         # к западу выше: Тигр (запад) выше Дракона (восток)
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "dragon_tiger")
    assert axis["right_max"]["rel_m"] > axis["left_max"]["rel_m"]
    assert axis["right_max"]["rel_m"] > 0, "у Тигра должен быть максимум, а не минимум"


def test_peak_nearer_than_500m_is_ignored(tmp_path: Path) -> None:
    """Вершина ищется дальше 500 м: склон под самой точкой о тыле не говорит."""
    pack = make_pack(tmp_path, facing=180.0)
    grid = make_grid(slope_y=0.01)
    # шип в 300 м к югу (за точкой) выше всего, что есть дальше 500 м
    n = int(2 * 2.0 * 1000 / 30) + 2
    r0 = int((Y0 + 2000 - Y0 + 300) / 30)   # строка, соответствующая y0 - 300 м ... ниже пересчитаем
    ys, xs = np.mgrid[0:n, 0:n]
    y = Y0 + 2000 - (ys + 0.5) * 30
    x = X0 - 2000 + (xs + 0.5) * 30
    data = grid.data.copy()
    data[np.hypot(x - X0, y - Y0 - (-300)) < 120] += 80.0   # шип на 300 м к югу
    grid = dem.DemGrid(data=data, transform=grid.transform, crs=grid.crs, resolution_m=30.0)
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert axis["back_max"]["dist_m"] >= 500, axis["back_max"]


def test_zero_is_reference_elevation_not_raw_point(tmp_path: Path) -> None:
    """Отсчёт от опорной высоты (как у стражей), сырая точка пишется отдельно."""
    pack = make_pack(tmp_path, facing=180.0)
    data = json.loads((pack / "site_pack.json").read_text())
    data["site"]["elev_m"] = 30.0            # опорная ниже сырой точки (след сооружения)
    (pack / "site_pack.json").write_text(json.dumps(data), encoding="utf-8")
    grid = make_grid(0.0, 0.0)               # ровная земля 50 м
    block = profiles.build_block(pack, grid, halves=(2.0,))
    assert block["point_elev_m"] == 50.0
    assert block["reference_elev_m"] == 30.0
    axis = block["axes"][0]
    rel = next(r for d, r in axis["_profile"] if d == -1500)
    assert rel is not None and abs(rel - 20.0) < 1.0, "rel считается от 30, а не от 50"


def test_far_crossings_use_wide_water(tmp_path: Path) -> None:
    """На ±10 км вода берётся из water25.geojson: Нил на 8 км должен найтись."""
    from shapely.geometry import LineString, mapping

    pack = make_pack(tmp_path, facing=180.0)
    grid = make_grid(0.0, 0.0)
    # Нил — линия север-юг в 8 км к востоку от точки (WGS84)
    from pyproj import Transformer as Tr

    inv = Tr.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    lon1, lat1 = inv.transform(X0 + 8000, Y0 - 2000)
    lon2, lat2 = inv.transform(X0 + 8000, Y0 + 2000)
    feat = {"type": "Feature", "properties": {"kind": "river", "name": "نهر النيل", "name_en": "Nile"},
            "geometry": mapping(LineString([(lon1, lat1), (lon2, lat2)]))}
    (pack / "water25.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": [feat]}), encoding="utf-8")
    block = profiles.build_block(pack, grid, halves=(2.0, 10.0))
    far = next(a for a in block["axes"] if a["half_km"] == 10.0 and a["id"] == "dragon_tiger")
    names = [c["name"] for c in far["crossings"]]
    assert "Nile" in names, names
    assert any(abs(c["dist_m"] - 8000) < 100 for c in far["crossings"])


def test_step_and_threshold_come_from_grid(tmp_path: Path) -> None:
    """Шаг и порог — из того рельефа, что вернул dtm.grid(), а не из пакета."""
    pack = make_pack(tmp_path, facing=180.0, source_res=1.0)   # пакет говорит «лидар»
    grid = make_grid(0.0, 0.0)
    block = profiles.build_block(pack, grid, halves=(2.0,), source_res=30.0)
    assert block["step_m"] == 15.0, "сетка 30 м → шаг 15 м, а не 1 м"
    assert block["noise_threshold_m"] == 6.0


# ---- правки по ревью #84 (шестой заход): первый коммит PR 3


def test_crossings_with_different_names_are_not_merged(tmp_path: Path) -> None:
    """Два разных объекта на одной дистанции — две строки; сливаются только совпадающие имена."""
    from shapely.geometry import LineString, mapping
    from pyproj import Transformer as Tr

    pack = make_pack(tmp_path, facing=180.0)
    grid = make_grid(0.0, 0.0)
    inv = Tr.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    feats = []
    for offset, name in ((0, "Canal A"), (5, "River B")):
        lon1, lat1 = inv.transform(X0 + 1000 + offset, Y0 - 2000)
        lon2, lat2 = inv.transform(X0 + 1000 + offset, Y0 + 2000)
        feats.append({"type": "Feature", "properties": {"kind": "canal", "name": name,
                                                         "name_en": name},
                      "geometry": mapping(LineString([(lon1, lat1), (lon2, lat2)]))})
    (pack / "water.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "dragon_tiger")
    names = sorted(c["name"] for c in axis["crossings"])
    assert names == ["Canal A", "River B"], names


def test_svg_bounds_include_zero_line(tmp_path: Path) -> None:
    """Общие границы рисунка включают ноль: иначе ноль у осей на разной высоте."""
    from geosite.report import profiles_view

    entry = {"id": "back_front", "half_km": 2.0, "labels": ["тыл", "фасад"],
             "relief_m": 30.0,
             "_profile": [[-2000, 60.0], [-1000, 70.0], [0, 0.0], [1000, 40.0], [2000, 30.0]]}
    svg = profiles_view.axis_svg(entry, bounds=(-100.0, 100.0))
    # нулевая линия при границах (-100, 100) — середина поля: 26 + (100/200)*164 = 108
    assert 'y1="108.0"' in svg, svg[:200]


def test_long_water_name_gets_ellipsis(tmp_path: Path) -> None:
    entry = {"id": "back_front", "half_km": 2.0, "labels": ["тыл", "фасад"], "relief_m": 10.0,
             "crossings": [{"kind": "canal", "name": "Очень длинное название канала имени кого-то",
                            "dist_m": 500, "side": "front"}],
             "_profile": [[-1000, 0.0], [0, 0.0], [1000, 5.0]]}
    from geosite.report import profiles_view

    svg = profiles_view.axis_svg(entry)
    assert "…" in svg
    assert "Очень длинное название ка" not in svg or "…" in svg


# ── ревью #85: столбики домов на профилях (А5)


def test_bars_drawn_and_shared_bounds(tmp_path: Path) -> None:
    """Столбик дома рисуется, а его верх входит в общий span: ноль у két осей на одной высоте."""
    from geosite.report import profiles_view

    e1 = {"id": "back_front", "half_km": 2.0, "labels": ["тыл", "фасад"], "relief_m": 5.0,
          "_profile": [[-2000, 0.0], [0, 0.0], [2000, 5.0]],
          "buildings": [{"s_m": 100, "base_rel_m": 0.0, "top_rel_m": 50.0, "height_m": 50.0}]}
    e2 = {"id": "dragon_tiger", "half_km": 2.0, "labels": ["лево", "право"], "relief_m": 5.0,
          "_profile": [[-2000, 0.0], [0, 0.0], [2000, 5.0]], "buildings": []}
    # общие границы так, как их считает build.py: профиль + ноль + столбики
    bounds = (-0.0, 50.0)
    import re

    s1 = profiles_view.axis_svg(e1, bounds)
    s2 = profiles_view.axis_svg(e2, bounds)
    assert len(re.findall(r'<rect x="', s1)) == 1 and not re.findall(r'<rect x="', s2)
    zero = r'y1="([0-9.]+)"[^>]*stroke="#c9bda8"'
    assert re.search(zero, s1).group(1) == re.search(zero, s2).group(1)
    # верх столбика в span: та же подпись масштаба у обеих осей
    assert profiles_view._scale_for(e1, 50.0) == profiles_view._scale_for(e2, 50.0)


# ── ревью #85: столбики — азимут с той же поправкой, расстояние до контура


def _with_buildings(pack: Path, ring_utm: list[tuple[float, float]], height: str = "20") -> None:
    from pyproj import Transformer as Tr
    inv = Tr.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    coords = [list(inv.transform(x, y)) for x, y in ring_utm] + [list(inv.transform(*ring_utm[0]))]
    feat = {"type": "Feature", "properties": {"kind": "building", "height": height,
                                              "osm_id": "way/1"},
            "geometry": {"type": "LineString", "coordinates": coords}}
    (pack / "buildings.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "radius_m": 2000, "features": [feat]}),
        encoding="utf-8")


def test_bars_use_same_azimuth_as_axis_with_convergence(tmp_path: Path) -> None:
    """Дом ровно на оси при сходимости 3°: азимут bars = to_deg − conv, как у линии земли."""
    pack = make_pack(tmp_path, facing=0.0)
    data = json.loads((pack / "site_pack.json").read_text(encoding="utf-8"))
    data["site"]["convergence_deg"] = 3.0
    (pack / "site_pack.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    az = math.radians(0.0 - 3.0)
    ux, uy = math.sin(az), math.cos(az)
    cx, cy = X0 + 500 * ux, Y0 + 500 * uy
    ring = [(cx - 5, cy - 5), (cx + 5, cy - 5), (cx + 5, cy + 5), (cx - 5, cy + 5)]
    _with_buildings(pack, ring)
    block = profiles.build_block(pack, make_grid(), halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert len(axis["buildings"]) == 1, "дом на оси с поправкой −conv должен попасть в столбики"
    assert axis["buildings"][0]["s_m"] == pytest.approx(500, abs=12)


def test_bars_measure_distance_to_contour_not_corners(tmp_path: Path) -> None:
    """Длинный дом пересекает ось серединой стены: углы дальше 25 м, а дом должен попасть."""
    pack = make_pack(tmp_path, facing=0.0)
    ang = math.radians(30.0)
    ux, uy = math.sin(ang), math.cos(ang)
    vx, vy = math.cos(ang), -math.sin(ang)           # поперёк дома
    cx, cy = X0, Y0 + 600.0
    half_len, half_w = 100.0, 2.0
    ring = []
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        ring.append((cx + a * half_len * ux + b * half_w * vx,
                     cy + a * half_len * uy + b * half_w * vy))
    _with_buildings(pack, ring)
    block = profiles.build_block(pack, make_grid(), halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert len(axis["buildings"]) == 1
    assert axis["buildings"][0]["dist_m"] <= 25


def test_aeqd_grid_has_no_utm_convergence(tmp_path: Path) -> None:
    """Лондон: сетка aeqd — поправки нет, истинный азимут 135° идёт прямо по оси.

    Точка на границе зоны UTM (lon 0.0): если бы считали в UTM с поправкой, ось
    повернулась бы на ~2,3°, и дом в 2 км не попал бы в столбики.
    """
    from pyproj import Transformer as Tr

    pack = make_pack(tmp_path, facing=135.0)
    lat, lon = 51.5, 0.0
    aeqd = f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs"
    data = json.loads((pack / "site_pack.json").read_text(encoding="utf-8"))
    data["site"].update({"lat": lat, "lon": lon, "grid_crs": aeqd, "grid_crs_kind": "aeqd",
                         "convergence_deg": None})
    data["orientation"]["facing_true_deg"] = 135.0
    (pack / "site_pack.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tr = Tr.from_crs("EPSG:4326", aeqd, always_xy=True)
    x0, y0 = tr.transform(lon, lat)
    res = 30.0
    n = 160
    gx = x0 - 2400 + (np.arange(n) + 0.5) * res
    gy = y0 + 2400 - (np.arange(n) + 0.5) * res
    xx, yy = np.meshgrid(gx, gy)
    grid = dem.DemGrid(data=np.full_like(xx, 50.0), transform=Affine(res, 0.0, x0 - 2400, 0.0, -res, y0 + 2400),
                       crs=aeqd, resolution_m=res)
    az = math.radians(135.0)
    ux, uy = math.sin(az), math.cos(az)
    cx, cy = x0 + 2000 * ux, y0 + 2000 * uy
    inv = Tr.from_crs(aeqd, "EPSG:4326", always_xy=True)
    ring = [(cx - 5, cy - 5), (cx + 5, cy - 5), (cx + 5, cy + 5), (cx - 5, cy + 5)]
    coords = [list(inv.transform(x, y)) for x, y in ring] + [list(inv.transform(*ring[0]))]
    feat = {"type": "Feature", "properties": {"kind": "building", "height": "20", "osm_id": "way/1"},
            "geometry": {"type": "LineString", "coordinates": coords}}
    (pack / "buildings.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "radius_m": 2000, "features": [feat]}),
        encoding="utf-8")
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert len(axis["buildings"]) == 1
    assert axis["buildings"][0]["s_m"] == pytest.approx(2000, abs=12)
