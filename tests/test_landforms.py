"""Проверки обёртки над WhiteboxTools `Geomorphons` и поля `landforms` в пакете.

Расчёт делает внешняя программа (MIT, Copyright (c) 2017-2021 John Lindsay). Тесты делятся на
два слоя: то, что бинаря не требует (доли классов, сектора, отсечение узких колец, запись в пакет),
и то, что требует (сам вызов `Geomorphons`). Если пакет `whitebox` не установлен, второй слой
пропускается — офлайн-прогон тогда не падает, но и не притворяется, что проверил расчёт.
"""

import json

import numpy as np
import pytest

from geosite import landforms as lf

needs_whitebox = pytest.mark.skipif(not lf.available(), reason="whitebox_tools не установлен")


def test_search_cells_follow_rings():
    assert lf.search_cells(500.0, 30.0) == 17
    assert lf.search_cells(2000.0, 30.0) == 67
    assert lf.search_cells(8000.0, 240.0) == 33
    assert lf.search_cells(10.0, 30.0) == 1          # меньше ячейки — всё равно одна


def test_class_shares_are_keyed_by_neutral_code():
    """Ключи — коды 1…10, а не подписи: толкование (龍, 砂) делает навык, а не пакет."""
    classes = np.array([[1, 1, 2, lf.NODATA], [3, 0, 2, 1]], dtype="int16")
    shares = lf.class_shares(classes)
    assert abs(sum(shares.values()) - 1.0) < 1e-9
    assert shares[1] == pytest.approx(3 / 6)
    assert shares[2] == pytest.approx(2 / 6)
    assert lf.CLASS_NAMES[3] == "хребет"


def test_ridge_valley_balance_uses_neighbour_classes():
    classes = np.full((4, 4), 3, dtype="int16")       # весь участок — хребет
    balance = lf.ridge_valley_balance(classes)
    assert balance["above_share"] == 1.0
    assert balance["below_share"] == 0.0
    assert balance["dominant"] == 3


def test_agreement_is_one_for_identical_rasters():
    a = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
    assert lf.agreement(a, a) == 1.0
    assert lf.agreement(a, np.full_like(a, 1)) < 1.0


def test_ring_sector_shares_split_the_ring():
    classes = np.full((9, 9), 6, dtype="int16")
    result = lf.ring_sector_shares(classes, cell_m=30.0, radius_m=200.0, min_ring_m=0.0)
    assert result["ring"][6] == pytest.approx(1.0)
    assert 0 < len(result["sectors"]) <= 24
    for sector in result["sectors"]:
        assert abs(sum(sector["shares"].values()) - 1.0) < 1e-9


def test_sectors_are_counted_from_the_site_not_the_raster_centre():
    """Сектора считаются от участка: он может стоять не в центре сетки.

    Если считать от центра массива, кольцо смещается и «север» уезжает вместе с ним.
    """
    from rasterio.transform import from_origin

    classes = np.full((9, 9), 6, dtype="int16")
    transform = from_origin(0, 900, 100, 100)          # 9×9 по 100 м
    centred = lf.ring_sector_shares(classes, radius_m=150.0, min_ring_m=50.0,
                                    transform=transform, x0=450.0, y0=450.0)
    outside = lf.ring_sector_shares(classes, radius_m=150.0, min_ring_m=50.0,
                                    transform=transform, x0=450.0, y0=5000.0)
    assert sum(x["cells"] for x in centred["sectors"]) > 0
    assert outside["sectors"] == [], "участок вне сетки — кольца нет, а не «всё плоско»"


def test_round_shares_drop_the_noise():
    assert lf._round_shares({1: 0.5004, 2: 0.0001, 3: 0.4996}) == {"1": 0.5, "3": 0.5}


def test_rings_report_is_none_without_tool(monkeypatch):
    """Без Whitebox поле не выдумывается: `None`, а причину пишет `terrain`."""
    monkeypatch.setattr(lf, "available", lambda: False)
    assert lf.rings_report(None, None, x0=0.0, y0=0.0) is None


def test_landforms_reach_the_pack(tmp_path, monkeypatch):
    """Поле в пакете: три кольца по 24 сектора, нейтральные коды и `dem_layer`."""
    from rasterio.transform import from_origin

    from geosite.dem import DemGrid
    from geosite.pack import build_pack

    grid = DemGrid(np.zeros((5, 5), dtype="float32"), from_origin(0, 500, 100, 100),
                   "EPSG:32630", 100.0)
    fake = {
        "tool": "whitebox.Geomorphons", "tool_version": "WhiteboxTools v2.4.0",
        "license": "MIT", "algo_version": lf.ALGO_VERSION, "flat_deg": 1.0,
        "classes": {str(k): v for k, v in lf.CLASS_NAMES.items()},
        "ridge_classes": [2, 3, 4, 5], "valley_classes": [7, 8, 9, 10],
        "bands": [{"name": "inner", "r_km": [0.5, 2.0], "nominal_km": [0.5, 2.0],
                   "grid_half_km": 20.0, "search_m": 1000.0, "search_cells": 11,
                   "search_capped": False, "resolution_m": 90.0,
                   "ring": {"1": 0.4, "3": 0.1},
                   "sectors": [{"from_deg": 0.0, "to_deg": 15.0, "shares": {"1": 0.4, "3": 0.1}}]}],
        "skipped": [{"name": "outer", "nominal_km": [8.0, 50.0], "reason": "сетка кончается на 8 км"}],
    }
    measured = {
        "elev_m": 20.0, "elev_meso_m": 20.0, "sectors": [], "x0": 250.0, "y0": 250.0,
        "grid_macro": grid, "landforms": fake,
        "terrain_notes": ["формы рельефа: сетка кончается на 8 км"],
        "point": {"slope_deg": 0.0, "aspect_deg": 0.0, "shape": "плоско", "elev_m": 20.0},
    }
    pack = build_pack(query={"input": "тест", "kind": "point", "resolved_by": "test",
                             "alternatives": []},
                      site={"lat": 0.0, "lon": 0.0, "elev_m": 20.0, "precision": "point",
                            "utm_epsg": 32630},
                      orientation={"facing_true_deg": 180.0, "declination_deg": None,
                                   "facing_mag_deg": None, "facing_mountain": "午",
                                   "sitting_mountain": "子", "source": "user_compass",
                                   "confidence": "high", "near_boundary": False},
                      chart_year={"value": 2026, "source": "current_year"},
                      measured=measured, warnings=[], notes=[], dem_resolution_m=90.0,
                      out_dir=tmp_path)
    payload = json.loads((tmp_path / "site_pack.json").read_text(encoding="utf-8"))
    block = payload["landforms"]
    assert block["tool"] == "whitebox.Geomorphons"
    assert block["classes"]["3"] == "хребет"
    assert block["bands"][0]["sectors"][0]["shares"] == {"1": 0.4, "3": 0.1}
    assert block["dem_layer"], "у поля рельефа обязан быть паспорт слоя"
    assert payload["algo"]["landforms"] == lf.ALGO_VERSION
    assert payload["algo"]["landforms"] == pack.algo.landforms
    assert any("формы рельефа" in note for note in payload["quality"].get("notes") or [])


def test_pack_without_landforms_keeps_field_null(tmp_path):
    """Нет инструмента — поле `null`, пакет собирается и схема проходит."""
    from rasterio.transform import from_origin

    from geosite.dem import DemGrid
    from geosite.pack import build_pack

    grid = DemGrid(np.zeros((5, 5), dtype="float32"), from_origin(0, 500, 100, 100),
                   "EPSG:32630", 100.0)
    measured = {
        "elev_m": 20.0, "elev_meso_m": 20.0, "sectors": [], "x0": 250.0, "y0": 250.0,
        "grid_macro": grid, "landforms": None,
        "point": {"slope_deg": 0.0, "aspect_deg": 0.0, "shape": "плоско", "elev_m": 20.0},
    }
    pack = build_pack(query={"input": "тест", "kind": "point", "resolved_by": "test",
                             "alternatives": []},
                      site={"lat": 0.0, "lon": 0.0, "elev_m": 20.0, "precision": "point",
                            "utm_epsg": 32630},
                      orientation={"facing_true_deg": 180.0, "declination_deg": None,
                                   "facing_mag_deg": None, "facing_mountain": "午",
                                   "sitting_mountain": "子", "source": "user_compass",
                                   "confidence": "high", "near_boundary": False},
                      chart_year={"value": 2026, "source": "current_year"},
                      measured=measured, warnings=[], notes=[], dem_resolution_m=90.0,
                      out_dir=tmp_path)
    assert pack.landforms is None
    payload = json.loads((tmp_path / "site_pack.json").read_text(encoding="utf-8"))
    assert payload.get("landforms") is None or "landforms" not in payload


@needs_whitebox
def test_geomorphons_on_flat_surface(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    n = 60
    dem = tmp_path / "flat.tif"
    with rasterio.open(dem, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                       crs="EPSG:32651", transform=from_origin(0, 0, 30, 30)) as ds:
        ds.write(np.full((n, n), 100.0, dtype="float32"), 1)

    classes = lf.geomorphons(str(dem), str(tmp_path / "forms.tif"), search=6, flat_deg=1.0)
    centre = classes[10:-10, 10:-10]
    assert set(np.unique(centre).tolist()) == {1}, "ровное поле должно быть плоскостью"


@needs_whitebox
def test_geomorphons_finds_peak_on_cone(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    n = 61
    yy, xx = np.mgrid[0:n, 0:n]
    cone = (300.0 - 3.0 * np.hypot(yy - n // 2, xx - n // 2)).astype("float32")
    dem = tmp_path / "cone.tif"
    with rasterio.open(dem, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                       crs="EPSG:32651", transform=from_origin(0, 0, 30, 30)) as ds:
        ds.write(cone, 1)

    classes = lf.geomorphons(str(dem), str(tmp_path / "forms.tif"), search=6, flat_deg=1.0)
    # Whitebox на пологом конусе (3 м на ячейку) ставит в вершине «плечо» или «хребет» — важно,
    # что это класс «выше окружающего», а не склон и не долина
    assert classes[n // 2, n // 2] in (2, 3, 4, 5), "вершина конуса должна быть «выше»"


@needs_whitebox
def test_version_is_reported():
    assert "WhiteboxTools" in (lf.version() or "")
