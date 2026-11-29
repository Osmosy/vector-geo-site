"""Проверки обёртки над WhiteboxTools `Geomorphons`.

Расчёт делает внешняя программа (MIT, Copyright (c) 2017-2021 John Lindsay). Тесты делятся на
два слоя: то, что бинаря не требует (доли классов, сводки, радиусы), и то, что требует (сам вызов
`Geomorphons`). Если пакет `whitebox` не установлен, второй слой пропускается — офлайн-прогон тогда
не падает, но и не притворяется, что проверил расчёт.
"""

import numpy as np
import pytest

from geosite import landforms as lf

needs_whitebox = pytest.mark.skipif(not lf.available(), reason="whitebox_tools не установлен")


def test_search_cells_follow_rings():
    assert lf.search_cells(500.0, 30.0) == 17
    assert lf.search_cells(2000.0, 30.0) == 67
    assert lf.search_cells(8000.0, 240.0) == 33
    assert lf.search_cells(10.0, 30.0) == 1          # меньше ячейки — всё равно одна


def test_class_shares_ignore_nodata_and_sum_to_one():
    classes = np.array([[1, 1, 2, lf.NODATA], [3, 0, 2, 1]], dtype="int16")
    shares = lf.class_shares(classes)
    assert abs(sum(shares.values()) - 1.0) < 1e-9
    assert shares["плоскость"] == pytest.approx(3 / 6)
    assert shares["вершина"] == pytest.approx(2 / 6)


def test_ridge_valley_balance_uses_neighbour_classes():
    classes = np.full((4, 4), 3, dtype="int16")       # весь участок — хребет
    balance = lf.ridge_valley_balance(classes)
    assert balance["above_share"] == 1.0
    assert balance["below_share"] == 0.0
    assert balance["dominant"] == "хребет"


def test_agreement_is_one_for_identical_rasters():
    a = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
    assert lf.agreement(a, a) == 1.0
    assert lf.agreement(a, np.full_like(a, 1)) < 1.0


def test_ring_sector_shares_split_the_ring():
    classes = np.full((9, 9), 6, dtype="int16")
    result = lf.ring_sector_shares(classes, cell_m=30.0, radius_m=200.0, min_ring_m=0.0)
    assert result["ring"]["склон"] == pytest.approx(1.0)
    assert 0 < len(result["sectors"]) <= 24
    for shares in result["sectors"].values():
        assert abs(sum(shares.values()) - 1.0) < 1e-9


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
