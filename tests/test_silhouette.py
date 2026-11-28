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
