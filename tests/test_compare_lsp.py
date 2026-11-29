"""Проверки `scripts/compare_lsp.py` без сети.

Сам скрипт читает COG по сети, но вся арифметика — чистые функции от массивов: уклон, отмывка,
уточнение солнца, D8-водосбор, TWI и статистика сравнения. Их и проверяем на синтетике; сетевой
путь проверяется прогоном `make lsp-crosscheck`, а не тестом.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _module():
    path = ROOT / "scripts" / "compare_lsp.py"
    spec = importlib.util.spec_from_file_location("compare_lsp", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cl = _module()


def test_slope_of_a_plane_is_its_angle():
    """Ровный скат 1:1 (45 м на 45 м) — уклон 45°."""
    n = 21
    ramp = np.tile(np.arange(n, dtype=float) * 45.0, (n, 1))
    slope = cl._slope_deg(ramp, 45.0, 45.0)
    assert slope[5:-5, 5:-5] == pytest.approx(45.0, abs=0.5)


def test_slope_of_flat_ground_is_zero():
    flat = np.full((10, 10), 100.0)
    assert np.nanmax(cl._slope_deg(flat, 30.0, 30.0)) < 1e-9


def test_box3_smooths_without_shifting_the_level():
    z = np.random.default_rng(20261129).normal(100.0, 10.0, (40, 40))
    smoothed = cl._box3(z)
    assert smoothed[5:-5, 5:-5].std() < z[5:-5, 5:-5].std(), "сглаживание уменьшает разброс"
    assert smoothed.mean() == pytest.approx(z.mean(), abs=0.05), "уровень остаётся прежним"
    assert np.allclose(cl._box3(np.full((5, 5), 7.0)), 7.0)


def test_d8_accumulates_downhill():
    """Вода копится вниз по склону: нижняя ячейка получает больше, чем верхняя."""
    n = 30
    z = np.tile(np.arange(n, dtype=float) * -1.0, (n, 1))[::-1]      # падение на восток
    sca = cl._d8_sca(z, 30.0, 30.0)
    row = n // 2
    assert sca[row, -5] > sca[row, 2] * 3


def test_d8_gives_one_cell_area_on_a_plane():
    """На ровном месте стока нет: удельная площадь — одна ячейка, а не «много»."""
    z = np.full((20, 20), 50.0)
    sca = cl._d8_sca(z, 30.0, 30.0)
    assert np.allclose(sca, 30.0 * 30.0 / 30.0)


def test_twi_follows_log_of_sca_over_tan_slope():
    sca = np.array([[100.0, 100.0]])
    slope = np.array([[45.0, 0.1]])
    twi = cl._twi(sca, slope)
    assert twi[0, 0] == pytest.approx(math.log(100.0), abs=1e-6)
    assert twi[0, 1] > twi[0, 0], "на пологом месте индекс влажности выше"


def test_best_sun_finds_the_azimuth_of_the_shade():
    """Отмывка с солнцем 240° должна опознаться как 240°, а не как 315°.

    Рельеф обязан быть разнообразным по экспозиции: на одном скате корреляция ±1 при любом
    азимуте, и опознать солнце по нему нельзя.
    """
    n = 60
    yy, xx = np.mgrid[0:n, 0:n]
    z = (300.0 - 4.0 * np.hypot(yy - 20, xx - 20)
         + 120.0 * np.sin(xx / 7.0) * np.cos(yy / 9.0))
    dx = dy = 30.0
    slope = cl._slope_deg(z, dx, dy)
    aspect = cl._aspect_deg(z, dx, dy)
    theirs = cl._hillshade_at(slope, aspect, 240.0, 30.0)
    best = cl._best_sun(slope, aspect, theirs)
    assert best["azimuth_deg"] == 240
    assert best["corr"] > 0.99


def test_stats_of_identical_rasters():
    a = np.linspace(1.0, 10.0, 100).reshape(10, 10)
    stats = cl._stats(a, a)
    assert stats["median_abs_diff"] == 0.0
    assert stats["corr"] == pytest.approx(1.0)


def test_stats_without_common_cells_says_so():
    a = np.full((3, 3), 1.0)
    a[0, 0] = np.nan
    b = np.array([[np.nan, np.nan, np.nan], [np.nan, 1.0, np.nan], [np.nan, np.nan, np.nan]])
    a_full = np.where(b == 1.0, np.nan, a)          # общих ячеек нет
    stats = cl._stats(a_full, b)
    assert stats["cells"] == 0
    assert "reason" in stats
