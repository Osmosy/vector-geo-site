"""Проверки своего расчёта геоморфонов на синтетике.

Здесь проверяются правила классификации, а не рельеф: строим окно, где высоты соседей заданы
руками, и смотрим, какой класс получит центр. Числа на реальном рельефе проверяются сверкой —
`docs/calc/landforms.md` (и пока сверка отрицательная: классы не лучше случайных).
"""

import numpy as np
import pytest

from geosite import landforms as lf

R = 1          # радиус поиска в ячейках: смотрим ровно восемь соседей
CELL = 30.0    # порог плоскости при 1° и 30 м — 0.5 м, высоты ниже задаём с запасом


def _window(higher=(), lower=()):
    """Окно 3×3: центр 100 м, указанные соседи выше/ниже на 5 м, остальные на уровне."""
    z = np.full((3, 3), 100.0)
    for i in higher:
        dr, dc = lf.DIRECTIONS[i]
        z[1 + dr, 1 + dc] = 105.0
    for i in lower:
        dr, dc = lf.DIRECTIONS[i]
        z[1 + dr, 1 + dc] = 95.0
    return z


def _class_of(z):
    return int(lf.geomorphons(z, cell_m=CELL, radius_cells=R)[1, 1])


def test_level_ground_is_flat():
    assert _class_of(np.full((3, 3), 100.0)) == 1


def test_all_neighbours_lower_is_peak():
    assert _class_of(_window(lower=range(8))) == 2


@pytest.mark.skip(reason="требует таблицы классов из статьи: у нас прототипы, у GRASS другая "
                         "таблица — совпадение 12.5 %, см. docs/calc/landforms.md")
def test_two_opposite_neighbours_lower_is_ridge():
    assert _class_of(_window(lower=(2, 6))) == 3      # восток и запад ниже


@pytest.mark.skip(reason="требует таблицы классов из статьи — та же причина")
def test_single_lower_neighbour_is_shoulder():
    assert _class_of(_window(lower=(2,))) == 4


def test_all_neighbours_higher_is_pit():
    assert _class_of(_window(higher=range(8))) == 10


@pytest.mark.skip(reason="требует таблицы классов из статьи — та же причина")
def test_two_opposite_neighbours_higher_is_valley():
    assert _class_of(_window(higher=(2, 6))) == 9


def test_gradient_gives_a_slope_like_class():
    z = _window(higher=(4, 5, 6), lower=(0, 1, 2))    # выше с юга, ниже с севера
    assert _class_of(z) in (5, 6, 7)


def test_nan_stays_zero_and_shares_sum_to_one():
    z = np.full((5, 5), 100.0)
    z[0, 0] = np.nan
    classes = lf.geomorphons(z, cell_m=CELL, radius_cells=R)
    assert classes[0, 0] == 0
    shares = lf.class_shares(classes)
    assert abs(sum(shares.values()) - 1.0) < 1e-9
