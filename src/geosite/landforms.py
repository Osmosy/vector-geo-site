"""Формы рельефа по геоморфонам — свой расчёт по статье Jasiewicz & Stepinski (2013).

Clean room: чужой код (`r.geomorphon` GRASS, WhiteboxTools, слой EDTM v3) не копировался и в
расчёт не входит. Реализация написана по описанию метода в статье:

  Jasiewicz J., Stepinski T.F. (2013). Geomorphons — a pattern recognition approach to
  classification and mapping of landforms. Geomorphology 182, 147–156.

Суть метода: в каждой ячейке смотрят в восемь направлений и сравнивают высоту на расстоянии
`radius_cells` с высотой самой ячейки. Сравнение трёхзначное: выше / в пределах порога плоскости /
ниже. Восемь знаков образуют шаблон, по шаблону определяется класс формы.

Порог плоскости — угловой: `|Δz| < tan(flat_deg) · расстояние`. Это важно: на дальнем радиусе
тот же перепад высот уже не считается «плоско», иначе склон 8 км выглядел бы плоскостью.

Правила классификации (наши, записаны явно — см. `docs/calc/landforms.md`): класс определяется
числом направлений «выше»/«ниже» и тем, идут ли они одним непрерывным куском. Набор правил
сознательно проще опубликованной таблицы на 256 шаблонов; насколько он совпадает с чужими
реализациями — измеряется сверкой с слоем EDTM v3 (`docs/calc/lsp_crosscheck.md`), а не
объявляется.

Классы пишутся нейтрально: толкование (龍, 砂, 明堂) делает навык, не пакет.
"""

from __future__ import annotations

import math

import numpy as np

ALGO_VERSION = "1.0.0"

# Порядок по часовой стрелке от севера: по нему считается непрерывность куска
DIRECTIONS: tuple[tuple[int, int], ...] = (
    (-1, 0),    # 0 север
    (-1, 1),    # 1 северо-восток
    (0, 1),     # 2 восток
    (1, 1),     # 3 юго-восток
    (1, 0),     # 4 юг
    (1, -1),    # 5 юго-запад
    (0, -1),    # 6 запад
    (-1, -1),   # 7 северо-запад
)

CLASS_NAMES: dict[int, str] = {
    1: "плоскость",
    2: "вершина",
    3: "хребет",
    4: "плечо",
    5: "отрог",
    6: "склон",
    7: "лощина",
    8: "подошва",
    9: "долина",
    10: "впадина",
}

# Классы, которые нужны для 龍 и 砂; остальные остаются в пакете как есть
RIDGE_CLASSES = (2, 3, 4, 5)     # выше окружающего: вершина, хребет, плечо, отрог
VALLEY_CLASSES = (7, 8, 9, 10)   # ниже окружающего: лощина, подошва, долина, впадина

FLAT_DEG = 1.0


def _shift(a: np.ndarray, dr: int, dc: int, steps: int) -> np.ndarray:
    """Сдвиг с заполнением края ближайшим значением (край окна — не обрыв)."""
    rows = np.arange(a.shape[0])[:, None] + dr * steps
    cols = np.arange(a.shape[1])[None, :] + dc * steps
    rows = np.clip(rows, 0, a.shape[0] - 1)
    cols = np.clip(cols, 0, a.shape[1] - 1)
    return a[rows, cols]


def _contiguous(flags: np.ndarray) -> np.ndarray:
    """Идут ли отмеченные направления одним куском по кругу.

    `flags` — массив формы (8, H, W): для каждого направления признак «этот знак».
    """
    doubled = np.concatenate([flags, flags], axis=0)
    # длина самой длинной серии единиц подряд по кругу; счётчик обязан быть целым:
    # в bool-массиве «run + 1» теряется и непрерывность никогда не находится
    run = np.zeros(doubled.shape, dtype="int16")
    run[0] = doubled[0]
    for i in range(1, 16):
        run[i] = (run[i - 1] + 1) * doubled[i]
    longest = run[:8].copy()
    for i in range(8, 16):
        longest[i - 8] = np.maximum(longest[i - 8], np.minimum(run[i], 8))
    best = longest.max(axis=0)
    total = flags.sum(axis=0)
    return (total > 0) & (best >= total)


def geomorphons(elev: np.ndarray, cell_m: float, radius_cells: int,
                flat_deg: float = FLAT_DEG) -> np.ndarray:
    """Классы форм рельефа 1…10 для окна высот.

    `elev` — высоты в метрах (NaN допустим: такие ячейки получают 0),
    `radius_cells` — расстояние поиска в ячейках, `flat_deg` — порог плоскости в градусах.
    """
    z = np.asarray(elev, dtype="float64")
    if radius_cells < 1:
        raise ValueError("radius_cells должен быть не меньше 1")
    tan_flat = math.tan(math.radians(flat_deg))

    higher = np.zeros((8,) + z.shape, dtype=bool)   # сосед выше центра
    lower = np.zeros((8,) + z.shape, dtype=bool)    # сосед ниже центра
    for i, (dr, dc) in enumerate(DIRECTIONS):
        dist = cell_m * radius_cells * (math.sqrt(2.0) if dr and dc else 1.0)
        dz = _shift(z, dr, dc, radius_cells) - z
        threshold = tan_flat * dist
        higher[i] = dz > threshold
        lower[i] = dz < -threshold

    n_higher = higher.sum(axis=0)
    n_lower = lower.sum(axis=0)
    out = np.zeros(z.shape, dtype="uint8")

    out[(n_higher == 0) & (n_lower == 0)] = 1                     # плоскость

    # Правила по числу направлений (см. docs/calc/landforms.md). Непрерывность куска нужна
    # только там, где шаблон смешанный: у «только ниже» или «только выше» нулей нет по
    # определению, и считать нечего.
    raised = (n_higher == 0) & (n_lower > 0)
    out[raised & (n_lower >= 6)] = 2                              # вершина
    out[raised & (n_lower >= 2) & (n_lower <= 5)] = 3             # хребет
    out[raised & (n_lower == 1)] = 4                              # плечо

    sunken = (n_lower == 0) & (n_higher > 0)
    out[sunken & (n_higher >= 6)] = 10                            # впадина
    out[sunken & (n_higher >= 2) & (n_higher <= 5)] = 9           # долина
    out[sunken & (n_higher == 1)] = 8                             # подошва

    mixed = (n_higher > 0) & (n_lower > 0)
    if mixed.any():
        plane = mixed & (n_higher + n_lower >= 6) & _contiguous(higher) & _contiguous(lower)
        out[plane] = 6                                            # склон
        rest = mixed & ~plane
        out[rest & (n_lower > n_higher)] = 5                       # отрог: больше вокруг ниже
        out[rest & (n_higher > n_lower)] = 7                       # лощина: больше вокруг выше
        out[rest & (n_higher == n_lower)] = 6

    out[~np.isfinite(z)] = 0
    return out


def class_shares(classes: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    """Доли классов (0…1) внутри маски; нули (нет данных) не считаются."""
    valid = classes > 0
    if mask is not None:
        valid &= mask.astype(bool)
    total = int(valid.sum())
    if total == 0:
        return {name: 0.0 for name in CLASS_NAMES.values()}
    out: dict[str, float] = {}
    for code, name in CLASS_NAMES.items():
        out[name] = float(((classes == code) & valid).sum()) / total
    return out


def ridge_valley_balance(classes: np.ndarray,
                         mask: np.ndarray | None = None) -> dict[str, object]:
    """Сводка для 龍 и 砂: доля «выше окружающего» и «ниже», плюс преобладающий класс."""
    shares = class_shares(classes, mask)
    above = sum(shares[CLASS_NAMES[c]] for c in RIDGE_CLASSES)
    below = sum(shares[CLASS_NAMES[c]] for c in VALLEY_CLASSES)
    dominant = max(shares.items(), key=lambda kv: kv[1])[0] if shares else None
    return {"above_share": round(above, 4), "below_share": round(below, 4),
            "dominant": dominant}
