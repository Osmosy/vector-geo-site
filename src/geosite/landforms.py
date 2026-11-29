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

Классификация — по ближайшему прототипу из таблицы I статьи (см. `docs/calc/landforms.md`).

**Состояние: не принято.** Сверка с GRASS `r.geomorphon` на том же рельефе и с теми же
параметрами (search=6, flat=1) дала совпадение 12.5 % — наша реконструкция таблицы не совпадает с
тем, что реализует GRASS. В сборку пакета модуль не вызывается; поле `landforms` не пишется.
Эталон считает `scripts/qgis_geomorphon_crosscheck.py` (GRASS внешним инструментом).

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


def _masks(z: np.ndarray, cell_m: float, radius_cells: int,
           flat_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Две маски формы (8, H, W): сосед выше центра и сосед ниже центра."""
    tan_flat = math.tan(math.radians(flat_deg))
    higher = np.zeros((8,) + z.shape, dtype=bool)
    lower = np.zeros((8,) + z.shape, dtype=bool)
    for i, (dr, dc) in enumerate(DIRECTIONS):
        dist = cell_m * radius_cells * (math.sqrt(2.0) if dr and dc else 1.0)
        dz = _shift(z, dr, dc, radius_cells) - z
        threshold = tan_flat * dist
        higher[i] = dz > threshold
        lower[i] = dz < -threshold
    return higher, lower


# Таблица I статьи (Stepinski & Jasiewicz, 2011; те же авторы и та же таблица, что в Jasiewicz &
# Stepinski, 2013): прототипы десяти форм по восьми направлениям. Порядок символов — как в таблице,
# порядок направлений у нас свой (N, NE, E, SE, S, SW, W, NW), и это не важно: классификация идёт
# по ближайшему прототипу (Хэмминг), а набор прототипов замкнут относительно поворота.
#
# '+' — сосед НИЖЕ центра (мы выше), '-' — сосед выше, 'o' — в пределах порога плоскости.
PROTOTYPES: dict[str, tuple[str, int]] = {
    "SL": ("+++oo---", 6),   # slope: выше с одной стороны, ниже с другой
    "SH": ("---ooooo", 4),   # shoulder: вокруг выше или вровень
    "VL": ("+++oo+++", 9),   # valley: вокруг ниже, две стороны вровень
    "CN": ("+++++---", 7),   # concave slope → лощина (hollow)
    "FL": ("oooooooo", 1),   # flat
    "RI": ("---oo---", 3),   # ridge: вокруг выше, две противоположные стороны вровень
    "FS": ("+++ooooo", 8),   # footslope: вокруг ниже или вровень
    "CV": ("-----+++", 5),   # convex slope → отрог (spur)
    "PK": ("++++++++", 2),   # peak: все соседи ниже
    "PT": ("--------", 10),  # pit: все соседи выше
}

_CLASS_NAMES_BY_CODE = {code: name for name, (_, code) in PROTOTYPES.items()}


def _classify(higher: np.ndarray, lower: np.ndarray) -> np.ndarray:
    """Класс = ближайший прототип по числу несовпавших направлений (Хэмминг)."""
    best = np.full(higher.shape[1:], 0, dtype="uint8")
    best_d = np.full(higher.shape[1:], 9, dtype="uint8")
    for pattern, code in PROTOTYPES.values():
        distance = np.zeros(higher.shape[1:], dtype="uint8")
        for i, symbol in enumerate(pattern):
            if symbol == "+":
                ok = lower[i]
            elif symbol == "-":
                ok = higher[i]
            else:
                ok = ~(higher[i] | lower[i])
            distance += (~ok).astype("uint8")
        better = distance < best_d
        best_d[better] = distance[better]
        best[better] = code
    return best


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

    higher, lower = _masks(z, cell_m, radius_cells, flat_deg)
    n_higher = higher.sum(axis=0)
    n_lower = lower.sum(axis=0)
    out = np.zeros(z.shape, dtype="uint8")

    out[:] = _classify(higher, lower)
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
