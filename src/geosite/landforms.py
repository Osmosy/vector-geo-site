"""Формы рельефа: тонкая обёртка над WhiteboxTools `Geomorphons` плюс наши сводки.

Почему Whitebox, а не своя реализация и не GRASS:

- WhiteboxTools — MIT (Copyright (c) 2017-2021 John Lindsay), Python-пакет `whitebox` — тоже MIT
  (`License: MIT license`, classifier OSI MIT). Лицензия разрешительная, поэтому исходники читать
  можно и правило clean room здесь не нужно; GRASS (GPL) в пакет не попадает и остаётся
  проверочным инструментом в `scripts/qgis_geomorphon_crosscheck.py`.
- `Geomorphons` есть в **открытой** сборке: WhiteboxTools v2.4.0, `--toolhelp=Geomorphons` отдаёт
  `search`, `threshold`, `fdist`, `skip`, `forms`. Платная ветка не нужна.
- Сверка Whitebox против GRASS `r.geomorphon` на одном DEM и с одинаковыми параметрами
  (`search=6`, плоскость 1°, `fdist=0`, `skip=0`): **94.4 %** совпадения на 30 976 ячейках —
  `docs/calc/landforms.md`.

Своя реализация (прототипы и расстояние Хэмминга) удалена: она давала 12.5 % совпадения с GRASS и
была неверной.

Классы пишутся нейтрально (1…10, как в Whitebox и GRASS): толкование (龍, 砂, 明堂) делает навык, а
не пакет.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

# Не `ALGO_VERSION`: пакет пока не пишет поле `landforms`, а версия модуля в `pack.ALGO`
# означала бы, что данные модуля в пакете есть и проверяемы (I-11 сверяет записанное). Как только
# поле появится в `site_pack`, константу переименовать в `ALGO_VERSION` и добавить ключ в `pack.ALGO`.
WRAPPER_VERSION = "2.0.0"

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

# Классы для 龍 и 砂: выше окружающего и ниже окружающего
RIDGE_CLASSES = (2, 3, 4, 5)
VALLEY_CLASSES = (7, 8, 9, 10)

NODATA = -32768
FLAT_DEG = 1.0


def binary() -> Path | None:
    """Путь к `whitebox_tools`: сначала WBT_PATH, потом пакет `whitebox`."""
    env = os.environ.get("WBT_PATH")
    if env:
        candidate = Path(env) / "whitebox_tools"
        if candidate.exists():
            return candidate
    try:
        import whitebox
    except ImportError:
        found = shutil.which("whitebox_tools")
        return Path(found) if found else None
    candidate = Path(whitebox.__file__).parent / "WBT" / "whitebox_tools"
    return candidate if candidate.exists() else None


def ensure_binary(timeout: int = 900) -> Path | None:
    """Догрузить бинарь WhiteboxTools, если пакет `whitebox` его ещё не распаковал.

    Пакет из pip приходит с пустой заглушкой вместо архива и скачивает ~100 МБ при первом
    обращении через `whitebox.download_wbt`. Делать это неявно при импорте нельзя, поэтому
    догрузка — отдельная явная функция для CI и первого запуска.
    """
    exe = binary()
    if exe is not None:
        return exe
    try:
        from whitebox.download_wbt import download_wbt
    except ImportError:
        return None
    download_wbt(verbose=False)
    return binary()


def available() -> bool:
    return binary() is not None


def version() -> str | None:
    exe = binary()
    if exe is None:
        return None
    proc = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=180)
    lines = (proc.stdout or "").strip().splitlines()
    return lines[0] if lines else None


def search_cells(radius_m: float, cell_m: float) -> int:
    """Радиус поиска в ячейках: 0.5 км → 17, 2 км → 67, 8 км → 267 при 30 м."""
    return max(1, int(round(radius_m / cell_m)))


def geomorphons(dem_path: str, out_path: str, *, search: int, flat_deg: float = FLAT_DEG,
                fdist: int = 0, skip: int = 0, timeout: int = 3600) -> np.ndarray:
    """Посчитать формы рельефа Whitebox `Geomorphons` и вернуть массив классов 1…10.

    `search` — радиус поиска в ячейках, `flat_deg` — порог плоскости в градусах, `fdist` —
    дистанция, с которой порог понижается, `skip` — с какой ячейки считать лучи.
    """
    exe = binary()
    if exe is None:
        raise RuntimeError("whitebox_tools не найден: поставьте пакет `whitebox` (MIT) "
                           "или задайте WBT_PATH")
    out = Path(out_path)
    cmd = [str(exe), "-r=Geomorphons", f"--wd={out.parent}", f"--dem={Path(dem_path).resolve()}",
           f"-o={out.resolve()}", f"--search={int(search)}", f"--threshold={float(flat_deg)}",
           f"--fdist={int(fdist)}", f"--skip={int(skip)}", "--forms"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out.exists():
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-4:]
        raise RuntimeError("Whitebox Geomorphons не отдал растр: " + " | ".join(tail))

    import rasterio

    with rasterio.open(out) as ds:
        return ds.read(1)


def class_shares(classes: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    """Доли классов (0…1) внутри маски; nodata и нули не считаются."""
    valid = (classes > 0) & (classes != NODATA)
    if mask is not None:
        valid &= mask.astype(bool)
    total = int(valid.sum())
    if total == 0:
        return {name: 0.0 for name in CLASS_NAMES.values()}
    return {name: float(((classes == code) & valid).sum()) / total
            for code, name in CLASS_NAMES.items()}


def ridge_valley_balance(classes: np.ndarray,
                         mask: np.ndarray | None = None) -> dict[str, object]:
    """Сводка для 龍 и 砂: доля «выше окружающего», «ниже» и преобладающий класс."""
    shares = class_shares(classes, mask)
    above = sum(shares[CLASS_NAMES[c]] for c in RIDGE_CLASSES)
    below = sum(shares[CLASS_NAMES[c]] for c in VALLEY_CLASSES)
    dominant = max(shares.items(), key=lambda kv: kv[1])[0] if shares else None
    return {"above_share": round(above, 4), "below_share": round(below, 4),
            "dominant": dominant}


def ring_sector_shares(classes: np.ndarray, *, cell_m: float, radius_m: float,
                       min_ring_m: float = 0.0, sectors: int = 24) -> dict[str, object]:
    """Доли классов по 24 секторам кольца между `min_ring_m` и `radius_m`.

    Пакет отдаёт только геометрию классов; 龍 и 砂 по этим долям считает навык.
    """
    n = classes.shape[0]
    centre = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    dx = (xx - centre) * cell_m
    dy = (centre - yy) * cell_m                      # север — вверх
    distance = np.hypot(dx, dy)
    band = (distance >= min_ring_m) & (distance <= radius_m)
    angle = (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0
    step = 360.0 / sectors
    out: dict[str, object] = {"radius_m": radius_m, "min_ring_m": min_ring_m,
                              "ring": class_shares(classes, band), "sectors": {}}
    for i in range(sectors):
        sector = band & (angle >= i * step) & (angle < (i + 1) * step)
        if sector.sum() == 0:
            continue
        out["sectors"][f"{i * step:.0f}-{(i + 1) * step:.0f}"] = class_shares(classes, sector)
    return out


def agreement(classes_a: np.ndarray, classes_b: np.ndarray) -> float:
    """Доля совпавших классов двух растров — для сверки реализаций."""
    ok = (classes_a > 0) & (classes_b > 0) & (classes_a != NODATA) & (classes_b != NODATA)
    if not ok.any():
        return float("nan")
    return float((classes_a[ok] == classes_b[ok]).mean())


def describe() -> dict[str, object]:
    """Короткая сводка для пакета и отчётов."""
    return {"tool": "whitebox.Geomorphons", "version": version(), "license": "MIT",
            "wrapper_version": WRAPPER_VERSION, "class_names": CLASS_NAMES,
            "flat_deg": FLAT_DEG, "rings_km": [0.5, 2.0, 8.0]}
