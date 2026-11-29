"""Формы рельефа: тонкая обёртка над WhiteboxTools `Geomorphons` плюс наши сводки.

Почему Whitebox, а не своя реализация и не GRASS:

- WhiteboxTools — MIT (Copyright (c) 2017-2021 John Lindsay), Python-пакет `whitebox` — тоже MIT
  (`License: MIT license`, classifier OSI MIT). Лицензия разрешительная, поэтому исходники читать
  можно и правило clean room здесь не нужно; GRASS (GPL) в пакет не попадает и остаётся
  проверочным инструментом в `scripts/qgis_geomorphon_crosscheck.py`.
- `Geomorphons` есть в **открытой** сборке: WhiteboxTools v2.4.0, `--toolhelp=Geomorphons` отдаёт
  `search`, `threshold`, `fdist`, `skip`, `forms`. Платная ветка не нужна.
- Сверка Whitebox против GRASS `r.geomorphon` на одном DEM и с одинаковыми параметрами:
  **94,4 %** (Чунцин, `search=6`) и **95,7 %** (Ханчжоу, `search=17`) — `docs/calc/landforms.md`.

Своя реализация (прототипы и расстояние Хэмминга) удалена: она давала 12,5 % совпадения с GRASS и
была неверной.

Классы в пакете — нейтральные коды 1…10 (`CLASS_NAMES` — только подпись). Что из этого 龍, что 砂,
решает навык, а не пакет.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ALGO_VERSION = "2.1.0"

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
SECTORS = 24

# Кольца пакета и масштаб поиска для каждого. Поиск — половина внешнего радиуса кольца: лучи
# должны видеть форму кольца, но не упираться в край сетки (мезо 8 км, макро 20 км).
# Номинал колец взят из `terrain.RINGS_KM`: 0.5–2, 2–8, 8–50 км. Наружное кольцо считается по
# макро-сетке, поэтому его внешняя граница — край сетки, а не 50 км; в пакете пишутся оба числа.
BANDS: tuple[dict, ...] = (
    {"name": "inner", "r_km": (0.5, 2.0), "nominal_km": (0.5, 2.0), "search_m": 1000.0,
     "grid": "meso"},
    {"name": "middle", "r_km": (2.0, 8.0), "nominal_km": (2.0, 8.0), "search_m": 4000.0,
     "grid": "meso"},
    {"name": "outer", "r_km": (8.0, 50.0), "nominal_km": (8.0, 50.0), "search_m": 20000.0,
     "grid": "macro"},
)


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


def grid_to_tif(grid, path) -> Path:
    """Записать сетку рельефа (`DemGrid`) в GeoTIFF: Whitebox работает по файлу, не по массиву."""
    import rasterio

    path = Path(path)
    data = np.asarray(grid.data, dtype="float32")
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1],
                       count=1, dtype="float32", crs=grid.crs, transform=grid.transform,
                       nodata=float("nan"), compress="deflate") as ds:
        ds.write(data, 1)
    return path


def class_shares(classes: np.ndarray, mask: np.ndarray | None = None) -> dict[int, float]:
    """Доли классов (0…1) внутри маски; nodata и нули не считаются. Ключи — коды 1…10."""
    valid = (classes > 0) & (classes != NODATA)
    if mask is not None:
        valid &= mask.astype(bool)
    total = int(valid.sum())
    if total == 0:
        return {code: 0.0 for code in CLASS_NAMES}
    return {code: float(((classes == code) & valid).sum()) / total for code in CLASS_NAMES}


def ridge_valley_balance(classes: np.ndarray,
                         mask: np.ndarray | None = None) -> dict[str, object]:
    """Сводка для 龍 и 砂: доля «выше окружающего», «ниже» и преобладающий класс."""
    shares = class_shares(classes, mask)
    above = sum(shares[c] for c in RIDGE_CLASSES)
    below = sum(shares[c] for c in VALLEY_CLASSES)
    dominant = max(shares.items(), key=lambda kv: kv[1])[0] if shares else None
    return {"above_share": round(above, 4), "below_share": round(below, 4),
            "dominant": dominant}


def _polar_masks(shape: tuple[int, int], transform, x0: float, y0: float, *,
                 min_ring_m: float, radius_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Маски кольца и азимутов относительно участка `(x0, y0)`, а не центра массива."""
    n_rows, n_cols = shape
    rows, cols = np.mgrid[0:n_rows, 0:n_cols]
    xs = transform.c + (cols + 0.5) * transform.a
    ys = transform.f + (rows + 0.5) * transform.e
    dx = xs - x0
    dy = ys - y0                                    # север — плюс по Y
    distance = np.hypot(dx, dy)
    band = (distance >= min_ring_m) & (distance <= radius_m)
    azimuth = (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0
    return band, azimuth


def ring_sector_shares(classes: np.ndarray, *, cell_m: float | None = None,
                       radius_m: float, min_ring_m: float = 0.0, sectors: int = SECTORS,
                       transform=None, x0: float | None = None,
                       y0: float | None = None) -> dict[str, object]:
    """Доли классов по 24 секторам кольца между `min_ring_m` и `radius_m`.

    Если даны `transform`, `x0`, `y0` — сектора считаются относительно участка (так делает пакет).
    Без них — от центра массива, как в простых проверках.
    """
    if transform is not None and x0 is not None and y0 is not None:
        band, azimuth = _polar_masks(classes.shape, transform, x0, y0,
                                     min_ring_m=min_ring_m, radius_m=radius_m)
    else:
        if cell_m is None:
            raise ValueError("нужен cell_m или transform с x0/y0")
        n = classes.shape[0]
        centre = (n - 1) / 2.0
        yy, xx = np.mgrid[0:n, 0:n]
        dx = (xx - centre) * cell_m
        dy = (centre - yy) * cell_m
        distance = np.hypot(dx, dy)
        band = (distance >= min_ring_m) & (distance <= radius_m)
        azimuth = (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0

    step = 360.0 / sectors
    sector_reports: list[dict] = []
    for i in range(sectors):
        sector = band & (azimuth >= i * step) & (azimuth < (i + 1) * step)
        if sector.sum() == 0:
            continue
        sector_reports.append({"from_deg": round(i * step, 1),
                               "to_deg": round((i + 1) * step, 1),
                               "cells": int(sector.sum()),
                               "shares": class_shares(classes, sector)})
    return {"radius_m": radius_m, "min_ring_m": min_ring_m,
            "ring": class_shares(classes, band), "sectors": sector_reports}


def _round_shares(shares: dict[int, float]) -> dict[str, float]:
    """Доли в пакет: три значности, мелочь не пишем — иначе пакет распухает впустую."""
    return {str(code): round(value, 3) for code, value in shares.items() if value >= 0.005}


def rings_report(meso, macro, *, x0: float, y0: float, sectors: int = SECTORS,
                 flat_deg: float = FLAT_DEG) -> dict | None:
    """Формы рельефа по кольцам и 24 секторам — то, что идёт в пакет.

    Три кольца: 0.5–2 км и 2–8 км по мезо-сетке (30…90 м), 8–20 км по макро-сетке (90 м).
    Возвращает `None`, если инструмент недоступен: пакет тогда пишет причину, а не пустоту.
    """
    if not available():
        return None
    bands: list[dict] = []
    skipped: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="geosite-lf-") as tmp:
        tmp_path = Path(tmp)
        written: dict[int, Path] = {}
        for band in BANDS:
            grid = meso if band["grid"] == "meso" else macro
            if grid is None:
                continue
            key = id(grid)
            if key not in written:
                written[key] = grid_to_tif(grid, tmp_path / f"dem_{len(written)}.tif")
            dem_tif = written[key]
            half_km = min(grid.shape) * float(grid.resolution_m) / 2000.0
            outer_km = min(band["r_km"][1], half_km)
            # полоса уже километра — это не кольцо, а линия: не измеряем и говорим причину
            if outer_km - band["r_km"][0] < 1.0:
                skipped.append({"name": band["name"], "nominal_km": list(band["nominal_km"]),
                                "reason": f"сетка кончается на {half_km:.1f} км — кольцо "
                                          f"{band['nominal_km'][0]:g}–{band['nominal_km'][1]:g} км "
                                          f"не измерено"})
                continue
            cells = search_cells(band["search_m"], grid.resolution_m)
            # лучи не должны упираться в край: не больше трети меньшей стороны сетки
            cap = max(1, min(grid.shape) // 3)
            capped = cells > cap
            used = min(cells, cap)
            classes = geomorphons(str(dem_tif), str(tmp_path / f"forms_{band['name']}.tif"),
                                  search=used, flat_deg=flat_deg)
            report = ring_sector_shares(
                classes, radius_m=outer_km * 1000.0,
                min_ring_m=band["r_km"][0] * 1000.0, sectors=sectors,
                transform=grid.transform, x0=x0, y0=y0)
            bands.append({
                "name": band["name"],
                "r_km": [band["r_km"][0], round(outer_km, 1)],
                "nominal_km": list(band["nominal_km"]),
                "grid_half_km": round(half_km, 1),
                "search_m": band["search_m"],
                "search_cells": used,
                "search_capped": capped,
                "resolution_m": round(float(grid.resolution_m), 1),
                "ring": _round_shares(report["ring"]),
                "sectors": [{"from_deg": s["from_deg"], "to_deg": s["to_deg"],
                             "shares": _round_shares(s["shares"])}
                            for s in report["sectors"]],
            })
    if not bands:
        return None
    return {
        "tool": "whitebox.Geomorphons",
        "tool_version": version(),
        "license": "MIT",
        "algo_version": ALGO_VERSION,
        "flat_deg": flat_deg,
        "classes": {str(code): name for code, name in CLASS_NAMES.items()},
        "ridge_classes": list(RIDGE_CLASSES),
        "valley_classes": list(VALLEY_CLASSES),
        "bands": bands,
        "skipped": skipped,
    }


def agreement(classes_a: np.ndarray, classes_b: np.ndarray) -> float:
    """Доля совпавших классов двух растров — для сверки реализаций."""
    ok = (classes_a > 0) & (classes_b > 0) & (classes_a != NODATA) & (classes_b != NODATA)
    if not ok.any():
        return float("nan")
    return float((classes_a[ok] == classes_b[ok]).mean())


def describe() -> dict[str, object]:
    """Короткая сводка для пакета и отчётов."""
    return {"tool": "whitebox.Geomorphons", "version": version(), "license": "MIT",
            "algo_version": ALGO_VERSION, "flat_deg": FLAT_DEG,
            "bands_km": [list(band["nominal_km"]) for band in BANDS], "sectors": SECTORS}
