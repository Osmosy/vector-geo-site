#!/usr/bin/env python3
"""Геоморфоны по GRASS r.geomorphon — внешним инструментом, как внешняя проверка (C3).

Запуск в образе QGIS (GRASS внутри), без экрана:

    docker run --rm -v "$PWD/out/hangzhou:/data" -v "$PWD/scripts:/scripts:ro" \\
        qgis/qgis:3.34 sh -c "python3 /scripts/qgis_geomorphon_crosscheck.py \\
            /data/layers/dsm.tif /data/forms_grass.tif --search 17 --flat 1 --dist 0"

GRASS — GPL, поэтому он используется **как внешняя программа**, ровно как QGIS: ни одна строка его
кода в репозиторий не попадает, `.tif` на выходе — обычные данные. Скрипт лежит вне пакета
`geosite` и не импортируется из него.

Если вторым аргументом передан наш растр классов (`--compare`), печатается совпадение и разбор по
классам: сколько процентов у нас и у GRASS.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CLASS_NAMES = {
    1: "плоскость", 2: "вершина", 3: "хребет", 4: "плечо", 5: "отрог",
    6: "склон", 7: "лощина", 8: "подошва", 9: "долина", 10: "впадина",
}


def run_grass(dem: str, out_tif: str, search: int, flat: float, dist: float) -> None:
    script = f"""
set -e
r.in.gdal input={dem} output=dem --overwrite -o
g.region raster=dem
r.geomorphon elevation=dem forms=forms search={search} skip=0 flat={flat} dist={dist} --overwrite
r.out.gdal input=forms output={out_tif} type=Byte --overwrite
"""
    cmd = ["grass", "--tmp-location", "EPSG:32651", "--exec", "bash", "-c", script]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-6:]
        print("GRASS вернул ошибку:", " | ".join(tail), file=sys.stderr)
        raise SystemExit(2)


def _read(path: str):
    """Прочитать растр: в образе QGIS есть GDAL, rasterio нет."""
    try:
        from osgeo import gdal
    except ImportError:                      # локально, вне образа
        import rasterio
        with rasterio.open(path) as ds:
            return ds.read(1)
    gdal.UseExceptions()
    dataset = gdal.Open(path)
    return dataset.GetRasterBand(1).ReadAsArray()


def compare(ours: str, grass: str) -> dict:
    import numpy as np

    a = _read(ours)
    b = _read(grass)
    ok = (a > 0) & (b > 0) & (b != 255) & (a != 255)
    if not ok.any():
        return {"agree": None, "reason": "нет общих годных ячеек"}
    agree = float((a[ok] == b[ok]).mean())
    per_class = {}
    for code, name in CLASS_NAMES.items():
        per_class[name] = {
            "ours": round(float(((a == code) & ok).sum() / ok.sum()), 4),
            "grass": round(float(((b == code) & ok).sum() / ok.sum()), 4),
        }
    return {"agree": round(agree, 4), "cells": int(ok.sum()), "per_class": per_class}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("dem")
    p.add_argument("out_tif")
    p.add_argument("--search", type=int, default=17, help="радиус поиска в ячейках")
    p.add_argument("--flat", type=float, default=1.0, help="порог плоскости, градусы")
    p.add_argument("--dist", type=float, default=0.0, help="дистанция плоскости, ячейки (0 — авто)")
    p.add_argument("--compare", help="наш растр классов для сверки")
    p.add_argument("--min-agree", type=float, default=None,
                   help="порог совпадения (доля): ниже — код возврата 1")
    args = p.parse_args()

    run_grass(args.dem, args.out_tif, args.search, args.flat, args.dist)
    print(f"GRASS: {args.out_tif} (search={args.search}, flat={args.flat}, dist={args.dist})")
    if args.compare:
        result = compare(args.compare, args.out_tif)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        agree = result.get("agree")
        if args.min_agree is not None:
            if agree is None:
                print("сверка невозможна: нет общих ячеек", file=sys.stderr)
                return 1
            if agree < args.min_agree:
                print(f"совпадение {agree:.3f} ниже порога {args.min_agree:.3f}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
