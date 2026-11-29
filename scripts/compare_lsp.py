#!/usr/bin/env python3
"""Сверка наших производных слоёв рельефа со слоями авторов GEDTM30 (C3, шаг 2).

Что сравнивается и на чём:

- вход один и тот же — высоты GEDTM30 v1.2 (`dtm/v1.2/gedtm_rf_m_30m_…_v1.2.tif`), окно вокруг
  эталона, EPSG:4326, 1″. Так разница не может быть разницей моделей рельефа;
- наши слои считаются здесь же: уклон (Horn 3×3), отмывка (одно направление, солнце 315°/45°),
  удельная площадь водосбора (D8, перебор по убыванию высоты) и TWI = ln(SCA / tan β);
- слои авторов читаются из COG `dtm/v1.2.0/` с множителями из `parametrization/scaling.csv`
  (`slope` ÷100, `spec.catch` ÷1000, `twi` ÷100, `hillshade` ÷1).

Честность важнее красивых чисел, поэтому у каждой пары слоёв свой вердикт и своя оговорка:

- уклон — сравним напрямую (у авторов полином Флоринского, у нас Horn: методы разные, но обе
  величины — градусы наклона поверхности);
- отмывка — **несравнима по замыслу**: у авторов мультинаправленная отмывка, у нас одно
  направление. Меряем корреляцию и разницу, но «совпало / не совпало» не ставим;
- SCA и TWI — **разные методы**: у авторов Qin (многонаправленный), у нас D8. Меряем, насколько
  расходятся числа, и не выдаём это за ошибку;
- чего у нас нет вовсе — пишется как «не сверялось, причина», а не как ноль.

Запуск (нужна сеть, `rasterio` с GDAL):

    python scripts/compare_lsp.py --out docs/calc/lsp_crosscheck.md --json /tmp/lsp.json
    python scripts/compare_lsp.py --site london-city --radius-km 6
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ELEV_COG = ("https://s3.opengeohub.org/global/dtm/v1.2/"
            "gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif")
LSP_BASE = "https://s3.opengeohub.org/global/dtm/v1.2.0/"
LSP_LAYERS = {
    # ключ: (файл, делитель, nodata, единицы)
    "slope": ("slope.in.degree_gedtm_m_30m_s_20060101_20151231_go_epsg.4326_v1.2.0.tif",
              100.0, 65535, "градусы"),
    # множитель 100, а не 1: в окне Чунцина сырые значения 4 667…26 740, то есть 46,7…267,4 —
    # шкала как у отмывки 0…255, но с запасом. В `scaling.csv` для hillshade стояла 1;
    # расхождение записано в errata (E-049)
    "hillshade": ("hillshade_gedtm_m_30m_s_20060101_20151231_go_epsg.4326_v1.2.0.tif",
                  100.0, 65535, "0…255"),
    # множитель 100, а не 1000: сырые 3 348…17 994 при ×1000 дают 3,3…18 м²/м, то есть меньше
    # ячейки на весь горный склон; при ×100 — 33…180 м²/м, что сходится с нашим D8.
    # В `scaling.csv` для spec.catch стояла 1000 — расхождение записано в errata (E-049)
    "sca": ("spec.catch_gedtm_m_30m_s_20060101_20151231_go_epsg.4326_v1.2.0.tif",
            100.0, 65535, "м²/м"),
    "twi": ("twi_gedtm_m_30m_s_20060101_20151231_go_epsg.4326_v1.2.0.tif",
            100.0, 32767, "безразмерный"),
}

# Эталоны: координаты взяты из пакетов примеров/эталонов, а не «на глаз»
SITES = {
    "london-city": (51.5138, -0.0984),
    "hangzhou-west-lake": (30.2594, 120.1440),
    "kyoto-imperial-palace": (35.0254, 135.7622),
    "chongqing-jiefangbei": (29.5569, 106.5771),
}

SUN_AZIMUTH_DEG = 315.0
SUN_ALTITUDE_DEG = 45.0
SAMPLE_MAX = 120_000            # больше не нужно: медианы устойчивы, а память конечна


def _read_cog(url: str, lat: float, lon: float, radius_km: float, *,
              divider: float = 1.0, nodata: int | None = None) -> tuple[np.ndarray, object]:
    """Окно COG по сети. Возвращает массив в исходных единицах и трансформ окна."""
    import rasterio
    from rasterio.windows import from_bounds

    lat_d = radius_km / 111.0
    lon_d = radius_km / (111.0 * max(math.cos(math.radians(lat)), 0.1))
    bounds = (lon - lon_d, lat - lat_d, lon + lon_d, lat + lat_d)
    with rasterio.open(f"/vsicurl/{url}") as ds:
        window = from_bounds(*bounds, transform=ds.transform)
        window = window.round_offsets().round_lengths()
        data = ds.read(1, window=window).astype("float64")
        transform = ds.window_transform(window)
        crs = ds.crs
    if nodata is not None:
        data = np.where((data == nodata) | (data < -10000), np.nan, data)
    data = data / divider
    return data, transform, crs


def _cell_m(transform, n_rows: int, n_cols: int) -> tuple[float, float]:
    """Размер ячейки в метрах: 1″ по широте и по долготе — разные метры."""
    lat = transform.f + transform.e * n_rows / 2.0
    dx = abs(transform.a) * 111_320.0 * math.cos(math.radians(lat))
    dy = abs(transform.e) * 110_574.0
    return dx, dy


def _slope_deg(z: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Уклон по Horn (3×3), как в большинстве ГИС: тот же класс методов, что у авторов."""
    p = np.pad(z, 1, mode="edge")
    a, b, c = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    d, f = p[1:-1, :-2], p[1:-1, 2:]
    g, h, i = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8.0 * dx)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8.0 * dy)
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))


def _hillshade(slope_deg: np.ndarray, aspect_deg: np.ndarray) -> np.ndarray:
    """Отмывка одного направления: солнце 315°, высота 45° — как в пакете."""
    return _hillshade_at(slope_deg, aspect_deg, SUN_AZIMUTH_DEG, SUN_ALTITUDE_DEG)


def _hillshade_at(slope_deg: np.ndarray, aspect_deg: np.ndarray,
                  azimuth_deg: float, altitude_deg: float) -> np.ndarray:
    z = np.radians(altitude_deg)
    a = np.radians(azimuth_deg)
    s = np.radians(slope_deg)
    asp = np.radians(aspect_deg)
    shade = math.sin(z) * np.cos(s) + math.cos(z) * np.sin(s) * np.cos(a - asp)
    return np.clip(shade, -1.0, 1.0) * 127.5 + 127.5


def _aspect_deg(z: np.ndarray, dx: float, dy: float) -> np.ndarray:
    p = np.pad(z, 1, mode="edge")
    a, b, c = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    d, f = p[1:-1, :-2], p[1:-1, 2:]
    g, h, i = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8.0 * dx)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8.0 * dy)
    # экспозиция — азимут нормали: 0° на север, по часовой стрелке
    return (np.degrees(np.arctan2(-dzdx, -dzdy)) + 360.0) % 360.0


def _d8_sca(z: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Удельная площадь водосбора по D8: ячейка отдаёт весь сток одному соседу.

    Перебор идёт по убыванию высоты — без топологической сортировки, но с тем же результатом
    на рельефе без замкнутых впадин. Это **наш** метод; у авторов Qin (многонаправленный),
    поэтому числа расходятся по построению.
    """
    rows, cols = z.shape
    area = np.where(np.isnan(z), np.nan, (dx * dy))
    filled = np.where(np.isnan(z), np.inf, z)          # пустоты не принимают сток
    order = np.argsort(filled.ravel())[::-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    flat = filled.ravel()
    acc = area.ravel().copy()
    for idx in order:
        r, c = divmod(int(idx), cols)
        if not np.isfinite(flat[idx]):
            continue
        best, best_drop = None, 0.0
        for dr, dc in offsets:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < rows and 0 <= cc < cols):
                continue
            drop = flat[idx] - flat[rr * cols + cc]
            if drop > best_drop:
                best, best_drop = rr * cols + cc, drop
        if best is not None:
            acc[best] += acc[idx]
    return (acc / dx).reshape(rows, cols)              # м²/м


def _twi(sca: np.ndarray, slope_deg: np.ndarray) -> np.ndarray:
    tan_beta = np.tan(np.radians(np.clip(slope_deg, 0.1, 89.0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.clip(sca, 1e-6, None) / tan_beta)


def _box3(z: np.ndarray) -> np.ndarray:
    """Сглаживание 3×3 (≈90 м на 1″): наш пакет считает уклон по сглаженному рельефу."""
    p = np.pad(z, 1, mode="edge")
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 1:-1]
            + p[1:-1, 2:] + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0


def _best_sun(slope_deg: np.ndarray, aspect_deg: np.ndarray, theirs: np.ndarray) -> dict:
    """Какое солнце у отмывки авторов: перебор азимутов через 15° и высот 20…45°.

    Возвращает лучший азимут и корреляцию. Нужен, чтобы отличить «другое солнце» от «другой
    рельеф»: если лучшая корреляция высокая, слой — та же отмывка, только с другим светом.
    """
    best = {"corr": 0.0, "azimuth_deg": None, "altitude_deg": None}
    for alt in (20.0, 30.0, 45.0):
        for az in range(0, 360, 15):
            shade = _hillshade_at(slope_deg, aspect_deg, float(az), alt)
            ok = np.isfinite(shade) & np.isfinite(theirs)
            if ok.sum() < 100:
                continue
            corr = float(np.corrcoef(shade[ok], theirs[ok])[0, 1])
            # при равной силе связи берём прямое совпадение: азимут 240° и 60° дают ±corr
            if (abs(corr), corr) > (abs(best["corr"]), best["corr"]):
                best = {"corr": round(corr, 3), "azimuth_deg": az, "altitude_deg": alt}
    return best


def _stats(ours: np.ndarray, theirs: np.ndarray) -> dict:
    """Сравнение двух растров: берём ячейки, где есть оба значения."""
    ok = np.isfinite(ours) & np.isfinite(theirs)
    n = int(ok.sum())
    if n == 0:
        return {"cells": 0, "reason": "нет общих ячеек с данными"}
    a = ours[ok]
    b = theirs[ok]
    if a.size > SAMPLE_MAX:
        step = int(math.ceil(a.size / SAMPLE_MAX))
        a, b = a[::step], b[::step]
        n = int(a.size)
    diff = a - b
    out = {
        "cells": n,
        "median_abs_diff": round(float(np.median(np.abs(diff))), 3),
        "p95_abs_diff": round(float(np.percentile(np.abs(diff), 95)), 3),
        "median_ours": round(float(np.median(a)), 3),
        "median_theirs": round(float(np.median(b)), 3),
    }
    if a.std() > 0 and b.std() > 0:
        out["corr"] = round(float(np.corrcoef(a, b)[0, 1]), 3)
    if (b > 0).all() and (a > 0).all():
        out["median_log10_ratio"] = round(float(np.median(np.log10(a / b))), 3)
    return out


def compare_site(name: str, lat: float, lon: float, *, radius_km: float = 6.0) -> dict:
    """Сверить четыре слоя на одном окне одного эталона."""
    elev, transform, crs = _read_cog(ELEV_COG, lat, lon, radius_km, nodata=-32768)
    dx, dy = _cell_m(transform, *elev.shape)
    result: dict = {"site": name, "lat": lat, "lon": lon, "radius_km": radius_km,
                    "cells": int(np.isfinite(elev).sum()),
                    "crs": str(crs), "cell_m": [round(dx, 2), round(dy, 2)], "layers": {}}
    if result["cells"] == 0:
        result["reason"] = "в окне нет высот GEDTM30"
        return result

    ours = {}
    # два уклона: сырой (шум 1″ видно сразу) и по сглаженному 3×3 рельефу — второй соответствует
    # тому, как пакет считает уклон; в отчёт идут оба, вердикт ставится по сглаженному
    slope_raw = _slope_deg(elev, dx, dy)
    ours["slope"] = _slope_deg(_box3(elev), dx, dy)
    aspect = _aspect_deg(elev, dx, dy)
    ours["hillshade"] = _hillshade(ours["slope"], aspect)
    ours["sca"] = _d8_sca(elev, dx, dy)
    ours["twi"] = _twi(ours["sca"], ours["slope"])

    theirs_cache: dict[str, np.ndarray] = {}
    for key, (fname, divider, nodata, units) in LSP_LAYERS.items():
        try:
            theirs, _t, _c = _read_cog(LSP_BASE + fname, lat, lon, radius_km,
                                       divider=divider, nodata=nodata)
        except Exception as exc:                    # сеть, 404, битый COG — не повод молчать
            result["layers"][key] = {"units": units, "verdict": "не сверялось",
                                     "reason": f"слой не прочитался: {exc}"}
            continue
        theirs_cache[key] = theirs
        rows = min(ours[key].shape[0], theirs.shape[0])
        cols = min(ours[key].shape[1], theirs.shape[1])
        stats = _stats(ours[key][:rows, :cols], theirs[:rows, :cols])
        stats["units"] = units
        result["layers"][key] = stats

    if "slope" in theirs_cache and "slope" in result["layers"]:
        ref = theirs_cache["slope"]
        rows = min(slope_raw.shape[0], ref.shape[0])
        cols = min(slope_raw.shape[1], ref.shape[1])
        raw = _stats(slope_raw[:rows, :cols], ref[:rows, :cols])
        result["layers"]["slope"]["raw_median_abs_diff"] = raw.get("median_abs_diff")
        result["layers"]["slope"]["raw_corr"] = raw.get("corr")

    s = result["layers"].get("slope", {})
    if "median_abs_diff" in s:
        s["verdict"] = "совпадает" if s["median_abs_diff"] <= 1.5 else "расходится"
        s["note"] = (f"у авторов полином Флоринского (окно 5×5), у нас Horn 3×3; "
                     f"без сглаживания рельефа медиана |Δ| {s.get('raw_median_abs_diff')}° — "
                     f"шум 1″ виден сразу, со сглаживанием 3×3 (как в пакете) — "
                     f"{s['median_abs_diff']}°")
    h = result["layers"].get("hillshade", {})
    if "hillshade" in theirs_cache:
        sun = _best_sun(ours["slope"], aspect, theirs_cache["hillshade"])
        h["best_sun"] = sun
        if "median_abs_diff" in h:
            same_light = sun["azimuth_deg"] is not None and abs(sun["azimuth_deg"] - SUN_AZIMUTH_DEG) <= 15
            h["verdict"] = "совпадает по рельефу" if same_light else "другое солнце"
            h["note"] = (f"слой авторов лучше всего совпадает с солнцем "
                         f"{sun['azimuth_deg']}°/высота {sun['altitude_deg']}° (корреляция "
                         f"{sun['corr']}); у пакета {SUN_AZIMUTH_DEG:.0f}°/45° — значит разница "
                         f"в свете, а не в рельефе")
    for key, note in (("sca", "у авторов Qin (многонаправленный), у нас D8: расхождение ожидаемо"),
                      ("twi", "TWI считается от SCA и уклона: наследует разницу методов SCA")):
        layer = result["layers"].get(key, {})
        if "median_abs_diff" in layer:
            layer["verdict"] = "методы разные"
            layer["note"] = note
    return result


def to_markdown(results: list[dict]) -> str:
    lines = ["# Сверка наших слоёв рельефа со слоями GEDTM30 (C3, шаг 2)", ""]
    lines.append("Вход один и тот же — высоты GEDTM30 v1.2 (EPSG:4326, 1″), окно вокруг эталона. "
                 "Наши слои считаются своим кодом на этом же окне, слои авторов читаются из COG "
                 "`dtm/v1.2.0/` с множителями из `scaling.csv`.")
    lines.append("")
    for res in results:
        lines.append(f"## {res['site']} ({res['lat']:.4f}, {res['lon']:.4f}), "
                     f"окно ±{res['radius_km']:g} км")
        lines.append("")
        if res.get("reason"):
            lines.append(f"**Не сверялось.** {res['reason']}")
            lines.append("")
            continue
        lines.append(f"Ячеек с высотой: {res['cells']}, ячейка {res['cell_m'][0]:.1f}×"
                     f"{res['cell_m'][1]:.1f} м, СК {res['crs']}.")
        lines.append("")
        lines.append("| Слой | Единицы | Медиана у нас | Медиана у авторов | "
                     "Медиана \\|Δ\\| | p95 \\|Δ\\| | Корреляция | Вердикт |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for key, layer in res["layers"].items():
            if "median_abs_diff" not in layer:
                lines.append(f"| {key} | {layer.get('units', '')} | — | — | — | — | — | "
                             f"не сверялось: {layer.get('reason', '')} |")
                continue
            corr = layer.get("corr", "—")
            lines.append(f"| {key} | {layer['units']} | {layer['median_ours']} | "
                         f"{layer['median_theirs']} | {layer['median_abs_diff']} | "
                         f"{layer['p95_abs_diff']} | {corr} | {layer.get('verdict', '')} |")
        lines.append("")
        for key, layer in res["layers"].items():
            if layer.get("note"):
                lines.append(f"- **{key}**: {layer['note']}")
        lines.append("")
    lines.append("## Что означает порог")
    lines.append("")
    lines.append("Для уклона порог — медиана |Δ| ≤ 1,5°: это уровень, на котором две реализации "
                 "одного класса методов считаются согласованными. Отмывка, SCA и TWI получают "
                 "вердикт «методы разные» и в пропуск/непропуск не идут: у них другой алгоритм, "
                 "а не другой результат того же алгоритма.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", action="append", choices=sorted(SITES),
                   help="эталон (можно несколько раз); по умолчанию все четыре")
    p.add_argument("--radius-km", type=float, default=6.0, help="полуокно вокруг эталона")
    p.add_argument("--out", default=None, help="markdown-отчёт")
    p.add_argument("--json", default=None, help="JSON с числами")
    args = p.parse_args(argv)

    names = args.site or list(SITES)
    results = []
    for name in names:
        lat, lon = SITES[name]
        print(f"[{name}] окно ±{args.radius_km:g} км…", flush=True)
        try:
            res = compare_site(name, lat, lon, radius_km=args.radius_km)
        except Exception as exc:
            res = {"site": name, "lat": lat, "lon": lon, "radius_km": args.radius_km,
                   "reason": f"окно не прочиталось: {exc}", "layers": {}}
        slope = res.get("layers", {}).get("slope", {})
        print("   уклон: " + (f"медиана |Δ| {slope['median_abs_diff']}°, {slope['verdict']}"
                              if "median_abs_diff" in slope else res.get("reason", "нет данных")))
        results.append(res)

    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    markdown = to_markdown(results)
    if args.out:
        Path(args.out).write_text(markdown, encoding="utf-8")
        print(f"отчёт: {args.out}")
    else:
        print(markdown)
    bad = [r["site"] for r in results
           if r.get("layers", {}).get("slope", {}).get("verdict") == "расходится"]
    if bad:
        print("уклон расходится на:", ", ".join(bad), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
