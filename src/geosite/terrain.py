"""Рельеф участка: 24 горы, четыре духа, драконья жила, описание точки.

Модуль только измеряет: высоты, углы, расстояния, доли. Оценок «хорошо / плохо» здесь нет.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import geo
from .dem import DemGrid, gradient, smooth

ALGO_VERSION = "3.9.0"

EYE_M = 2.0          # высота глаз для угла горизонта
RINGS_KM = [(0.0, 0.5), (0.5, 2.0), (2.0, 8.0), (8.0, 50.0)]
HILL_THRESHOLD_M = 5.0   # превышение над точкой, с которого считаем «возвышенность»


@dataclass
class PolarFrame:
    """Полярные координаты пикселей относительно участка в UTM."""
    dist: np.ndarray
    bearing: np.ndarray
    valid: np.ndarray


def polar_frame(grid: DemGrid, x0: float, y0: float, *,
                offset_deg: float | None = None) -> PolarFrame:
    """Расстояние и **истинный** азимут каждого пикселя от точки участка.

    В UTM сеточный север повёрнут к центральному меридиану зоны (у Лондона на 2.27°) —
    без поправки повёрнуты все секторы. Поправка считается по CRS самой сетки, поэтому
    для азимутальной проекции она нулевая, а для UTM подставляется сама.
    """
    h, w = grid.data.shape
    rows, cols = np.mgrid[0:h, 0:w]
    xs = grid.transform.c + (cols + 0.5) * grid.transform.a
    ys = grid.transform.f + (rows + 0.5) * grid.transform.e
    dx, dy = xs - x0, ys - y0
    dist = np.hypot(dx, dy)
    if offset_deg is None:
        offset_deg = geo.offset_for_grid(grid, x0, y0)
    bearing = (np.degrees(np.arctan2(dx, dy)) + offset_deg) % 360.0
    valid = ~np.isnan(grid.data)
    return PolarFrame(dist, bearing, valid)


def sector_slice(bearing: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Маска сектора с учётом перехода через 360°."""
    lo, hi = geo.normalize_deg(lo), geo.normalize_deg(hi)
    if lo <= hi:
        return (bearing >= lo) & (bearing < hi)
    return (bearing >= lo) | (bearing < hi)


@dataclass
class MountainMetrics:
    name: str
    rings: list[dict] = field(default_factory=list)


def mountain_sectors(grid: DemGrid, frame: PolarFrame, z0: float,
                     rings: list[tuple[float, float]] = RINGS_KM) -> list[MountainMetrics]:
    """24 горы × кольца: превышение, угол горизонта, доля возвышенностей."""
    rel = grid.data - z0
    out: list[MountainMetrics] = []
    for idx, name in enumerate(geo.MOUNTAINS):
        center = idx * geo.SECTOR_DEG
        mask_sector = sector_slice(frame.bearing, center - geo.HALF_SECTOR, center + geo.HALF_SECTOR)
        rings_out = []
        for r0, r1 in rings:
            band = mask_sector & (frame.dist >= r0 * 1000.0) & (frame.dist < r1 * 1000.0)
            mask = band & frame.valid
            # G4.4: пустоты (море, дыры радарной съёмки) не интерполируются, но и не молчат:
            # ноль вместо «нет данных» читался бы как «здесь плоско» (как в E-025)
            void_share = round(float(np.mean(~frame.valid[band])), 4) if band.any() else None
            if not mask.any():
                rings_out.append({"r_km": [r0, r1], "max_rel_elev_m": None, "mean_rel_elev_m": None,
                                  "horizon_deg": None, "horizon_azimuth": None, "hill_share": None,
                                  "peaks": [], "void_share": void_share})
                continue
            vals = rel[mask]
            dists = frame.dist[mask]
            # S5: пустое кольцо даёт null с причиной, а не RuntimeWarning из nanmean.
            # «Не измерено» ≠ «плоско»: у арктической точки DEM нет вовсе.
            measured = np.isfinite(vals)
            if not measured.any():
                rings_out.append({"r_km": [r0, r1], "max_rel_elev_m": None,
                                  "mean_rel_elev_m": None, "horizon_deg": None,
                                  "horizon_azimuth": None, "hill_share": None, "peaks": [],
                                  "void_share": void_share, "reason": "кольцо без измерений"})
                continue
            vals = vals[measured]
            dists = dists[measured]
            # E-064: угол — с поправкой на кривизну Земли и преломление; высоты не трогаем
            seen = vals - EYE_M - geo.curvature_drop_m(dists)
            angles = np.degrees(np.arctan2(seen, np.maximum(dists, 1.0)))
            imax = int(np.argmax(angles))
            rings_out.append({
                "r_km": [r0, r1],
                "max_rel_elev_m": round(float(np.nanmax(vals)), 1),
                "mean_rel_elev_m": round(float(np.nanmean(vals)), 1),
                "horizon_deg": round(float(angles[imax]), 2),
                "horizon_azimuth": round(float(frame.bearing[mask][measured][imax]), 1),
                "hill_share": round(float(np.mean(vals > HILL_THRESHOLD_M)), 3),
                "peaks": [],
                "void_share": void_share,
            })
        out.append(MountainMetrics(name, rings_out))
    return out


@dataclass
class SpiritMetrics:
    rel_elev_m: float
    dist_km: float
    continuity: float
    azimuth_deg: float | None = None    # азимут самой высокой точки сектора (E-059)
    note: str = ""


def _sector_stats(frame: PolarFrame, rel: np.ndarray, center_deg: float, half_width: float,
                  r_max_km: float, azimuth_bins: int = 24, r_min_km: float = 1.0) -> SpiritMetrics:
    mask = (sector_slice(frame.bearing, center_deg - half_width, center_deg + half_width)
            & (frame.dist <= r_max_km * 1000.0) & (frame.dist >= r_min_km * 1000.0) & frame.valid)
    if not mask.any():
        return SpiritMetrics(0.0, 0.0, 0.0, note="нет данных в секторе")
    vals, dists, brg = rel[mask], frame.dist[mask], frame.bearing[mask]
    keep = vals > HILL_THRESHOLD_M
    rel_max = float(vals.max())
    i_max = int(np.argmax(vals))
    dist_km = float(dists[i_max] / 1000.0)   # расстояние до самой высокой точки сектора
    azimuth = float(brg[i_max])              # и её азимут (раньше ставили по оси сектора)
    # непрерывность: доля азимутальных корзин, где есть возвышенность в пределах r_max
    lo = geo.normalize_deg(center_deg - half_width)
    bins = ((brg[keep] - lo) % 360.0 / (2 * half_width) * azimuth_bins).astype(int) if keep.any() else np.array([], dtype=int)
    continuity = len(np.unique(bins[bins < azimuth_bins])) / azimuth_bins if keep.any() else 0.0
    return SpiritMetrics(round(rel_max, 1), round(dist_km, 2), round(float(continuity), 2),
                         azimuth_deg=round(azimuth, 1))


def four_spirits(grid: DemGrid, frame: PolarFrame, z0: float, facing_deg: float,
                 *, meso_km: float = 8.0) -> dict:
    """Четыре духа считаются от оси участка, а не от сторон света."""
    rel = grid.data - z0
    behind = geo.normalize_deg(facing_deg + 180.0)
    tortoise = _sector_stats(frame, rel, behind, 45.0, meso_km)
    bird = _sector_stats(frame, rel, facing_deg, 45.0, meso_km)
    dragon = _sector_stats(frame, rel, facing_deg - 90.0, 45.0, meso_km)   # слева от смотрящего
    tiger = _sector_stats(frame, rel, facing_deg + 90.0, 45.0, meso_km)    # справа
    # H4: имена нейтральные — «сзади, спереди, слева, справа» от наблюдателя, стоящего в доме
    # лицом к фасаду. Кто здесь 玄武 и кто 青龍, решает навык по школе.
    return {
        "back": {"rel_elev_m": tortoise.rel_elev_m, "dist_km": tortoise.dist_km, "continuity": tortoise.continuity,
                 "azimuth_deg": tortoise.azimuth_deg},
        "front": {"rel_elev_m": bird.rel_elev_m, "dist_km": bird.dist_km, "continuity": bird.continuity,
                  "azimuth_deg": bird.azimuth_deg,
                  "open_plain_km": round(bird.dist_km if bird.dist_km else meso_km, 2), "table_hill": None},
        "left": {"rel_elev_m": dragon.rel_elev_m, "dist_km": dragon.dist_km, "continuity": dragon.continuity,
                 "azimuth_deg": dragon.azimuth_deg},
        "right": {"rel_elev_m": tiger.rel_elev_m, "dist_km": tiger.dist_km, "continuity": tiger.continuity,
                  "azimuth_deg": tiger.azimuth_deg},
        "left_vs_right": round(dragon.rel_elev_m - tiger.rel_elev_m, 1),
    }


@dataclass
class VeinResult:
    length_km: float
    drop_m: float
    bends: int
    saddles: int | None
    peak_xy: tuple[float, float] | None
    peak_elev: float
    path: list[tuple[float, float]]


def dragon_vein(grid: DemGrid, x0: float, y0: float, z0: float, *,
                steps_m: tuple[float, ...] = (500.0, 1000.0, 2000.0),
                max_km: float = 50.0, min_climb_m: float = 0.1) -> VeinResult:
    """Хребет вверх от участка до высшей точки (локального максимума).

    Путь только вверх и без возврата в пройденные ячейки: из точки перебираются восемь
    направлений на трёх дальностях (0.5 / 1 / 2 км), берётся самое высокое среди тех, что
    выше текущей высоты и ещё не пройдены. Нет такого — путь обрывается: это и есть вершина.
    Раньше на пологом склоне разрешались «плоские» шаги, путь уходил вниз на полметра,
    счётчик сбрасывался и жила наматывала 50 км по кругу (ложные изгибы, «живой дракон»).
    Длина считается по фактическим шагам, изгибы — с гистерезисом 60°.
    Выбранный дальний шаг (2 км) дробим по 500 м вдоль того же луча и берём самую высокую
    точку луча: иначе путь перелетает вершину и разворачивается назад (Лондон: 9,5 вместо
    8,5 км, ревью #94).
    """
    path = [(x0, y0)]
    x, y, z_prev = x0, y0, z0
    bends, turn_accum = 0, 0.0
    prev_dir: float | None = None

    def _cell(px: float, py: float) -> tuple[int, int]:
        col, row = ~grid.transform @ (px, py)
        return int(round(col)), int(round(row))

    visited = {_cell(x0, y0)}
    total_len = 0.0
    for _ in range(int(max_km * 1000 / min(steps_m))):
        best = None
        for step in steps_m:
            for a in range(0, 360, 45):
                dx = math.cos(math.radians(a)) * step
                dy = math.sin(math.radians(a)) * step
                nx, ny = x + dx, y + dy
                if _cell(nx, ny) in visited:
                    continue
                z = grid.point_value(nx, ny)
                if math.isnan(z) or z < z_prev + min_climb_m:
                    continue
                if best is None or z > best[2] + 1e-6:
                    best = (dx, dy, z, step, nx, ny)
        if best is None:
            break                                  # выше некуда (или всё пройдено) — вершина
        dx, dy, z_new, step, nx, ny = best
        if step > min(steps_m):
            # дробим луч: из 2000 м берём ту точку через 500 м, где выше (вершина может
            # быть на 1500 м; без этого жила перелетает и разворачивается назад)
            n_sub = int(round(step / min(steps_m)))
            z_best, x_best, y_best = z_new, nx, ny
            for k in range(1, n_sub):
                sx, sy = x + dx * k / n_sub, y + dy * k / n_sub
                if _cell(sx, sy) in visited:
                    continue
                zz = grid.point_value(sx, sy)
                if math.isnan(zz) or zz < z_prev + min_climb_m:
                    continue
                if zz > z_best + 1e-6:
                    z_best, x_best, y_best = zz, sx, sy
            z_new, nx, ny = z_best, x_best, y_best
        direction = geo.azimuth_xy(nx - x, ny - y, geo.offset_for_grid(grid, x0, y0))
        if prev_dir is not None:
            turn_accum += geo.angle_distance(direction, prev_dir)
            if turn_accum >= 60.0:
                bends += 1
                turn_accum = 0.0
        prev_dir = direction
        total_len += math.hypot(nx - x, ny - y)
        x, y, z_prev = nx, ny, z_new
        path.append((x, y))
        visited.add(_cell(x, y))
        if total_len > max_km * 1000:
            break
    peak_z = grid.point_value(*path[-1])
    return VeinResult(round(total_len / 1000.0, 2),
                      round(float(peak_z - z0), 1) if not math.isnan(peak_z) else 0.0,
                      bends, None, (path[-1][0], path[-1][1]),
                      round(float(peak_z), 1) if not math.isnan(peak_z) else 0.0, path)


def _landforms_block(meso, macro, *, x0: float, y0: float, enabled: bool) -> dict:
    """C3: формы рельефа по кольцам и 24 секторам — или причина, почему их нет.

    Молча не пропускаем: если инструмент не установлен или расчёт упал, в пакете `landforms: null`
    и строка в `terrain_notes`. Пустые доли выглядели бы как измерение «ровно».
    """
    import os

    from . import landforms as lf

    if not enabled or os.environ.get("GEOSITE_LANDFORMS", "1") in ("0", "false", "False"):
        return {"landforms": None, "terrain_notes": ["формы рельефа: выключены настройкой"]}
    if not lf.available():
        return {"landforms": None, "terrain_notes": [
            "формы рельефа: WhiteboxTools не установлен (extra [landforms]) — поле не пишется"]}
    try:
        report = lf.rings_report(meso, macro, x0=x0, y0=y0)
    except Exception as exc:                              # внешняя программа может упасть
        return {"landforms": None, "terrain_notes": [f"формы рельефа: расчёт не выполнен ({exc})"]}
    if report is None:
        return {"landforms": None, "terrain_notes": ["формы рельефа: пустой ответ инструмента"]}
    notes = [f"формы рельефа: {item['reason']}" for item in report.get("skipped") or []]
    return {"landforms": report, "terrain_notes": notes} if notes else {"landforms": report}


def point_description(grid: DemGrid, x0: float, y0: float) -> dict:
    """Уклон, экспозиция, форма места (чаша / уступ / гребень / низина)."""
    slope, aspect = gradient(grid)
    col, row = ~grid.transform @ (x0, y0)
    r, c = int(row), int(col)
    z0 = grid.point_value(x0, y0)
    if not (0 <= r < grid.data.shape[0] and 0 <= c < grid.data.shape[1]):
        return {"slope_deg": None, "aspect_deg": None, "shape": "вне сетки", "elev_m": z0}
    local_slope = float(slope[r, c])
    local_aspect = float(aspect[r, c])
    k = max(3, int(round(200 / grid.resolution_m)) | 1)
    around = grid.data[max(0, r - k):r + k + 1, max(0, c - k):c + k + 1]
    measured = np.isfinite(around)
    lifted = (float(grid.data[r, c]) - float(np.nanmean(around[measured]))) if measured.any() else None
    if lifted is None:
        # S5: окрестность не измерена — форма не «склон», а «не измерено»
        return {"slope_deg": None if not np.isfinite(local_slope) else round(local_slope, 1),
                "aspect_deg": None if not np.isfinite(local_aspect) else round(local_aspect, 1),
                "shape": "не измерено", "elev_m": z0}
    if lifted > 8:
        shape = "гребень"
    elif lifted < -8:
        shape = "низина"
    elif local_slope < 2:
        shape = "плоско / уступ"
    else:
        shape = "склон"
    return {"slope_deg": round(local_slope, 1), "aspect_deg": round(local_aspect, 1),
            "shape": shape, "elev_m": round(float(z0), 1),
            "lift_over_200m_m": round(float(lifted), 1)}


def measure_site(lat: float, lon: float, *, crs: int | str, resolution_m: float,
                 macro_km: float = 20.0, meso_km: float = 8.0,
                 facing_deg: float | None = None, smooth_m: float = 300.0,
                 point_smooth_m: float = 90.0, dem_path=None,
                 macro_grid=None, meso_grid=None, with_landforms: bool = True):
    """Полный замер рельефа: макро- и мезо-охваты в UTM.

    `macro_grid` / `meso_grid` — готовые сетки (DTM из `dtm.grid`): тогда сеть не нужна и
    считаются те же величины, но по земле, а не по поверхности. Иначе грузится DSM.
    """
    from pyproj import Transformer

    from .dem import load_dem, load_dem_file

    tr = Transformer.from_crs("EPSG:4326", geo.crs_str(crs), always_xy=True)
    x0, y0 = tr.transform(lon, lat)

    if dem_path is not None:
        macro = load_dem_file(dem_path)
        meso = macro
    elif macro_grid is not None:
        macro = macro_grid
    else:
        macro = load_dem(lat, lon, macro_km, crs=crs, resolution_m=max(resolution_m, 90.0))
    # Готовая сетка или файл могут быть в другой СК, чем запрошенная: тогда координаты участка
    # надо пересчитать в СК сетки. Иначе точка уезжает за край (высота null, кольца пустые)
    grid_crs = getattr(macro, "crs", None)
    if grid_crs and str(grid_crs) != geo.crs_str(crs):
        x0, y0 = Transformer.from_crs("EPSG:4326", grid_crs, always_xy=True).transform(lon, lat)
    macro_s = smooth(macro, smooth_m)
    z0 = macro_s.point_value(x0, y0)
    if dem_path is None:
        meso = meso_grid if meso_grid is not None else load_dem(
            lat, lon, meso_km, crs=crs, resolution_m=resolution_m)
    meso_s = smooth(meso, min(smooth_m, 120.0))
    z0_meso = meso_s.point_value(x0, y0)
    if math.isnan(z0):
        z0 = z0_meso

    frame_macro = polar_frame(macro_s, x0, y0)
    sectors = mountain_sectors(macro_s, frame_macro, z0)

    result = {
        "elev_m": None if math.isnan(z0) else round(float(z0), 1),
        "elev_meso_m": None if math.isnan(z0_meso) else round(float(z0_meso), 1),
        "sectors": [{"mountain": m.name, "rings": m.rings} for m in sectors],
        "frame": frame_macro,
        "grid_macro": macro_s,
        "grid_meso": meso_s,
        # Точку считаем по сглаженному слою: на 30-метровом DSM крыши дают уклон 20° и «гребень»
        "point": point_description(smooth(meso, max(point_smooth_m, 9 * resolution_m)), x0, y0),
        "x0": x0, "y0": y0,
        # откуда рельеф: пакет обязан сказать, Copernicus это или запасной SRTM
        "dem_source": getattr(macro, "source", "copernicus"),
        "dem_label": getattr(macro, "label", ""),
        "dem_kind": getattr(macro, "kind", "dsm_smoothed"),
        "dem_vertical_datum": getattr(macro, "vertical_datum", None),
        "dem_resolution_m": getattr(macro, "resolution_m", None),
        "dem_attribution": getattr(macro, "attribution", ""),
    }
    # E-052: пустота приходит из сетки как NaN, а не как None — сравнение с None её не видело
    measured = not math.isnan(z0)
    if facing_deg is not None and measured:
        result["four_spirits"] = four_spirits(macro_s, frame_macro, z0, facing_deg, meso_km=meso_km)
    # E-031: высота точки не измерена (пустота DEM в самой точке) — относительные высоты
    # и жила считаются от чего-то, а не от нуля: `null` с причиной честнее выдуманного нуля
    if not measured:
        result["dragon_vein"] = None
        result["terrain_notes"] = list(result.get("terrain_notes") or []) + [
            "рельеф: высота точки не измерена (пустота DEM) — четыре духа и жила не считаются"]
        return result
    vein = dragon_vein(macro_s, x0, y0, z0)
    # путь жилы в пакете (долгота, широта): карта, отчёт, QGIS и 3D рисуют одно и то же
    from pyproj import Transformer
    inv = Transformer.from_crs(geo.crs_str(crs), "EPSG:4326", always_xy=True)
    vx, vy = zip(*vein.path)
    vlon, vlat = inv.transform(list(vx), list(vy))
    vein_ll = [[round(float(lon), 6), round(float(lat), 6)] for lon, lat in zip(vlon, vlat)]
    result["dragon_vein"] = {
        "to_peak": None,
        "path": vein_ll,
        "length_km": vein.length_km,
        "drop_m": vein.drop_m,
        "bends": vein.bends,
        "saddles": vein.saddles,
        # «живой» дракон — извилистый: много изгибов на длине; прямой луч — «мёртвый»
        "alive": vein.bends >= max(3, int(vein.length_km / 10)),
        "peak_elev_m": vein.peak_elev,
    }
    result.update(_landforms_block(meso_s, macro_s, x0=x0, y0=y0, enabled=with_landforms))
    return result
