"""Острова: суша, со всех сторон окружённая водой в пределах окна (V5, инвариант I-16).

Зачем. Формы водных драконов из 水龍經 живут в масштабе 10–50 км, и главные их элементы —
острова, рукава и заливы. В пакете до сих пор не было понятия «остров», а без него «жемчужное
ожерелье» (T-001) и «извилистая вода, обращённая к залу» (T-002) не описать числами.

Модуль считает по маске воды на сетке 30 м:

- воду — из полигонов OSM (озёра, реки, морские заливы), из моря (`sea.payload_polygons`) и из
  линий русел с тегом `width` (буферизуются по половине ширины);
- остров — связная суша, чей периметр не касается края окна и граничит с водой не меньше чем на
  90 % (допуск на мосты и причалы);
- поля острова — площадь, длина, ширина, вытянутость, азимут оси, ближайшее расстояние до
  участка, какие воды его окружают, роль по геометрии, ширина протоки в самом узком месте и флаг
  искусственного разреза. `channel_width_m: null` — другого берега в окне нет. На сетке 30 м канал
  уже 15 м не виден, поэтому флаг имеет смысл только при мелкой ячейке — около 5 м.

Толкование здесь не делается: классы геометрии нейтральные (`in_channel`, `at_mouth`,
`offshore`), смысл добавляет навык.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

ALGO_VERSION = "2.0.0"

CELL_M = 30.0
MIN_AREA_KM2 = 0.002          # 2 000 м²: мельче — это камень у берега, а не остров
BOUNDARY_WATER_SHARE = 0.90   # доля периметра, которая обязана граничить с водой (I-16)
ARTIFICIAL_CUT_MAX_M = 15.0   # канал уже этого — искусственный разрез
# Эрозия перед разметкой: мост шириной 20–30 м иначе склеивает остров с материком.
# Глубина ровно одна ячейка: на двух пропадает Эллис-Айленд (11 ячеек), а на Манхэттене
# и дамбах Нью-Йорка хватает одной.
BRIDGE_CELLS = 1
NAMES_KINDS = ("sea", "river", "stream", "canal", "lake", "dock")


@dataclass
class Island:
    """Остров и его геометрия. Ни одного слова о смысле — это работа навыка."""

    id: str
    name: str | None
    area_km2: float
    length_km: float
    width_km: float
    elongation: float
    axis_azimuth_deg: float
    centroid_lat: float
    centroid_lon: float
    nearest_m: float
    site_inside: bool
    ring_of: list[dict] = field(default_factory=list)
    sea_share: float = 0.0
    role_hint: str | None = None
    artificial_cut: bool = False
    channel_width_m: float | None = None
    geom: str = "island"


def _circle_mask(n: int, cell: float, radius_m: float) -> np.ndarray:
    half = n * cell / 2.0
    xs = (np.arange(n) + 0.5) * cell - half
    ys = half - (np.arange(n) + 0.5) * cell
    return np.hypot(xs[None, :], ys[:, None]) <= radius_m


def _grid_to_xy(n: int, cell: float, x0: float, y0: float, cols, rows):
    half = n * cell / 2.0
    xs = x0 - half + (np.asarray(cols) + 0.5) * cell
    ys = y0 + half - (np.asarray(rows) + 0.5) * cell
    return xs, ys


def _rasterize_polygons(polygons, n: int, cell: float, x0: float, y0: float) -> np.ndarray:
    """Полигоны (списки (lon, lat)) → маска на сетке. shapely + rasterio, без PyQGIS."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine
    from shapely.geometry import Polygon

    n_half = n * cell / 2.0
    transform = Affine(cell, 0.0, x0 - n_half, 0.0, -cell, y0 + n_half)
    shapes = []
    for poly in polygons:
        shell = poly[0] if isinstance(poly, tuple) else poly
        holes = poly[1] if isinstance(poly, tuple) else []
        if len(shell) < 3:
            continue
        try:
            geom = Polygon(shell, holes=[h for h in (holes or []) if len(h) >= 3])
        except Exception:      # noqa: BLE001 - битый контур не должен ронять пакет
            continue
        if geom.is_empty or not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty:
            continue
        shapes.append(geom)
    if not shapes:
        return np.zeros((n, n), dtype=bool)
    band = rasterize(shapes, out_shape=(n, n), transform=transform, fill=0, default_value=1,
                     all_touched=False, dtype="uint8")
    return band.astype(bool)


def _components(mask: np.ndarray, *, connectivity: int = 8) -> tuple[np.ndarray, int]:
    """Связные компоненты без scipy: обход в ширину по 8 (или 4) соседям."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    rows, cols = mask.shape
    if connectivity == 8:
        steps = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    current = 0
    for r in range(rows):
        for c in range(cols):
            if not mask[r, c] or labels[r, c]:
                continue
            current += 1
            queue = deque([(r, c)])
            labels[r, c] = current
            while queue:
                cr, cc = queue.popleft()
                for dr, dc in steps:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc] and not labels[nr, nc]:
                        labels[nr, nc] = current
                        queue.append((nr, nc))
    return labels, current


def _erode4(mask: np.ndarray) -> np.ndarray:
    """Эрозия на одну ячейку по четырём соседям: снимает мосты и дамбы шириной до двух ячеек."""
    out = mask.copy()
    out[1:, :] &= mask[:-1, :]
    out[:-1, :] &= mask[1:, :]
    out[:, 1:] &= mask[:, :-1]
    out[:, :-1] &= mask[:, 1:]
    return out


def _grow_within(seed: np.ndarray, allowed: np.ndarray, steps: int = 2) -> np.ndarray:
    """Расширить ядро компоненты обратно по суше, но не дальше `steps` ячеек.

    Без ограничения по шагам рост уходит через мост на материк и склеивает остров с ним:
    именно это случилось с Манхэттеном — ядро отдельное, а рост возвращал весь материк.
    """
    current = seed & allowed
    for _ in range(max(1, steps)):
        nxt = current.copy()
        nxt[1:, :] |= current[:-1, :]
        nxt[:-1, :] |= current[1:, :]
        nxt[:, 1:] |= current[:, :-1]
        nxt[:, :-1] |= current[:, 1:]
        nxt &= allowed
        if np.array_equal(nxt, current):
            break
        current = nxt
    return current


def _far_shore(labels: np.ndarray, passable: np.ndarray) -> dict[tuple[int, int], tuple]:
    """Для каждой ячейки и стороны: сколько ячеек воды до берега и чей это берег.

    Берег — номер компоненты суши; 0 — луч вышел за край выборки, другого берега не видно.
    """
    out = {}
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        run = np.zeros(labels.shape, dtype=np.int32)
        shore = np.where(passable, 0, labels)
        size = labels.shape[0] if dr else labels.shape[1]
        order = range(size) if dr < 0 or dc < 0 else range(size - 1, -1, -1)
        for i in order:
            here = np.s_[i, :] if dr else np.s_[:, i]
            j = i + (dr or dc)
            if 0 <= j < size:
                there = np.s_[j, :] if dr else np.s_[:, j]
                shore[here] = np.where(passable[here], shore[there], shore[here])
                run[here] = np.where(passable[here], run[there] + 1, 0)
            else:
                run[here] = passable[here]
        out[dr, dc] = (run, shore)
    return out


def _parse_width_m(tags: dict) -> float | None:
    raw = (tags or {}).get("width")
    if not raw:
        return None
    text = str(raw).replace(",", ".")
    digits = ""
    for ch in text:
        if ch.isdigit() or ch == ".":
            digits += ch
        elif digits:
            break
    try:
        value = float(digits)
    except ValueError:
        return None
    if "km" in text:
        value *= 1000.0
    return value if 0.5 <= value <= 5000 else None


def islands(
    features,
    *,
    lat: float,
    lon: float,
    crs,
    radius_m: float,
    sea_polygons=None,
    cell_m: float = CELL_M,
    names: dict | None = None,
    nearest_mountain: str | None = None,
) -> list[Island]:
    """Найти острова в круге выборки.

    `features` — то же, что в `water.measure_water` (полигоны и линии OSM); `sea_polygons` —
    контуры моря из `sea.payload_polygons`; `names` — подписи `place=island|islet` по ключу
    «lon,lat» (необязательно).
    """
    from pyproj import Transformer

    to_xy = Transformer.from_crs("EPSG:4326", str(crs) if isinstance(crs, int) else crs,
                                 always_xy=True)
    x0, y0 = to_xy.transform(lon, lat)
    n = int(math.ceil(2 * radius_m / cell_m))

    water = np.zeros((n, n), dtype=bool)
    # дыры мультиполигона — это суша внутри воды: остров в озере получается только с ними
    polys = [(f.coords, list(getattr(f, "holes", []) or [])) for f in features
             if getattr(f, "geom", "line") == "area" and f.coords]
    for poly in (sea_polygons or []):
        polys.append((list(poly), []))
    if polys:
        projected = []
        for shell, holes in polys:
            try:
                xs, ys = to_xy.transform([p[0] for p in shell], [p[1] for p in shell])
            except Exception:   # noqa: BLE001
                continue
            proj_holes = []
            for hole in holes:
                try:
                    hx, hy = to_xy.transform([p[0] for p in hole], [p[1] for p in hole])
                except Exception:   # noqa: BLE001
                    continue
                proj_holes.append(list(zip(hx, hy)))
            projected.append((list(zip(xs, ys)), proj_holes))
        water |= _rasterize_polygons(projected, n, cell_m, x0, y0)

    # линии русел с явной шириной: буфер по половине ширины (без ширины линия островов не делит)
    for feature in features:
        if getattr(feature, "geom", "line") != "line" or not feature.coords:
            continue
        width = _parse_width_m(getattr(feature, "tags", {}) or {})
        if not width:
            continue
        xs, ys = to_xy.transform([p[0] for p in feature.coords], [p[1] for p in feature.coords])
        for px, py in zip(xs, ys):
            half_m = width / 2.0
            cells = int(math.ceil(half_m / cell_m))
            cols, rows = np.meshgrid(np.arange(-cells, cells + 1), np.arange(-cells, cells + 1))
            mask = (cols * cell_m) ** 2 + (rows * cell_m) ** 2 <= half_m ** 2
            cc = int((px - (x0 - n * cell_m / 2)) // cell_m)
            rr = int(((y0 + n * cell_m / 2) - py) // cell_m)
            for dc, dr, ok in zip(cols[mask], rows[mask], mask[mask]):
                c, r = cc + int(dc), rr + int(dr)
                if 0 <= r < n and 0 <= c < n:
                    water[r, c] = True

    return islands_from_mask(water, n= n, cell_m=cell_m, x0=x0, y0=y0, crs=crs, lat=lat,
                             lon=lon, features=features, names=names,
                             nearest_mountain=nearest_mountain)


def islands_from_mask(water: np.ndarray, *, n: int, cell_m: float, x0: float, y0: float,
                      crs, lat: float, lon: float, features=(), names: dict | None = None,
                      nearest_mountain: str | None = None) -> list[Island]:
    """Острова по готовой маске воды: одна и та же геометрия для пакета и для силуэта (V6)."""
    from pyproj import Transformer

    to_xy = Transformer.from_crs("EPSG:4326", str(crs) if isinstance(crs, int) else crs,
                                 always_xy=True)
    radius_m = n * cell_m / 2.0
    circle = _circle_mask(n, cell_m, radius_m)
    land = (~water) & circle
    # Мост — это суша шириной 20–30 м. Без снятия таких перемычек Манхэттен склеивается с
    # Бронксом и Нью-Джерси, и острова не находится вовсе. Эрозия на ячейку режет мосты,
    # затем каждая компонента расширяется обратно по суше — площадь остаётся настоящей.
    core = land
    for _ in range(BRIDGE_CELLS):
        core = _erode4(core)
    labels, count = _components(core)
    if count:
        grown = np.zeros_like(labels)
        for label in range(1, count + 1):
            grown[_grow_within(labels == label, land, steps=BRIDGE_CELLS + 1)] = label
        labels = grown
    if not count:
        return []

    # Мост над протокой — не берег: снятые эрозией перемычки (суша без компоненты) луч проходит
    far_shore = _far_shore(np.where(circle, labels, 0), circle & (water | (labels == 0)))
    out: list[Island] = []
    for label in range(1, count + 1):
        cells = labels == label
        area_m2 = float(cells.sum()) * cell_m * cell_m
        if area_m2 / 1e6 < MIN_AREA_KM2:
            continue
        rows, cols = np.nonzero(cells)
        if rows.min() == 0 or cols.min() == 0 or rows.max() == n - 1 or cols.max() == n - 1:
            continue                          # суша касается края окна — это материк
        # I-16: из контактов, выходящих за пределы острова, почти все должны приходиться на
        # воду. Считать долю от всех соседних пар нельзя: у большого острова внутренние пары
        # задавят периметр, и доля воды выйдет 3 % у острова, окружённого водой со всех сторон.
        touching = 0
        other_land = 0
        for r, c in zip(rows, cols):
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < n and 0 <= nc < n):
                    continue
                if labels[nr, nc] == label:
                    continue
                if water[nr, nc]:
                    touching += 1
                else:
                    other_land += 1
        if not (touching + other_land):
            continue
        if touching / (touching + other_land) < BOUNDARY_WATER_SHARE:
            continue

        px, py = _grid_to_xy(n, cell_m, x0, y0, cols, rows)
        # вытянутость по главным осям: собственные числа ковариации координат
        cx, cy = px.mean(), py.mean()
        cov = np.cov(np.vstack([px - cx, py - cy]))
        eigval, eigvec = np.linalg.eigh(cov)
        major = float(np.sqrt(max(eigval[1], 0.0)))     # СКО вдоль оси
        minor = float(np.sqrt(max(eigval[0], 0.0)))
        length_km = 4.0 * major / 1000.0                # ~полный размах для равномерной полосы
        width_km = 4.0 * minor / 1000.0
        elongation = (length_km / width_km) if width_km > 1e-6 else float("inf")
        vx, vy = eigvec[0, 1], eigvec[1, 1]
        azimuth = math.degrees(math.atan2(vx, vy)) % 180.0

        # чем окружён остров: ближайший объект воды у каждой граничной ячейки
        ring: dict[tuple[str, str], int] = {}
        boundary_cells = []
        for r, c in zip(rows, cols):
            near_water = any(0 <= r + dr < n and 0 <= c + dc < n and water[r + dr, c + dc]
                             for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))
            if near_water:
                boundary_cells.append((r, c))
        if boundary_cells:
            bx, by = _grid_to_xy(n, cell_m, x0, y0,
                                 [c for _r, c in boundary_cells],
                                 [r for r, _c in boundary_cells])
            step = max(1, len(bx) // 120)
            for feature in features:
                if not feature.coords:
                    continue
                fxs, fys = to_xy.transform([p[0] for p in feature.coords],
                                           [p[1] for p in feature.coords])
                fx = np.asarray(fxs)[::max(1, len(fxs) // 200)]
                fy = np.asarray(fys)[::max(1, len(fys) // 200)]
                near = 0
                for xi, yi in zip(bx[::step], by[::step]):
                    if float(np.min(np.hypot(fx - xi, fy - yi))) <= cell_m * 2.0:
                        near += 1
                if near:
                    key = (feature.name or "", feature.kind)
                    ring[key] = ring.get(key, 0) + near
        total_ring = sum(ring.values()) or 1
        ring_of = [{"name": name or None, "kind": kind, "share": round(hit / total_ring, 3)}
                   for (name, kind), hit in sorted(ring.items(), key=lambda kv: -kv[1])][:4]
        sea_share = round(sum(h["share"] for h in ring_of if h["kind"] == "sea"), 3)
        river_share = round(sum(h["share"] for h in ring_of
                                if h["kind"] in {"river", "stream", "canal"}), 3)
        if sea_share >= 0.85:
            role = "offshore"
        elif river_share >= 0.6 and sea_share < 0.15:
            role = "in_channel"
        elif sea_share > 0.0:
            role = "at_mouth"
        else:
            # озеро или пруд: трёх ролей из V5 тут нет, и выдумывать четвёртую нельзя —
            # в ring_of записано, какая вода вокруг, этого достаточно
            role = None

        # Ширина протоки — самое узкое место между островом и другим берегом (E-051). Меряется
        # поперёк: от граничной ячейки по четырём сторонам до чужой суши. Расстояние «до ближайшей
        # суши» здесь не годится: у прилегающей воды это берег самого острова, всегда одна ячейка.
        # Косую протоку луч по осям завышает (до √2), точность — ячейка сетки.
        channel: float | None = None
        for r, c in boundary_cells:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and water[nr, nc]:
                    run, shore = far_shore[dr, dc]
                    if shore[nr, nc] not in (0, label):
                        width_est = float(run[nr, nc]) * cell_m
                        channel = width_est if channel is None else min(channel, width_est)

        inv = Transformer.from_crs(str(crs) if isinstance(crs, int) else crs, "EPSG:4326",
                                   always_xy=True)
        clon, clat = inv.transform(cx, cy)
        nearest = float(np.min(np.hypot(px - x0, py - y0))) if len(px) else 0.0
        inside = bool((np.hypot(px - x0, py - y0) <= cell_m).any())

        name = None
        if names:
            for key, value in names.items():
                try:
                    nlon, nlat = (float(v) for v in key.split(","))
                except ValueError:
                    continue
                nx, ny = to_xy.transform(nlon, nlat)
                if float(np.min(np.hypot(px - nx, py - ny))) <= cell_m * 2:
                    name = value
                    break

        out.append(Island(
            id=f"island-{label}",
            name=name,
            area_km2=round(area_m2 / 1e6, 4),
            length_km=round(length_km, 3),
            width_km=round(width_km, 3),
            elongation=round(elongation, 2) if math.isfinite(elongation) else None,
            axis_azimuth_deg=round(azimuth, 1),
            centroid_lat=round(clat, 6),
            centroid_lon=round(clon, 6),
            nearest_m=round(nearest, 1),
            site_inside=inside,
            ring_of=ring_of,
            sea_share=sea_share,
            role_hint=role,
            artificial_cut=channel is not None and channel < ARTIFICIAL_CUT_MAX_M,
            channel_width_m=None if channel is None else round(channel, 1),
        ))

    out.sort(key=lambda i: -i.area_km2)
    return out
