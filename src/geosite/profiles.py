"""Профили высот по осям 坐向 и 龍虎 (блок А).

Оси строятся от фасада: «тыл — фасад» (facing + 180° → facing) и «Дракон — Тигр»
(facing − 90° → facing + 90°). Высоты — из DTM пакета (`dtm.grid`), интерполяция
билинейная, шаг не мельче половины родной ячейки. Пороги погрешности — из сверки
GEDTM30 с лидаром (`docs/calc/dtm.md`), записаны в `docs/calc/profiles.md`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ALGO_VERSION = "1.0.0"

# Пороги «вывода о форме не делать» (docs/calc/dtm.md: p95 сверки с лидаром)
GEDTM_NOISE_M = 6.0            # GEDTM30, открытая местность (AHN p95 5,73)
GEDTM_NOISE_BUILT_M = 8.0      # GEDTM30, застройка ≥ 30 % кольца (Лондон p95 7,99)
BUILT_SHARE_LIMIT = 0.30
LIDAR_NOISE_M = 0.5            # лидар — рабочее значение

HALF_KM_MAIN = 2.0             # основной профиль отчёта
HALF_KM_FAR = 10.0             # жила и крупная вода
HALF_KM_NEAR = 0.5             # только при лидаре

SIDE8 = ("С", "СВ", "В", "ЮВ", "Ю", "ЮЗ", "З", "СЗ")


def _side8(az: float | None) -> str:
    if az is None:
        return "—"
    return SIDE8[int(round((az % 360) / 45.0)) % 8]


def _bilinear(grid, x: float, y: float) -> float | None:
    """Билинейная высота в точке сетки; NaN на любом углу ячейки — разрыв, None."""
    inv = ~grid.transform
    col, row = inv @ (x, y)
    c, r = col - 0.5, row - 0.5
    c0, r0 = int(math.floor(c)), int(math.floor(r))
    data = grid.data
    if r0 < 0 or c0 < 0 or r0 + 1 >= data.shape[0] or c0 + 1 >= data.shape[1]:
        return None
    vals = (data[r0, c0], data[r0, c0 + 1], data[r0 + 1, c0], data[r0 + 1, c0 + 1])
    if any(v != v for v in vals):
        return None
    fc, fr = c - c0, r - r0
    top = vals[0] * (1 - fc) + vals[1] * fc
    bottom = vals[2] * (1 - fc) + vals[3] * fc
    return float(top * (1 - fr) + bottom * fr)


def noise_threshold(pack: dict, source_res: float | None = None) -> tuple[float, str]:
    """Порог погрешности рельефа: по источнику, который реально вернул dtm.grid()."""
    dtm = (pack.get("files") or {}).get("dtm") or {}
    source_res = float(source_res or dtm.get("source_resolution_m") or dtm.get("resolution_m")
                       or 30.0)
    if source_res <= 2.0:
        return LIDAR_NOISE_M, "лидар: рабочее значение 0,5 м"
    built = float((pack.get("land_cover") or {}).get("built") or 0.0)
    if built >= BUILT_SHARE_LIMIT:
        return GEDTM_NOISE_BUILT_M, ("GEDTM30 в застройке ≥ 30 % (p95 7,99 м против EA LIDAR) "
                                     "— порог 8 м")
    return GEDTM_NOISE_M, "GEDTM30 на открытой местности (p95 5,73 м против AHN) — порог 6 м"


def axis_specs(pack: dict) -> tuple[list[dict], float | None]:
    """Оси в истинных азимутах и поправка сходимости меридианов (utm) или None (aeqd)."""
    orient = pack.get("orientation") or {}
    site = pack.get("site") or {}
    facing = orient.get("facing_true_deg")
    conv = None
    if site.get("grid_crs_kind") == "utm" and site.get("convergence_deg") is not None:
        conv = float(site["convergence_deg"])
    if facing is None:
        # без фасада — юг–север и запад–восток, без подписей 坐, 向, 龍, 虎
        return ([{"id": "south_north", "from_deg": 180.0, "to_deg": 0.0, "labels": ("юг", "север")},
                 {"id": "west_east", "from_deg": 270.0, "to_deg": 90.0, "labels": ("запад", "восток")}],
                conv)
    facing = float(facing) % 360
    tail, front = (facing + 180) % 360, facing
    dragon, tiger = (facing - 90) % 360, (facing + 90) % 360
    return ([{"id": "back_front", "from_deg": tail, "to_deg": front,
              "labels": (f"тыл 坐, {_side8(tail)}", f"фасад 向, {_side8(front)}")},
             {"id": "dragon_tiger", "from_deg": dragon, "to_deg": tiger,
              "labels": (f"Дракон 青龍, {_side8(dragon)}", f"Тигр 白虎, {_side8(tiger)}")}],
            conv)


def sample_axis(grid, x0: float, y0: float, z0: float, az_true: float,
                conv: float | None, half_km: float, step_m: float) -> list[tuple[float, float | None]]:
    """Отсчёт по оси: (расстояние от точки, м; превышение над точкой, м | None — разрыв)."""
    az_grid = (az_true - (conv or 0.0)) % 360
    ux, uy = math.sin(math.radians(az_grid)), math.cos(math.radians(az_grid))
    n = int(round(half_km * 1000 / step_m))
    out: list[tuple[float, float | None]] = []
    for i in range(-n, n + 1):
        d = i * step_m
        z = _bilinear(grid, x0 + ux * d, y0 + uy * d)
        out.append((d, None if z is None else z - z0))
    return out


def _read_wide(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except Exception:                                   # noqa: BLE001
        return {}


def _crossings(pack_dir: Path, grid, pack: dict, axis: dict, half_km: float,
               x0: float, y0: float, conv: float | None) -> list[dict]:
    """Пересечения оси с водой из water.geojson: вид, имя, расстояние, сторона."""
    path = pack_dir / "water.geojson"
    wide = pack_dir / "water25.geojson"
    if half_km > 5.0 and wide.exists():
        path = wide                                    # Нил на 8 км есть только в широком слое
    if not path.exists():
        return []
    try:
        from pyproj import Transformer
        from shapely.geometry import LineString, shape
        from shapely.ops import transform as shp_transform
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                   # noqa: BLE001
        return []
    tr = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True).transform
    # латинские имена по исходному name: арабское имя в отчёте читается с перестановкой
    latin: dict[str, str] = {}
    for source_data in (data, _read_wide(wide)):
        for f2 in source_data.get("features") or []:
            pr2 = f2.get("properties") or {}
            if pr2.get("name") and (pr2.get("name_ru") or pr2.get("name_en")):
                latin[str(pr2["name"])] = str(pr2.get("name_ru") or pr2.get("name_en"))
    az1 = (axis["from_deg"] - (conv or 0.0)) % 360
    az2 = (axis["to_deg"] - (conv or 0.0)) % 360
    half = half_km * 1000
    p1 = (x0 + math.sin(math.radians(az1)) * half, y0 + math.cos(math.radians(az1)) * half)
    p2 = (x0 + math.sin(math.radians(az2)) * half, y0 + math.cos(math.radians(az2)) * half)
    line = LineString([p1, p2])
    out: list[dict] = []
    for feat in data.get("features") or []:
        props = feat.get("properties") or {}
        try:
            geom = shp_transform(tr, shape(feat["geometry"]))
            hit = line.intersection(geom)
        except Exception:                               # noqa: BLE001
            continue
        if hit.is_empty:
            continue
        pts = [hit] if hit.geom_type == "Point" else list(getattr(hit, "geoms", []))
        dists = []
        for pt in pts:
            if pt.geom_type == "Point":
                dx, dy = pt.x - x0, pt.y - y0
                # сторона: вперёд по оси — к to_deg
                along = (dx * math.sin(math.radians(az2)) + dy * math.cos(math.radians(az2)))
                dists.append(along)
        if not dists:
            continue
        d = min(dists, key=abs)
        side = "back" if d < 0 else "front"
        if axis["id"] == "dragon_tiger":
            side = "left" if d < 0 else "right"
        name = (props.get("name_ru") or props.get("name_en") or props.get("name")
                or "без названия")
        if any("\u0600" <= ch <= "\u06ff" for ch in str(name)):
            name = latin.get(str(props.get("name")), str(name))
        out.append({"kind": props.get("kind"), "name": name,
                    "dist_m": round(abs(d)), "side": side})
    # совпадающие пересечения (один объект двумя линиями) — одна строка, имя важнее прочерка
    merged: list[dict] = []
    for c in sorted(out, key=lambda c: c["dist_m"]):
        for m in merged:
            same_place = abs(m["dist_m"] - c["dist_m"]) <= 30 and m["side"] == c["side"]
            names_fit = (m.get("name") == c.get("name")
                         or m.get("name") == "без названия" or c.get("name") == "без названия")
            if same_place and names_fit:
                if m.get("name") == "без названия":
                    m["name"] = c["name"]
                break
        else:
            merged.append(dict(c))
    out = merged
    # крупная вода не должна теряться за ближними каналами: Нил на 8,2 км — в списке всегда
    major = [c for c in out if c.get("kind") in ("river", "sea", "bay")][:4]
    rest = [c for c in out if c not in major][:4]
    return sorted(major + rest, key=lambda c: c["dist_m"])


def _side_stats(profile: list[tuple[float, float | None]], sign: int,
                min_dist_m: float = 500.0) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Вершина и впадина одной стороны, не ближе `min_dist_m` от точки.

    500 м отсекают склон под самой точкой: «1,5 м на 15 м» о тыле ничего не говорит.
    """
    vals = [(d, r) for d, r in profile
            if r is not None and d * sign > 0 and abs(d) >= min_dist_m]
    if not vals:
        return None
    return max(vals, key=lambda p: p[1]), min(vals, key=lambda p: p[1])


def _stats(profile: list[tuple[float, float | None]], axis_id: str) -> dict:
    rel = [r for _, r in profile if r is not None]
    if not rel:
        return {}
    out: dict[str, Any] = {"relief_m": round(max(rel) - min(rel), 1)}
    a, b = _side_stats(profile, -1), _side_stats(profile, +1)
    if axis_id == "back_front":
        # сзади — вершина опоры, спереди — самая низкая точка (открытость)
        out["a"] = a[0] if a else None
        out["b"] = b[1] if b else None
        out["keys"] = ("back_max", "front_min")
    else:
        # 龍 и 虎 — обе вершины: сравнение «кто выше» не должно быть min против max
        out["a"] = a[0] if a else None
        out["b"] = b[0] if b else None
        out["keys"] = ("left_max", "right_max")
    return out


BAR_RADIUS_M = 25.0
BAR_MAX_PER_AXIS = 24


def _bars(pack_dir: Path, pack: dict, spec: dict, half_km: float, x0: float, y0: float,
          conv: float, z0: float, grid, res: float, tr) -> list[dict]:
    """Столбики домов: известная высота и не дальше 25 м от оси (А5).

    Основание — земля вокруг контура (как в built_forms), а не рельеф на самой оси:
    иначе пирамида или дом стояли бы на своём следе.
    """
    from .buildings import _ground_around, load_dossier_heights, parse_height
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import nearest_points

    src = pack_dir / "buildings.geojson"
    if not src.exists():
        src = pack_dir / "near.geojson"
    if not src.exists():
        return [], 0
    data = json.loads(src.read_text(encoding="utf-8"))
    dossier = load_dossier_heights(pack_dir)
    az = math.radians(spec["to_deg"] - (conv or 0.0))   # как sample_axis и вода
    ux, uy = math.sin(az), math.cos(az)
    out: list[dict] = []
    for f in data.get("features") or []:
        props = f.get("properties") or {}
        if props.get("kind") != "building":
            continue
        info = parse_height({"height": props.get("height"), "levels": props.get("levels"),
                             "roof:height": props.get("roof:height"),
                             "roof:levels": props.get("roof:levels")})
        if props.get("height_m") is not None:
            info["height_m"] = props["height_m"]
        source = props.get("height_source", "osm_height" if info["height_m"] else "unknown")
        for item in dossier:
            if ((item.get("osm_id") and item.get("osm_id") == props.get("osm_id"))
                    or (item.get("name") and item.get("name") == props.get("name"))) \
                    and item.get("height_m") is not None:
                info["height_m"] = round(float(item["height_m"]), 1)
                source = "literature"
                break
        if info["height_m"] is None:
            continue
        geom = f.get("geometry") or {}
        if geom.get("type") == "Polygon":
            outer = geom["coordinates"][0]
        elif geom.get("type") == "MultiPolygon":
            outer = geom["coordinates"][0][0]
        elif geom.get("type") == "LineString":
            outer = geom["coordinates"]
        else:
            continue
        if len(outer) < 3:
            continue
        ring = outer if len(outer) >= 4 and outer[0] == outer[-1] else outer + [outer[0]]
        site = pack.get("site") or {}
        if site.get("lat") is not None:
            try:                                       # host_building: точка внутри дома
                if Polygon(ring).contains(Point(site["lon"], site["lat"])):
                    continue
            except Exception:                          # noqa: BLE001
                pass
        ring_utm = [tr.transform(x, y) for x, y in ring]
        # расстояние до контура, а не до углов: длинный дом может пересечь ось серединой стены
        axis_line = LineString([(x0 - ux * half_km * 1000, y0 - uy * half_km * 1000),
                                (x0 + ux * half_km * 1000, y0 + uy * half_km * 1000)])
        wall = LineString(ring_utm)
        perp = axis_line.distance(wall)
        if perp > BAR_RADIUS_M:
            continue
        on_axis, _ = nearest_points(axis_line, wall)
        s_m = (on_axis.x - x0) * ux + (on_axis.y - y0) * uy
        if abs(s_m) > half_km * 1000:
            continue
        ground = _ground_around(grid, ring_utm, res)
        if ground is None:
            continue
        out.append({"s_m": round(s_m), "base_rel_m": round(ground - z0, 1),
                    "top_rel_m": round(ground + info["height_m"] - z0, 1),
                    "height_m": info["height_m"], "height_source": source,
                    "name": props.get("name"), "dist_m": round(perp, 1)})
    # плотная застройка: до 24 самых высоких на ось, иначе столбики закрывают линию земли
    total = len(out)
    if total > BAR_MAX_PER_AXIS:
        out = sorted(out, key=lambda b: -b["height_m"])[:BAR_MAX_PER_AXIS]
    return sorted(out, key=lambda b: b["s_m"]), total


def build_block(pack_dir: Path, grid, *, halves: tuple[float, ...] | None = None,
                source_res: float | None = None) -> dict:
    """Блок `profiles` из готовой сетки DTM (для тестов — своя синтетическая сетка)."""
    from pyproj import Transformer

    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    site = pack.get("site") or {}
    lat0, lon0 = site["lat"], site["lon"]
    # координаты — в сетке рельефа (grid.crs), а не в utm_epsg: у Лондона это aeqd,
    # и поправка сходимости к UTM там не применяется — иначе ось поворачивается на 2,27°
    transformer = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    x0, y0 = transformer.transform(lon0, lat0)
    point_elev = _bilinear(grid, x0, y0)
    if point_elev is None:
        raise ValueError("в точке нет высоты DTM — профиль не строится")
    # Отсчёт — от той же опорной высоты, что у стражей (site.elev_m из сглаженной сетки):
    # сырой DTM в точке стоит на пирамиде/соборе, и его след даёт «выступ» 15–20 м.
    reference = site.get("elev_m")
    z0 = float(reference) if reference is not None else float(point_elev)

    grid_res = float(getattr(grid, "resolution_m", 30.0) or 30.0)
    src_res = float(source_res or getattr(grid, "source_resolution_m", None) or grid_res)
    threshold, threshold_reason = noise_threshold(pack, src_res)
    step_m = max(grid_res / 2.0, 1.0)                  # шаг не мельче половины ячейки сетки
    lidar = src_res <= 2.0 and grid_res <= 2.0
    halves = halves or ((HALF_KM_MAIN, HALF_KM_FAR, HALF_KM_NEAR) if lidar
                        else (HALF_KM_MAIN, HALF_KM_FAR))
    specs, conv = axis_specs(pack)
    axes: list[dict] = []
    for half_km in halves:
        for spec in specs:
            profile = sample_axis(grid, x0, y0, z0, spec["to_deg"], conv, half_km, step_m)
            st = _stats(profile, spec["id"])
            if not st:
                continue
            bars, bars_total = _bars(pack_dir, pack, spec, half_km, x0, y0, conv, z0, grid,
                                     grid_res, transformer)
            entry: dict[str, Any] = {
                "id": spec["id"], "from_deg": round(spec["from_deg"], 1),
                "to_deg": round(spec["to_deg"], 1), "half_km": half_km,
                "labels": list(spec["labels"]),
                "relief_m": st["relief_m"],
                "within_noise": st["relief_m"] < threshold,
                "crossings": _crossings(pack_dir, grid, pack, spec, half_km, x0, y0, conv),
                "buildings": bars,
                "buildings_total": bars_total,
            }
            k_a, k_b = st["keys"]
            a, b = st["a"], st["b"]
            entry[k_a] = ({"rel_m": round(a[1], 1), "dist_m": round(abs(a[0]))} if a else None)
            entry[k_b] = ({"rel_m": round(b[1], 1), "dist_m": round(abs(b[0]))} if b else None)
            entry["_profile"] = [(round(d), None if r is None else round(r, 2)) for d, r in profile]
            axes.append(entry)
    return {
        "algo_version": ALGO_VERSION,
        "dem_layer": getattr(grid, "kind", "dtm") or "dtm",
        "source": getattr(grid, "source", None),
        "source_resolution_m": src_res,
        "grid_resolution_m": grid_res,
        "step_m": step_m,
        "noise_threshold_m": threshold,
        "noise_reason": threshold_reason,
        "point_elev_m": round(point_elev, 1),
        "reference_elev_m": round(z0, 1),
        "axes": axes,
    }


def compute(pack_dir: Path) -> dict:
    """Посчитать профили по пакету через dtm.grid и записать profiles.json + блок в пакет."""
    from . import dtm

    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    site = pack.get("site") or {}
    grid, info = dtm.grid(site["lat"], site["lon"], crs=site.get("grid_crs") or f"EPSG:{site['utm_epsg']}",
                          radius_km=HALF_KM_FAR + 0.5, resolution_m=30.0)
    if grid is None:
        raise SystemExit(f"нет DTM для профилей: {info.get('reason')}")
    src_res = float(getattr(grid, "source_resolution_m", None) or info.get("resolution_m") or 30.0)
    block = build_block(pack_dir, grid, halves=(HALF_KM_MAIN, HALF_KM_FAR), source_res=src_res)

    if src_res <= 2.0 and getattr(grid, "resolution_m", 30.0) > 2.0:
        # лидар есть — ближний профиль ±500 м считаем на метровке, а не на 30-метровой сетке
        near_grid, near_info = dtm.grid(site["lat"], site["lon"],
                                        crs=site.get("grid_crs") or f"EPSG:{site['utm_epsg']}",
                                        radius_km=HALF_KM_NEAR + 0.1, resolution_m=1.0)
        if near_grid is not None:
            near = build_block(pack_dir, near_grid, halves=(HALF_KM_NEAR,), source_res=src_res)
            block["axes"] = near["axes"] + block["axes"]

    (pack_dir / "profiles.json").write_text(
        json.dumps(block, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    pack["profiles"] = {k: v for k, v in block.items() if k != "axes"}
    pack["profiles"]["axes"] = [{k: v for k, v in a.items() if k != "_profile"} for a in block["axes"]]
    from .pack import _dump_pack

    (pack_dir / "site_pack.json").write_text(_dump_pack(pack) + "\n", encoding="utf-8")
    return block
