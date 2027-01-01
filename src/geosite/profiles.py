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


def noise_threshold(pack: dict) -> tuple[float, str]:
    """Порог погрешности рельефа для этого пакета и почему он такой."""
    dtm = (pack.get("files") or {}).get("dtm") or {}
    source_res = float(dtm.get("source_resolution_m") or dtm.get("resolution_m") or 30.0)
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


def _crossings(pack_dir: Path, grid, pack: dict, axis: dict, half_km: float,
               x0: float, y0: float, conv: float | None) -> list[dict]:
    """Пересечения оси с водой из water.geojson: вид, имя, расстояние, сторона."""
    path = pack_dir / "water.geojson"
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
        out.append({"kind": props.get("kind"), "name": props.get("name_ru") or props.get("name_en")
                    or props.get("name") or "без названия", "dist_m": round(abs(d)),
                    "side": side})
    out.sort(key=lambda c: c["dist_m"])
    return out[:8]


def _stats(profile: list[tuple[float, float | None]]) -> dict:
    rel = [r for _, r in profile if r is not None]
    if not rel:
        return {}
    return {"relief_m": round(max(rel) - min(rel), 1),
            "back": (max((p for p in profile if p[0] < 0 and p[1] is not None),
                         key=lambda p: p[1], default=None)),
            "front": (min((p for p in profile if p[0] > 0 and p[1] is not None),
                          key=lambda p: p[1], default=None))}


def build_block(pack_dir: Path, grid, *, halves: tuple[float, ...] | None = None) -> dict:
    """Блок `profiles` из готовой сетки DTM (для тестов — своя синтетическая сетка)."""
    from pyproj import Transformer

    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    site = pack.get("site") or {}
    lat0, lon0 = site["lat"], site["lon"]
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{site['utm_epsg']}", always_xy=True)
    x0, y0 = transformer.transform(lon0, lat0)
    z0 = _bilinear(grid, x0, y0)
    if z0 is None:
        raise ValueError("в точке нет высоты DTM — профиль не строится")

    threshold, threshold_reason = noise_threshold(pack)
    src_res = float(((pack.get("files") or {}).get("dtm") or {}).get("source_resolution_m") or 30.0)
    step_m = max(src_res / 2.0, 1.0)                   # шаг не мельче половины родной ячейки
    lidar = src_res <= 2.0
    halves = halves or ((HALF_KM_MAIN, HALF_KM_FAR, HALF_KM_NEAR) if lidar
                        else (HALF_KM_MAIN, HALF_KM_FAR))
    specs, conv = axis_specs(pack)
    axes: list[dict] = []
    for half_km in halves:
        for spec in specs:
            profile = sample_axis(grid, x0, y0, z0, spec["to_deg"], conv, half_km, step_m)
            # профиль считается по оси from_deg → to_deg; знаки: назад (<0) и вперёд (>0)
            st = _stats(profile)
            if not st:
                continue
            entry: dict[str, Any] = {
                "id": spec["id"], "from_deg": round(spec["from_deg"], 1),
                "to_deg": round(spec["to_deg"], 1), "half_km": half_km,
                "labels": list(spec["labels"]),
                "relief_m": st["relief_m"],
                "within_noise": st["relief_m"] < threshold,
                "crossings": _crossings(pack_dir, grid, pack, spec, half_km, x0, y0, conv),
            }
            back, front = st["back"], st["front"]
            if spec["id"] == "back_front":
                entry["back_max"] = ({"rel_m": round(back[1], 1), "dist_m": round(abs(back[0]))}
                                     if back else None)
                entry["front_min"] = ({"rel_m": round(front[1], 1), "dist_m": round(abs(front[0]))}
                                      if front else None)
            else:
                entry["left_max"] = ({"rel_m": round(back[1], 1), "dist_m": round(abs(back[0]))}
                                     if back else None)
                entry["right_max"] = ({"rel_m": round(front[1], 1), "dist_m": round(abs(front[0]))}
                                      if front else None)
            entry["_profile"] = [(round(d), None if r is None else round(r, 2)) for d, r in profile]
            axes.append(entry)
    return {
        "algo_version": ALGO_VERSION,
        "dem_layer": "dtm",
        "source_resolution_m": src_res,
        "step_m": step_m,
        "noise_threshold_m": threshold,
        "noise_reason": threshold_reason,
        "axes": axes,
    }


def compute(pack_dir: Path) -> dict:
    """Посчитать профили по пакету через dtm.grid и записать profiles.json + блок в пакет."""
    from . import dtm

    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    site = pack.get("site") or {}
    grid, info = dtm.grid(site["lat"], site["lon"], crs=site["utm_epsg"],
                          radius_km=HALF_KM_FAR + 0.5, resolution_m=30.0)
    if grid is None:
        raise SystemExit(f"нет DTM для профилей: {info.get('reason')}")
    block = build_block(pack_dir, grid)
    (pack_dir / "profiles.json").write_text(
        json.dumps(block, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    pack["profiles"] = {k: v for k, v in block.items() if k != "axes"}
    pack["profiles"]["axes"] = [{k: v for k, v in a.items() if k != "_profile"} for a in block["axes"]]
    (pack_dir / "site_pack.json").write_text(
        json.dumps(pack, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return block
