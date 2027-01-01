"""Высоты зданий и их роль городских 砂 (блок Б).

Только измерение: высота берётся из тега `height`, из `building:levels` (+ крыша) с
пометкой «оценка», из досье (`literature`) или не известна вовсе. Догадки по типу дома
не вводятся: в отчёте честная доля «высота известна у N из M домов».
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

ALGO_VERSION = "1.0.0"
RADIUS_M = 2000
MAX_HEIGHT_M = 850.0
LEVEL_M = 3.0
ROOF_LEVEL_M = 2.5
FEET_M = 0.3048
MIN_ANGLE_DEG = 5.0
TOP_PER_SIDE = 3

EXCLUDE = {"construction", "ruins", "collapsed", "roof", "carport", "parking_entrance"}
CACHE_DIR = Path.home() / ".cache" / "geosite" / "osm"
MIRRORS = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)


def _number(text: str) -> float | None:
    """Число из тега: «12», «12 m», «12,5», «40'» (футы). None — не разобрали."""
    s = str(text).strip().replace(",", ".")
    if not s:
        return None
    feet = s.endswith("'") or s.endswith("ft")
    s = s.rstrip("'").strip()
    for suffix in ("ft", "m", "M"):
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    try:
        value = float(s)
    except ValueError:
        return None
    if feet:
        value *= FEET_M
    return value


def parse_height(props: dict) -> dict:
    """Высота здания из тегов OSM: {height_m, height_source, confidence, reason}."""
    raw = props.get("height")
    if raw is not None:
        text = str(raw).strip()
        if ";" in text:
            return {"height_m": None, "height_source": "unknown", "confidence": "none",
                    "reason": f"несколько чисел через «;»: {text!r}"}
        value = _number(text)
        if value is None:
            return {"height_m": None, "height_source": "unknown", "confidence": "none",
                    "reason": f"не разобрали height={text!r}"}
        if value <= 0 or value > MAX_HEIGHT_M:
            return {"height_m": None, "height_source": "unknown", "confidence": "none",
                    "reason": f"нереальная высота {value:g} м"}
        return {"height_m": round(value, 1), "height_source": "osm_height",
                "confidence": "high", "reason": None}

    levels = props.get("levels", props.get("building:levels"))
    if levels is not None:
        text = str(levels).strip()
        try:
            n_levels = int(float(text.replace(",", ".")))
        except ValueError:
            n_levels = 0
        if n_levels > 0:
            roof = props.get("roof:height")
            if roof is not None:
                roof_m = _number(roof)
            else:
                roof_levels = props.get("roof:levels")
                try:
                    roof_m = float(str(roof_levels).replace(",", ".")) * ROOF_LEVEL_M \
                        if roof_levels is not None else 0.0
                except ValueError:
                    roof_m = 0.0
            value = n_levels * LEVEL_M + (roof_m or 0.0)
            if value > MAX_HEIGHT_M:
                return {"height_m": None, "height_source": "unknown", "confidence": "none",
                        "reason": f"по этажам вышло {value:g} м — больше {MAX_HEIGHT_M:g} м"}
            return {"height_m": round(value, 1), "height_source": "osm_levels",
                    "confidence": "medium", "reason": None}

    lit = props.get("literature_height")
    if lit is not None:
        value = _number(lit)
        if value and 0 < value <= MAX_HEIGHT_M:
            return {"height_m": round(value, 1), "height_source": "literature",
                    "confidence": "high", "reason": None}
    return {"height_m": None, "height_source": "unknown", "confidence": "none",
            "reason": "в OSM нет height и building:levels"}


# ── сбор из OSM ──────────────────────────────────────────────────────────────

def query(lat: float, lon: float, radius_m: int = RADIUS_M) -> str:
    r = int(radius_m)
    return ("[out:json][timeout:180];"
            f'(way(around:{r},{lat},{lon})["building"];'
            f'relation(around:{r},{lat},{lon})["building"];'
            ");out body geom;")


def _cache_path(lat: float, lon: float, radius_m: int) -> Path:
    key = hashlib.sha256(f"{lat:.4f},{lon:.4f},{radius_m}".encode()).hexdigest()[:20]
    return CACHE_DIR / f"buildings-{key}.json"


def fetch_raw(lat: float, lon: float, radius_m: int = RADIUS_M, *,
              allow_network: bool = True, retries: int = 3) -> dict:
    """Сырой ответ Overpass по зданиям, с кешем: сеть только если кеша нет."""
    path = _cache_path(lat, lon, radius_m)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if not allow_network:
        raise FileNotFoundError(f"нет кеша зданий: {path}")
    import urllib.parse
    import urllib.request

    body = urllib.parse.urlencode({"data": query(lat, lon, radius_m)}).encode()
    last: Exception | None = None
    for _ in range(retries):
        for mirror in MIRRORS:
            try:
                req = urllib.request.Request(mirror, data=body,
                                             headers={"User-Agent": "vector-geo-site"})
                with urllib.request.urlopen(req, timeout=240) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if payload.get("elements"):
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(payload), encoding="utf-8")
                return payload
            except Exception as exc:                   # noqa: BLE001
                last = exc
    raise RuntimeError(f"Overpass недоступен: {last}")


def _rings(el: dict) -> list[list[list[float]]]:
    """Контуры элемента OSM (way — один, relation — внешние кольца)."""
    geom = el.get("geometry")
    if geom:
        return [[[pt["lon"], pt["lat"]] for pt in geom if "lon" in pt]]
    out: list[list[list[float]]] = []
    for member in el.get("members") or []:
        if member.get("role") in ("outer", "") and member.get("geometry"):
            out.append([[pt["lon"], pt["lat"]] for pt in member["geometry"] if "lon" in pt])
    return out


def to_geojson(payload: dict, *, osm_date: str = "") -> dict:
    """Элементы Overpass → FeatureCollection зданий с уже разобранной высотой."""
    features: list[dict] = []
    for el in sorted(payload.get("elements") or [], key=lambda e: (e.get("type", ""), e.get("id", 0))):
        tags = el.get("tags") or {}
        cls = tags.get("building")
        if cls in EXCLUDE or not cls:
            continue
        rings = [r for r in _rings(el) if len(r) >= 3]
        if not rings:
            continue
        props: dict[str, Any] = {
            "kind": "building", "class": cls, "name": tags.get("name"),
            "height": tags.get("height"), "levels": tags.get("building:levels"),
            "roof:height": tags.get("roof:height"), "roof:levels": tags.get("roof:levels"),
            "osm_id": f'{el.get("type")}/{el.get("id")}',
        }
        props.update(parse_height({"height": tags.get("height"),
                                   "levels": tags.get("building:levels"),
                                   "roof:height": tags.get("roof:height"),
                                   "roof:levels": tags.get("roof:levels")}))
        features.append({"type": "Feature", "properties": props,
                         "geometry": {"type": "Polygon", "coordinates": rings[0]}}
                        if len(rings) == 1 else
                        {"type": "Feature", "properties": props,
                         "geometry": {"type": "MultiPolygon", "coordinates": [[r] for r in rings]}})
    return {"type": "FeatureCollection", "osm_date": osm_date, "features": features}


def collect(pack_dir: Path, *, allow_network: bool = True) -> dict:
    """`geosite buildings`: запрос OSM → buildings.geojson + высоты в пакете."""
    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    site = pack["site"]
    payload = fetch_raw(site["lat"], site["lon"], RADIUS_M, allow_network=allow_network)
    date = ((payload.get("osm3s") or {}).get("timestamp_osm_base") or "")[:10]
    geo = to_geojson(payload, osm_date=date)
    (pack_dir / "buildings.geojson").write_text(
        json.dumps(geo, ensure_ascii=False) + "\n", encoding="utf-8")
    return geo


# ── built_forms: какие дома работают как 砂 ──────────────────────────────────

def _centroid(coords: list[list[float]]) -> tuple[float, float]:
    """Центр площади контура, а не среднее вершин (замыкающая точка искажает среднее)."""
    ring = list(coords)
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring = ring[:-1]
    try:
        from shapely.geometry import Polygon
        c = Polygon(ring).centroid
        return float(c.x), float(c.y)
    except Exception:                                  # noqa: BLE001
        xs = [c[0] for c in ring]
        ys = [c[1] for c in ring]
        return sum(xs) / len(xs), sum(ys) / len(ys)


def _bilinear(grid, x: float, y: float) -> float | None:
    from .profiles import _bilinear as bil
    return bil(grid, x, y)


def _mountain_of(sectors: list[dict], azimuth: float) -> str:
    for sec in sectors:
        lo, hi = sec.get("from_deg"), sec.get("to_deg")
        if lo is None or hi is None:
            continue
        width = (hi - lo) % 360 or 360
        if (azimuth - lo) % 360 < width:
            return str(sec.get("mountain") or "—")
    return "—"


def _side(azimuth: float, facing: float | None) -> str:
    if facing is None:
        return "—"
    delta = (azimuth - facing) % 360
    if delta < 45 or delta >= 315:
        return "front"
    if delta < 135:
        return "right"
    if delta < 225:
        return "back"
    return "left"


def build_forms(pack_dir: Path, *, grid=None) -> dict:
    """Блок `built_forms`: земля под контуром + высота дома → превышение и угол."""
    from pyproj import Transformer
    from shapely.geometry import Point, Polygon, MultiPolygon

    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    site = pack["site"]
    src = pack_dir / "buildings.geojson"
    if not src.exists():
        src = pack_dir / "near.geojson"
    data = json.loads(src.read_text(encoding="utf-8"))
    feats = [f for f in data.get("features") or []

             if (f.get("properties") or {}).get("kind") == "building"]
    site_res = float(((pack.get("files") or {}).get("dtm") or {}).get("source_resolution_m") or 30.0)
    land_layer = getattr(grid, "kind", "dtm") if grid is not None else "dtm"
    has_land = land_layer == "dtm" and grid is not None
    z0 = site.get("elev_m")
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{site['utm_epsg']}", always_xy=True)
    x0, y0 = tr.transform(site["lon"], site["lat"])
    facing = (pack.get("orientation") or {}).get("facing_true_deg")
    sectors = pack.get("sectors") or []

    by_side: dict[str, list[dict]] = {"back": [], "front": [], "left": [], "right": []}
    host = None
    with_height = 0
    for f in feats:
        props = f.get("properties") or {}
        info = parse_height({"height": props.get("height"), "levels": props.get("levels"),
                             "roof:height": props.get("roof:height"),
                             "roof:levels": props.get("roof:levels")})
        if props.get("height_m") is not None:
            info["height_m"] = props["height_m"]
            info["height_source"] = props.get("height_source", "osm_height")
        geom = f.get("geometry") or {}
        if geom.get("type") == "Polygon":
            outer = geom["coordinates"][0]
        elif geom.get("type") == "MultiPolygon":
            outer = geom["coordinates"][0][0]
        elif geom.get("type") == "LineString":
            outer = geom["coordinates"]           # кольцо контуром, как в near.geojson
        else:
            continue
        if len(outer) < 3:
            continue
        lon_c, lat_c = _centroid(outer)
        cx, cy = tr.transform(lon_c, lat_c)
        dist = math.hypot(cx - x0, cy - y0)
        if dist > RADIUS_M:
            continue
        # точка 穴 внутри контура — это host_building, из 砂 исключается
        try:
            ring = outer if len(outer) >= 4 and outer[0] == outer[-1] else outer + [outer[0]]
            inside = Polygon(ring).contains(Point(site["lon"], site["lat"]))
        except Exception:                              # noqa: BLE001
            inside = False
        if inside:
            host = {"osm_id": props.get("osm_id"), "name": props.get("name"),
                    "height_m": info["height_m"]}
            continue
        if info["height_m"] is None:
            continue
        with_height += 1
        az = math.degrees(math.atan2(cx - x0, cy - y0)) % 360
        ground = _bilinear(grid, cx, cy) if has_land else None
        rel_top = angle = None
        if ground is not None and z0 is not None:
            rel_top = round(ground + info["height_m"] - float(z0), 1)
            angle = round(math.degrees(math.atan2(ground + info["height_m"] - float(z0), dist)), 1)
        side = _side(az, facing)
        row = {"osm_id": props.get("osm_id"), "name": props.get("name"),
               "height_m": info["height_m"], "height_source": info["height_source"],
               "confidence": info["confidence"], "dist_m": round(dist),
               "angle_deg": angle, "rel_top_m": rel_top,
               "mountain": _mountain_of(sectors, az), "side": side}
        if side in by_side and angle is not None and angle >= MIN_ANGLE_DEG:
            by_side[side].append(row)
    for side in by_side:
        by_side[side].sort(key=lambda r: -(r.get("angle_deg") or 0))
        by_side[side] = by_side[side][:TOP_PER_SIDE]
    block = {"radius_m": RADIUS_M, "osm_date": data.get("osm_date"),
             "count": len(feats), "with_height": with_height,
             "height_known_share": round(with_height / len(feats), 3) if feats else 0.0,
             "by_side": by_side, "host_building": host,
             "dem_layer": land_layer if has_land else "dsm",
             "min_angle_deg": MIN_ANGLE_DEG}
    if not has_land:
        block["note"] = "только DSM — высота земли неизвестна, rel_top_m и angle_deg не считались"
    pack["built_forms"] = block
    from .pack import _dump_pack
    (pack_dir / "site_pack.json").write_text(_dump_pack(pack) + "\n", encoding="utf-8")
    return block
