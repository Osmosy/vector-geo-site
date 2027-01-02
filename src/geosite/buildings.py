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

EXCLUDE = {"construction", "ruins", "collapsed", "roof", "carport", "parking_entrance", "no"}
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


def _same(a: list[float], b: list[float]) -> bool:
    return abs(a[0] - b[0]) < 1e-7 and abs(a[1] - b[1]) < 1e-7


def _stitch(lines: list[list[list[float]]]) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Сшить линии по концам в кольца; незамкнутые вернуть отдельно (пропуск с причиной).

    В OSM внешняя граница relation часто разрезана на несколько линий: каждая по
    отдельности — не дом, а кусок стены.
    """
    rest = [list(line) for line in lines if len(line) >= 2]
    rings: list[list[list[float]]] = []
    unclosed: list[list[list[float]]] = []
    while rest:
        cur = rest.pop(0)
        changed = True
        while not _same(cur[0], cur[-1]) and changed:
            changed = False
            for i, line in enumerate(rest):
                if _same(line[0], cur[-1]):
                    cur = cur + line[1:]
                elif _same(line[-1], cur[-1]):
                    cur = cur + list(reversed(line))[1:]
                else:
                    continue
                rest.pop(i)
                changed = True
                break
        if _same(cur[0], cur[-1]) and len(cur) >= 4:
            rings.append(cur[:-1])
        else:
            unclosed.append(cur)
    return rings, unclosed


def _outer_and_holes(el: dict) -> tuple[list[tuple[list, list]], int]:
    """(список (внешнее кольцо, внутренние кольца), число незамкнутых кусков)."""
    geom = el.get("geometry")
    if geom:
        ring = [[pt["lon"], pt["lat"]] for pt in geom if "lon" in pt]
        if len(ring) < 3:
            return [], 1
        if not _same(ring[0], ring[-1]):
            return [], 1
        return [(ring[:-1], [])], 0
    outer_lines: list[list] = []
    inner_lines: list[list] = []
    for member in el.get("members") or []:
        pts = [[pt["lon"], pt["lat"]] for pt in (member.get("geometry") or []) if "lon" in pt]
        if len(pts) < 2:
            continue
        (inner_lines if member.get("role") == "inner" else outer_lines).append(pts)
    outers, unclosed = _stitch(outer_lines)
    inners, _ = _stitch(inner_lines)
    if not outers:
        return [], len(unclosed) or 1
    polys = []
    for outer in outers:
        my_holes = [h for h in inners if _point_in_ring(h[0], outer)]
        polys.append((outer, my_holes))
    return polys, len(unclosed)


def _point_in_ring(pt: list[float], ring: list[list[float]]) -> bool:
    x, y = pt
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _ring_key(ring: list[list[float]]) -> tuple:
    return tuple((round(c[0], 6), round(c[1], 6)) for c in ring[:4])


def _round_ring(ring: list[list[float]]) -> list[list[float]]:
    """Кольцо GeoJSON: 7 знаков и первая точка повторена в конце (R1: замкнутое)."""
    out = [[round(c[0], 7), round(c[1], 7)] for c in ring]
    if out and out[0] != out[-1]:
        out.append(out[0])
    return out


def to_geojson(payload: dict, *, osm_date: str = "", query_text: str | None = None,
               radius_m: int = RADIUS_M) -> dict:
    """Элементы Overpass → FeatureCollection: дворы сохраняются, куски сшиваются,
    незамкнутые контуры пропускаются с причиной, пустые поля не пишутся."""
    features: list[dict] = []
    skipped: list[dict] = []
    seen_ids: set[str] = set()
    seen_rings: set[tuple] = set()
    # relation раньше way: контур с двором важнее отдельной линии того же контура
    order = sorted(payload.get("elements") or [],
                   key=lambda e: (0 if e.get("type") == "relation" else 1, e.get("id", 0)))
    for el in order:
        tags = el.get("tags") or {}
        cls = tags.get("building")
        if cls in EXCLUDE or not cls:
            continue
        oid = f'{el.get("type")}/{el.get("id")}'
        if oid in seen_ids:
            continue
        if el.get("type") == "relation" and tags.get("type") not in (
                None, "multipolygon", "building", "collection"):
            # site-связка (тоннели, комплекс): это не контур одного дома
            skipped.append({"osm_id": oid, "reason": f'relation type={tags.get("type")} — не контур дома'})
            continue
        polys, unclosed = _outer_and_holes(el)
        polys = [p for p in polys if len(p[0]) >= 3]
        if unclosed:
            skipped.append({"osm_id": oid, "reason": f"контур не замкнут: кусков {unclosed}"})
        if not polys:
            continue
        polys = [p for p in polys if _ring_key(p[0]) not in seen_rings]
        if not polys:
            continue
        for outer, _ in polys:
            seen_rings.add(_ring_key(outer))
        seen_ids.add(oid)
        props: dict[str, Any] = {"kind": "building", "class": cls, "osm_id": oid}
        for key, val in (("name", tags.get("name")), ("name_ru", tags.get("name:ru")),
                         ("height", tags.get("height")),
                         ("levels", tags.get("building:levels")),
                         ("roof:shape", tags.get("roof:shape")),
                         ("roof:height", tags.get("roof:height")),
                         ("roof:levels", tags.get("roof:levels")),
                         ("historic", tags.get("historic"))):
            if val is not None:
                props[key] = val
        props.update(parse_height({"height": tags.get("height"),
                                   "levels": tags.get("building:levels"),
                                   "roof:height": tags.get("roof:height"),
                                   "roof:levels": tags.get("roof:levels")}))
        for drop in ("reason",):
            if props.get(drop) is None:
                props.pop(drop, None)
        # историческая постройка: высота в OSM может быть исходной, а не нынешней
        props["height_kind"] = "historical" if tags.get("historic") else "current"
        if len(polys) == 1:
            outer, holes = polys[0]
            geometry = {"type": "Polygon",
                        "coordinates": [_round_ring(outer)] + [_round_ring(h) for h in holes]}
        else:
            geometry = {"type": "MultiPolygon",
                        "coordinates": [[_round_ring(outer)] + [_round_ring(h) for h in holes]
                                        for outer, holes in polys]}
        features.append({"type": "Feature", "properties": props, "geometry": geometry})
    out = {"type": "FeatureCollection", "osm_date": osm_date, "radius_m": int(radius_m),
           "features": features}
    if skipped:
        out["skipped"] = skipped
    if query_text:
        out["query"] = query_text
    return out


def collect(pack_dir: Path, *, allow_network: bool = True) -> dict:
    """`geosite buildings`: запрос OSM → buildings.geojson + высоты в пакете."""
    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    site = pack["site"]
    payload = fetch_raw(site["lat"], site["lon"], RADIUS_M, allow_network=allow_network)
    date = ((payload.get("osm3s") or {}).get("timestamp_osm_base") or "")[:10]
    q = query(site["lat"], site["lon"], RADIUS_M)
    geo = to_geojson(payload, osm_date=date, query_text=q, radius_m=RADIUS_M)
    (pack_dir / "buildings.geojson").write_text(
        json.dumps(geo, ensure_ascii=False) + "\n", encoding="utf-8")
    (pack_dir / "buildings.osm-query.txt").write_text(q + "\n", encoding="utf-8")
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


SIDE_RU = {"back": "тыл", "front": "фасад", "left": "лев", "right": "прав"}
SIDE_BOUNDARIES = {45.0: ("front", "right"), 135.0: ("right", "back"),
                   225.0: ("back", "left"), 315.0: ("left", "front")}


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


def _side_boundary(azimuth: float, facing: float | None, tol: float = 2.0) -> str | None:
    """Дом у границы сторон (ближе 2°): «тыл / лев» — иначе вывод на долях градуса."""
    if facing is None:
        return None
    delta = (azimuth - facing) % 360
    for bdeg, names in SIDE_BOUNDARIES.items():
        d = min(abs(delta - bdeg), 360 - abs(delta - bdeg))
        if d <= tol:
            return f"{SIDE_RU[names[0]]} / {SIDE_RU[names[1]]}"
    return None


def _ground_around(grid, ring_utm, res: float) -> float | None:
    """Земля вокруг контура: медиана точек в кольце 1–2 ячейки от стены.

    Центр контура не годится для исторических объектов: в рельефе там сидит след
    сооружения (пирамида на 21 м выше плато), и высота дома сложилась бы дважды.
    """
    from shapely.geometry import Point, Polygon

    poly = Polygon(ring_utm)
    if not poly.is_valid:
        poly = poly.buffer(0)
    band = poly.buffer(2.5 * res).difference(poly.buffer(0.5 * res))
    if band.is_empty:
        return _bilinear(grid, poly.centroid.x, poly.centroid.y)
    minx, miny, maxx, maxy = band.bounds
    step = max(res / 3.0, 5.0)
    vals: list[float] = []
    y = miny
    while y <= maxy:
        x = minx
        while x <= maxx:
            if band.contains(Point(x, y)):
                v = _bilinear(grid, x, y)
                if v is not None:
                    vals.append(v)
            x += step
        y += step
    if not vals:
        return _bilinear(grid, poly.centroid.x, poly.centroid.y)
    vals.sort()
    return vals[len(vals) // 2]


def load_dossier_heights(pack_dir: Path) -> list[dict]:
    """Высоты из досье (`dossier/heights.yaml`): текст, ссылка, исходная или нынешняя."""
    path = Path(pack_dir) / "dossier" / "heights.yaml"
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    try:
        import yaml
        data = yaml.safe_load(text) or {}
        items = data.get("buildings") if isinstance(data, dict) else []
        return list(items or [])
    except Exception:                                  # noqa: BLE001 — простой разбор без yaml
        out: list[dict] = []
        cur: dict | None = None
        for line in text.splitlines():
            if line.strip().startswith("- "):
                if cur:
                    out.append(cur)
                cur = {}
                line = line.strip()[2:]
            if cur is not None and ":" in line:
                k, v = line.split(":", 1)
                cur[k.strip()] = v.strip().strip('"')
        if cur:
            out.append(cur)
        return out


def build_forms(pack_dir: Path, *, grid=None) -> dict:
    """Блок `built_forms`: земля вокруг контура + высота дома → превышение и угол."""
    from pyproj import Transformer
    from shapely.geometry import Point, Polygon

    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    site = pack["site"]
    src = pack_dir / "buildings.geojson"
    if not src.exists():
        src = pack_dir / "near.geojson"
    data = json.loads(src.read_text(encoding="utf-8"))
    radius = int(data.get("radius_m") or RADIUS_M)
    feats = [f for f in data.get("features") or []
             if (f.get("properties") or {}).get("kind") == "building"]
    land_layer = getattr(grid, "kind", "dtm") if grid is not None else "dtm"
    has_land = land_layer == "dtm" and grid is not None
    res = float(getattr(grid, "resolution_m", 30.0) or 30.0)
    z0 = site.get("elev_m")
    # та же сетка и поправка, что у профилей: из самой сетки рельефа, не из метки пакета
    from . import gridframe

    fr = gridframe.frame(pack, grid)
    tr, x0, y0, conv = fr["transformer"], fr["x0"], fr["y0"], fr["conv"]
    facing = (pack.get("orientation") or {}).get("facing_true_deg")
    sectors = pack.get("sectors") or []
    dossier = load_dossier_heights(pack_dir)

    by_side: dict[str, list[dict]] = {"back": [], "front": [], "left": [], "right": []}
    host = None
    with_height = 0
    for f in feats:
        props = f.get("properties") or {}
        info = parse_height({"height": props.get("height"), "levels": props.get("levels"),
                             "roof:height": props.get("roof:height"),
                             "roof:levels": props.get("roof:levels")})
        kind = props.get("height_kind") or ("historical" if props.get("historic") else "current")
        source_ref = None
        if props.get("height_m") is not None:
            info["height_m"] = props["height_m"]
            info["height_source"] = props.get("height_source", "osm_height")
        for item in dossier:
            same = ((item.get("osm_id") and item.get("osm_id") == props.get("osm_id"))
                    or (item.get("name") and item.get("name") == props.get("name")))
            if same and item.get("height_m") is not None:
                info = {"height_m": round(float(item["height_m"]), 1),
                        "height_source": "literature", "confidence": "high", "reason": None}
                kind = str(item.get("kind") or kind)
                source_ref = str(item.get("source") or "")
                break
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
        ring_utm = [tr.transform(x, y) for x, y in ring]
        try:
            c = Polygon(ring_utm).centroid
            cx, cy = float(c.x), float(c.y)
        except Exception:                              # noqa: BLE001
            cx, cy = _centroid(outer)
            cx, cy = tr.transform(cx, cy)
        dist = math.hypot(cx - x0, cy - y0)
        if dist > radius:
            continue
        try:
            inside = Polygon(ring).contains(Point(site["lon"], site["lat"]))
        except Exception:                              # noqa: BLE001
            inside = False
        known = info["height_m"] is not None
        if known:
            with_height += 1
        if inside:
            host = {"osm_id": props.get("osm_id"), "name": props.get("name"),
                    "name_ru": props.get("name_ru"),
                    "height_m": info["height_m"], "height_source": info["height_source"],
                    "source_ref": source_ref}
            continue
        if not known:
            continue
        # азимут по сетке + сходимость = истинный (в aeqd сходимости нет)
        az = (math.degrees(math.atan2(cx - x0, cy - y0)) + conv) % 360
        ground = _ground_around(grid, ring_utm, res) if has_land else None
        rel_top = angle = None
        if ground is not None and z0 is not None:
            top = ground + info["height_m"]
            rel_top = round(top - float(z0), 1)
            angle = round(math.degrees(math.atan2(top - float(z0), dist)), 1)
        side = _side(az, facing)
        boundary = _side_boundary(az, facing)
        row = {"osm_id": props.get("osm_id"), "name": props.get("name"),
               "name_ru": props.get("name_ru"),
               "azimuth_deg": round(az, 1), "side_boundary": boundary,
               "height_m": info["height_m"], "height_source": info["height_source"],
               "confidence": info["confidence"], "height_kind": kind,
               "source_ref": source_ref,
               "dist_m": round(dist), "angle_deg": angle, "rel_top_m": rel_top,
               "mountain": _mountain_of(sectors, az), "side": side}
        if side in by_side and angle is not None and angle >= MIN_ANGLE_DEG:
            by_side[side].append(row)
    for side in by_side:
        by_side[side].sort(key=lambda r: -(r.get("angle_deg") or 0))
        by_side[side] = by_side[side][:TOP_PER_SIDE]
    block = {"radius_m": radius, "osm_date": data.get("osm_date"),
             "query": (data.get("query") or "")[:400],
             "count": len(feats), "with_height": with_height,
             "height_known_share": round(with_height / len(feats), 3) if feats else 0.0,
             "by_side": by_side, "host_building": host,
             "dem_layer": land_layer if has_land else "dsm",
             "min_angle_deg": MIN_ANGLE_DEG,
             "ground_rule": "медиана земли в кольце 1–3 ячейки от контура"}
    if not has_land:
        block["note"] = "только DSM — высота земли неизвестна, rel_top_m и angle_deg не считались"
    ref_note = ((pack.get("quality") or {}).get("reference_note")
                or (pack.get("site") or {}).get("elev_note"))
    pack["built_forms"] = block
    from .pack import _dump_pack
    (pack_dir / "site_pack.json").write_text(_dump_pack(pack) + "\n", encoding="utf-8")
    return block
