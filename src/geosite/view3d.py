"""3D-вид места (блок В ТЗ): `view3d.html` одним файлом, без сервера и интернета.

Слои В2: рельеф (Terrain RGB из DTM пакета), вода и течение (`flow_chosen`), здания
(`buildings.geojson`: известная высота — объём, неизвестная — плоский контур, руины —
тонкий контур), 穴 и ось 坐向, жила 龍 (`dragon_vein.path`). Сетка и поправка — только
через `gridframe` (`gridframe.frame(pack)`).

Правила В3: вертикальный масштаб 1×/2×/3× (рельеф и дома вместе), HTML-подписи, щелчок —
высота земли, расстояние и азимут от 穴, сектор; по дому — высота и источник; внизу
источники и лицензии; без WebGL — две SVG-карты и причина.
Ограничения В4: до 10 МБ, внешних запросов ноль. Дома грузятся gzip+base64, показываются
сначала ближние 500 м и самые высокие, остальные — по кнопке.
"""

from __future__ import annotations

import base64
import gzip
import json
import math
from pathlib import Path

import numpy as np

from . import dtm, geo, gridframe
from .cartography import _png_rgba

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "view3d_assets"
ZOOM = 13
VIEW_VERSION = "1.1.0"   # не входит в pack.ALGO: страница строится из пакета, пакет её не знает
MAX_BYTES = 10 * 1024 * 1024
NEAR_M = 500.0
TALLEST = 60


def _tile_x(lon: float, z: int) -> int:
    return int((lon + 180.0) / 360.0 * (2 ** z))


def _tile_y(lat: float, z: int) -> int:
    r = math.radians(lat)
    return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * (2 ** z))


def _pixel_lonlat(tx: int, ty: int, z: int, size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """lon/lat центров пикселей тайла (Web Mercator)."""
    n = 2 ** z
    xs = (tx + (np.arange(size) + 0.5) / size) / n * 360.0 - 180.0
    ys = (ty + (np.arange(size) + 0.5) / size) / n
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * ys))))
    lon, lat = np.meshgrid(xs, lat)
    return lon, lat


def decode_rgb(r: int, g: int, b: int) -> float:
    """Terrain RGB → метры (кодировка mapbox: (h + 10000) * 10)."""
    return ((r * 65536 + g * 256 + b) * 1.0) / 10.0 - 10000.0


def encode_rgb(h: float) -> int:
    return int(round((h + 10000.0) * 10.0))


def _sample(grid, lon: np.ndarray, lat: np.ndarray, to_grid) -> np.ndarray:
    gx, gy = to_grid.transform(np.asarray(lon, dtype=float).ravel(), np.asarray(lat, dtype=float).ravel())
    cols, rows = ~grid.transform @ (gx, gy)
    cols = np.clip(cols, 0, grid.data.shape[1] - 1.001)
    rows = np.clip(rows, 0, grid.data.shape[0] - 1.001)
    c0, r0 = cols.astype(int), rows.astype(int)
    fc, fr = cols - c0, rows - r0
    z = np.asarray(grid.data, dtype="float32")
    z = np.where(np.isnan(z), np.nanmin(z), z)
    v = (z[r0, c0] * (1 - fc) * (1 - fr) + z[r0, c0 + 1] * fc * (1 - fr)
         + z[r0 + 1, c0] * (1 - fc) * fr + z[r0 + 1, c0 + 1] * fc * fr)
    return v


def terrain_tiles(grid, site: dict, radius_km: float, z: int = ZOOM,
                  size: int = 256) -> dict[str, str]:
    """Terrain RGB тайлы рельефа вокруг точки: {z/x/y: base64 PNG}."""
    from pyproj import Transformer

    to_grid = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    lat, lon = site["lat"], site["lon"]
    dlon = radius_km * 1000 / (111_320.0 * math.cos(math.radians(lat)))
    dlat = radius_km * 1000 / 110_540.0
    x0, x1 = _tile_x(lon - dlon, z), _tile_x(lon + dlon, z)
    y0, y1 = _tile_y(lat + dlat, z), _tile_y(lat - dlat, z)
    tiles: dict[str, str] = {}
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            plon, plat = _pixel_lonlat(tx, ty, z, size)
            h = _sample(grid, plon, plat, to_grid).reshape(plon.shape)
            v = np.clip(np.round((h + 10000.0) * 10.0), 0, 0xFFFFFF).astype(np.uint32)
            rgba = np.zeros((*h.shape, 4), dtype="uint8")
            rgba[..., 0] = (v >> 16) & 255
            rgba[..., 1] = (v >> 8) & 255
            rgba[..., 2] = v & 255
            rgba[..., 3] = 255
            tiles[f"{z}/{tx}/{ty}"] = base64.b64encode(_png_rgba(rgba)).decode()
    return tiles


def tile_bounds(tiles: dict[str, str]) -> list[float]:
    """Границы вшитых тайлов [запад, юг, восток, север] — за ними запросов быть не должно."""
    xs = [int(k.split("/")[1]) for k in tiles]
    ys = [int(k.split("/")[2]) for k in tiles]
    n = 2 ** int(next(iter(tiles)).split("/")[0])
    west = min(xs) / n * 360.0 - 180.0
    east = (max(xs) + 1) / n * 360.0 - 180.0
    south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (max(ys) + 1) / n))))
    north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * min(ys) / n))))
    return [round(west, 6), round(south, 6), round(east, 6), round(north, 6)]


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _azimuth_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _flow_arrows(line: list[tuple[float, float]], flow_chosen: str, step_m: float = 1500.0) -> list[dict]:
    """Стрелки течения по всей линии: точка и истинный азимут своего отрезка (каждые ~1,5 км)."""
    out: list[dict] = []
    acc = 0.0
    next_at = 0.0
    toward_start = flow_chosen == "downstream_toward_start"
    for (lo1, la1), (lo2, la2) in zip(line[:-1], line[1:]):
        seg = _haversine_m(la1, lo1, la2, lo2)
        if seg <= 0:
            continue
        b = _azimuth_deg(la1, lo1, la2, lo2)     # (lat1, lon1, lat2, lon2)
        if toward_start:
            b = (b + 180.0) % 360.0
        while next_at < acc + seg:
            t = (next_at - acc) / seg
            out.append({"type": "Feature",
                        "geometry": {"type": "Point",
                                     "coordinates": [round(lo1 + (lo2 - lo1) * t, 6),
                                                     round(la1 + (la2 - la1) * t, 6)]},
                        "properties": {"bearing": round(b, 1)}})
            next_at += step_m
        acc += seg
    return out


def _ground_at(grid, to_grid, lon: float, lat: float) -> float:
    return float(_sample(grid, np.array([lon]), np.array([lat]), to_grid)[0])


def _ring_points(coords: list) -> list[tuple[float, float]]:
    return [(float(p[0]), float(p[1])) for p in coords if isinstance(p, (list, tuple)) and len(p) >= 2]


def _iter_polygons(geom: dict):
    if geom["type"] == "Polygon":
        yield geom["coordinates"]
    elif geom["type"] == "MultiPolygon":
        yield from geom["coordinates"]


def _pyramid_steps(geom: dict, *, wall_h: float, roof_h: float, base_props: dict,
                   n_steps: int = 24) -> list[dict]:
    """Ступени пирамидальной крыши: n слоёв, каждый следующий контур меньше к центру.

    Низ дома — стены до wall_h, верх — скат roof_h слоями; последний слой сходится почти
    в точку (1/n), общая высота wall_h + roof_h = h. Форма из OSM `roof:shape=pyramidal`
    и `roof:height`; для не-пирамидальных крыш не вызывается.
    """
    out: list[dict] = []
    for poly in _iter_polygons(geom):
        ring = _ring_points(poly[0])
        if len(ring) < 4:
            continue
        pts = ring[:-1] if ring[0] == ring[-1] else ring
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        if wall_h > 0.01:
            out.append({"type": "Feature",
                        "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in ring]]},
                        "properties": {**base_props, "base": 0.0, "top": round(wall_h, 2)}})
        for i in range(n_steps):
            f0, f1 = i / n_steps, (i + 1) / n_steps
            sm = 1.0 - (f0 + f1) / 2.0          # середина слоя — почти точка наверху
            scaled = [[round(cx + (x - cx) * sm, 6), round(cy + (y - cy) * sm, 6)] for x, y in pts]
            scaled.append(scaled[0])
            out.append({"type": "Feature",
                        "geometry": {"type": "Polygon", "coordinates": [scaled]},
                        "properties": {**base_props, "base": round(wall_h + roof_h * f0, 2),
                                       "top": round(wall_h + roof_h * f1, 2)}})
    return out


FLATTEN_THRESHOLD_M = 6.0


def _build_layers(pack_dir: Path, pack: dict, grid, to_grid, site: dict, radius_m: float) -> dict:
    from .buildings import _ground_around

    lat0, lon0 = float(site["lat"]), float(site["lon"])
    dlon = radius_m / (111_320.0 * math.cos(math.radians(lat0)))
    dlat = radius_m / 110_540.0

    def inside(lon: float, lat: float) -> bool:
        return abs(lon - lon0) <= dlon and abs(lat - lat0) <= dlat

    # ── вода: линии и площади; течение — только где его показывает отчёт (flow_chosen) ──
    water_feats, flow_feats = [], []
    flow_by_id = {}
    for w in pack.get("water") or []:
        if w.get("flow_chosen") in ("downstream_toward_end", "downstream_toward_start"):
            if (w.get("length_2km_m") or 0) > 0:
                flow_by_id[w.get("id")] = w["flow_chosen"]
    wg_path = pack_dir / "water.geojson"
    if wg_path.exists():
        wg = json.loads(wg_path.read_text(encoding="utf-8"))
        for f in wg.get("features") or []:
            geom = f.get("geometry") or {}
            if geom.get("type") not in ("LineString", "Polygon", "MultiPolygon"):
                continue
            pts = _ring_points(geom["coordinates"]) if geom["type"] == "LineString" else [
                p for poly in _iter_polygons(geom) for ring in poly for p in _ring_points(ring)]
            if not any(inside(lon, lat) for lon, lat in pts):
                continue
            props = f.get("properties") or {}
            keep = {k: props.get(k) for k in ("id", "name", "kind", "geom", "bend_kind")
                    if props.get(k) is not None}
            out_geom = geom
            if props.get("geom") == "area" and geom["type"] == "LineString":
                # площадь OSM приходит замкнутой линией с пометкой geom=area — в полигон
                ring = _ring_points(geom["coordinates"])
                if len(ring) >= 4:
                    if ring[0] != ring[-1]:
                        ring.append(ring[0])
                    out_geom = {"type": "Polygon", "coordinates": [[list(p) for p in ring]]}
            water_feats.append({"type": "Feature", "geometry": out_geom, "properties": keep})
            wid = props.get("id")
            if wid in flow_by_id and geom["type"] == "LineString" and props.get("geom") != "area":
                line = _ring_points(geom["coordinates"])
                if len(line) >= 2:
                    for arrow in _flow_arrows(line, flow_by_id[wid]):
                        arrow["properties"]["name"] = props.get("name")
                        flow_feats.append(arrow)

    # ── здания: высота из buildings.geojson; руины — тонкий контур из near.geojson ──
    bld_feats, ruin_feats, roof_feats = [], [], []
    host = (pack.get("built_forms") or {}).get("host_building") or {}
    bg_path = pack_dir / "buildings.geojson"
    near_marked: list[tuple[dict, float]] = []
    if bg_path.exists():
        bg = json.loads(bg_path.read_text(encoding="utf-8"))
        for f in bg.get("features") or []:
            geom = f.get("geometry") or {}
            if geom.get("type") not in ("Polygon", "MultiPolygon"):
                continue
            coords = [p for poly in _iter_polygons(geom) for p in _ring_points(poly[0])]
            if not coords or not any(inside(lon, lat) for lon, lat in coords):
                continue
            props = f.get("properties") or {}
            cx = sum(p[0] for p in coords) / len(coords)
            cy = sum(p[1] for p in coords) / len(coords)
            dist = _haversine_m(lat0, lon0, cy, cx)
            h = props.get("height_m")
            # земля вокруг контура — та же функция, что в built_forms (медиана в кольце 1–2
            # ячеек от стены), а не среднее по углам: у Хеопса среднее давало 62,3 м
            outer = _ring_points(_iter_polygons(geom).__next__()[0])
            ring_utm = [tuple(to_grid.transform(lo, la)) for lo, la in outer]
            g = _ground_around(grid, ring_utm, float(grid.transform.a))
            ground = float(g) if g is not None else _ground_at(grid, to_grid, cx, cy)
            dem_center = _ground_at(grid, to_grid, cx, cy)
            roof_shape = props.get("roof:shape")
            roof_h = None
            if props.get("roof:height") not in (None, ""):
                try:
                    roof_h = float(props["roof:height"])
                except (TypeError, ValueError):
                    roof_h = None
            note = None
            if props.get("historic") == "tomb" and roof_shape != "pyramidal":
                # формы нет ни в roof:shape, ни в досье — коробка с честной пометкой
                note = "форма условная"
            dossier_h = None
            if host and host.get("osm_id") == props.get("osm_id") and host.get("height_m") is not None \
                    and h is not None and abs(float(host["height_m"]) - float(h)) > 0.05:
                # корпус (OSM) остаётся корпусом, досье говорит о куполе/полной высоте
                dossier_h = float(host["height_m"])
            def _rnd(c):
                return [round(x, 5) for x in c] if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)) \
                    else [_rnd(x) for x in c]

            # компактно: пустые поля не пишем (12 609 домов × null = сотни КБ)
            bp: dict = {"osm_id": props.get("osm_id"), "h": (float(h) if h is not None else None),
                        "d": round(dist)}
            name = props.get("name_ru") or props.get("name")
            if name:
                bp["name"] = name
            if props.get("class"):
                bp["cls"] = props.get("class")
            if props.get("height_source"):
                bp["src"] = props.get("height_source")
            if dossier_h is not None:
                bp["dossier_h"] = dossier_h
            if note:
                bp["note"] = note
            if roof_shape == "pyramidal":
                bp["roof_shape"] = "pyramidal"
            if (dem_center - ground) > FLATTEN_THRESHOLD_M and h is not None:
                bp["ground_m"] = round(ground, 1)
                bp["dem_center_m"] = round(dem_center, 1)
            feat = {"type": "Feature", "geometry": {"type": geom["type"], "coordinates": _rnd(geom["coordinates"])},
                    "properties": bp}
            if roof_shape == "pyramidal" and h is not None:
                hh = float(h)
                rh = roof_h if (roof_h is not None and 0 < roof_h <= hh) else hh
                wall_h = max(0.0, hh - rh)
                feat["properties"].update({"pyramidal": True, "wall_h": round(wall_h, 2),
                                           "roof_h": round(rh, 2)})
                # в ступенях только то, что нужно для отрисовки/поиска; остальное — по osm_id
                base_props = {"osm_id": feat["properties"].get("osm_id"),
                              "h": feat["properties"].get("h"),
                              "roof_shape": "pyramidal"}
                roof_feats.extend(_pyramid_steps(feat["geometry"], wall_h=wall_h, roof_h=rh,
                                                 base_props=base_props))
            near_marked.append((feat, dist))
        near_marked.sort(key=lambda x: x[1])
        for i, (feat, dist) in enumerate(near_marked):
            if dist <= NEAR_M:
                feat["properties"]["near"] = True
        with_h = sorted([f for f, _ in near_marked if f["properties"]["h"]],
                        key=lambda f: -f["properties"]["h"])[:TALLEST]
        for f in with_h:
            f["properties"]["tall"] = True
        # крыши-ступени подчиняются тому же отбору, что и дома (ревью #94: крыши
        # висели над скрытыми домами за Темзой)
        by_id = {f["properties"].get("osm_id"): f["properties"] for f, _ in near_marked}
        for rf in roof_feats:
            bp = by_id.get(rf["properties"].get("osm_id"))
            if bp:
                if bp.get("near"):
                    rf["properties"]["near"] = True
                if bp.get("tall"):
                    rf["properties"]["tall"] = True
        bld_feats = [f for f, _ in near_marked]
    ng_path = pack_dir / "near.geojson"
    if ng_path.exists():
        ng = json.loads(ng_path.read_text(encoding="utf-8"))
        for f in ng.get("features") or []:
            props = f.get("properties") or {}
            if props.get("class") != "ruins" or props.get("kind") != "building":
                continue
            geom = f.get("geometry") or {}
            if geom.get("type") not in ("LineString", "Polygon", "MultiPolygon"):
                continue
            pts = _ring_points(geom["coordinates"]) if geom["type"] == "LineString" else [
                p for poly in _iter_polygons(geom) for ring in poly for p in _ring_points(ring)]
            if any(inside(lon, lat) for lon, lat in pts):
                ruin_feats.append({"type": "Feature", "geometry": geom, "properties": {}})

    # ── 穴 и ось 坐向 (истинный азимут фасада) ──
    facing = float((pack.get("orientation") or {}).get("facing_true_deg") or 0.0)
    d = 2500.0
    ends = []
    for az in (facing, (facing + 180.0) % 360.0):
        a = math.radians(az)
        ends.append([round(lon0 + d * math.sin(a) / (111320.0 * math.cos(math.radians(lat0))), 6),
                     round(lat0 + d * math.cos(a) / 110540.0, 6)])
    axis_geo = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": ends},
                "properties": {}}
    site_geo = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon0, lat0]},
                "properties": {}}

    # ── жила — путь из пакета ──
    vein = pack.get("dragon_vein") or {}
    vein_path = [[float(a), float(b)] for a, b in (vein.get("path") or [])]
    vein_geo = ({"type": "Feature", "geometry": {"type": "LineString", "coordinates": vein_path},
                 "properties": {"length_km": vein.get("length_km")}} if len(vein_path) >= 2 else None)

    # ── 24 горы (сектор по азимуту) ──
    sectors = []
    for s in pack.get("sectors") or []:
        name = s.get("mountain")
        az = geo.mountain_center(name) if name in geo.MOUNTAINS else None
        sectors.append({"name": name, "az": az, "side": geo.side8(az)})

    # ── 24 горы и четыре стража: подписи со стороной света ──
    def _ll(az: float, dist_m: float):
        a = math.radians(az)
        return (round(lon0 + dist_m * math.sin(a) / (111_320.0 * math.cos(math.radians(lat0))), 6),
                round(lat0 + dist_m * math.cos(a) / 110_540.0, 6))
    labels: list[dict] = []
    for sec in sectors:
        if sec.get("az") is None:
            continue
        lon, lat = _ll(float(sec["az"]), 2800.0)
        labels.append({"kind": "mountain", "text": f"{sec['name']} ({sec['side']})",
                       "lon": lon, "lat": lat})
    spirits = pack.get("four_spirits") or {}
    for key, name, rel in (("back", "玄武", 180.0), ("front", "朱雀", 0.0),
                           ("left", "青龍", -90.0), ("right", "白虎", 90.0)):
        it = spirits.get(key) or {}
        if it.get("rel_elev_m") is None and it.get("dist_km") is None:
            continue
        bearing = float(it.get("azimuth_deg")) if it.get("azimuth_deg") is not None \
            else (facing + rel) % 360.0
        dist_km = it.get("dist_km")
        if it.get("rel_elev_m") is None or dist_km is None:
            continue
        lon, lat = _ll(bearing, float(dist_km) * 1000.0)
        elev = float(it["rel_elev_m"])
        sign = "+" if elev >= 0 else "−"
        labels.append({"kind": "guard", "text": f"{name} ({geo.side8(bearing)}, {round(bearing)}°) · "
                       f"{str(dist_km).replace('.', ',')} км · {sign}{abs(elev):.1f} м".replace(".", ","),
                       "lon": lon, "lat": lat})

    # ── палеорусло из paleo.geojson (горизонтали строятся после выравнивания бугров) ──
    contour_feats: list[dict] = []
    paleo_feats: list[dict] = []
    pg_path = pack_dir / "paleo.geojson"
    if pg_path.exists():
        try:
            pg = json.loads(pg_path.read_text(encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            pg = {}
        for f in pg.get("features") or []:
            pr = f.get("properties") or {}
            if pr.get("kind") not in ("paleochannel", "palaeochannel", "paleoriver"):
                continue
            geom = f.get("geometry") or {}
            if geom.get("type") != "LineString":
                continue
            pts = _ring_points(geom["coordinates"])
            if not any(inside(lon, lat) for lon, lat in pts):
                continue
            paleo_feats.append({"type": "Feature",
                                "geometry": {"type": "LineString",
                                             "coordinates": [[round(lon, 6), round(lat, 6)] for lon, lat in pts]},
                                "properties": {"name": pr.get("name"), "confidence": pr.get("confidence"),
                                               "flow": pr.get("flow")}})

    # тон за краем вшитого рельефа: за границей тайлов земля ровная — помечаем другим тоном
    def _rect(km: float):
        dl = km * 1000.0 / (111_320.0 * math.cos(math.radians(lat0)))
        dt = km * 1000.0 / 110_540.0
        return [[round(lon0 - dl, 6), round(lat0 - dt, 6)], [round(lon0 + dl, 6), round(lat0 - dt, 6)],
                [round(lon0 + dl, 6), round(lat0 + dt, 6)], [round(lon0 - dl, 6), round(lat0 + dt, 6)],
                [round(lon0 - dl, 6), round(lat0 - dt, 6)]]
    return {"edge": {"type": "Feature", "geometry": {"type": "Polygon",
                    "coordinates": [_rect(60.0), _rect(radius_m / 1000.0 + 3.5)]},
                    "properties": {}},
            "water": {"type": "FeatureCollection", "features": water_feats},
            "flow": {"type": "FeatureCollection", "features": flow_feats},
            "buildings": {"type": "FeatureCollection", "features": bld_feats},
            "roofs": {"type": "FeatureCollection", "features": roof_feats},
            "ruins": {"type": "FeatureCollection", "features": ruin_feats},
            "axis": axis_geo, "site": site_geo,
            "vein": vein_geo, "vein_km": vein.get("length_km"),
            "sectors": sectors, "facing": facing, "labels": labels,
            "contours": {"type": "FeatureCollection", "features": contour_feats},
            "paleo": {"type": "FeatureCollection", "features": paleo_feats},
            "shown": sum(1 for f in bld_feats if f["properties"].get("near") or f["properties"].get("tall")),
            "total": len(bld_feats)}


def _svg_maps(pack_dir: Path) -> tuple[str, str]:
    """Две обычные SVG-карты для запасного показа, если 3D не запустилось."""
    import tempfile

    from . import cartography

    out = []
    with tempfile.TemporaryDirectory() as td:
        for mode in ("near", "landscape"):
            path = Path(td) / f"{mode}.svg"
            cartography.render(pack_dir, mode=mode, width=760, out_svg=path)
            out.append(path.read_text(encoding="utf-8"))
    return out[0], out[1]


def _gz_b64(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, 6)).decode("ascii")


def _march_level(Z, xs, ys, level: float) -> list[list[tuple[float, float]]]:
    """Изолинии одного уровня методом marching squares (без matplotlib — он ломал CI)."""
    rows = np.isfinite(Z)
    with np.errstate(invalid="ignore"):
        hi = Z > level
    # пересечения горизонтальных рёбер (r,c)-(r,c+1)
    cross = rows[:, :-1] & rows[:, 1:] & (hi[:, :-1] != hi[:, 1:])
    rc, cc = np.nonzero(cross)
    zA, zB = Z[rc, cc], Z[rc, cc + 1]
    t = (level - zA) / (zB - zA)
    hpt = {}
    for k in range(len(rc)):
        x = xs[cc[k]] + t[k] * (xs[cc[k] + 1] - xs[cc[k]])
        hpt[(int(rc[k]), int(cc[k]))] = (float(x), float(ys[rc[k]]))
    # пересечения вертикальных рёбер (r,c)-(r+1,c)
    vcross = rows[:-1, :] & rows[1:, :] & (hi[:-1, :] != hi[1:, :])
    rv, cv = np.nonzero(vcross)
    zC, zD = Z[rv, cv], Z[rv + 1, cv]
    t2 = (level - zC) / (zD - zC)
    vpt = {}
    for k in range(len(rv)):
        y = ys[rv[k]] + t2[k] * (ys[rv[k] + 1] - ys[rv[k]])
        vpt[(int(rv[k]), int(cv[k]))] = (float(xs[cv[k]]), float(y))
    cells: dict[tuple[int, int], dict[str, tuple[float, float]]] = {}
    for (r, c), pt in hpt.items():
        cells.setdefault((r, c), {})["T"] = pt
        cells.setdefault((r - 1, c), {})["B"] = pt
    for (r, c), pt in vpt.items():
        cells.setdefault((r, c), {})["L"] = pt
        cells.setdefault((r, c - 1), {})["R"] = pt
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for (r, c), edges in cells.items():
        keys = list(edges)
        if len(keys) == 2:
            segs.append((edges[keys[0]], edges[keys[1]]))
        elif len(keys) == 4:
            if r < 0 or c < 0 or r + 1 >= Z.shape[0] or c + 1 >= Z.shape[1]:
                continue
            corners = [("T", "L"), ("T", "R"), ("B", "R"), ("B", "L")]  # tl, tr, br, bl
            vals = [Z[r, c], Z[r, c + 1], Z[r + 1, c + 1], Z[r + 1, c]]
            center = float(np.mean(vals))
            pairs = []
            for adj, val in zip(corners, vals):
                if (val > level) != (center > level):
                    pairs.append((edges[adj[0]], edges[adj[1]]))
            if len(pairs) == 2:
                segs.extend(pairs)
    # связать отрезки в цепочки
    def key(pt):
        return (round(pt[0], 2), round(pt[1], 2))
    adj: dict = {}
    for a, b in segs:
        ka, kb = key(a), key(b)
        if ka == kb:
            continue
        adj.setdefault(ka, []).append((kb, a, b))
        adj.setdefault(kb, []).append((ka, b, a))
    used = set()
    chains = []
    starts = [k for k, v in adj.items() if len(v) == 1] + list(adj)
    for st in starts:
        if st in used:
            continue
        for nxt, p0, p1 in adj.get(st, []):
            ek = (min(st, nxt), max(st, nxt))
            if ek in used:
                continue
            used.add(ek)
            chain = [p0, p1]
            cur, prev = nxt, st
            while True:
                moved = False
                for nn, q0, q1 in adj.get(cur, []):
                    ek2 = (min(cur, nn), max(cur, nn))
                    if ek2 in used or nn == prev:
                        continue
                    used.add(ek2)
                    chain.append(q1)
                    prev, cur = cur, nn
                    moved = True
                    break
                if not moved:
                    break
            chains.append(chain)
    return chains


def _box_smooth(data: np.ndarray, k: int = 3) -> np.ndarray:
    """Сглаживание DTM окном k×k (k=3 → 90 м): убирает шум 30-м ячеек перед горизонталями."""
    r = k // 2
    pad = np.pad(np.asarray(data, dtype="float64"), r, mode="edge")
    valid = np.isfinite(pad)
    z = np.where(valid, pad, 0.0)
    rows_n, cols_n = data.shape
    total = np.zeros_like(data, dtype="float64")
    count = np.zeros_like(data, dtype="float64")
    for dr in range(k):
        for dc in range(k):
            total += z[dr:dr + rows_n, dc:dc + cols_n]
            count += valid[dr:dr + rows_n, dc:dc + cols_n]
    out = np.where(count > 0, total / np.maximum(count, 1.0), np.nan)
    out[~np.isfinite(data)] = np.nan
    return out


def _contour_features(grid, to_grid, lat0: float, lon0: float, radius_m: float,
                      interval_m: float = 10.0, simplify_m: float = 12.0,
                      smooth_cells: int = 3, min_ring_m: float = 500.0) -> list[dict]:
    """Горизонтали из DTM пакета: сглаживание 90 м, линии через interval_m, упрощение 12 м,
    замкнутые петли короче min_ring_m не рисуются (шум модели, ревью #94)."""
    from shapely.geometry import LineString
    from pyproj import Transformer

    data = _box_smooth(grid.data, smooth_cells)
    res = float(grid.transform.a)
    rows_n, cols_n = data.shape
    xs = grid.transform.c + (np.arange(cols_n) + 0.5) * res
    ys = grid.transform.f - (np.arange(rows_n) + 0.5) * res
    if not np.isfinite(data).any():
        return []
    zmin, zmax = float(np.nanmin(data)), float(np.nanmax(data))
    lo = math.floor(zmin / interval_m) * interval_m
    levels = [float(v) for v in np.arange(lo, zmax + interval_m, interval_m) if v > zmin]
    if not levels:
        return []
    to_ll = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    dlon = radius_m / (111_320.0 * math.cos(math.radians(lat0)))
    dlat = radius_m / 110_540.0
    feats: list[dict] = []
    for lev in levels:
        for chain in _march_level(data, xs, ys, lev):
            if len(chain) < 3:
                continue
            raw = LineString(chain)
            if raw.is_ring and raw.length < min_ring_m:
                continue
            line = raw.simplify(simplify_m)
            coords = list(line.coords)
            if len(coords) < 3:
                continue
            out = []
            inside_any = False
            for x, y in coords:
                lon, lat = to_ll.transform(x, y)
                if abs(lon - lon0) <= dlon and abs(lat - lat0) <= dlat:
                    inside_any = True
                out.append([round(lon, 5), round(lat, 5)])
            if not inside_any:
                continue
            feats.append({"type": "Feature",
                          "geometry": {"type": "LineString", "coordinates": out},
                          "properties": {"elev": float(lev),
                                         "major": 1 if abs(lev % 50.0) < 1e-6 else 0}})
    return feats


def flatten_bumps(grid, layers: dict, to_grid) -> dict:
    """Убрать бугор под домом из рельефа, а не из дома (ревью #93, п. 2).

    Если рельеф в центре дома выше земли вокруг больше порога (6 м), ячейки внутри контура
    опускаются до `ground_m`, кольцо 2 ячейки вне контура — плавный переход. Тогда видимая
    высота дома = h × масштаб, основание 0, и пирамида не растёт на свой бугор.
    """
    from shapely.geometry import Point, Polygon

    data = np.array(grid.data, dtype="float32", copy=True)
    res = float(grid.transform.a)
    rows_n, cols_n = data.shape
    done = 0
    for feat in layers["buildings"]["features"]:
        pr = feat["properties"]
        h, ground, center = pr.get("h"), pr.get("ground_m"), pr.get("dem_center_m")
        if h is None or ground is None or center is None or (center - ground) <= FLATTEN_THRESHOLD_M:
            continue
        for poly_coords in _iter_polygons(feat["geometry"]):
            ring = _ring_points(poly_coords[0])
            poly = Polygon([tuple(to_grid.transform(lo, la)) for lo, la in ring])
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                continue
            minx, miny, maxx, maxy = poly.bounds
            c0 = max(0, int((minx - grid.transform.c) / res) - 3)
            c1 = min(cols_n - 1, int((maxx - grid.transform.c) / res) + 3)
            r0 = max(0, int((grid.transform.f - maxy) / res) - 3)
            r1 = min(rows_n - 1, int((grid.transform.f - miny) / res) + 3)
            band = 2.0 * res
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    tf = grid.transform
                    x = tf.a * (c + 0.5) + tf.b * (r + 0.5) + tf.c
                    y = tf.d * (c + 0.5) + tf.e * (r + 0.5) + tf.f
                    pt = Point(x, y)
                    d = 0.0 if poly.contains(pt) else poly.distance(pt)
                    if d == 0.0:
                        w = 1.0
                    elif d < band:
                        w = 1.0 - d / band
                    else:
                        continue
                    orig = float(data[r, c])
                    if not math.isfinite(orig):
                        continue
                    data[r, c] = ground * w + orig * (1.0 - w)
        pr["flattened"] = True
        pr["dem_before_m"] = center
        for rf in (layers.get("roofs") or {}).get("features") or []:
            if rf["properties"].get("osm_id") == pr.get("osm_id"):
                rf["properties"]["flattened"] = True
                rf["properties"]["dem_before_m"] = center
        done += 1
    return {"grid": _wrap_grid(grid, data), "count": done}


def _wrap_grid(grid, data):
    import copy
    g = copy.copy(grid)
    g.data = data
    return g


def build(pack_dir: Path | str, out_path: Path | str, *, radius_km: float = 5.0,
          final: bool = True, width: int = 900) -> dict:
    """Собрать `view3d.html` из пакета. Вернуть сводку: размер, слои, что скрыто."""
    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    site = pack.get("site") or {}
    if not site.get("lat") or not site.get("lon"):
        raise ValueError("в пакете нет site.lat/site.lon")
    fr = gridframe.frame(pack)
    grid, info = dtm.grid(site["lat"], site["lon"], crs=fr["crs"],
                          radius_km=radius_km + 0.5, resolution_m=30.0)
    if grid is None:
        raise ValueError(f"нет DTM: {info.get('reason')}")
    from pyproj import Transformer

    to_grid = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    # запас тайлов: наклон 55° и высокий экран смотрят за край обзора — без него MapLibre
    # просит несуществующие тайлы (ошибка «нет тайла»). Где домов мало (Гиза), тайлы
    # вдвое точнее (z14, шаг ~8 м): на крутом склоне пирамиды это держит высоту в 1 м.
    layers = _build_layers(pack_dir, pack, grid, to_grid, site, radius_km * 1000.0)
    # ревью #93: бугор под домом убираем из РЕЛЬЕФА (а не из высоты дома)
    flat = flatten_bumps(grid, layers, to_grid)
    grid = flat["grid"]
    # горизонтали — по рельефу ПОСЛЕ выравнивания бугров (иначе повторяют след пирамиды)
    layers["contours"] = {"type": "FeatureCollection",
                          "features": _contour_features(grid, to_grid, float(site["lat"]),
                                                        float(site["lon"]), radius_km * 1000.0)}
    # подписи высот у кратных 50 м: HTML-маркерами (symbol-слой требует glyphs, а страница
    # без сети — шрифтовой сервер недоступен)
    clabels = []
    for cf in layers["contours"]["features"]:
        if cf["properties"].get("major") != 1:
            continue
        coords = cf["geometry"]["coordinates"]
        pt = coords[len(coords) // 2]
        clabels.append({"kind": "contour",
                        "text": f'{int(round(cf["properties"]["elev"]))} м',
                        "lon": pt[0], "lat": pt[1]})
    if len(clabels) > 40:
        step = len(clabels) / 40.0
        clabels = [clabels[int(i * step)] for i in range(40)]
    layers["labels"].extend(clabels)
    bg_size = (pack_dir / "buildings.geojson").stat().st_size if (pack_dir / "buildings.geojson").exists() else 0
    z = ZOOM
    # Где домов мало (Гиза), тайл 512 px (шаг ~8 м): на крутом склоне пирамиды двойная
    # интерполяция иначе даёт 2 м на точку. У Лондона 256 px — иначе страница > 10 МБ.
    tile_px = 512 if bg_size < 1_000_000 else 256
    tiles = terrain_tiles(grid, site, radius_km + 2.0, z=z, size=tile_px)
    bounds = tile_bounds(tiles)
    # ровный «краевой» тайл: за краем вшитого рельефа горизонт на наклонном экране всё равно
    # виден — отдаём ровную высоту вместо ошибки «нет тайла»
    edge_h = float(np.nanmean(np.asarray(grid.data, dtype="float32")))
    ev = np.clip(np.round((edge_h + 10000.0) * 10.0), 0, 0xFFFFFF).astype(np.uint32)
    ergba = np.zeros((tile_px, tile_px, 4), dtype="uint8")
    ergba[..., 0], ergba[..., 1], ergba[..., 2], ergba[..., 3] = (ev >> 16) & 255, (ev >> 8) & 255, ev & 255, 255
    edge_b64 = base64.b64encode(_png_rgba(ergba)).decode()
    layers["edge_tile"] = edge_b64
    layers["flattened"] = flat["count"]
    sites = pack.get("site") or {}
    facing = layers["facing"]
    point = {"lat": site["lat"], "lon": site["lon"],
             "bearing": (facing + 180.0) % 360.0, "facing": facing}

    near_svg, land_svg = _svg_maps(pack_dir)
    html = _page(tiles, bounds, point, layers, near_svg, land_svg,
                 final=final, zoom=z, tile_size=tile_px,
                 js_asset=(ASSETS / "maplibre-gl.js").read_text(encoding="utf-8"),
                 css_asset=(ASSETS / "maplibre-gl.css").read_text(encoding="utf-8"),
                 worker=(ASSETS / "maplibre-gl-csp-worker.js").read_text(encoding="utf-8"))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    size = out_path.stat().st_size
    return {"out": str(out_path), "bytes": size,
            "under_10mb": size <= MAX_BYTES, "tiles": len(tiles), "bounds": bounds,
            "buildings": layers["total"], "shown": layers["shown"],
            "hidden": layers["total"] - layers["shown"], "vein_km": layers["vein_km"],
            "radius_km": radius_km, "final": final, "flattened": flat["count"],
            "algo_version": VIEW_VERSION}


def _page(tiles: dict, bounds: list, point: dict, layers: dict, near_svg: str, land_svg: str,
          *, final: bool, js_asset: str, css_asset: str, worker: str, zoom: int = ZOOM,
          tile_size: int = 256) -> str:
    data = json.dumps(tiles, separators=(",", ":")).replace("</", "<\\/")
    layers_json = json.dumps({k: v for k, v in layers.items()
                              if k not in ("buildings",)}, ensure_ascii=False,
                             separators=(",", ":")).replace("</", "<\\/")
    bld_json = json.dumps(layers["buildings"], ensure_ascii=False,
                          separators=(",", ":")).replace("</", "<\\/")
    worker_b64 = base64.b64encode(worker.encode("utf-8")).decode()
    point_json = json.dumps(point)
    bounds_json = json.dumps(bounds)
    svg_css = """.fallback{display:none;position:absolute;inset:0;overflow:auto;background:#fffdf7;z-index:20;padding:12px;box-sizing:border-box;}
.fallback svg{max-width:100%;height:auto;display:block;margin:0 auto 8px;}
.fallback .why{max-width:760px;margin:0 auto 8px;font:14px sans-serif;color:#4a3f2f;}"""
    html = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>3D-вид места</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>{css_asset}
html,body{{margin:0;height:100%;height:100dvh;overflow:hidden;}}
#map{{position:absolute;inset:0;}}
#panel{{position:absolute;left:8px;top:8px;z-index:5;background:#fffdf7ee;padding:8px 10px;
border:1px solid #c9bda8;border-radius:4px;font:13px/1.35 sans-serif;max-width:min(300px,calc(100% - 30px));}}
#panel label{{display:block;white-space:nowrap;}}
#panel .row{{margin-top:6px;display:flex;gap:6px;flex-wrap:wrap;align-items:center;}}
#panel button{{font:12px sans-serif;padding:4px 8px;border:1px solid #b8a98f;background:#f6f0e4;
border-radius:3px;cursor:pointer;}}
#hud{{position:absolute;left:8px;bottom:44px;z-index:5;background:#fffdf7ee;padding:6px 10px;
border:1px solid #c9bda8;border-radius:4px;font:13px/1.4 sans-serif;max-width:min(360px,calc(100% - 30px));display:none;}}
#status{{position:absolute;right:8px;bottom:30px;z-index:5;font:11px sans-serif;color:#6f5f47;}}
#status pre{{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;max-width:45vw;}}
#note{{color:#6f5f47;font-size:12px;margin-top:4px;}}
#panel-toggle{{display:none;font:13px sans-serif;padding:6px 10px;border:1px solid #b8a98f;
background:#f6f0e4;border-radius:3px;cursor:pointer;}}
@media (max-width:600px){{
  #panel-toggle{{display:block;}}
  #panel.closed #panel-body{{display:none;}}
  #panel{{max-width:calc(100% - 30px);}}
  #foot{{font-size:10px;}}
}}
#foot{{position:absolute;left:8px;right:8px;bottom:2px;z-index:6;font:11px/1.3 sans-serif;
color:#4a3f2f;background:#fffdf7cc;padding:2px 4px;}}
.svg-label{{font:13px sans-serif;color:#3a3020;background:#fffdf7cc;padding:1px 4px;border-radius:3px;
border:1px solid #c9bda8;white-space:nowrap;}}
{svg_css}
</style></head>
<body>
<div id="map"></div>
<div id="panel">
<button id="panel-toggle" type="button">Слои</button>
<div id="panel-body">
<label><input type="checkbox" id="cb-water" checked> Вода и течение</label>
<label><input type="checkbox" id="cb-buildings" checked> Дома (высоты из OSM и досье)</label>
<label><input type="checkbox" id="cb-ruins" checked> Руины (тонкий контур)</label>
<label><input type="checkbox" id="cb-vein" checked> Жила 龍</label>
<label><input type="checkbox" id="cb-axis" checked> 穴 и ось 坐向</label>
<label><input type="checkbox" id="cb-contours" checked> Горизонтали</label>
<label><input type="checkbox" id="cb-paleo" checked> Палеорусло</label>
<label><input type="checkbox" id="cb-marks" checked> 24 горы и 4 стража</label>
<div class="row"><span>Высота:</span>
<select id="scale"><option value="1">1×</option><option value="2">2×</option><option value="3">3×</option></select>
<button id="topview" type="button">Вид сверху, север вверх</button></div>
<div class="row"><button id="showall" type="button">Показать все дома</button></div>
<div class="row"><button id="showmarks" type="button">Все горы и стражи</button></div>
<div id="note"></div>
</div>
</div>
<div id="hud"></div>
<div id="status"><pre id="status-json"></pre></div>
<div id="foot">© OpenStreetMap contributors, GEDTM30 (30 м) · рельеф шаг около 30 м · MapLibre GL JS · <span id="foot-note"></span></div>
<div id="fallback" class="fallback">
<div class="why" id="fallback-why"></div>
{near_svg}
{land_svg}
</div>
<script>{js_asset}</script>
<script>
(function() {{
  const WORKER_B64 = "{worker_b64}";
  const TILES = {data};
  const BOUNDS = {bounds_json};
  const POINT = {point_json};
  const LAYERS = {layers_json};
  const BLD = {bld_json};
  const EDGE_TILE = LAYERS.edge_tile;
  let edgeMisses = 0;
  const FINAL = {"true" if final else "false"};
  const MAX_KM = {14.0};
  const show = (obj) => {{
    window.__view3d = obj;
    try {{ document.title = "v3d " + JSON.stringify(obj); }} catch (e) {{}}
    if (!FINAL) {{
      document.getElementById("status").style.display = "block";
      const el = document.getElementById("status-json");
      el.textContent = JSON.stringify(obj, null, 1);
    }}
  }};
  const fail3d = (why) => {{
    document.getElementById("map").style.display = "none";
    document.getElementById("panel").style.display = "none";
    document.getElementById("hud").style.display = "none";
    const fb = document.getElementById("fallback");
    fb.style.display = "block";
    document.getElementById("fallback-why").textContent =
      "3D не запустилось: " + why + ". Скачайте файл и откройте его в браузере (Chrome, Firefox или Safari) с включённым WebGL — обычные карты показаны ниже.";
    show({{ok: false, errors: [String(why)], fallback: true}});
  }};
  // WebGL без окна / без ускорения
  try {{
    const c = document.createElement("canvas");
    const gl = c.getContext("webgl2") || c.getContext("webgl");
    if (!gl) throw new Error("нет WebGL");
  }} catch (e) {{ fail3d(String(e && e.message ? e.message : e)); return; }}
  const workerCode = new TextDecoder().decode(Uint8Array.from(atob(WORKER_B64), c => c.charCodeAt(0)));
  maplibregl.setWorkerUrl(URL.createObjectURL(new Blob([workerCode], {{type: "text/javascript"}})));
  maplibregl.addProtocol("probe", (params) => {{
    const key = params.url.replace("probe://", "");
    const b64 = TILES[key];
    if (!b64) {{ edgeMisses++; return Promise.resolve({{data: Uint8Array.from(atob(EDGE_TILE), c => c.charCodeAt(0)).buffer}}); }}
    const bin = atob(b64);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return Promise.resolve({{data: arr.buffer}});
  }});
  let map;
  window.__v3dmap = null;
  try {{
    map = new maplibregl.Map({{
      container: "map", center: [POINT.lon, POINT.lat], zoom: 14, pitch: 55,
      bearing: POINT.bearing, maxBounds: BOUNDS, attributionControl: false, hash: false,
      maxPitch: 85,
      style: {{
        version: 8,
        sources: {{
          demTerrain: {{type: "raster-dem", tiles: ["probe://{{z}}/{{x}}/{{y}}"], tileSize: {tile_size},
            minzoom: {zoom}, maxzoom: {zoom}, encoding: "mapbox", bounds: BOUNDS,
            attribution: "© OpenStreetMap contributors, GEDTM30 (30 м)"}},
          demHill: {{type: "raster-dem", tiles: ["probe://{{z}}/{{x}}/{{y}}"], tileSize: {tile_size},
            minzoom: {zoom}, maxzoom: {zoom}, encoding: "mapbox", bounds: BOUNDS}}
        }},
        layers: [
          {{id: "bg", type: "background", paint: {{"background-color": "#fffdf7"}}}},
          {{id: "hill", type: "hillshade", source: "demHill", paint: {{"hillshade-exaggeration": 0.6}}}}
        ],
        terrain: {{source: "demTerrain", exaggeration: 1}}
      }}
    }});
  }} catch (e) {{ fail3d(String(e && e.message ? e.message : e)); return; }}
  window.__v3dmap = map;
  const errors = [];
  map.on("error", (e) => errors.push(String(e && e.error ? e.error.message : e)));
  const scaleOf = {{k: 1}};
  let bldGeo = null;
  // chosen — постоянное число выбранных домов (не зависит от вида и момента);
  // rendered — только для проверки в браузере (ревью #94)
  let hiddenInfo = {{total: 0, shown: 0, all: false, rendered: 0}};
  const setNote = () => {{
    const n = hiddenInfo.shown, total = hiddenInfo.total;
    let txt;
    if (!total) txt = "Домов в пакете нет.";
    else if (hiddenInfo.all) txt = `Выбраны все дома: ${{total}}.`;
    else if (n < total) txt = `Выбрано ${{n}} из ${{total}} домов: ближние 500 м и самые высокие. Остальные — по кнопке.`;
    else txt = `Выбраны все дома: ${{total}}.`;
    document.getElementById("note").textContent = txt;
    document.getElementById("foot-note").textContent = total ? `выбрано ${{n}} из ${{total}}` : "";
  }};
  const updateRendered = () => {{
    if (!map || !map.getLayer("buildings-flat")) return;
    const layers = ["buildings-flat", "buildings-extrude", "roof-steps"].filter(id => map.getLayer(id));
    const fs = map.queryRenderedFeatures({{layers}});
    const ids = new Set();
    for (const f of fs) if (f.properties && f.properties.osm_id) ids.add(f.properties.osm_id);
    hiddenInfo.rendered = ids.size;
  }};
  const rescaleBuildings = () => {{
    if (!bldGeo) return;
    const k = scaleOf.k;
    for (const f of bldGeo.features) {{
      // MapLibre сам ставит дом на рельеф: основание 0. Бугор под домом убран из тайлов
      // (flatten_bumps), поэтому видимая высота дома = h × масштаб (ревью #93, п. 2).
      const p = f.properties;
      p.base_k = 0;
      if (p.h != null) p.top_k = p.h * k;
    }}
    map.getSource("buildings").setData(bldGeo);
  }};
  let roofsGeo = null;
  const rescaleRoofs = () => {{
    if (!roofsGeo) return;
    const k = scaleOf.k;
    for (const f of roofsGeo.features) {{
      f.properties.base_k = f.properties.base * k;
      f.properties.top_k = f.properties.top * k;
    }}
    map.getSource("roofs").setData(roofsGeo);
  }};
  let ready = false;
  map.on("load", () => {{
    try {{
      const addSrc = (id, obj) => map.addSource(id, {{type: "geojson", data: obj}});
      if (LAYERS.water.features.length) addSrc("water", LAYERS.water);
      if (LAYERS.flow.features.length) addSrc("flow", LAYERS.flow);
      if (LAYERS.ruins.features.length) addSrc("ruins", LAYERS.ruins);
      addSrc("axis", LAYERS.axis);
      addSrc("site", LAYERS.site);
      if (LAYERS.contours && LAYERS.contours.features.length) {{
        addSrc("contours", LAYERS.contours);
        map.addLayer({{id: "contours", type: "line", source: "contours",
          paint: {{"line-color": "#b39a75",
                   "line-width": ["case", ["==", ["get", "major"], 1], 1.5, 0.65],
                   "line-opacity": 0.62}}}});
      }}
      if (LAYERS.paleo && LAYERS.paleo.features.length) {{
        addSrc("paleo", LAYERS.paleo);
        map.addLayer({{id: "paleo", type: "line", source: "paleo",
          paint: {{"line-color": "#2f8f86", "line-width": 2.4, "line-dasharray": [5, 2.5],
                   "line-opacity": 0.9}}}});
      }}
      const shownFilter = ["any", ["==", ["get", "near"], true], ["==", ["get", "tall"], true]];
      if (LAYERS.roofs && LAYERS.roofs.features.length) {{
        roofsGeo = LAYERS.roofs;
        addSrc("roofs", roofsGeo);
        rescaleRoofs();
        map.addLayer({{id: "roof-steps", type: "fill-extrusion", source: "roofs",
          filter: shownFilter,   // тот же отбор, что у домов: крыши не висят над скрытыми
          paint: {{"fill-extrusion-color": ["interpolate", ["linear"], ["get", "h"], 5, "#dcd0bd", 30, "#c2a97c", 120, "#9c7d4e", 300, "#6f5635"],
                   "fill-extrusion-height": ["get", "top_k"], "fill-extrusion-base": ["get", "base_k"],
                   "fill-extrusion-opacity": 0.95,
          "fill-extrusion-vertical-gradient": false}}}});
      }}
      addSrc("edge", LAYERS.edge);
      if (LAYERS.vein) addSrc("vein", LAYERS.vein);
      // ── тон за краем вшитого рельефа: там земля ровная, помечаем фоном ──
      map.addLayer({{id: "dem-edge", type: "fill", source: "edge",
        paint: {{"fill-color": "#c9bfae", "fill-opacity": 0.55}}}});
      map.addLayer({{id: "dem-edge-line", type: "line", source: "edge",
        paint: {{"line-color": "#9b8d77", "line-width": 1.1, "line-dasharray": [5, 3]}}}});
      // ── вода ──
      if (LAYERS.water.features.length) {{
        map.addLayer({{id: "water-fill", type: "fill", source: "water",
          filter: ["in", ["geometry-type"], ["literal", ["Polygon", "MultiPolygon"]]],
          paint: {{"fill-color": "#9fc6e8", "fill-opacity": 0.75}}}});
        map.addLayer({{id: "water-line", type: "line", source: "water",
          filter: ["in", ["geometry-type"], ["literal", ["LineString", "MultiLineString"]]],
          paint: {{"line-color": "#3f7fb6", "line-width": 1.6}}}});
      }}
      const arrowPx = 48;
      const cv = document.createElement("canvas"); cv.width = cv.height = arrowPx;
      const cx2 = cv.getContext("2d");
      cx2.clearRect(0, 0, arrowPx, arrowPx);
      cx2.fillStyle = "#14507f"; cx2.strokeStyle = "#fffdf7"; cx2.lineWidth = 3;
      cx2.beginPath(); cx2.moveTo(24, 4); cx2.lineTo(42, 42); cx2.lineTo(24, 33); cx2.lineTo(6, 42);
      cx2.closePath(); cx2.fill(); cx2.stroke();
      const img = cx2.getImageData(0, 0, arrowPx, arrowPx);
      map.addImage("flow-arrow", {{width: arrowPx, height: arrowPx, data: img.data}});
      if (LAYERS.flow.features.length) {{
        map.addLayer({{id: "flow-arrows", type: "symbol", source: "flow",
          layout: {{"icon-image": "flow-arrow", "icon-size": 0.55, "icon-rotate": ["get", "bearing"],
                    "icon-rotation-alignment": "map", "icon-allow-overlap": true}},
          paint: {{"icon-opacity": 0.95}}}});
      }}
      // ── руины ──
      if (LAYERS.ruins.features.length) {{
        map.addLayer({{id: "ruins", type: "line", source: "ruins",
          paint: {{"line-color": "#b6a894", "line-width": 0.9, "line-dasharray": [2, 1.5]}}}});
      }}
      // ── дома: все (gzip), показываем ближние 500 м + самые высокие ──
      bldGeo = BLD;
      hiddenInfo.total = bldGeo.features.length;
      hiddenInfo.shown = LAYERS.shown;
      addSrc("buildings", bldGeo);
      rescaleBuildings();
      const notPyramid = ["!", ["has", "pyramidal"]];
      map.addLayer({{id: "buildings-flat", type: "fill", source: "buildings",
        filter: ["all", shownFilter, notPyramid, ["!", ["has", "top_k"]]],
        paint: {{"fill-color": "#d9cfc0", "fill-opacity": 0.85, "fill-outline-color": "#8f8371"}}}});
      map.addLayer({{id: "buildings-extrude", type: "fill-extrusion", source: "buildings",
        filter: ["all", shownFilter, notPyramid, ["has", "top_k"]],
        paint: {{"fill-extrusion-color": ["interpolate", ["linear"], ["get", "h"], 5, "#e6dccb", 30, "#c9b590", 120, "#a6885a", 300, "#7a5f3c"],
                 "fill-extrusion-height": ["get", "top_k"], "fill-extrusion-base": ["get", "base_k"],
                 "fill-extrusion-opacity": 0.92,
          "fill-extrusion-vertical-gradient": false}}}});
      // ── жила 龍 ──
      if (LAYERS.vein) {{
        map.addLayer({{id: "vein", type: "line", source: "vein",
          paint: {{"line-color": "#a8621b", "line-width": 2.6, "line-opacity": 0.9}}}});
      }}
      // ── ось 坐向 и 穴 ──
      map.addLayer({{id: "axis", type: "line", source: "axis",
        paint: {{"line-color": "#7a4f8f", "line-width": 1.8, "line-dasharray": [4, 2]}}}});
      map.addLayer({{id: "gun-dot", type: "circle", source: "site",
        paint: {{"circle-radius": 6, "circle-color": "#c8302a", "circle-stroke-color": "#fff", "circle-stroke-width": 2}}}});
      const label = (text) => {{
        const el = document.createElement("div"); el.className = "svg-label"; el.textContent = text;
        return el;
      }};
      new maplibregl.Marker({{element: label("穴"), offset: [0, -14]}})
        .setLngLat([POINT.lon, POINT.lat]).addTo(map);
      // подписи 坐/向 на концах оси
      const ax = LAYERS.axis.geometry.coordinates;
      // подписи 坐/向 — ближе к центру: на концах 2,5 км их закрывали подписи гор
      const at = (pt) => [POINT.lon + (pt[0] - POINT.lon) * 0.42, POINT.lat + (pt[1] - POINT.lat) * 0.42];
      new maplibregl.Marker({{element: label("向")}}).setLngLat(at(ax[0])).addTo(map);
      new maplibregl.Marker({{element: label("坐")}}).setLngLat(at(ax[1])).addTo(map);
      if (LAYERS.vein && LAYERS.vein_km != null && LAYERS.vein.geometry.coordinates.length >= 2) {{
        const pts = LAYERS.vein.geometry.coordinates;
        const mid = pts[Math.floor(pts.length / 2)];
        new maplibregl.Marker({{element: label("龍 " + String(LAYERS.vein_km).replace(".", ",") + " км")}})
          .setLngLat(mid).addTo(map);
      }}
      // ── 24 горы и четыре стража: подписи со стороной света ──
      const markEls = [];
      const contourEls = [];
      for (const m of (LAYERS.labels || [])) {{
        const el = label(m.text);
        el.style.font = m.kind === "guard" ? "600 12px sans-serif" : "11px sans-serif";
        if (m.kind === "guard") el.style.background = "#f3e6cfcc";
        if (m.kind === "contour") {{
          el.style.background = "#f7f1e4b0";
          el.style.color = "#7d6a4f";
          el.style.font = "10px sans-serif";
        }}
        new maplibregl.Marker({{element: el, offset: m.kind === "guard" ? [0, -16] : [0, 0]}})
          .setLngLat([m.lon, m.lat]).addTo(map);
        if (m.kind === "contour") contourEls.push(el); else markEls.push(el);
      }}
      window.__v3dMarks = markEls;
      window.__v3dContourLabels = contourEls;
      if (LAYERS.paleo && LAYERS.paleo.features.length) {{
        const pf = LAYERS.paleo.features[0];
        const pc = pf.geometry.coordinates;
        const el = label("палеорусло: " + (pf.properties.name || "—"));
        el.style.font = "11px sans-serif";
        new maplibregl.Marker({{element: el}}).setLngLat(pc[Math.floor(pc.length / 2)]).addTo(map);
      }}
      setNote();
      ready = true;
    }} catch (e) {{ errors.push(String(e && e.message ? e.message : e)); fail3d(String(e)); return; }}
  }});
  document.getElementById("panel-toggle").addEventListener("click", () => {{
    document.getElementById("panel").classList.toggle("closed");
  }});
  const toggle = (ids, on) => {{
    for (const id of ids) if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", on ? "visible" : "none");
  }};
  const bind = (id, ids) => {{
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("change", () => toggle(ids, el.checked));
  }};
  bind("cb-water", ["water-fill", "water-line", "flow-arrows"]);
  bind("cb-buildings", ["buildings-flat", "buildings-extrude", "roof-steps"]);
  bind("cb-ruins", ["ruins"]);
  bind("cb-vein", ["vein"]);
  bind("cb-axis", ["axis", "gun-dot"]);
  bind("cb-contours", ["contours"]);
  document.getElementById("cb-contours").addEventListener("change", (ev) => {{
    for (const el of (window.__v3dContourLabels || [])) el.style.display = ev.target.checked ? "" : "none";
  }});
  bind("cb-paleo", ["paleo"]);
  document.getElementById("cb-marks").addEventListener("change", (ev) => {{
    for (const el of (window.__v3dMarks || [])) el.style.display = ev.target.checked ? "" : "none";
  }});
  document.getElementById("scale").addEventListener("change", (ev) => {{
    const k = Number(ev.target.value) || 1;
    scaleOf.k = k;
    try {{
      map.setTerrain({{source: "demTerrain", exaggeration: k}});
      rescaleBuildings();
      rescaleRoofs();
    }} catch (e) {{ errors.push(String(e)); }}
  }});
  document.getElementById("topview").addEventListener("click", () => {{
    map.easeTo({{pitch: 0, bearing: 0, duration: 600}});
  }});
  document.getElementById("showmarks").addEventListener("click", () => {{
    const ms = (LAYERS.labels || []).filter(m => m.kind === "mountain" || m.kind === "guard");
    if (!ms.length) return;
    const lons = ms.map(m => m.lon), lats = ms.map(m => m.lat);
    const panel = document.getElementById("panel");
    // панель слева не должна закрывать 青龍 и 朱雀: +140 — половина ширины подписи
    const left = panel && !panel.classList.contains("closed")
      ? (panel.offsetWidth + 140) : 40;
    // maxBounds (края вшитых тайлов) не даёт сдвинуть центр вправо — на время подбора
    // вида снимаем его и возвращаем расширенным на показанный прямоугольник
    map.setMaxBounds(null);
    map.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]],
                  {{padding: {{top: 40, right: 40, bottom: 40, left}}, duration: 600}});
    map.once("moveend", () => {{
      try {{
        const b = map.getBounds();
        map.setMaxBounds([
          [Math.min(BOUNDS[0], b.getWest()), Math.min(BOUNDS[1], b.getSouth())],
          [Math.max(BOUNDS[2], b.getEast()), Math.max(BOUNDS[3], b.getNorth())]]);
      }} catch (e) {{ errors.push(String(e)); }}
    }});
  }});
  map.on("idle", updateRendered);
  map.on("moveend", updateRendered);
  document.getElementById("showall").addEventListener("click", () => {{
    if (!map.getSource("buildings")) return;
    for (const id of ["buildings-flat", "buildings-extrude"]) {{
      if (map.getLayer(id)) map.setFilter(id, ["!", ["has", "pyramidal"]]);
    }}
    if (map.getLayer("roof-steps")) map.setFilter("roof-steps", null);   // крыши — все
    hiddenInfo.all = true;
    hiddenInfo.shown = hiddenInfo.total;
    setNote();
    setTimeout(updateRendered, 250);
  }});
  const distM = (lat1, lon1, lat2, lon2) => {{
    const R = 6371008.8, p1 = lat1 * Math.PI / 180, p2 = lat2 * Math.PI / 180;
    const dp = p2 - p1, dl = (lon2 - lon1) * Math.PI / 180;
    const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
    return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
  }};
  const azM = (lat1, lon1, lat2, lon2) => {{
    const p1 = lat1 * Math.PI / 180, p2 = lat2 * Math.PI / 180, dl = (lon2 - lon1) * Math.PI / 180;
    const y = Math.sin(dl) * Math.cos(p2);
    const x = Math.cos(p1) * Math.sin(p2) - Math.sin(p1) * Math.cos(p2) * Math.cos(dl);
    return (Math.atan2(y, x) * 180 / Math.PI + 360) % 360;
  }};
  const SIDE = {{"С": "С", "СВ": "СВ", "В": "В", "ЮВ": "ЮВ", "Ю": "Ю", "ЮЗ": "ЮЗ", "З": "З", "СЗ": "СЗ"}};
  const sectorOf = (az) => {{
    let best = null, bestD = 1e9;
    for (const s of LAYERS.sectors) {{
      if (s.az == null) continue;
      let d = Math.abs(((s.az - az + 540) % 360) - 180);
      if (d < bestD) {{ bestD = d; best = s; }}
    }}
    return best;
  }};
  map.on("click", (ev) => {{
    if (!ready) return;
    let bldNow = {{}};
    const lngLat = ev.lngLat;
    const rel = map.queryTerrainElevation([lngLat.lng, lngLat.lat]);
    const abs = (rel === null || rel === undefined) ? null : rel + map.transform.elevation;
    const dist = distM(POINT.lat, POINT.lon, lngLat.lat, lngLat.lng);
    const az = azM(POINT.lat, POINT.lon, lngLat.lat, lngLat.lng);
    const sec = sectorOf(az);
    let html = `<b>Земля:</b> ${{abs === null ? "нет данных" : abs.toFixed(1) + " м"}} · ` +
               `${{dist < 1000 ? dist.toFixed(0) + " м" : (dist / 1000).toFixed(2) + " км"}} · азимут ${{az.toFixed(1)}}°`;
    if (sec) html += ` · сектор ${{sec.name}} (${{sec.side}})`;
    const feats = map.queryRenderedFeatures(ev.point, {{layers: ["buildings-extrude", "buildings-flat", "roof-steps"]}});
    if (feats.length) {{
      let p = feats[0].properties;
      const iso = p.osm_id;
      const bf = iso && bldGeo ? bldGeo.features.find(f => f.properties.osm_id === iso) : null;
      if (bf) p = Object.assign({{}}, bf.properties, {{roof_shape: p.roof_shape}});
      bldNow = p;
      let hh = "неизвестна";
      if (p.h != null) {{
        hh = p.h + " м";
        if (p.src) hh += ` (источник: ${{p.src}})`;
        if (p.dossier_h != null) hh = `корпус ${{p.h}} м, с куполом ${{p.dossier_h}} м (досье)`;
      }}
      html += `<br><b>Дом:</b> ${{p.name || "без названия"}} · высота ` + hh;
      if (p.flattened) html += ` · рельеф под зданием выровнен, в DTM было ${{p.dem_before_m}} м`;
      if (p.note) html += ` · ${{p.note}}`;
    }}
    const hud = document.getElementById("hud");
    hud.innerHTML = html; hud.style.display = "block";
    window.__view3dLastClick = {{elev: abs, dist_m: Math.round(dist), az_deg: Math.round(az * 10) / 10,
                                 sector: sec ? sec.name : null,
                                 building: feats.length ? {{name: bldNow.name || null,
                                                            h: bldNow.h ?? null,
                                                            src: bldNow.src || null,
                                                            dossier_h: bldNow.dossier_h ?? null,
                                                            flattened: !!bldNow.flattened,
                                                            dem_before_m: bldNow.dem_before_m ?? null,
                                                            note: bldNow.note || null}} : null}};
  }});
  map.once("idle", () => {{
    setTimeout(() => {{
      let rel = null, abs = null;
      try {{
        rel = map.queryTerrainElevation([POINT.lon, POINT.lat]);
        abs = (rel === null || rel === undefined) ? null : rel + map.transform.elevation;
      }} catch (e) {{ errors.push(String(e)); }}
      updateRendered();
      const perLayer = {{}};
      for (const id of ["buildings-flat", "buildings-extrude", "roof-steps"]) {{
        if (map.getLayer(id)) perLayer[id] = map.queryRenderedFeatures({{layers: [id]}}).length;
      }}
      show({{ok: errors.length === 0 && ready, errors, elev_rel: rel, elev_abs: abs,
             terrain: map.getTerrain() ? map.getTerrain().exaggeration : null,
             buildings: hiddenInfo, rendered_layers: perLayer, vein_km: LAYERS.vein_km, edge_tiles: edgeMisses,
             flattened: LAYERS.flattened,
             roofs: roofsGeo ? {{features: roofsGeo.features.length,
                                 pyramids: roofsGeo.features.filter(f => f.properties.roof_shape === "pyramidal"
                                   && f.properties.base === 0).length,
                                 top_max: Math.max(...roofsGeo.features.map(f => f.properties.top))}} : null,
             height_check: (() => {{
               const withH = bldGeo ? bldGeo.features.filter(f => f.properties.h != null) : [];
               const k = scaleOf.k;
               return {{with_h: withH.length,
                        bad: withH.filter(f => Math.abs(f.properties.top_k - f.properties.h * k) > 1e-6
                                                || f.properties.top_k <= 0).length}};
             }})(),
             bearing: map.getBearing(), bounds: BOUNDS,
             gl: !!map.painter && !!map.painter.context,
             tilesLoaded: map.areTilesLoaded(), version: maplibregl.version || null,
             page_w: window.innerWidth, scroll_w: document.documentElement.scrollWidth,
             resources: performance.getEntriesByType("resource").map(r => r.name)
                          .filter(n => !n.startsWith("blob:") && !n.startsWith("data:"))}});
    }}, 900);
  }});
}})();
</script></body></html>""".replace("</style>", css if False else "</style>")
    return html
