"""Проект QGIS рядом с пакетом: слои в GeoPackage, стили `.qml`, файл `site.qgz`.

Всё пишется своим кодом: `.qgz` — это zip с XML проекта, GeoPackage — SQLite (см. `gpkg.py`).
PyQGIS не используется и не импортируется: пакет `geosite` не должен зависеть от GPL-библиотек,
QGIS нужен только как внешний инструмент просмотра и сверки.

Группы слоёв и порядок — как в ТЗ (V1): «Рельеф», «Вода», «24 горы», «Ось и стороны»,
«Особые точки», «Солнце».
"""

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer

from . import gpkg

VERSION = "1.0.0"
RING_RADII_M = (500.0, 2000.0, 8000.0)
GROUPS = ("Рельеф", "Вода", "24 горы", "Ось и стороны", "Особые точки", "Солнце")


@dataclass
class LayerSpec:
    key: str
    file: str
    name: str
    group: str
    geometry: str          # point | line | area
    style: str | None = None
    note: str = ""
    crs_wkt: str | None = None      # у растра своя СК: DEM бывает в aeqd, слои — в UTM

    def as_dict(self) -> dict:
        return {"key": self.key, "file": self.file, "name": self.name, "group": self.group,
                "geometry": self.geometry, "style": self.style, "note": self.note}


def _crs_of(pack: dict) -> CRS:
    """Та же сетка, что у рельефа и карт: site.grid_crs (aeqd у Лондона, UTM у Гизы)."""
    from . import gridframe

    return CRS.from_user_input(gridframe.grid_crs(pack))


def _lonlat_transform(pack: dict) -> tuple[CRS, Transformer]:
    crs = _crs_of(pack)
    to_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return crs, to_xy


def _circumference(cx: float, cy: float, radius_m: float, steps: int = 180):
    angles = np.linspace(0.0, 2 * math.pi, steps + 1)
    return [(cx + radius_m * math.cos(a), cy + radius_m * math.sin(a)) for a in angles]


def _azimuth_point(cx: float, cy: float, azimuth_deg: float, distance_m: float, *,
                   conv: float = 0.0):
    # азимут от севера по часовой стрелке; ось Y — север. В UTM сетка повёрнута на
    # сходимость меридианов: из истинного азимута её вычитаем (ревью #88, п. 3)
    rad = math.radians(azimuth_deg - conv)
    return cx + distance_m * math.sin(rad), cy + distance_m * math.cos(rad)


def build(site_pack_path: Path, out_dir: Path, *, dem_window: dict | None = None) -> dict:
    """Собрать `layers/`, `.qml` и `site.qgz` рядом с пакетом. Вернуть сводку."""
    pack = json.loads(Path(site_pack_path).read_text(encoding="utf-8"))
    site = pack.get("site") or {}
    lat, lon = float(site.get("lat", 0.0)), float(site.get("lon", 0.0))
    crs, to_xy = _lonlat_transform(pack)
    from . import gridframe

    # код зоны надёжнее proj-строки: без EPSG is_utm() мог не узнать UTM и γ молча стала бы 0
    _epsg = crs.to_epsg()
    conv = gridframe.convergence_deg(lat, lon, f"EPSG:{_epsg}" if _epsg else "EPSG:4326")
    cx, cy = to_xy.transform(lon, lat)
    out_dir = Path(out_dir)
    layers_dir = out_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    srs_wkt = crs.to_wkt()

    specs: list[LayerSpec] = []
    written: list[str] = []
    skipped: list[dict] = []

    # --- 24 горы: кольца и сектора -------------------------------------
    rings = gpkg.GeoPackage(layers_dir / "rings.gpkg", srs_id=_srs_id(crs), srs_name=crs.name,
                            srs_wkt=srs_wkt)
    ring_layer = rings.layer("rings", "linestring",
                             {"r_km": float, "kind": str, "label": str},
                             description="кольца выборки 0.5 / 2 / 8 км")
    for radius in RING_RADII_M:
        ring = _circumference(cx, cy, radius)
        rings.add("rings", gpkg.wkb_line(ring), {"r_km": radius / 1000.0, "kind": "ring",
                                                 "label": f"кольцо {radius / 1000:g} км"},
                  extent=(cx - radius, cy - radius, cx + radius, cy + radius))
    sectors = pack.get("sectors") or []
    spokes = rings.layer("sectors", "linestring",
                         {"mountain": str, "from_deg": float, "to_deg": float, "mid_deg": float},
                         description="24 сектора гор: линия по середине сектора, 8 км")
    labels = rings.layer("sector_labels", "point",
                         {"mountain": str, "mid_deg": float, "label": str},
                         description="подписи 24 гор на внешнем кольце")
    for sector in sectors:
        mid = _sector_mid(sector)
        end = _azimuth_point(cx, cy, mid, RING_RADII_M[-1], conv=conv)
        rings.add("sectors", gpkg.wkb_line([(cx, cy), end]),
                  {"mountain": sector.get("mountain"), "from_deg": sector.get("from_deg"),
                   "to_deg": sector.get("to_deg"), "mid_deg": round(mid, 1)},
                  extent=(min(cx, end[0]), min(cy, end[1]), max(cx, end[0]), max(cy, end[1])))
        label_xy = _azimuth_point(cx, cy, mid, RING_RADII_M[-1] * 1.04, conv=conv)
        rings.add("sector_labels", gpkg.wkb_point(*label_xy),
                  {"mountain": sector.get("mountain"), "mid_deg": round(mid, 1),
                   "label": sector.get("mountain") or ""},
                  extent=(label_xy[0], label_xy[1], label_xy[0], label_xy[1]))
    vein_path = (pack.get("dragon_vein") or {}).get("path") or []
    if len(vein_path) >= 2:
        vpts = [tuple(to_xy.transform(plon, plat)) for plon, plat in vein_path]
        rings.layer("vein", "linestring", {"length_km": float},
                    description="жила 龍 — путь из пакета (dragon_vein.path)")
        rings.add("vein", gpkg.wkb_line(vpts),
                  {"length_km": (pack.get("dragon_vein") or {}).get("length_km")},
                  extent=(min(p[0] for p in vpts), min(p[1] for p in vpts),
                          max(p[0] for p in vpts), max(p[1] for p in vpts)))
    rings.write()
    written.append("rings.gpkg")
    specs += [
        LayerSpec("rings", "layers/rings.gpkg|layername=rings", "Кольца 0.5 / 2 / 8 км",
                  "24 горы", "line", "rings.qml"),
        LayerSpec("sectors", "layers/rings.gpkg|layername=sectors", "24 сектора гор",
                  "24 горы", "line", "sectors.qml"),
        LayerSpec("sector_labels", "layers/rings.gpkg|layername=sector_labels", "Подписи гор",
                  "24 горы", "point", "labels.qml"),
    ]
    if len((pack.get("dragon_vein") or {}).get("path") or []) >= 2:
        specs.append(LayerSpec("vein", "layers/rings.gpkg|layername=vein", "Жила 龍 (путь пакета)",
                               "Ось и стороны", "line", "vein.qml"))

    # --- Вода -----------------------------------------------------------
    water_path = Path(site_pack_path).parent / (pack.get("files", {}).get("water_geojson") or "")
    metrics = {w.get("id"): w for w in (pack.get("water") or [])}
    water_layers = _write_water(water_path, metrics, layers_dir, crs, to_xy)
    if water_layers:
        written.append("water.gpkg")
        if "water_areas" in water_layers:
            specs.append(LayerSpec("water_areas", "layers/water.gpkg|layername=water_areas",
                                   "Вода: площади", "Вода", "area", "water_area.qml"))
        if "water_lines" in water_layers:
            specs.append(LayerSpec("water_lines", "layers/water.gpkg|layername=water_lines",
                                   "Вода: линии и течение", "Вода", "line", "water_line.qml"))
    else:
        skipped.append({"layer": "water.gpkg",
                        "reason": f"нет пригодной геометрии воды: {water_path.name} отсутствует "
                                  f"или не содержит линий и площадей"})

    # --- Ось и стороны --------------------------------------------------
    axis = gpkg.GeoPackage(layers_dir / "axis.gpkg", srs_id=_srs_id(crs), srs_name=crs.name,
                           srs_wkt=srs_wkt)
    site_layer = axis.layer("site", "point", {"label": str, "lat": float, "lon": float},
                            description="участок")
    axis.add("site", gpkg.wkb_point(cx, cy), {"label": "участок", "lat": lat, "lon": lon},
             extent=(cx, cy, cx, cy))
    sides = axis.layer("sides", "linestring",
                       {"side": str, "azimuth_deg": float, "length_km": float},
                       description="стороны back/front/left/right по ориентации пакета")
    facing = (pack.get("orientation") or {}).get("facing_true_deg")
    if facing is None:
        skipped.append({"layer": "axis.gpkg:sides",
                        "reason": "в пакете нет orientation.facing_true_deg"})
    else:
        for side, delta in (("front", 0.0), ("back", 180.0), ("left", -90.0), ("right", 90.0)):
            azimuth = (float(facing) + delta) % 360.0
            end = _azimuth_point(cx, cy, azimuth, RING_RADII_M[1], conv=conv)
            axis.add("sides", gpkg.wkb_line([(cx, cy), end]),
                     {"side": side, "azimuth_deg": round(azimuth, 1), "length_km": 2.0},
                     extent=(min(cx, end[0]), min(cy, end[1]), max(cx, end[0]), max(cy, end[1])))
    axis.write()
    written.append("axis.gpkg")
    specs += [LayerSpec("site", "layers/axis.gpkg|layername=site", "Участок",
                        "Ось и стороны", "point", "site.qml"),
              LayerSpec("sides", "layers/axis.gpkg|layername=sides", "Стороны",
                        "Ось и стороны", "line", "sides.qml")]

    # --- Солнце ---------------------------------------------------------
    sun = gpkg.GeoPackage(layers_dir / "sun.gpkg", srs_id=_srs_id(crs), srs_name=crs.name,
                          srs_wkt=srs_wkt)
    noon_layer = sun.layer("noons", "linestring",
                           {"event": str, "date": str, "azimuth_deg": float,
                            "altitude_deg": float},
                           description="полуденное солнце по сезонам")
    for noon in ((pack.get("sun") or {}).get("noons") or []):
        azimuth = noon.get("azimuth_deg")
        if azimuth is None:
            continue
        end = _azimuth_point(cx, cy, float(azimuth), RING_RADII_M[1], conv=conv)
        sun.add("noons", gpkg.wkb_line([(cx, cy), end]),
                {"event": noon.get("event"), "date": noon.get("date"),
                 "azimuth_deg": float(azimuth),
                 "altitude_deg": float(noon.get("altitude_deg") or 0.0)},
                extent=(min(cx, end[0]), min(cy, end[1]), max(cx, end[0]), max(cy, end[1])))
    sun.write()
    written.append("sun.gpkg")
    specs.append(LayerSpec("noons", "layers/sun.gpkg|layername=noons", "Полуденное солнце",
                           "Солнце", "line", "sun.qml"))

    # --- Особые точки ---------------------------------------------------
    points_spec = _write_features(pack, layers_dir, crs, cx, cy, to_xy)
    if points_spec:
        written.append("features.gpkg")
        specs.append(points_spec)
    else:
        skipped.append({"layer": "features.gpkg", "reason": "в пакете нет точек для слоя"})

    # --- Рельеф ---------------------------------------------------------
    raster_specs, raster_skipped = _write_rasters(dem_window, layers_dir, out_dir, crs)
    written += [s["file"] for s in raster_specs]
    skipped += raster_skipped
    specs += [LayerSpec(s["key"], s["file"], s["name"], "Рельеф", "raster", None, s.get("note", ""),
                        s.get("crs_wkt")) for s in raster_specs]

    styles_dir = out_dir / "styles"
    styles_dir.mkdir(parents=True, exist_ok=True)
    styles_written = _write_styles(styles_dir)
    qgz = write_project(out_dir, pack, specs, crs, styles_dir, lat=lat, lon=lon)

    summary = {
        "version": VERSION,
        "site": {"lat": lat, "lon": lon},
        "crs": crs.to_string(),
        "project": qgz.name,
        "layers": [s.as_dict() for s in specs],
        "files": written + [qgz.name] + sorted(styles_written),
        "skipped": skipped,
        "date": __import__("datetime").date.today().isoformat(),
        "note": "слои без данных не создаются: в skipped причина, а не пустой слой",
    }
    (out_dir / "qgis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    return summary


def _srs_id(crs: CRS) -> int:
    return int(crs.to_epsg() or 0) or 0


def _sector_mid(sector: dict) -> float:
    start = float(sector.get("from_deg", 0.0))
    end = float(sector.get("to_deg", 0.0))
    span = (end - start) % 360.0
    return (start + span / 2.0) % 360.0


def _write_water(water_path: Path, metrics: dict, layers_dir: Path, crs: CRS,
                 to_xy: Transformer) -> list[str]:
    """Слой воды: объявляется только тот, в который действительно попали объекты.

    Пустой слой в GeoPackage — ловушка: в QGIS он выглядит как «данных нет», хотя причина в
    том, что пакет хранит воду линиями. Поэтому набор слоёв — по факту геометрии.
    """
    if not water_path or not water_path.exists():
        return []
    data = json.loads(water_path.read_text(encoding="utf-8"))
    areas: list[tuple[bytes, dict, tuple[float, float, float, float]]] = []
    lines: list[tuple[bytes, dict, tuple[float, float, float, float]]] = []
    for feature in data.get("features", []):
        geometry = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        wid = props.get("id") or props.get("osm_id")
        attr = _attr({**metrics.get(wid, {}), **props})
        for geom_kind, rings in _geometry_rows(geometry, to_xy):
            if geom_kind == "area":
                for ring in rings:
                    if len(ring) < 4:
                        continue
                    xs = [p[0] for p in ring]
                    ys = [p[1] for p in ring]
                    areas.append((gpkg.wkb_polygon([ring]), attr,
                                  (min(xs), min(ys), max(xs), max(ys))))
            else:
                line = rings[0]
                if len(line) < 2:
                    continue
                xs = [p[0] for p in line]
                ys = [p[1] for p in line]
                lines.append((gpkg.wkb_line(line), attr,
                              (min(xs), min(ys), max(xs), max(ys))))
    if not areas and not lines:
        return []

    store = gpkg.GeoPackage(layers_dir / "water.gpkg", srs_id=_srs_id(crs), srs_name=crs.name,
                            srs_wkt=crs.to_wkt())
    base_fields = {"id": str, "name": str, "kind": str, "geom_kind": str, "visible": int,
                   "tidal": str, "seasonal": str, "nearest_m": float, "area_m2": float}
    written = []
    if areas:
        store.layer("water_areas", "polygon", base_fields, description="вода: площади")
        for blob, attr, extent in areas:
            store.add("water_areas", blob, attr, extent=extent)
        written.append("water_areas")
    if lines:
        line_fields = dict(base_fields)
        line_fields.update({"flow_chosen": str, "direction_deg": float})
        store.layer("water_lines", "linestring", line_fields,
                    description="вода: линии, течение по flow_chosen")
        for blob, attr, extent in lines:
            store.add("water_lines", blob, attr, extent=extent)
        written.append("water_lines")
    store.write()
    return written


def _geometry_rows(geometry: dict, to_xy: Transformer) -> list[tuple[str, list]]:
    """GeoJSON-геометрия → список (вид, кольца/линии) в проекции пакета."""
    kind = geometry.get("type")
    coords = geometry.get("coordinates") or []
    if not coords:
        return []
    if kind == "LineString":
        return [("line", [_project(coords, to_xy)])]
    if kind == "MultiLineString":
        return [("line", [_project(line, to_xy)]) for line in coords]
    if kind == "Polygon":
        return [("area", [_project(ring, to_xy) for ring in coords])]
    if kind == "MultiPolygon":
        return [("area", [_project(ring, to_xy) for ring in poly]) for poly in coords]
    if kind == "Point":
        x, y = to_xy.transform(coords[0], coords[1])
        return [("line", [[(x, y), (x, y)]])]
    return []


def _project(ring: list, to_xy: Transformer) -> list[tuple[float, float]]:
    xs, ys = to_xy.transform([p[0] for p in ring], [p[1] for p in ring])
    return list(zip(xs, ys))


def _attr(meta: dict) -> dict:
    def num(value):
        return None if value is None else float(value)

    def flag(value):
        return None if value is None else int(bool(value))

    return {
        "id": meta.get("id"),
        "name": meta.get("name"),
        "kind": meta.get("kind"),
        "geom_kind": meta.get("geom"),
        "visible": flag(meta.get("visible")),
        "tidal": None if meta.get("tidal") is None else str(meta.get("tidal")),
        "seasonal": None if meta.get("seasonal") is None else str(meta.get("seasonal")),
        "nearest_m": num(meta.get("nearest_m")),
        "area_m2": num(meta.get("area_m2")),
        "flow_chosen": meta.get("flow_chosen"),
        "direction_deg": num(meta.get("direction_deg")),
    }


def _write_features(pack: dict, layers_dir: Path, crs: CRS, cx: float, cy: float,
                    to_xy: Transformer) -> LayerSpec | None:
    """Особые точки: ближайшая вода каждого вида и море, если оно есть."""
    from . import gridframe

    _site = pack.get("site") or {}
    _epsg = crs.to_epsg()
    conv = gridframe.convergence_deg(float(_site.get("lat", 0.0)), float(_site.get("lon", 0.0)),
                                     f"EPSG:{_epsg}" if _epsg else "EPSG:4326")
    water = pack.get("water") or []
    if not water:
        return None
    gp = gpkg.GeoPackage(layers_dir / "features.gpkg", srs_id=_srs_id(crs), srs_name=crs.name,
                         srs_wkt=crs.to_wkt())
    layer = gp.layer("features", "point", {"kind": str, "name": str, "nearest_m": float,
                                           "mountain": str, "role": str},
                     description="ближайшая вода каждого вида")
    seen = set()
    for item in water:
        kind = item.get("kind")
        if kind in seen:
            continue
        nearest = item.get("nearest_m")
        azimuth = item.get("nearest_azimuth_deg")
        if nearest is None or azimuth is None:
            continue
        seen.add(kind)
        x, y = _azimuth_point(cx, cy, float(azimuth), float(nearest), conv=conv)
        gp.add("features", gpkg.wkb_point(x, y),
               {"kind": kind, "name": item.get("name"), "nearest_m": float(nearest),
                "mountain": item.get("nearest_mountain"), "role": "nearest_water"},
               extent=(x, y, x, y))
    gp.write()
    return LayerSpec("features", "layers/features.gpkg|layername=features",
                     "Ближайшая вода по видам", "Особые точки", "point", "features.qml")


def _reproject_window(elev, transform, src_crs, dst_crs):
    """Перевести окно рельефа в СК пакета.

    `calculate_default_transform` принимает границы **в исходной** СК (`left, bottom, right,
    top`), а не пересчитанные углы: с пересчитанными охват уезжал на тысячи километров
    (X 215 429…566 572 при участке 225 208), и снимок проекта получался пустым.
    """
    from rasterio.transform import array_bounds
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    height, width = elev.shape
    left, bottom, right, top = array_bounds(height, width, transform)
    dst_transform, dst_width, dst_height = calculate_default_transform(
        src_crs, dst_crs, width, height, left, bottom, right, top,
        resolution=float(abs(transform.a)))
    out = np.full((dst_height, dst_width), np.nan, dtype="float32")
    reproject(source=elev, destination=out, src_transform=transform, src_crs=src_crs,
              dst_transform=dst_transform, dst_crs=dst_crs,
              resampling=Resampling.bilinear, dst_nodata=np.nan)
    return out, dst_transform


def _write_rasters(dem_window: dict | None, layers_dir: Path, out_dir: Path, crs=None):
    """Растры рельефа — только если передано окно DEM; иначе честный пропуск с причиной."""
    specs: list[dict] = []
    skipped: list[dict] = []
    if not dem_window:
        skipped.append({"layer": "dsm.tif / dtm.tif / hillshade.tif",
                        "reason": "окно DEM не передано (--dem-window): в пакете растр не "
                                  "хранится, а сеть в CI запрещена"})
        return specs, skipped

    import rasterio
    from rasterio.transform import Affine

    elev = np.asarray(dem_window["elev"], dtype="float32")
    transform = Affine(*dem_window["transform"][:6])
    src_crs = dem_window["crs"]
    if crs is not None and str(src_crs) != str(crs):
        # DEM часто в aeqd вокруг точки, а слои — в UTM зоны. Без пересчёта растр и векторы
        # не совмещаются: QGIS строит охват по всем слоям, и снимок без экрана выходит пустым.
        elev, transform = _reproject_window(elev, transform, src_crs, crs)
    cell_m = float(abs(transform.a)) or float(dem_window.get("cell_m", 30.0))
    rasters = [("dsm.tif", elev)]
    if dem_window.get("dtm") is not None:
        rasters.append(("dtm.tif", np.asarray(dem_window["dtm"], "float32")))
    for name, array in rasters:
        path = layers_dir / name
        with rasterio.open(path, "w", driver="GTiff", height=array.shape[0],
                           width=array.shape[1], count=1, dtype="float32", crs=crs,
                           transform=transform, compress="deflate") as ds:
            ds.write(array, 1)
        specs.append({"key": name.split(".")[0], "file": f"layers/{name}",
                      "name": name.split(".")[0].upper(), "note": "окно рельефа",
                      "crs_wkt": _wkt_of(crs)})
    shade = _hillshade(elev, cell_m)
    path = layers_dir / "hillshade.tif"
    with rasterio.open(path, "w", driver="GTiff", height=shade.shape[0], width=shade.shape[1],
                       count=1, dtype="uint8", crs=crs, transform=transform,
                       compress="deflate") as ds:
        ds.write(shade, 1)
    specs.append({"key": "hillshade", "file": "layers/hillshade.tif", "name": "Отмывка",
                  "note": "своя отмывка, северо-запад 45°", "crs_wkt": _wkt_of(crs)})
    return specs, skipped


def _hillshade(elev: np.ndarray, cell_m: float) -> np.ndarray:
    """Отмывка 0..255: азимут 315°, высота 45°, без учёта широты."""
    dy, dx = np.gradient(elev, cell_m)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    azimuth = math.radians(315.0)
    altitude = math.radians(45.0)
    shade = (math.sin(altitude) * np.cos(slope)
             + math.cos(altitude) * np.sin(slope) * np.cos(azimuth - aspect))
    return np.clip(shade * 255.0, 0, 255).astype("uint8")


def _write_styles(styles_dir: Path) -> list[str]:
    palette = {
        "water_area.qml": ("fill", "18,48,79,255", "10,30,50,255"),
        "water_line.qml": ("line", None, "18,48,79,255"),
        "rings.qml": ("line", None, "150,120,40,160"),
        "sectors.qml": ("line", None, "200,160,60,120"),
        "labels.qml": ("point", None, "90,60,20,255"),
        "site.qml": ("point", None, "190,40,30,255"),
        "sides.qml": ("line", None, "120,60,120,200"),
        "sun.qml": ("line", None, "230,150,20,200"),
        "features.qml": ("point", None, "40,120,150,255"),
        "vein.qml": ("line", None, "200,100,20,220"),
    }
    written = []
    for name, (kind, fill, stroke) in palette.items():
        (styles_dir / name).write_text(_qml(kind, fill, stroke), encoding="utf-8")
        written.append(f"styles/{name}")
    return written


def _qml(kind: str, fill: str | None, stroke: str) -> str:
    if kind == "fill":
        return f'''<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" styleCategories="Symbology">
  <renderer-v2 type="singleSymbol" symbollevels="0" enableorderby="0">
    <symbols>
      <symbol type="fill" name="0" alpha="1">
        <layer class="SimpleFill" pass="0" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="{fill}"/>
            <Option name="outline_color" type="QString" value="{stroke}"/>
            <Option name="outline_width" type="QString" value="0.26"/>
            <Option name="style" type="QString" value="solid"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
'''
    if kind == "point":
        return f'''<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" styleCategories="Symbology">
  <renderer-v2 type="singleSymbol" symbollevels="0" enableorderby="0">
    <symbols>
      <symbol type="marker" name="0" alpha="1">
        <layer class="SimpleMarker" pass="0" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="{stroke}"/>
            <Option name="outline_color" type="QString" value="255,255,255,255"/>
            <Option name="size" type="QString" value="3"/>
            <Option name="name" type="QString" value="circle"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
'''
    return f'''<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" styleCategories="Symbology">
  <renderer-v2 type="singleSymbol" symbollevels="0" enableorderby="0">
    <symbols>
      <symbol type="line" name="0" alpha="1">
        <layer class="SimpleLine" pass="0" locked="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="{stroke}"/>
            <Option name="line_width" type="QString" value="0.4"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
'''


def write_project(out_dir: Path, pack: dict, specs: list[LayerSpec], crs: CRS,
                  styles_dir: Path, *, lat: float, lon: float) -> Path:
    """Собрать `site.qgz`: zip с `site.qgs` (XML проекта) и относительными путями."""
    layers_xml = []
    tree_items = []
    order = []
    for index, spec in enumerate(specs):
        layer_id = f"{spec.key}_{index}"
        style_path = f"styles/{spec.style}" if spec.style else ""
        geometry = {"point": "Point", "line": "Line", "area": "Polygon",
                    "raster": "Raster"}.get(spec.geometry, "Line")
        source = spec.file
        # стиль встраивается в проект: отдельный .qml рядом QGIS сам не подхватывает
        renderer = _renderer_xml(styles_dir / spec.style) if spec.style else ""
        # type у maplayer всегда "vector"/"raster": "line" и "point" QGIS молча выкидывает
        layer_type = "raster" if spec.geometry == "raster" else "vector"
        # labelsEnabled без него QGIS показывает точки, но не подписывает их
        labels_on = "1" if _labeling_xml(spec) else "0"
        layers_xml.append(f'''    <maplayer type="{layer_type}"'''
                          f''' geometry="{geometry}" hasScaleBasedVisibilityFlag="0"'''
                          f''' labelsEnabled="{labels_on}"'''
                          f''' styleCategories="Symbology|Labeling">
      <id>{layer_id}</id>
      <datasource>{source}</datasource>
      <layername>{_esc(spec.name)}</layername>
      {_srs_xml(spec.crs_wkt or crs)}
      <provider encoding="UTF-8">{'gdal' if spec.geometry == 'raster' else 'ogr'}</provider>
      {renderer}
      {_labeling_xml(spec)}
      <blendMode>0</blendMode>
    </maplayer>''')
        tree_items.append(f'      <layer-tree-layer id="{layer_id}" name="{_esc(spec.name)}"'
                          f' providerKey="{"gdal" if spec.geometry == "raster" else "ogr"}"'
                          f' checked="Qt::Checked" expanded="1" source="{source}"/>')
        order.append(f'    <layer id="{layer_id}"/>')

    groups_xml = []
    for group in GROUPS:
        members = [f'        <layer-tree-layer id="{spec.key}_{i}"'
                   f' name="{_esc(spec.name)}"'
                   f' providerKey="{"gdal" if spec.geometry == "raster" else "ogr"}"'
                   f' checked="Qt::Checked" expanded="1" source="{spec.file}"/>'
                   for i, spec in enumerate(specs) if spec.group == group]
        if not members:
            continue
        groups_xml.append(f'''      <layer-tree-group name="{_esc(group)}" checked="Qt::Checked" expanded="1">
{chr(10).join(members)}
      </layer-tree-group>''')

    title = (f"Участок {lat:.4f}, {lon:.4f} — пакет site_pack/2, "
             f"{__import__('datetime').date.today().isoformat()}")
    project = f'''<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" projectname="{_esc(out_dir.name)}">
  <homePath path=""/>
  <title>{_esc(title)}</title>
  <transaction mode="Disabled"/>
  <projectFlags set=""/>
  <projectCrs>
    {_srs_xml(crs, wrap=False)}
  </projectCrs>
  <layer-tree-group name="" checked="Qt::Checked" expanded="1">
{chr(10).join(groups_xml)}
  </layer-tree-group>
  <projectlayers>
{chr(10).join(layers_xml)}
  </projectlayers>
  <properties>
    <Paths>
      <Absolute type="bool">false</Absolute>
    </Paths>
  </properties>
  <layerorder>
{chr(10).join(order)}
  </layerorder>
</qgis>
'''
    qgs = out_dir / "site.qgs"
    qgs.write_text(project, encoding="utf-8")
    qgz = out_dir / "site.qgz"
    with zipfile.ZipFile(qgz, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(qgs, "site.qgs")
    qgs.unlink()
    return qgz


def _crs_label(crs) -> str:
    """Короткое имя СК для сообщений: полный WKT в причине пропуска читать невозможно."""
    from pyproj import CRS

    if crs is None:
        return "нет"
    try:
        parsed = CRS.from_user_input(crs)
    except Exception:      # noqa: BLE001
        return str(crs)[:40]
    authority = f"{parsed.to_authority()[0]}:{parsed.to_authority()[1]}" if parsed.to_authority() else ""
    return authority or parsed.name[:40]


def _wkt_of(crs) -> str:
    """WKT слоя: строка CRS, объект pyproj или None — во всех случаях строка для XML."""
    from pyproj import CRS

    if crs is None:
        return ""
    if isinstance(crs, str):
        try:
            return CRS.from_user_input(crs).to_wkt()
        except Exception:      # noqa: BLE001
            return crs
    return CRS.from_user_input(crs).to_wkt()


LABEL_FIELDS = {"sector_labels": "label", "site": "label", "features": "name"}


def _labeling_xml(spec: "LayerSpec") -> str:
    """Подписи из атрибута: без них слой «подписи гор» и «участок» читаются как точки."""
    field = LABEL_FIELDS.get(spec.key)
    if not field:
        return ""
    size = 9 if spec.key == "sector_labels" else 10
    return f"""<labeling type="simple">
        <settings>
          <text-style fieldName="{field}" fontSize="{size}" fontFamily="DejaVu Sans"
                      textColor="40,40,40,255" fontSizeUnit="Point" fontWeight="50"/>
          <text-format placeDirectionSymbol="0" multilineAlign="0"/>
          <placement placement="1" dist="1.5" quadOffset="4" xOffset="0" yOffset="0"
                     offsetUnits="MM" labelOffsetMapUnitScale="0,0,0,0,0,0"/>
          <rendering scaleVisibility="0" obstacle="1" labelPerPart="0" displayAll="0"
                     upsidedownLabels="0" fontLimitPixelSize="0"/>
        </settings>
      </labeling>"""


def _renderer_xml(style_path: Path) -> str:
    """Вытащить `<renderer-v2>` из своего `.qml`, чтобы вложить его в проект."""
    if not style_path.exists():
        return ""
    text = style_path.read_text(encoding="utf-8")
    start = text.find("<renderer-v2")
    if start < 0:
        return ""
    end = text.find("</renderer-v2>", start)
    if end < 0:
        return ""
    return text[start:end + len("</renderer-v2>")]


def _srs_xml(crs_text, *, wrap: bool = True) -> str:
    """Блок `<spatialrefsys>` так, как его пишет сам QGIS.

    Проверено в образе qgis/qgis:3.34: без `<authid>`/`<srid>` проект открывался с пустой СК
    (растр DEM в aeqd оказывался рядом со слоями в UTM), а у `projectCrs` не должно быть
    обёртки `<srs>` — QGIS ждёт сразу `<spatialrefsys>`.
    """
    from pyproj import CRS

    if not crs_text:
        inner = '<spatialrefsys nativeFormat="Wkt"><wkt></wkt></spatialrefsys>'
        return f"<srs>{inner}</srs>" if wrap else inner
    crs = CRS.from_user_input(crs_text)
    authority = crs.to_authority()
    auth = f"{authority[0]}:{authority[1]}" if authority else ""
    epsg = authority[1] if authority and authority[0] == "EPSG" else ""
    try:
        proj4 = crs.to_proj4() or ""
    except Exception:      # noqa: BLE001
        proj4 = ""
    ellipsoid = ""
    try:
        code = crs.ellipsoid.to_epsg()
        ellipsoid = f"EPSG:{code}" if code else ""
    except Exception:      # noqa: BLE001
        ellipsoid = ""
    # nativeFormat="Wkt" обязателен: без него QGIS не разбирает блок и оставляет СК пустой
    inner = (
        '<spatialrefsys nativeFormat="Wkt">'
        f"<wkt>{_esc(crs.to_wkt())}</wkt>"
        f"<proj4>{_esc(proj4)}</proj4>"
        f"<srsid>{epsg}</srsid><srid>{epsg}</srid><authid>{auth}</authid>"
        f"<description>{_esc(crs.name)}</description>"
        "<projectionacronym></projectionacronym>"
        f"<ellipsoidacronym>{ellipsoid}</ellipsoidacronym>"
        f"<geographicflag>{'true' if crs.is_geographic else 'false'}</geographicflag>"
        "</spatialrefsys>"
    )
    return f"<srs>{inner}</srs>" if wrap else inner


def _esc(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))
