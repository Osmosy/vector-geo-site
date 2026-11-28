"""Силуэт воды в крупном масштабе (V6): 10–50 км, вода тёмным, суша светлым.

Зачем. Формы водных драконов 水龍經 описывают воду в масштабе 10–50 км — шире круга выборки
участка (8 км). На таком масштабе видны острова, рукава и заливы, из которых состоят формы.

Источники маски воды по ТЗ:

1. полигоны OSM (если передан `--osm-file`), с дырами мультиполигонов;
2. снимок ESA WorldCover 2021, класс 80 (`water`) — 10 м, приводится к сетке 30 м средним;
3. море из `sea.payload_polygons`, если есть.

Правило согласия признаков из S2 применяется, когда источников два и больше: ячейка считается
водой, если её подтверждает хотя бы половина источников. При одном источнике в сводке пишется
`sources_agree: null` — «подтвердить нечем», а не «согласны».

Толкование не делается: силуэт, острова и оси — это геометрия.
"""

from __future__ import annotations

import base64
import io
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

VERSION = "1.0.0"   # версия артефактов силуэта, в пакет не входит
RADII_KM = (10.0, 25.0, 50.0)
CELL_M = 30.0


@dataclass
class Silhouette:
    lat: float
    lon: float
    radius_km: float
    cell_m: float
    crs: str
    n: int
    x0: float
    y0: float
    water: np.ndarray
    sources: list[str]
    agree: bool | None
    islands: list
    channels: int | None = None


def _grid(lat: float, lon: float, radius_km: float, cell_m: float) -> tuple[str, int, float, float]:
    from pyproj import Transformer

    from . import geo

    crs = geo.crs_str(geo.grid_crs(lat, lon, 20)["crs"])
    x0, y0 = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    n = int(math.ceil(2 * radius_km * 1000.0 / cell_m))
    return crs, n, x0, y0


def water_from_cover(cover: dict, *, crs: str, n: int, cell_m: float, x0: float, y0: float,
                     threshold: float = 0.5) -> np.ndarray:
    """Маска воды из окна WorldCover: доля класса 80 в ячейке, порог 50 %."""
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject

    arr = (np.asarray(cover["array"]) == 80).astype("float32")
    dst = np.zeros((n, n), dtype="float32")
    src_transform = Affine(*cover["transform"])
    dst_transform = Affine(cell_m, 0.0, x0 - n * cell_m / 2.0, 0.0, -cell_m, y0 + n * cell_m / 2.0)
    reproject(source=arr, destination=dst, src_transform=src_transform, src_crs="EPSG:4326",
              dst_transform=dst_transform, dst_crs=crs, resampling=Resampling.average)
    return dst >= threshold


def _bbox(lat: float, lon: float, radius_km: float) -> tuple[float, float, float, float]:
    dlat = radius_km * 1000.0 / 111132.0
    dlon = radius_km * 1000.0 / (111132.0 * max(0.05, math.cos(math.radians(lat))))
    return lat - dlat, lat + dlat, lon - dlon, lon + dlon


def water_from_tiles(lat: float, lon: float, radius_km: float, *, crs: str, n: int,
                     cell_m: float, x0: float, y0: float,
                     threshold: float = 0.5) -> tuple[np.ndarray, list[str]]:
    """Маска воды из тайлов WorldCover: окно 25–50 км пересекает границы тайлов 3°.

    `landcover.window` читает один тайл, и на границе половина окна оказывалась сушей —
    у Петербурга (59.94, 30.31) окно лежит на стыке широты 60° и долготы 30°.
    """
    import rasterio
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject
    from rasterio.windows import from_bounds

    from . import landcover

    lat_min, lat_max, lon_min, lon_max = _bbox(lat, lon, radius_km)
    dst_transform = Affine(cell_m, 0.0, x0 - n * cell_m / 2.0, 0.0, -cell_m, y0 + n * cell_m / 2.0)
    out = np.zeros((n, n), dtype="float32")
    used: list[str] = []
    step = 3.0
    lat0 = math.floor(lat_min / step) * step
    lon0 = math.floor(lon_min / step) * step
    la = lat0
    while la < lat_max:
        lo = lon0
        while lo < lon_max:
            tile_lat = la + 1.5
            tile_lon = lo + 1.5
            url = landcover.tile_url(tile_lat, tile_lon)
            try:
                with rasterio.open(url) as ds:
                    window = from_bounds(max(lon_min, lo), max(lat_min, la),
                                         min(lon_max, lo + step), min(lat_max, la + step),
                                         ds.transform).round_offsets().round_lengths()
                    band = ds.read(1, window=window)
                    src_transform = ds.window_transform(window)
            except Exception:      # noqa: BLE001 - тайла нет (океан) или сеть недоступна
                lo += step
                continue
            if band.size:
                arr = (band == 80).astype("float32")
                part = np.zeros((n, n), dtype="float32")
                reproject(source=arr, destination=part, src_transform=src_transform,
                          src_crs="EPSG:4326", dst_transform=dst_transform, dst_crs=crs,
                          resampling=Resampling.average)
                out = np.maximum(out, part)
                used.append(landcover.tile_name(tile_lat, tile_lon))
            lo += step
        la += step
    return out >= threshold, used


def build(lat: float, lon: float, radius_km: float, *, cell_m: float = CELL_M,
          cover: dict | None = None, features=None, sea_polygons=None,
          names: dict | None = None, offline: bool = False) -> Silhouette | None:
    from . import islands as islands_mod
    from . import landcover

    if radius_km not in RADII_KM:
        raise ValueError(f"радиус берётся из {RADII_KM}, пришёл {radius_km}")
    crs, n, x0, y0 = _grid(lat, lon, radius_km, cell_m)

    sources: list[str] = []
    masks: list[np.ndarray] = []
    if cover is not None:
        masks.append(water_from_cover(cover, crs=crs, n=n, cell_m=cell_m, x0=x0, y0=y0))
        sources.append(f"worldcover:{cover.get('tile')}")
    elif not offline:
        tiled, used = water_from_tiles(lat, lon, radius_km, crs=crs, n=n, cell_m=cell_m,
                                       x0=x0, y0=y0)
        if used:
            masks.append(tiled)
            sources.append("worldcover:" + "+".join(sorted(set(used))))

    if features:
        projected = []
        from pyproj import Transformer

        to_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        for feature in features:
            if getattr(feature, "geom", "line") != "area" or not feature.coords:
                continue
            xs, ys = to_xy.transform([p[0] for p in feature.coords], [p[1] for p in feature.coords])
            projected.append((list(zip(xs, ys)), []))
        for poly in (sea_polygons or []):
            xs, ys = to_xy.transform([p[0] for p in poly], [p[1] for p in poly])
            projected.append((list(zip(xs, ys)), []))
        if projected:
            masks.append(islands_mod._rasterize_polygons(projected, n, cell_m, x0, y0))
            sources.append("osm")

    if not masks:
        return None

    if len(masks) > 1:
        stack = np.stack(masks).astype("int8")
        # правило S2: ячейка — вода, если её подтверждает не меньше половины источников
        water = stack.sum(axis=0) * 2 >= len(masks)
        # доля ячеек, где источники согласны между собой; при одном источнике — None
        agree = float((stack.max(axis=0) == stack.min(axis=0)).mean())
    else:
        water = masks[0]
        agree = None

    found = islands_mod.islands_from_mask(water, n=n, cell_m=cell_m, x0=x0, y0=y0, crs=crs,
                                          lat=lat, lon=lon, features=features or [], names=names)
    return Silhouette(lat=lat, lon=lon, radius_km=radius_km, cell_m=cell_m, crs=crs, n=n,
                      x0=x0, y0=y0, water=water, sources=sources, agree=agree, islands=found)


def write_mask(path: Path, sil: Silhouette) -> Path:
    """water_mask.tif: 0/1, 30 м, в проекция пакета, с CRS в метаданных."""
    import rasterio
    from rasterio.transform import Affine

    transform = Affine(sil.cell_m, 0.0, sil.x0 - sil.n * sil.cell_m / 2.0,
                       0.0, -sil.cell_m, sil.y0 + sil.n * sil.cell_m / 2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=sil.n, width=sil.n, count=1,
                       dtype="uint8", crs=sil.crs, transform=transform, compress="deflate") as ds:
        ds.write(sil.water.astype("uint8"), 1)
        ds.update_tags(source=";".join(sil.sources), radius_km=sil.radius_km,
                       cell_m=sil.cell_m, date=date.today().isoformat())
    return path


def _svg(sil: Silhouette, *, title: str) -> str:
    """SVG силуэта: тёмная вода, светлая суша, линейка и север. PNG внутри — своя отрисовка."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 9), dpi=120)
    land = (~sil.water).astype("uint8")
    ax.imshow(land, cmap=matplotlib.colors.ListedColormap(["#12304f", "#f4efe2"]),
              interpolation="nearest", origin="upper", extent=(
                  -sil.radius_km, sil.radius_km, -sil.radius_km, sil.radius_km))
    ax.set_axis_off()
    half = sil.n * sil.cell_m / 2000.0
    ax.set_xlim(-sil.radius_km * 0.98, sil.radius_km * 0.98)
    ax.set_ylim(-sil.radius_km * 0.98, sil.radius_km * 0.98)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, transparent=False)
    plt.close(fig)
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    size = 1000
    scale_m = 10000.0 if sil.radius_km >= 25 else 5000.0
    bar_px = scale_m / (sil.radius_km * 2000.0) * size
    label = f"{scale_m / 1000:.0f} км"
    islands_line = ", ".join(f"{i.area_km2:.2f} км²" for i in sil.islands[:6]) or "нет"
    caption = (f"{title}: силуэт воды в круге {sil.radius_km:g} км. Источники: "
               f"{', '.join(sil.sources) or 'нет'}. Островов: {len(sil.islands)} "
               f"({islands_line}). Дата: {date.today().isoformat()}. "
               f"Тёмное — вода (маска 0/1, {sil.cell_m:g} м), светлое — суша.")
    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{size}" height="{size + 90}" viewBox="0 0 {size} {size + 90}">
  <rect width="100%" height="100%" fill="#f4efe2"/>
  <image x="0" y="0" width="{size}" height="{size}" xlink:href="data:image/png;base64,{png_b64}"/>
  <g stroke="#12304f" fill="#12304f" font-family="DejaVu Sans, sans-serif">
    <line x1="40" y1="{size - 30}" x2="{40 + bar_px:.1f}" y2="{size - 30}" stroke-width="6"/>
    <text x="{40 + bar_px / 2:.1f}" y="{size - 45}" font-size="16" text-anchor="middle">{label}</text>
    <text x="{size - 60}" y="60" font-size="26" text-anchor="middle">N</text>
    <line x1="{size - 60}" y1="70" x2="{size - 60}" y2="130" stroke-width="4"/>
  </g>
  <text x="20" y="{size + 28}" font-size="14" fill="#12304f" font-family="DejaVu Sans, sans-serif">{caption}</text>
</svg>
'''
    return svg


def _geojson_islands(sil: Silhouette) -> dict:
    """Острова в GeoJSON: геометрия — контур компоненты по маске, свойства — поля V5."""
    from rasterio.features import shapes
    from rasterio.transform import Affine

    from . import islands as islands_mod

    transform = Affine(sil.cell_m, 0.0, sil.x0 - sil.n * sil.cell_m / 2.0,
                       0.0, -sil.cell_m, sil.y0 + sil.n * sil.cell_m / 2.0)
    land = (~sil.water) & islands_mod._circle_mask(sil.n, sil.cell_m, sil.radius_km * 1000.0)
    labels, _count = islands_mod._components(land)
    features = []
    for island in sil.islands:
        try:
            label = int(island.id.split("-")[1])
        except (ValueError, IndexError):
            continue
        comp = (labels == label).astype("uint8")
        for geom, value in shapes(comp, transform=transform, connectivity=8):
            if int(value) != 1:
                continue
            props = {k: v for k, v in island.__dict__.items() if k != "ring_of"}
            props["ring_of"] = island.ring_of
            features.append({"type": "Feature", "geometry": geom, "properties": props})
    return {"type": "FeatureCollection", "name": "islands", "features": features}


def write_all(sil: Silhouette, out_dir: Path, *, title: str) -> dict:
    """Все артефакты V6 в каталог: маска, SVG, острова, сводка."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write_mask(out_dir / "water_mask.tif", sil)
    (out_dir / "silhouette.svg").write_text(_svg(sil, title=title), encoding="utf-8")
    (out_dir / "islands.geojson").write_text(
        json.dumps(_geojson_islands(sil), ensure_ascii=False), encoding="utf-8")
    summary = {
        "radius_km": sil.radius_km,
        "cell_m": sil.cell_m,
        "crs": sil.crs,
        "sources": sil.sources,
        "sources_agree": sil.agree,
        "islands": len(sil.islands),
        "biggest_island_km2": round(max((i.area_km2 for i in sil.islands), default=0.0), 4),
        "channels": sil.channels,
        "mouths": None,
        "note": ("каналы и устья считаются по OSM; без --osm-file они null, а не 0"
                 if sil.channels is None else "каналы по OSM"),
        "date": date.today().isoformat(),
        "lat": sil.lat,
        "lon": sil.lon,
    }
    (out_dir / "silhouette.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    return summary
