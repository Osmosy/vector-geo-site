"""Силуэт воды в крупном масштабе (V6): 2–50 км, вода тёмным, суша светлым.

Зачем. Формы водных драконов 水龍經 описывают воду в масштабе 10–50 км — шире круга выборки
участка (8 км). На таком масштабе видны острова, рукава и заливы, из которых состоят формы.
Малые радиусы 2 и 5 км нужны для формы 湖蕩聚砂: по листу 21 её пески стоят в 半里–里
(≈0,3–0,6 км), то есть окно текста — сотни метров, а не десятки километров.

Источники маски воды по ТЗ:

1. полигоны OSM (если передан `--osm-file`, иначе — запрос Overpass сам, как у воды),
   с дырами мультиполигонов;
2. снимок ESA WorldCover 2021, класс 80 (`water`) — 10 м, приводится к сетке `--cell`;
3. море из OSM: контуры заливов и гаваней (`natural=bay`, `water=bay|harbour|strait`) —
   `--sea-file` с геометрией или запрос Overpass сам; без моря Верхняя бухта Нью-Йорка
   в OSM-слое отсутствует (она нарисована отношением `natural=bay`, а не `natural=water`).

Правило согласия признаков из S2 применяется, когда источников два и больше: ячейка считается
водой, если её подтверждает хотя бы половина источников. При одном источнике в сводке пишется
`sources_agree: null` — «подтвердить нечем», а не «согласны».

При шаге меньше 10 м WorldCover только растягивается и ничего не уточняет: основным источником
берётся OSM, WorldCover остаётся для проверки (доля согласия), и это пишется в сводку
(`primary: "osm"`, `rule: "osm_primary_worldcover_check"`).

Толкование не делается: силуэт, острова и оси — это геометрия.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

VERSION = "1.0.0"   # версия артефактов силуэта, в пакет не входит
RADII_KM = (2.0, 5.0, 10.0, 25.0, 50.0)
CELL_M = 30.0
CELL_FAITHFUL_M = 10.0      # шаг WorldCover; мельче него снимок только растягивается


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
    primary: str | None = None      # чей голос решающий: osm / worldcover / agree
    rule: str | None = None         # правило сборки маски, см. docs/calc/silhouette.md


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


def _is_sea_tags(tags: dict) -> bool:
    """Теги контура моря: залив, пролив, гавань (по тегу, а не по имени)."""
    if (tags.get("natural") or "") in {"bay", "strait"}:
        return True
    return (tags.get("water") or "").lower() in {"bay", "harbour", "strait"}


def sea_query(lat: float, lon: float, radius_m: int) -> str:
    """Запрос Overpass с геометрией контуров моря: `out body geom`, а не `out tags center`.

    Отдельный от `sea._query`: тот ответ несёт только теги и центр (нужны правилу моря в
    пакете), а маске силуэта нужны кольца. `place=sea|ocean` не спрашиваем: полигон океана
    огромен, его граница — береговая линия, а не залив.
    """
    r = int(radius_m)
    return (
        "[out:json][timeout:120];"
        f'(way(around:{r},{lat},{lon})["natural"~"^(bay|strait)$"];'
        f'relation(around:{r},{lat},{lon})["natural"~"^(bay|strait)$"];'
        f'way(around:{r},{lat},{lon})["water"~"^(bay|harbour|strait)$"];'
        f'relation(around:{r},{lat},{lon})["water"~"^(bay|harbour|strait)$"];'
        ");out body geom;"
    )


def fetch_sea_payload(lat: float, lon: float, radius_m: int, *, allow_network: bool = True,
                      retries: int = 2) -> dict | None:
    """Ответ Overpass с контурами моря; `None` — не смотрели (офлайн без кеша)."""
    from . import water as water_mod

    path = water_mod._cache_path(lat, lon, radius_m, kind="sea-geom")
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    if not allow_network or os.environ.get("GEOSITE_OFFLINE") == "1":
        return None
    try:
        payload = water_mod._ask(sea_query(lat, lon, radius_m), retries=retries)
    except RuntimeError:
        return None
    if payload.get("elements"):
        water_mod.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
    return payload


def sea_polygons_from_payload(payload: dict | None, *, lat: float, lon: float,
                              radius_m: float) -> list[tuple[list, list]]:
    """Контуры моря из ответа с геометрией: список (кольцо, дыры) в градусах.

    Заливы в OSM — отношения-мультиполигоны (Верхняя бухта Нью-Йорка: `natural=bay`,
    `water=river`, 70 членов) или замкнутые way. Отношение собирается как у воды
    (`water._assemble_relation`), вместе с дырами-островами внутри залива.
    """
    from . import water as water_mod

    out: list[tuple[list, list]] = []
    for el in (payload or {}).get("elements") or []:
        tags = el.get("tags") or {}
        if not _is_sea_tags(tags):
            continue
        if el.get("type") == "way" and el.get("geometry"):
            coords = [(g["lon"], g["lat"]) for g in el["geometry"] if g]
            closed = (len(coords) > 3
                      and abs(coords[0][0] - coords[-1][0]) < 1e-9
                      and abs(coords[0][1] - coords[-1][1]) < 1e-9)
            if closed:
                out.append((coords, []))
        elif el.get("type") == "relation" and el.get("members"):
            for feature in water_mod._assemble_relation(el, lat=lat, lon=lon,
                                                        radius_m=radius_m):
                if len(feature.coords) >= 4:
                    out.append((feature.coords, list(feature.holes or [])))
    return out


def build(lat: float, lon: float, radius_km: float, *, cell_m: float = CELL_M,
          cover: dict | None = None, features=None, sea_polygons=None,
          names: dict | None = None, offline: bool = False) -> Silhouette | None:
    from . import islands as islands_mod
    from . import landcover

    if radius_km not in RADII_KM:
        raise ValueError(f"радиус берётся из {RADII_KM}, пришёл {radius_km}")
    crs, n, x0, y0 = _grid(lat, lon, radius_km, cell_m)

    sources: list[str] = []
    cover_mask: np.ndarray | None = None
    osm_mask: np.ndarray | None = None
    if cover is not None:
        cover_mask = water_from_cover(cover, crs=crs, n=n, cell_m=cell_m, x0=x0, y0=y0)
        sources.append(f"worldcover:{cover.get('tile')}")
    elif not offline:
        tiled, used = water_from_tiles(lat, lon, radius_km, crs=crs, n=n, cell_m=cell_m,
                                       x0=x0, y0=y0)
        if used:
            cover_mask = tiled
            sources.append("worldcover:" + "+".join(sorted(set(used))))

    projected = []
    if features or sea_polygons:
        from pyproj import Transformer

        to_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

        def _project(shell, holes):
            if len(shell) < 3:
                return None
            xs, ys = to_xy.transform([p[0] for p in shell], [p[1] for p in shell])
            proj_holes = []
            for hole in holes or []:
                if len(hole) < 3:
                    continue
                hx, hy = to_xy.transform([p[0] for p in hole], [p[1] for p in hole])
                proj_holes.append(list(zip(hx, hy)))
            return list(zip(xs, ys)), proj_holes

        for feature in (features or []):
            if getattr(feature, "geom", "line") != "area" or not feature.coords:
                continue
            item = _project(feature.coords, getattr(feature, "holes", None) or [])
            if item is not None:
                projected.append(item)
        for poly in (sea_polygons or []):
            shell, holes = (poly if isinstance(poly, tuple) else (poly, []))
            item = _project(shell, holes)
            if item is not None:
                projected.append(item)
    if projected:
        osm_mask = islands_mod._rasterize_polygons(projected, n, cell_m, x0, y0)
        sources.append("osm")

    masks = [m for m in (cover_mask, osm_mask) if m is not None]
    if not masks:
        return None

    agree: float | None = None
    water: np.ndarray
    if len(masks) == 1:
        water = masks[0]
        if cover_mask is not None:
            primary = "worldcover"
            rule = "worldcover_only" if cell_m < CELL_FAITHFUL_M else "single_source"
        else:
            primary, rule = "osm", "single_source"
    else:
        assert cover_mask is not None and osm_mask is not None
        stack = np.stack([cover_mask, osm_mask]).astype("int8")
        # доля ячеек, где источники согласны между собой; при одном источнике — None
        agree = float((stack.max(axis=0) == stack.min(axis=0)).mean())
        if cell_m < CELL_FAITHFUL_M:
            # WorldCover 10 м на шаге мельче 10 м только растягивается: решает OSM,
            # WorldCover остаётся проверкой (agree), а не вторым голосом
            water = osm_mask
            primary, rule = "osm", "osm_primary_worldcover_check"
        else:
            # правило S2: ячейка — вода, если её подтверждает не меньше половины источников
            water = stack.sum(axis=0) * 2 >= len(masks)
            primary, rule = "agree", "agree_half"

    found = islands_mod.islands_from_mask(water, n=n, cell_m=cell_m, x0=x0, y0=y0, crs=crs,
                                          lat=lat, lon=lon, features=features or [], names=names)
    return Silhouette(lat=lat, lon=lon, radius_km=radius_km, cell_m=cell_m, crs=crs, n=n,
                      x0=x0, y0=y0, water=water, sources=sources, agree=agree, islands=found,
                      primary=primary, rule=rule)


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
    # Рисунок — PIL, без matplotlib: matplotlib был установлен только локально и ломал CI
    # (`ModuleNotFoundError` на шаге «Тесты: офлайн»). Растр собирается из той же маски 0/1.
    from PIL import Image

    rgb = np.empty((*sil.water.shape, 3), dtype="uint8")
    rgb[...] = (244, 239, 226)
    rgb[sil.water] = (18, 48, 79)
    img = Image.fromarray(rgb, mode="RGB")
    if img.size != (1000, 1000):
        img = img.resize((1000, 1000), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    size = 1000
    if sil.radius_km >= 25:
        scale_m = 10000.0
    elif sil.radius_km >= 10:
        scale_m = 5000.0
    elif sil.radius_km >= 5:
        scale_m = 2000.0
    else:
        scale_m = 1000.0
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
        "primary": sil.primary,
        "rule": sil.rule,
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
