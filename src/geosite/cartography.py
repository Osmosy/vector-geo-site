"""Карта основных элементов (R7): SVG из данных пакета, без внешних подложек.

Два режима:

* ``landscape`` — ландшафт 8–25 км: отмывка и горизонтали по DTM, вода по типам,
  кольца, 24 горы, стражи, 明堂, жила, точка и ось фасада;
* ``near`` — ближнее окружение 0–500 м: рельеф, вода, дороги и постройки из OSM,
  ось фасада.

Каждый элемент фэншуй-слоя подписан полем пакета в легенде — проверка R7 требует,
чтобы ссылка на поле была видимой, а не подразумеваемой.
"""

from __future__ import annotations

import base64
import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np

from . import dem, dtm, geo, terrain

# Сторона света для знака: нужно для подписи «酉 (З)» по R4.4
SIDE = {
    "子": "С", "癸": "С", "丑": "С", "艮": "СВ", "寅": "СВ", "甲": "СВ",
    "卯": "В", "乙": "В", "辰": "В", "巽": "ЮВ", "巳": "ЮВ", "丙": "ЮВ",
    "午": "Ю", "丁": "Ю", "未": "Ю", "坤": "ЮЗ", "申": "ЮЗ", "庚": "ЮЗ",
    "酉": "З", "辛": "З", "戌": "З", "乾": "СЗ", "亥": "СЗ", "壬": "СЗ",
}

WATER_STYLE = {
    "river": {"width": 2.0, "colour": "#2b6f9e"},
    "canal": {"width": 1.2, "colour": "#3d84b4"},
    "stream": {"width": 0.7, "colour": "#5b98bf"},
    "lake": {"fill": "#9dc3dd"},
    "sea": {"fill": "#7fb0d2"},
    "dock": {"width": 1.0, "colour": "#8aa8bb"},
    "culvert": {"width": 0.8, "colour": "#7d94a3"},
    "pond": {"fill": "#9dc3dd"},
}

FIELD = {
    "site": "site.lat/lon",
    "facing": "orientation.facing_true_deg",
    "mountains": "orientation + sectors[].from_deg",
    "spirits": "four_spirits.*",
    "mingtang": "terrain + water",
    "vein": "terrain.vein",
    "water": "water.geojson + water[].kind/hidden_share",
    "rings": "site + sectors[].rings[].r_km",
    "paleo": "paleo.geojson (H3)",
}


# ── мелкая геометрия ────────────────────────────────────────────────────────────

def _meters(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    k = 111_320.0
    return (lon - lon0) * k * math.cos(math.radians(lat0)), (lat - lat0) * k


def _png_rgba(array: np.ndarray) -> bytes:
    """8-битный RGBA PNG без зависимостей."""
    h, w = array.shape[:2]
    raw = b"".join(b"\x00" + array[y].astype("uint8").tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    head = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _relief_layer(grid, *, shade_alpha: float = 0.16, contour_step: float = 20.0,
                  contour_alpha: float = 0.35, max_px: int = 1100) -> tuple[str, dict]:
    """Отмывка + горизонтали одной RGBA-картинкой: альфа = тень, линии — темнее."""
    z = np.array(grid.data, dtype="float64")
    z = np.where(np.isnan(z), np.nanmin(z), z)
    dy, dx = np.gradient(z, grid.resolution_m)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az, alt = math.radians(315.0), math.radians(45.0)
    shade = (np.sin(alt) * np.cos(slope)
             + np.cos(alt) * np.sin(slope) * np.cos(az - aspect))
    shade = np.clip((shade + 1.0) / 2.0, 0.0, 1.0)
    # сжать контраст: иначе плато выглядит как горы
    shade = 0.55 + (shade - 0.5) * 0.75
    alpha = (1.0 - shade) ** 2 * shade_alpha * 255.0

    # горизонтали: там, где высота пересекает шаг
    band = np.floor(z / contour_step)
    edge = np.zeros_like(z, dtype=bool)
    edge[1:, :] |= band[1:, :] != band[:-1, :]
    edge[:, 1:] |= band[:, 1:] != band[:, :-1]
    alpha = np.where(edge, np.maximum(alpha, contour_alpha * 255.0), alpha)

    step = max(1, int(round(max(z.shape) / max_px)))
    a = alpha[::step, ::step]
    rgba = np.zeros((*a.shape, 4), dtype="uint8")
    rgba[..., :3] = 40
    rgba[..., 3] = a.astype("uint8")
    png = _png_rgba(rgba)
    b64 = base64.b64encode(png).decode()
    return f"data:image/png;base64,{b64}", {"contour_step_m": contour_step, "alpha": shade_alpha}


# ── вода ───────────────────────────────────────────────────────────────────────

def _water_features(pack_dir: Path) -> list[dict]:
    """Вода из water.geojson: геометрия плюс атрибуты из пакета (kind, скрытость)."""
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    attrs = {w.get("id"): w for w in pack.get("water") or []}
    feats: list[dict] = []
    for path in (pack_dir / "water.geojson", pack_dir / "water25.geojson"):
        if not path.exists():
            continue
        gj = json.loads(path.read_text(encoding="utf-8"))
        for f in gj.get("features") or []:
            p = f.get("properties") or {}
            gid = p.get("id")
            meta = attrs.get(gid) or {}
            kind = (p.get("kind") or meta.get("kind") or "stream")
            hidden = p.get("hidden_share")
            if hidden is None:
                hidden = meta.get("hidden_share") or 0.0
            feats.append({
                "id": gid,
                "kind": kind,
                "name": p.get("name") or (meta.get("names") or [None])[0],
                "hidden": float(hidden or 0) > 0.5,
                "geom": f.get("geometry") or {},
                "source": str(path.name),
                "nearest_m": p.get("nearest_m") or meta.get("nearest_m"),
            })
    return feats


def _lines_of(geom: dict) -> list[list[tuple[float, float]]]:
    t = geom.get("type")
    c = geom.get("coordinates") or []
    if t == "LineString":
        return [c]
    if t == "MultiLineString":
        return list(c)
    if t == "Polygon":
        return [ring for ring in c[:1]]
    if t == "MultiPolygon":
        return [poly[0] for poly in c if poly]
    return []


ROAD_WIDTH = {"motorway": 2.6, "trunk": 2.4, "primary": 2.2, "secondary": 1.7,
              "tertiary": 1.4, "residential": 1.0, "unclassified": 0.9, "service": 0.6,
              "pedestrian": 0.8, "footway": 0.5, "path": 0.5, "steps": 0.5,
              "corridor": 0.5, "construction": 0.8}


def _near_features(pack_dir: Path) -> list[dict]:
    path = Path(pack_dir) / "near.geojson"
    if not path.exists():
        return []
    gj = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for f in gj.get("features") or []:
        out.append({"props": f.get("properties") or {}, "geom": f.get("geometry") or {}})
    return out


# ── основной рендер ────────────────────────────────────────────────────────────

def render(pack_dir: Path, *, mode: str = "landscape", radius_km: float = 25.0,
           out_svg: Path | None = None, width: int = 1040, epoch: str = "now",
           legend: bool = True) -> dict:
    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    lat0, lon0 = pack["site"]["lat"], pack["site"]["lon"]
    facing = float((pack.get("orientation") or {}).get("facing_true_deg") or 0.0)

    grid, info = dtm.grid(lat0, lon0, crs=pack["site"]["utm_epsg"], radius_km=radius_km,
                          resolution_m=30.0 if mode == "landscape" else 10.0)
    if grid is None:
        raise SystemExit(f"нет DTM для карты: {info.get('reason')}")
    from pyproj import Transformer
    x0, y0 = Transformer.from_crs("EPSG:4326", geo.crs_str(pack["site"]["utm_epsg"]),
                                  always_xy=True).transform(lon0, lat0)
    grid_s = terrain.smooth(grid, 60.0 if mode == "landscape" else 20.0)
    shade_uri, relief_meta = _relief_layer(grid_s)

    # окно карты в метрах, с полями под легенду
    pad_top, pad_bottom, pad_side = 50, (300 if legend else 96), 50
    plot = width - 2 * pad_side
    h = int(plot * (1 if mode == "landscape" else 1) + pad_top + pad_bottom)
    R = radius_km * 1000.0

    def sx(x: float) -> float:
        return pad_side + (x + R) / (2 * R) * plot

    def sy(y: float) -> float:
        return pad_top + (R - y) / (2 * R) * plot

    def path_of(points: list[tuple[float, float]], close: bool = False) -> str:
        pts = [f"{sx(x):.1f},{sy(y):.1f}" for x, y in points]
        return "M" + " L".join(pts) + (" Z" if close else "")

    parts: list[str] = []
    add = parts.append

    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {h}" '
        f'width="{width}" height="{h}" font-family="DejaVu Sans, Arial, sans-serif">')
    add('<defs>' + ''.join(
        f'<marker id="arr{c}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#{c}"/></marker>'
        for c in ("1f7a4d", "a3402c")) + '<clipPath id="plot"><rect x="%.1f" y="%.1f" width="%.1f" height="%.1f"/>'
        '</clipPath></defs>' % (pad_side, pad_top, plot, plot))
    add(f'<rect width="{width}" height="{h}" fill="#fffdf7"/>')
    add(f'<image x="{pad_side}" y="{pad_top}" width="{plot}" height="{plot}" '
        f'href="{shade_uri}" clip-path="url(#plot)" preserveAspectRatio="none"/>')
    add(f'<rect x="{pad_side}" y="{pad_top}" width="{plot}" height="{plot}" fill="none" '
        f'stroke="#c9bda8" stroke-width="1"/>')
    add('<g clip-path="url(#plot)">')

    # близкие слои: постройки и дороги (только для ближней карты)
    near_stats = {"buildings": 0, "roads": 0}
    if mode == "near":
        near = _near_features(pack_dir)
        for f in near:
            if f["props"].get("kind") != "building":
                continue
            for line in _lines_of(f["geom"]):
                if len(line) < 3:
                    continue
                pts = [_meters(c[1], c[0], lat0, lon0) for c in line]
                add(f'<path d="{path_of(pts, close=True)}" fill="#e9e1cf" fill-opacity="0.85" '
                    f'stroke="#a99b80" stroke-width="0.7"/>')
                near_stats["buildings"] += 1
        for f in near:
            if f["props"].get("kind") != "road":
                continue
            w = ROAD_WIDTH.get(f["props"].get("class") or "", 0.6)
            for line in _lines_of(f["geom"]):
                if len(line) < 2:
                    continue
                pts = [_meters(c[1], c[0], lat0, lon0) for c in line]
                dashed = ' stroke-dasharray="3 2"' if f["props"].get("class") in ("path", "footway", "steps") else ""
                add(f'<path d="{path_of(pts)}" fill="none" stroke="#8d8577" stroke-width="{w}" '
                    f'stroke-opacity="0.9"{dashed}/>')
                near_stats["roads"] += 1

    add('<g id="layer-water">')
    # вода
    feats = _water_features(pack_dir)
    water_drawn = {"river": 0, "canal": 0, "hidden": 0, "areas": 0}
    for f in feats:
        style = WATER_STYLE.get(f["kind"], {"width": 0.6, "colour": "#7aa7c4"})
        for line in _lines_of(f["geom"]):
            if len(line) < 2:
                continue
            pts = [_meters(c[1], c[0], lat0, lon0) for c in line]
            closed = len(line) > 3 and line[0] == line[-1]
            is_area = f["geom"].get("type") in ("Polygon", "MultiPolygon") or (
                closed and f["kind"] in ("lake", "pond", "sea"))
            dash = ' stroke-dasharray="3 2.2"' if f["hidden"] else ""
            if is_area and style.get("fill"):
                add(f'<path d="{path_of(pts, close=True)}" fill="{style["fill"]}" '
                    f'fill-opacity="0.35" stroke="#2b6f9e" stroke-width="0.5"{dash}/>')
                water_drawn["areas"] += 1
            else:
                w = style.get("width", 0.8)
                if f["kind"] == "river":
                    w *= 1.6
                add(f'<path d="{path_of(pts)}" fill="none" stroke="{style.get("colour", "#2b6f9e")}" '
                    f'stroke-width="{w:.2f}" stroke-opacity="{0.55 if f["hidden"] else 0.95}"{dash}/>')
                water_drawn["river" if f["kind"] == "river" else "canal"] += 1
                if f["hidden"]:
                    water_drawn["hidden"] += 1

    # подписи крупной воды: только именованные и в пределах окна
    labelled = 0
    for f in feats:
        if not f["name"] or f["kind"] in ("stream", "culvert", "dock"):
            continue
        lines = _lines_of(f["geom"])
        if not lines:
            continue
        mid = lines[0][len(lines[0]) // 2]
        x, y = _meters(mid[1], mid[0], lat0, lon0)
        if abs(x) > R * 0.95 or abs(y) > R * 0.95 or labelled >= 7:
            continue
        add(f'<text x="{sx(x):.0f}" y="{sy(y):.0f}" font-size="16" fill="#1f5677" '
            f'paint-order="stroke" stroke="#fffdf7" stroke-width="2.6">{_esc(f["name"])}</text>')
        labelled += 1

    add("</g>")
    add('<g id="layer-rings">')
    # кольца
    for r_km, label in ((0.5, "0,5"), (2.0, "2"), (8.0, "8"), (radius_km, f"{radius_km:g}")):
        if r_km > radius_km * 1.001:
            continue
        rr = r_km * 1000.0 / (2 * R) * plot
        dash = ' stroke-dasharray="6 4"' if r_km in (2.0, radius_km) else ' stroke-dasharray="2 3"'
        add(f'<circle cx="{sx(0):.1f}" cy="{sy(0):.1f}" r="{rr:.1f}" fill="none" stroke="#6f5f47" '
            f'stroke-width="1.1" stroke-opacity="0.9"{dash}/>')
        add(f'<text x="{sx(0)+rr*0.707:.0f}" y="{sy(0)-rr*0.707:.0f}" font-size="15" fill="#8d7a5c">'
            f'{label} км</text>')

    add("</g>")
    add('<g id="layer-mountains">')
    # 24 горы: лучи с подписями «знак (сторона)»
    mf = 17 if mode == "landscape" else 11
    for name in geo.MOUNTAINS:
        lo, hi = geo.mountain_bounds(name)
        centre = (lo + hi) / 2.0
        a = math.radians(90.0 - centre)
        if mode == "landscape":
            r0, r1 = 1_200.0, 4_600.0
        else:
            r0, r1 = 150.0, 420.0
        ax0, ay0 = math.cos(a) * r0, math.sin(a) * r0
        ax1, ay1 = math.cos(a) * r1, math.sin(a) * r1
        add(f'<line x1="{sx(ax0):.1f}" y1="{sy(ay0):.1f}" x2="{sx(ax1):.1f}" y2="{sy(ay1):.1f}" '
            f'stroke="#a99570" stroke-width="0.8"/>')
        if mode == "landscape":
            label_r = R * (0.955 if geo.MOUNTAINS.index(name) % 2 == 0 else 0.885)
        else:
            label_r = r1 + 30.0
        lx, ly = math.cos(a) * label_r, math.sin(a) * label_r
        add(f'<text x="{sx(lx):.0f}" y="{sy(ly):.0f}" font-size="{mf}" text-anchor="middle" '
            f'fill="#7a6a52"><tspan font-family="Noto Serif CJK SC, serif">{name}</tspan> ({SIDE[name]})</text>')

    add("</g>")
    add('<g id="layer-mingtang">')
    # 明堂: сектор 45° перед фасадом до 2 км
    if mode == "landscape":
        a0 = math.radians(90.0 - (facing - 22.5))
        a1 = math.radians(90.0 - (facing + 22.5))
        r = 2000.0
        d = (f"M{sx(0):.1f},{sy(0):.1f} L{sx(math.cos(a0)*r):.1f},{sy(math.sin(a0)*r):.1f} "
             f"A{r/(2*R)*plot:.1f},{r/(2*R)*plot:.1f} 0 0 0 {sx(math.cos(a1)*r):.1f},{sy(math.sin(a1)*r):.1f} Z")
        add(f'<path d="{d}" fill="#c9a227" fill-opacity="0.16" stroke="#c9a227" stroke-width="0.7"/>')
        add(f'<text x="{sx(math.cos(math.radians(90-facing))*1.35e3):.0f}" '
            f'y="{sy(math.sin(math.radians(90-facing))*1.35e3):.0f}" font-size="16" '
            f'text-anchor="middle" fill="#8a6d1f">明堂</text>')

    add("</g>")
    add('<g id="layer-vein">')
    # жила 龍: пересчёт тем же алгоритмом, что в пакете
    try:
        vein = terrain.dragon_vein(grid_s, x0, y0, float(grid_s.point_value(x0, y0)))
        rel = [(x - x0, y - y0) for x, y in vein.path]
        if len(rel) > 1:
            add(f'<path d="{path_of(rel)}" fill="none" stroke="#a8621b" '
                f'stroke-width="2.2" stroke-opacity="0.85" stroke-linejoin="round"/>')
            add(f'<text x="{sx(rel[-1][0]):.0f}" y="{sy(rel[-1][1]):.0f}" font-size="15" '
                f'fill="#a8621b">龍 {vein.length_km:.0f} км, {vein.drop_m:+.0f} м</text>')
    except Exception:                                      # жила — не повод падать всей карте
        vein = None

    add("</g>")
    add('<g id="layer-spirits">')
    # четыре стражи: стрелки по направлению из orientation, длина — four_spirits.dist_km
    spirits = pack.get("four_spirits") or {}
    for key, bearing, label in (
        ("back", facing + 180.0, "玄武"),
        ("front", facing, "朱雀"),
        ("left", facing - 90.0, "青龍"),
        ("right", facing + 90.0, "白虎"),
    ):
        block = spirits.get(key)
        if not block:
            continue
        dist = float(block.get("dist_km") or 0) * 1000.0
        a = math.radians(90.0 - bearing)
        x, y = math.cos(a) * dist, math.sin(a) * dist
        strong = float(block.get("rel_elev_m") or 0)
        colour = "#1f7a4d" if strong > 0 else "#a3402c"
        add(f'<line x1="{sx(x*0.55):.1f}" y1="{sy(y*0.55):.1f}" x2="{sx(x):.1f}" y2="{sy(y):.1f}" '
            f'stroke="{colour}" stroke-width="2" marker-end="url(#arr{colour[1:]})"/>')
        add(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.2" fill="{colour}"/>')
        add(f'<text x="{sx(x):.0f}" y="{sy(y)-8:.0f}" font-size="17" text-anchor="middle" fill="{colour}" '
            f'paint-order="stroke" stroke="#fffdf7" stroke-width="2.4">'
            f'{label} {strong:+.0f} м · {block.get("dist_km")} км</text>')

    add("</g>")
    # точка и ось фасада
    a = math.radians(90.0 - facing)
    add(f'<circle cx="{sx(0):.1f}" cy="{sy(0):.1f}" r="5.5" fill="#b03a2e" stroke="#fffdf7" stroke-width="1.6"/>')
    add(f'<text x="{sx(0)+14:.0f}" y="{sy(0)-10:.0f}" font-size="18" fill="#b03a2e" '
        f'paint-order="stroke" stroke="#fffdf7" stroke-width="3">穴</text>')
    add(f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(math.cos(a)*1.6e3):.1f}" '
        f'y2="{sy(math.sin(a)*1.6e3):.1f}" stroke="#b03a2e" stroke-width="2.4"/>')
    add(f'<text x="{sx(math.cos(a)*1.75e3):.0f}" y="{sy(math.sin(a)*1.75e3):.0f}" font-size="17" '
        f'fill="#b03a2e">向 {facing:.0f}°</text>')

    add('<g id="layer-paleo">')
    # палеослой «тогда» — только если заведён
    paleo = pack_dir / "paleo.geojson"
    paleo_drawn = False
    if epoch == "then" and paleo.exists():
        gj = json.loads(paleo.read_text(encoding="utf-8"))
        for f in gj.get("features") or []:
            for line in _lines_of(f.get("geometry") or {}):
                pts = [_meters(c[1], c[0], lat0, lon0) for c in line]
                add(f'<path d="{path_of(pts)}" fill="none" stroke="#1f6fb2" stroke-width="7" '
                    f'stroke-opacity="0.28" stroke-dasharray="10 6" stroke-linecap="round"/>')
                paleo_drawn = True

    add("</g>")
    add("</g>")

    # север, масштаб
    nx, ny = width - 78, pad_top + 46
    add(f'<g transform="translate({nx},{ny})"><path d="M0,-26 L9,12 L0,5 L-9,12 Z" fill="#1d1a16"/>'
        f'<text x="0" y="30" font-size="15" text-anchor="middle" fill="#1d1a16">С</text></g>')
    bar_m = 5_000.0 if mode == "landscape" else 100.0
    bar_px = bar_m / (2 * R) * plot
    by = pad_top + plot + 34
    add(f'<line x1="{pad_side}" y1="{by}" x2="{pad_side + bar_px}" y2="{by}" stroke="#1d1a16" stroke-width="2.5"/>')
    add(f'<line x1="{pad_side}" y1="{by - 6}" x2="{pad_side}" y2="{by + 6}" stroke="#1d1a16" stroke-width="2"/>')
    add(f'<line x1="{pad_side + bar_px}" y1="{by - 6}" x2="{pad_side + bar_px}" y2="{by + 6}" stroke="#1d1a16" stroke-width="2"/>')
    bar_label = f"{bar_m / 1000:.0f} км" if mode == "landscape" else f"{bar_m:.0f} м"
    add(f'<text x="{pad_side}" y="{by + 20}" font-size="15" fill="#1d1a16">{bar_label}</text>')

    # легенда: элемент — как показан — поле пакета
    ly = pad_top + plot + 62
    rows = [] if not legend else [
        ("шаг 20 м, плотность 16 %", "отмывка и горизонтали", "DTM пакета"),
        ("синяя линия / площадь", "вода: реки, каналы, водоёмы", FIELD["water"]),
        ("синий пунктир", "暗水 — скрытая вода", "water[].hidden_share"),
        ("оранжевая линия", "жила 龍", FIELD["vein"]),
        ("тонкие лучи", "24 горы, знак (сторона)", FIELD["mountains"]),
        ("стрелки", "四神: 玄武 · 朱雀 · 青龍 · 白虎", FIELD["spirits"]),
        ("жёлтый сектор", "明堂 — зона перед фасадом", FIELD["mingtang"]),
        ("красная точка и луч", "穴 и ось фасада", FIELD["site"] + ", " + FIELD["facing"]),
        ("кольца", "0,5 / 2 / 8 / 25 км", FIELD["rings"]),
    ]
    if rows:
        add(f'<text x="{pad_side}" y="{ly-14}" font-size="18" font-weight="700" fill="#1d1a16">'
            f'Условные обозначения</text>')
    col_w = plot / 3.0
    for i, (how, what, field) in enumerate(rows):
        cx = pad_side + (i % 3) * col_w
        cy = ly + (i // 3) * 44
        add(f'<text x="{cx}" y="{cy}" font-size="14" fill="#8d7a5c">{_esc(field)}</text>')
        add(f'<text x="{cx}" y="{cy+11}" font-size="16.5" fill="#1d1a16">{_esc(what)} — {_esc(how)}</text>')

    add(f'<text x="{pad_side}" y="{h-14}" font-size="13.5" fill="#6b6154">'
        f'Источник: пакет vector-geo-site (DTM GEDTM30 30 м, вода OSM), '
        f'{pack.get("algo", {}).get("date") or "дата сборки пакета"}. '
        f'Внешних подложек нет. Схема построена из полей пакета: см. подписи у каждого элемента.</text>')
    add("</svg>")

    svg = "\n".join(parts)
    if out_svg:
        Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
        Path(out_svg).write_text(svg, encoding="utf-8")

    return {
        "mode": mode,
        "radius_km": radius_km,
        "water": water_drawn,
        "water_labelled": labelled,
        "vein_km": getattr(vein, "length_km", None),
        "paleo": paleo_drawn,
        "near": near_stats, 
        "fields": FIELD,
        "relief": relief_meta,
        "svg_bytes": len(svg.encode()),
        "out": str(out_svg) if out_svg else None,
    }


def _esc(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
