"""Карта основных элементов (R7): SVG из данных пакета, без внешних подложек.

Два режима:

* ``landscape`` — основной масштаб 8–10 км плюс врезка 25 км («где река и долина»):
  отмывка и горизонтали по DTM, вода по типу и размеру, дороги крупных классов,
  кольца, 24 горы, стражи, 明堂, жила, точка и ось фасада;
* ``near`` — ближнее окружение 0–500 м: только отмывка, без ступенчатых горизонталей;
  вода, постройки и дороги из OSM, ось фасада.

R7/R6.9: у каждого элемента легенды указано поле пакета, есть север, масштаб, источник
и дата; подписи разводятся (список занятых прямоугольников); различимость не только
цветом — штриховка 明堂, пунктир 暗水, толщина линии по типу воды.
"""

from __future__ import annotations

import base64
import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np

from . import dtm, geo, terrain

SIDE = {
    "子": "С", "癸": "С", "丑": "С", "艮": "СВ", "寅": "СВ", "甲": "СВ",
    "卯": "В", "乙": "В", "辰": "В", "巽": "ЮВ", "巳": "ЮВ", "丙": "ЮВ",
    "午": "Ю", "丁": "Ю", "未": "Ю", "坤": "ЮЗ", "申": "ЮЗ", "庚": "ЮЗ",
    "酉": "З", "辛": "З", "戌": "З", "乾": "СЗ", "亥": "СЗ", "壬": "СЗ",
}

# Транслитерация: name:ru и name:en в OSM есть не у всех арабских названий
TRANSLIT = {
    "نهر النيل": "Нил",
    "فرع رشيد": "Розеттское русло",
    "فرع دمياط": "Дамьеттское русло",
    "ترعة المنصورية": "Теръат-эль-Мансурия",
    "ترعة المريوطية": "Теръат-эль-Мариутия",
    "ترعة الماريوطية": "Теръат-эль-Мариутия",
    "ترعة الاسماعلية": "Теръат-эль-Исмаилия",
    "قناة الإسماعيلية": "Исмаилийский канал",
    "ترعة الشرقاوية": "Теръат-эш-Шаркавия",
    "ترعة بحر شبين": "Бахр-Шибин",
    "بحيرة الفسطاط": "Биркет-эль-Фустат",
    "سور مجرى العيون": "Магра-эль-Ойюн",
    "Bahr el Libeini": "Бахр-эль-Либини",
    "Tereet Al-Sharqaweya": "Теръат-эш-Шаркавия",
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
    "roads": "roads25.geojson / near.geojson",
    "flow": "порядок точек OSM (уверенность низкая)",
}

ROAD_WIDTH = {"motorway": 1.8, "trunk": 1.6, "primary": 1.3, "secondary": 1.0,
              "tertiary": 0.8, "residential": 0.7, "unclassified": 0.6,
              "service": 0.5, "pedestrian": 0.6, "footway": 0.4, "path": 0.4,
              "steps": 0.4, "corridor": 0.4, "construction": 0.6}


# ── вода: тип и размер дают толщину и оттенок ────────────────────────────────

def _name_of(props: dict) -> str | None:
    """Русское имя: сначала наш словарь, потом name:ru, потом name:en, потом как в OSM."""
    name = (props.get("name") or "").strip()
    if name in TRANSLIT:
        return TRANSLIT[name]
    for key in ("name_ru", "name_en"):
        value = props.get(key)
        if value:
            return value
    return name or None


def water_style(props: dict) -> dict:
    """Река — 3,4; крупный канал (по width или имени) — 2,1; канал — 1,3; ручей — 0,7."""
    kind = props.get("kind")
    hidden = float(props.get("hidden_share") or 0) > 0.5
    raw = props.get("width")
    try:
        width_m = float(str(raw).replace("m", "").strip()) if raw else None
    except ValueError:
        width_m = None
    if kind == "river":
        return {"stroke": "#17567f", "width": 3.4, "hidden": hidden}
    if kind == "canal":
        big = (width_m is not None and width_m >= 12) or (width_m is None and bool(_name_of(props)))
        return {"stroke": "#2c74a4" if big else "#4e8fb8", "width": 2.1 if big else 1.3, "hidden": hidden}
    if kind in ("lake", "pond", "sea"):
        return {"fill": "#9dc3dd", "stroke": "#2f6f9e", "width": 0.7, "area": True, "hidden": hidden}
    return {"stroke": "#7aa7c4", "width": 0.7, "hidden": hidden}


# ── кадр ─────────────────────────────────────────────────────────────────────

class Frame:
    def __init__(self, *, lat0: float, lon0: float, radius_m: float, x: float, y: float, side: float):
        self.lat0, self.lon0, self.R = lat0, lon0, radius_m
        self.x, self.y, self.side = x, y, side

    def xy(self, lat: float, lon: float) -> tuple[float, float]:
        k = 111_320.0
        mx = (lon - self.lon0) * k * math.cos(math.radians(self.lat0))
        my = (lat - self.lat0) * k
        return (self.x + (mx + self.R) / (2 * self.R) * self.side,
                self.y + (self.R - my) / (2 * self.R) * self.side)

    def path(self, coords: list, close: bool = False) -> str:
        pts = [f"{self.xy(c[1], c[0])[0]:.1f},{self.xy(c[1], c[0])[1]:.1f}" for c in coords]
        return "M" + " L".join(pts) + (" Z" if close else "")

    def scale(self) -> float:
        return self.side / (2 * self.R)


def _png_rgba(array: np.ndarray) -> bytes:
    h, w = array.shape[:2]
    raw = b"".join(b"\x00" + array[y].astype("uint8").tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    head = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def relief_uri(grid, *, contours: bool = True, step_m: float = 20.0,
               shade_alpha: float = 0.16, contour_alpha: float = 0.3) -> str:
    z = np.array(grid.data, dtype="float64")
    z = np.where(np.isnan(z), np.nanmin(z), z)
    dy, dx = np.gradient(z, grid.resolution_m)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az, alt = math.radians(315.0), math.radians(45.0)
    shade = np.clip((np.sin(alt) * np.cos(slope)
                     + np.cos(alt) * np.sin(slope) * np.cos(az - aspect) + 1) / 2, 0, 1)
    shade = 0.55 + (shade - 0.5) * 0.75
    alpha = (1 - shade) ** 2 * shade_alpha * 255.0
    if contours:
        band = np.floor(z / step_m)
        edge = np.zeros_like(z, dtype=bool)
        edge[1:, :] |= band[1:, :] != band[:-1, :]
        edge[:, 1:] |= band[:, 1:] != band[:, :-1]
        alpha = np.where(edge, np.maximum(alpha, contour_alpha * 255), alpha)
    rgba = np.zeros((*alpha.shape, 4), dtype="uint8")
    rgba[..., :3] = 40
    rgba[..., 3] = alpha.astype("uint8")
    return "data:image/png;base64," + base64.b64encode(_png_rgba(rgba)).decode()


# ── данные ───────────────────────────────────────────────────────────────────

def _features(pack_dir: Path, names: tuple[str, ...]) -> list[dict]:
    out = []
    for name in names:
        path = Path(pack_dir) / name
        if not path.exists():
            continue
        for f in json.loads(path.read_text(encoding="utf-8")).get("features") or []:
            out.append({"props": f.get("properties") or {}, "geom": f.get("geometry") or {}})
    return out


def _lines(geom: dict) -> list[list]:
    t = geom.get("type")
    c = geom.get("coordinates") or []
    if t == "LineString":
        return [c]
    if t == "MultiLineString":
        return list(c)
    if t == "Polygon":
        return c[:1]
    if t == "MultiPolygon":
        return [p[0] for p in c if p]
    return []


def _in_frame(line: list, frame: "Frame", margin: float = 1.02) -> bool:
    """Точка внутри кадра (с запасом): иначе в SVG попадает вода за 25 км."""
    if not line:
        return False
    k = 111_320.0
    lim = frame.R * margin
    coslat = math.cos(math.radians(frame.lat0))
    for c in line:
        mx = (c[0] - frame.lon0) * k * coslat
        my = (c[1] - frame.lat0) * k
        if abs(mx) <= lim and abs(my) <= lim:
            return True
    return False


def _closed(line: list) -> bool:
    return len(line) > 3 and line[0] == line[-1]


def _overlaps(box, placed, pad: float = 3.0) -> bool:
    return any(not (box[2] + pad < b[0] or box[0] - pad > b[2]
                    or box[3] + pad < b[1] or box[1] - pad > b[3]) for b in placed)


def _esc(text) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ── слои ─────────────────────────────────────────────────────────────────────

def _draw_water(frame: Frame, feats: list[dict], *, labels: bool, placed: list,
                font: float, max_labels: int = 8) -> tuple[list[str], dict]:
    svg: list[str] = []
    stats = {"river": 0, "canal": 0, "stream": 0, "hidden": 0, "areas": 0, "labelled": 0}
    for f in feats:
        props = f["props"]
        style = water_style(props)
        kind = props.get("kind") or "stream"
        for line in _lines(f["geom"]):
            if len(line) < 2 or not _in_frame(line, frame):
                continue
            dash = ' stroke-dasharray="4 2.6"' if style.get("hidden") else ""
            if style.get("area") and _closed(line):
                svg.append(f'<path d="{frame.path(line, close=True)}" fill="{style["fill"]}" '
                           f'fill-opacity="0.4" stroke="{style["stroke"]}" stroke-width="{style["width"]}"{dash}/>')
                stats["areas"] += 1
                continue
            svg.append(f'<path d="{frame.path(line)}" fill="none" stroke="{style["stroke"]}" '
                       f'stroke-width="{style["width"]:.2f}" stroke-linecap="round" '
                       f'stroke-opacity="{0.5 if style.get("hidden") else 0.95}"{dash}/>')
            key = kind if kind in ("river", "canal", "stream") else "stream"
            stats[key] += 1
            if style.get("hidden"):
                stats["hidden"] += 1
        if not labels or stats["labelled"] >= max_labels:
            continue
        name = _name_of(props)
        if not name or props.get("kind") in ("stream", "culvert", "dock"):
            continue
        lines = _lines(f["geom"])
        if not lines:
            continue
        mid = lines[0][len(lines[0]) // 2]
        x, y = frame.xy(mid[1], mid[0])
        if not (frame.x + 8 < x < frame.x + frame.side - 8 and frame.y + 8 < y < frame.y + frame.side - 8):
            continue
        box = (x - len(name) * font * 0.28, y - font, x + len(name) * font * 0.28, y + font * 0.35)
        if _overlaps(box, placed):
            continue
        placed.append(box)
        stats["labelled"] += 1
        svg.append(f'<text x="{x:.0f}" y="{y:.0f}" font-size="{font}" fill="#15496b" '
                   f'paint-order="stroke" stroke="#fffdf7" stroke-width="3.2">{_esc(name)}</text>')
    return svg, stats


def _draw_flow(frame: Frame, feats: list[dict], *, min_px: float = 14.0,
               cap: int = 40) -> tuple[list[str], int]:
    """Стрелки 來水/去水: направление — по порядку точек OSM; Нил — с юга на север.

    Одна стрелка на объект, только река и крупные каналы: иначе карта превращается
    в поле стрелок и перестаёт читаться (R6.9).
    """
    svg: list[str] = []
    count = 0
    for f in feats:
        props = f["props"]
        if props.get("kind") not in ("river", "canal"):
            continue
        if props.get("kind") == "canal" and water_style(props)["width"] < 2.0:
            continue
        if count >= cap:
            break
        name = _name_of(props) or ""
        for line in _lines(f["geom"]):
            if len(line) < 3 or not _in_frame(line, frame, 0.95):
                continue
            pts = [frame.xy(c[1], c[0]) for c in line]
            length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
            if length < min_px:
                continue
            i = int(len(pts) * 0.6)
            (x1, y1), (x2, y2) = pts[max(0, i - 1)], pts[min(len(pts) - 1, i + 1)]
            if name == "Нил" and y2 > y1:          # Нил течёт на север
                x1, y1, x2, y2 = x2, y2, x1, y1
            if math.hypot(x2 - x1, y2 - y1) < 1.5:
                continue
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
            px, py = pts[i]
            svg.append(f'<g transform="translate({px:.1f},{py:.1f}) rotate({ang:.1f})">'
                       f'<path d="M-8,-5 L5,0 L-8,5 Z" fill="#12527c"/></g>')
            count += 1
            break
    return svg, count


def _draw_mountains(frame: Frame, *, font: float, edge: bool = True) -> list[str]:
    svg: list[str] = []
    cx, cy = frame.xy(frame.lat0, frame.lon0)
    sc = frame.scale()
    for name in geo.MOUNTAINS:
        lo, hi = geo.mountain_bounds(name)
        a = math.radians(90 - (lo + hi) / 2)
        r0, r1 = frame.R * 0.16, frame.R * (0.46 if edge else 0.3)
        svg.append(f'<line x1="{cx + math.cos(a) * r0 * sc:.1f}" y1="{cy - math.sin(a) * r0 * sc:.1f}" '
                   f'x2="{cx + math.cos(a) * r1 * sc:.1f}" y2="{cy - math.sin(a) * r1 * sc:.1f}" '
                   f'stroke="#a99570" stroke-width="0.8"/>')
        lr = frame.R * (0.955 if geo.MOUNTAINS.index(name) % 2 == 0 else 0.885) if edge else r1 + frame.R * 0.05
        svg.append(f'<text x="{cx + math.cos(a) * lr * sc:.0f}" y="{cy - math.sin(a) * lr * sc:.0f}" '
                   f'font-size="{font}" text-anchor="middle" fill="#7a6a52">'
                   f'<tspan font-family="Noto Serif CJK SC, serif">{name}</tspan> ({SIDE[name]})</text>')
    return svg


def _draw_vein(frame: Frame, grid, x0: float, y0: float, z0: float) -> tuple[list[str], object]:
    try:
        vein = terrain.dragon_vein(grid, x0, y0, z0)
    except Exception:
        return [], None
    if len(vein.path) < 2:
        return [], vein
    cx, cy = frame.xy(frame.lat0, frame.lon0)
    sc = frame.scale()
    d = "".join(f"{'M' if i == 0 else ' L'}{cx + (x - x0) * sc:.1f},{cy - (y - y0) * sc:.1f}"
                for i, (x, y) in enumerate(vein.path))
    end = vein.path[-1]
    svg = [f'<path d="{d}" fill="none" stroke="#a8621b" stroke-width="2.4" stroke-opacity="0.85" '
           f'stroke-linejoin="round"/>',
           f'<text x="{cx + (end[0] - x0) * sc:.0f}" y="{cy - (end[1] - y0) * sc:.0f}" font-size="14" '
           f'fill="#a8621b" paint-order="stroke" stroke="#fffdf7" stroke-width="3">'
           f'龍 {vein.length_km:.0f} км</text>']
    return svg, vein


def _draw_spirits(frame: Frame, facing: float, spirits: dict, *, font: float, placed: list) -> list[str]:
    svg: list[str] = []
    cx, cy = frame.xy(frame.lat0, frame.lon0)
    sc = frame.scale()
    for key, bearing, label in (("back", facing + 180, "玄武"), ("front", facing, "朱雀"),
                                ("left", facing - 90, "青龍"), ("right", facing + 90, "白虎")):
        block = spirits.get(key)
        if not block:
            continue
        dist = float(block.get("dist_km") or 0) * 1000 * sc
        a = math.radians(90 - bearing)
        x, y = cx + math.cos(a) * dist, cy - math.sin(a) * dist
        value = float(block.get("rel_elev_m") or 0)
        colour = "#1f7a4d" if value > 0 else "#a3402c"
        svg.append(f'<line x1="{cx + math.cos(a) * dist * 0.55:.1f}" y1="{cy - math.sin(a) * dist * 0.55:.1f}" '
                   f'x2="{x:.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="2" '
                   f'marker-end="url(#arr{colour[1:]})"/>')
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{colour}"/>')
        text = f'{label} {value:+.0f} м · {block.get("dist_km")} км'
        ty = y - 10 if key != "back" else y + font + 4
        box = (x - len(text) * font * 0.28, ty - font, x + len(text) * font * 0.28, ty + 4)
        if _overlaps(box, placed):
            ty = ty + font * 1.5 if key != "back" else ty - font * 1.5
            box = (box[0], ty - font, box[2], ty + 4)
        placed.append(box)
        svg.append(f'<text x="{x:.0f}" y="{ty:.0f}" font-size="{font}" text-anchor="middle" fill="{colour}" '
                   f'paint-order="stroke" stroke="#fffdf7" stroke-width="3">{_esc(text)}</text>')
    return svg


def _draw_roads(frame: Frame, feats: list[dict], *, quiet: bool = True) -> tuple[list[str], int]:
    """Дороги: на ландшафте — тихий серый фон (0,55), иначе сетка спорит с темой."""
    svg: list[str] = []
    count = 0
    factor = 0.7 if quiet else 1.0
    colour = "#a09a8d" if quiet else "#7e7768"
    opacity = 0.55 if quiet else 0.9
    for f in feats:
        if f["props"].get("kind") not in (None, "road"):
            continue
        w = ROAD_WIDTH.get(f["props"].get("class") or "", 0.6) * factor
        dashed = ' stroke-dasharray="3 2"' if f["props"].get("class") in ("path", "footway", "steps") else ""
        for line in _lines(f["geom"]):
            if len(line) < 2 or not _in_frame(line, frame, 1.05):
                continue
            svg.append(f'<path d="{frame.path(line)}" fill="none" stroke="{colour}" stroke-width="{w:.2f}" '
                       f'stroke-opacity="{opacity}"{dashed}/>')
            count += 1
    return svg, count


def _draw_buildings(frame: Frame, feats: list[dict]) -> tuple[list[str], int]:
    svg: list[str] = []
    count = 0
    for f in feats:
        if f["props"].get("kind") != "building":
            continue
        for line in _lines(f["geom"]):
            if len(line) < 3 or not _in_frame(line, frame, 1.05):
                continue
            svg.append(f'<path d="{frame.path(line, close=True)}" fill="#e9e1cf" fill-opacity="0.85" '
                       f'stroke="#a99b80" stroke-width="0.7"/>')
            count += 1
    return svg, count


# ── сборка ───────────────────────────────────────────────────────────────────

def render(pack_dir: Path, *, mode: str = "landscape", radius_km: float | None = None,
           out_svg: Path | None = None, width: int = 1040, epoch: str = "now",
           legend: bool = True, inset_km: float = 25.0) -> dict:
    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    lat0, lon0 = pack["site"]["lat"], pack["site"]["lon"]
    facing = float((pack.get("orientation") or {}).get("facing_true_deg") or 0.0)
    crs = pack["site"]["utm_epsg"]

    from pyproj import Transformer
    x0, y0 = Transformer.from_crs("EPSG:4326", geo.crs_str(crs), always_xy=True).transform(lon0, lat0)

    radius_km = radius_km or (9.0 if mode == "landscape" else 0.5)
    cover_km = max(radius_km, inset_km) if mode == "landscape" else radius_km
    grid, info = dtm.grid(lat0, lon0, crs=crs, radius_km=cover_km, resolution_m=30.0)
    if grid is None:
        raise SystemExit(f"нет DTM для карты: {info.get('reason')}")
    grid_s = terrain.smooth(grid, 60.0 if mode == "landscape" else 20.0)

    pad_top, pad_side = 50, 50
    plot = width - 2 * pad_side
    pad_bottom = 350 if legend else 100
    height = pad_top + plot + pad_bottom
    frame = Frame(lat0=lat0, lon0=lon0, radius_m=radius_km * 1000, x=pad_side, y=pad_top, side=plot)
    placed: list[tuple[float, float, float, float]] = []

    water = _features(pack_dir, ("water.geojson", "water25.geojson"))
    roads = _features(pack_dir, ("roads25.geojson",)) if mode == "landscape" else _features(pack_dir, ("near.geojson",))

    parts: list[str] = []
    add = parts.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" font-family="DejaVu Sans, Arial, sans-serif">')
    add('<defs>'
        + "".join(f'<marker id="arr{c}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                  f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#{c}"/></marker>' for c in ("1f7a4d", "a3402c"))
        + '<pattern id="hatch" width="6" height="6" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">'
          '<line x1="0" y1="0" x2="0" y2="6" stroke="#a8841c" stroke-width="2.2" stroke-opacity="0.65"/></pattern>'
        + f'<clipPath id="plot"><rect x="{pad_side}" y="{pad_top}" width="{plot}" height="{plot}"/></clipPath>'
        + '</defs>')
    add(f'<rect width="{width}" height="{height}" fill="#fffdf7"/>')
    add(f'<rect x="{pad_side}" y="{pad_top}" width="{plot}" height="{plot}" fill="#fbf7ec"/>')
    add(f'<image x="{pad_side}" y="{pad_top}" width="{plot}" height="{plot}" clip-path="url(#plot)" '
        f'href="{relief_uri(grid_s, contours=(mode != "near"))}" preserveAspectRatio="none"/>')
    add(f'<rect x="{pad_side}" y="{pad_top}" width="{plot}" height="{plot}" fill="none" stroke="#c9bda8"/>')
    add('<g clip-path="url(#plot)">')

    road_svg, road_count = _draw_roads(frame, roads, quiet=(mode == "landscape"))
    if road_svg:
        add('<g id="layer-roads">')
        parts.extend(road_svg)
        add("</g>")
    buildings = 0
    if mode == "near":
        bsvg, buildings = _draw_buildings(frame, roads)
        add('<g id="layer-buildings">')
        parts.extend(bsvg)
        add("</g>")

    water_svg, water_stats = _draw_water(frame, water, labels=True, placed=placed,
                                         font=15 if mode == "landscape" else 11)
    add('<g id="layer-water">')
    parts.extend(water_svg)
    add("</g>")

    flow_svg, flow_count = _draw_flow(frame, water)
    add('<g id="layer-flow">')
    parts.extend(flow_svg)
    add("</g>")

    add('<g id="layer-rings">')
    for r_km, text in ((0.5, "0,5"), (2, "2"), (8, "8"), (radius_km, f"{radius_km:g}")):
        if r_km > radius_km * 1.001:
            continue
        rr = r_km * 1000 * plot / (2 * frame.R)
        dash = ' stroke-dasharray="6 4"' if r_km in (2, radius_km) else ' stroke-dasharray="2 3"'
        add(f'<circle cx="{pad_side + plot / 2:.1f}" cy="{pad_top + plot / 2:.1f}" r="{rr:.1f}" fill="none" '
            f'stroke="#6f5f47" stroke-width="1.1" stroke-opacity="0.85"{dash}/>')
        add(f'<text x="{pad_side + plot / 2 + rr * 0.707:.0f}" y="{pad_top + plot / 2 - rr * 0.707:.0f}" '
            f'font-size="14" fill="#6f5f47">{text} км</text>')
    add("</g>")

    add('<g id="layer-mountains">')
    parts.extend(_draw_mountains(frame, font=16 if mode == "landscape" else 10.5, edge=True))
    add("</g>")

    vein = None
    if mode == "landscape":
        cx, cy = pad_side + plot / 2, pad_top + plot / 2
        a0, a1 = math.radians(90 - (facing - 22.5)), math.radians(90 - (facing + 22.5))
        r = 2000 * plot / (2 * frame.R)
        d = (f"M{cx:.1f},{cy:.1f} L{cx + math.cos(a0) * r:.1f},{cy - math.sin(a0) * r:.1f} "
             f"A{r:.1f},{r:.1f} 0 0 0 {cx + math.cos(a1) * r:.1f},{cy - math.sin(a1) * r:.1f} Z")
        add('<g id="layer-mingtang">')
        add(f'<path d="{d}" fill="#c9a227" fill-opacity="0.26" stroke="#a8841c" stroke-width="1.4"/>')
        add(f'<path d="{d}" fill="url(#hatch)"/>')
        add(f'<text x="{cx + math.cos(math.radians(90 - facing)) * 1450 * plot / (2 * frame.R):.0f}" '
            f'y="{cy - math.sin(math.radians(90 - facing)) * 1450 * plot / (2 * frame.R):.0f}" font-size="16" '
            f'text-anchor="middle" fill="#7d6416" paint-order="stroke" stroke="#fffdf7" stroke-width="3">明堂</text>')
        add("</g>")
        vein_svg, vein = _draw_vein(frame, grid_s, x0, y0, float(grid_s.point_value(x0, y0)))
        add('<g id="layer-vein">')
        parts.extend(vein_svg)
        add("</g>")

    add('<g id="layer-spirits">')
    parts.extend(_draw_spirits(frame, facing, pack.get("four_spirits") or {},
                               font=15 if mode == "landscape" else 10, placed=placed))
    add("</g>")

    paleo_drawn = False
    if epoch == "then" and (pack_dir / "paleo.geojson").exists():
        add('<g id="layer-paleo">')
        for f in _features(pack_dir, ("paleo.geojson",)):
            for line in _lines(f["geom"]):
                add(f'<path d="{frame.path(line)}" fill="none" stroke="#1f6fb2" stroke-width="7" '
                    f'stroke-opacity="0.3" stroke-dasharray="10 6" stroke-linecap="round"/>')
                paleo_drawn = True
        add("</g>")

    cx, cy = pad_side + plot / 2, pad_top + plot / 2
    a = math.radians(90 - facing)
    add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="#b03a2e" stroke="#fffdf7" stroke-width="1.6"/>')
    add(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + math.cos(a) * 1600 * plot / (2 * frame.R):.1f}" '
        f'y2="{cy - math.sin(a) * 1600 * plot / (2 * frame.R):.1f}" stroke="#b03a2e" stroke-width="2.4"/>')
    add(f'<text x="{cx + 16:.0f}" y="{cy - 10:.0f}" font-size="18" fill="#b03a2e" paint-order="stroke" '
        f'stroke="#fffdf7" stroke-width="3">穴</text>')
    add(f'<text x="{cx + math.cos(a) * 1800 * plot / (2 * frame.R) + 6:.0f}" '
        f'y="{cy - math.sin(a) * 1800 * plot / (2 * frame.R):.0f}" font-size="16" fill="#b03a2e" '
        f'paint-order="stroke" stroke="#fffdf7" stroke-width="3">向 {facing:.0f}°</text>')
    add("</g>")

    # врезка 25 км
    if mode == "landscape":
        iw = plot * 0.33
        ix, iy = pad_side + plot - iw - 10, pad_top + 10
        iframe = Frame(lat0=lat0, lon0=lon0, radius_m=inset_km * 1000, x=ix, y=iy, side=iw)
        add('<g id="layer-inset">')
        add(f'<rect x="{ix:.0f}" y="{iy:.0f}" width="{iw:.0f}" height="{iw:.0f}" fill="#fdfaf1" '
            f'stroke="#8d7a5c" stroke-width="1.4"/>')
        add(f'<image x="{ix:.0f}" y="{iy:.0f}" width="{iw:.0f}" height="{iw:.0f}" '
            f'href="{relief_uri(grid_s, contours=False, shade_alpha=0.13)}" preserveAspectRatio="none"/>')
        add(f'<clipPath id="insetClip"><rect x="{ix:.0f}" y="{iy:.0f}" width="{iw:.0f}" height="{iw:.0f}"/></clipPath>')
        add('<g clip-path="url(#insetClip)">')
        big = [w for w in water if w["props"].get("kind") in ("river", "canal")]
        mini_svg, _ = _draw_water(iframe, big, labels=False, placed=[], font=10)
        parts.extend(mini_svg)
        for f in _features(pack_dir, ("paleo.geojson",)):
            for line in _lines(f["geom"]):
                add(f'<path d="{iframe.path(line)}" fill="none" stroke="#1f6fb2" stroke-width="3.4" '
                    f'stroke-opacity="0.6" stroke-dasharray="5 3"/>')
        mx, my = iframe.xy(lat0, lon0)
        rr = radius_km * 1000 * iframe.scale()
        add(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="{rr:.1f}" fill="none" stroke="#b03a2e" stroke-width="1.3" '
            f'stroke-dasharray="4 3"/>')
        add(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="3" fill="#b03a2e"/>')
        add("</g>")
        add(f'<rect x="{ix:.0f}" y="{iy + iw - 24:.0f}" width="{iw:.0f}" height="24" fill="#fdfaf1" fill-opacity="0.85"/>')
        add(f'<text x="{ix + 8:.0f}" y="{iy + iw - 7:.0f}" font-size="13" fill="#5b4c39">'
            f'врезка 25 км: Нил и долина</text>')
        add("</g>")

    # север и масштаб
    add(f'<g transform="translate({width - 84},{pad_top + 44})"><path d="M0,-26 L9,12 L0,5 L-9,12 Z" '
        f'fill="#1d1a16"/><text x="0" y="30" font-size="15" text-anchor="middle" fill="#1d1a16">С</text></g>')
    bar_m = 2000.0 if mode == "landscape" else 100.0
    bar_px = bar_m * plot / (2 * frame.R)
    by = pad_top + plot + 30
    add(f'<line x1="{pad_side}" y1="{by}" x2="{pad_side + bar_px:.1f}" y2="{by}" stroke="#1d1a16" stroke-width="2.5"/>')
    add(f'<line x1="{pad_side}" y1="{by - 6}" x2="{pad_side}" y2="{by + 6}" stroke="#1d1a16" stroke-width="2"/>')
    add(f'<line x1="{pad_side + bar_px:.1f}" y1="{by - 6}" x2="{pad_side + bar_px:.1f}" y2="{by + 6}" '
        f'stroke="#1d1a16" stroke-width="2"/>')
    bar_label = f"{bar_m / 1000:.0f} км" if mode == "landscape" else f"{bar_m:.0f} м"
    add(f'<text x="{pad_side}" y="{by + 20}" font-size="15" fill="#1d1a16">{bar_label}</text>')

    rows = [] if not legend else [
        ("отмывка + горизонтали 20 м", "рельеф", "DTM пакета"),
        ("3,4 / 2,1 / 1,3 / 0,7", "река · кр. канал · канал · ручей", FIELD["water"]),
        ("синий пунктир", "暗水 — скрытая вода", "water[].hidden_share"),
        ("стрелки по течению", "來水 / 去水, Нил: Ю → С", FIELD["flow"]),
        ("оранжевая линия", "жила 龍", FIELD["vein"]),
        ("лучи у края", "24 горы, знак (сторона)", FIELD["mountains"]),
        ("цветные стрелки", "四神: 玄武 · 朱雀 · 青龍 · 白虎", FIELD["spirits"]),
        ("жёлтый сектор в штрих", "明堂 — зона перед фасадом", FIELD["mingtang"]),
        ("красная точка и луч", "穴 и ось фасада", FIELD["site"] + ", " + FIELD["facing"]),
        ("серые линии", "дороги: motorway / trunk / primary", FIELD["roads"]),
    ]
    ly = pad_top + plot + 56
    if rows:
        add(f'<text x="{pad_side}" y="{ly - 16}" font-size="18" font-weight="700" fill="#1d1a16">'
            f'Условные обозначения</text>')
        col = plot / 2
        for i, (how, what, field) in enumerate(rows):
            cxr, cyr = pad_side + (i % 2) * col, ly + (i // 2) * 46
            add(f'<text x="{cxr}" y="{cyr}" font-size="14" fill="#8d7a5c">{_esc(field)}</text>')
            add(f'<text x="{cxr}" y="{cyr + 15}" font-size="16.5" fill="#1d1a16">'
                f'{_esc(what)} — {_esc(how)}</text>')

    add(f'<text x="{pad_side}" y="{height - 16}" font-size="13" fill="#6b6154">'
        f'Источник: пакет vector-geo-site (DTM GEDTM30 30 м, вода и дороги OSM), '
        f'{pack.get("algo", {}).get("date") or "дата сборки пакета"}. Подложек нет; каждый элемент '
        f'подписан полем пакета.</text>')
    add("</svg>")

    svg = "\n".join(parts)
    if out_svg:
        Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
        Path(out_svg).write_text(svg, encoding="utf-8")
    return {"mode": mode, "radius_km": radius_km, "water": water_stats, "flow_arrows": flow_count,
            "roads": road_count, "buildings": buildings, "vein_km": getattr(vein, "length_km", None),
            "paleo": paleo_drawn, "fields": FIELD, "svg_bytes": len(svg.encode()),
            "out": str(out_svg) if out_svg else None}
