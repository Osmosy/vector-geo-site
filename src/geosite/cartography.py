"""Карта основных элементов (R7): SVG из данных пакета, без внешних подложек.

Два режима:

* ``landscape`` — основной масштаб 8–10 км, врезка 25 км («где река и долина») **за рамкой**
  справа; отмывка и горизонтали по DTM, вода по типу и размеру, дороги крупных классов,
  кольца, 24 горы, стражи, 明堂, жила, точка и ось фасада;
* ``near`` — ближнее окружение 0–500 м: только отмывка, без ступенчатых горизонталей;
  вода, постройки и дороги из OSM, ось фасада.

R6.9: подписи разводятся движком ``Labeler`` — перебор смещений, запрет выхода за рамку,
выноска к якорю, когда подпись сдвинута; ``label_stats`` считает столкновения для
``scripts/check_report.py``. Различимость не только цветом: штриховка 明堂, пунктир 暗水,
толщина линии по типу воды.
"""

from __future__ import annotations

import base64
import json
import math
import re
import struct
import zlib
from pathlib import Path

import numpy as np

from . import dtm, geo, terrain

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
    "قنات": "Подземный канал",
    "بحيرة الفسطاط": "Биркет-эль-Фустат",
    "سور مجرى العيون": "Магра-эль-Ойюн",
    "Bahr el Libeini": "Бахр-эль-Либини",
    "Mariotya Canal": "канал Мариутия",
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

CJK = re.compile(r"[\u2e80-\u9fff\uff00-\uffef]")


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


# ── разводка подписей ───────────────────────────────────────────────────────

def text_width(text: str, size: float) -> float:
    """Оценка ширины без шрифтового движка: CJK — 1 em, латиница — 0.55 em."""
    cjk = len(CJK.findall(text))
    return (len(text) - cjk) * size * 0.55 + cjk * size


class Labeler:
    """Раскладка подписей: без наложений, внутри рамки, с выноской при сдвиге.

    Порядок важен: кто добавлен раньше, у того приоритет. Каждая подпись пробует
    смещения по возрастанию расстояния; если якорь нужен — рисуется тонкая выноска.
    """

    def __init__(self, bounds: tuple[float, float, float, float], *, pad: float = 3.0):
        self.x0, self.y0, self.x1, self.y1 = bounds
        self.pad = pad
        self.boxes: list[tuple[float, float, float, float]] = []
        self.items: list[str] = []
        self.moved = 0
        self.failed = 0
        self.placed = 0
        self.failed_texts: list[str] = []

    def _box(self, text: str, x: float, y: float, size: float, anchor: str):
        w = text_width(text, size)
        h = size * 1.15
        left = x - (0 if anchor == "start" else w / 2 if anchor == "middle" else w)
        return (left, y - h * 0.78, left + w, y + h * 0.22)

    def _free(self, box) -> bool:
        if box[0] < self.x0 or box[2] > self.x1 or box[1] < self.y0 or box[3] > self.y1:
            return False
        for b in self.boxes:
            if not (box[2] + self.pad < b[0] or box[0] - self.pad > b[2]
                    or box[3] + self.pad < b[1] or box[1] - self.pad > b[3]):
                return False
        return True

    def add(self, text: str, x: float, y: float, *, size: float = 15, colour: str = "#1d1a16",
            anchor: str = "middle", family: str | None = None, weight: str | None = None,
            halo: float = 3.0, leader: bool = True, cadence: float | None = None) -> None:
        step = cadence if cadence is not None else size * 1.25
        candidates: list[tuple[float, float]] = [(0.0, 0.0)]
        for ring in (1, 2, 3, 4, 5, 6, 7, 8):
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1),
                           (0, -2), (0, 2), (-2, 0), (2, 0)):
                candidates.append((dx * ring * step * 1.6, dy * ring * step))
        chosen = None
        for dx, dy in candidates:
            box = self._box(text, x + dx, y + dy, size, anchor)
            if self._free(box):
                chosen = (x + dx, y + dy, box, dx, dy)
                break
        if chosen is None:                       # совсем тесно: ставим у якоря, считаем провал
            box = self._box(text, x, y, size, anchor)
            chosen = (x, y, box, 0.0, 0.0)
            self.failed += 1
            self.failed_texts.append(text)
        tx, ty, box, dx, dy = chosen
        tx, ty, box = self._clamp(text, tx, ty, size, anchor, box)
        self.boxes.append(box)
        self.placed += 1
        if dx or dy:
            self.moved += 1
            if leader and math.hypot(dx, dy) > size * 1.2:
                lx, ly = min(max(x, box[0]), box[2]), ty - size * 0.35
                self.items.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{lx:.1f}" y2="{ly:.1f}" '
                                  f'stroke="{colour}" stroke-width="0.8" stroke-opacity="0.55"/>')
        attrs = [f'x="{tx:.0f}"', f'y="{ty:.0f}"', f'font-size="{size}"', f'fill="{colour}"',
                 f'text-anchor="{anchor}"']
        if family:
            attrs.append(f'font-family="{family}"')
        if weight:
            attrs.append(f'font-weight="{weight}"')
        if halo:
            attrs.append(f'paint-order="stroke" stroke="#fffdf7" stroke-width="{halo}"')
        self.items.append(f"<text {' '.join(attrs)}>{_esc(text)}</text>")

    def _clamp(self, text: str, x: float, y: float, size: float, anchor: str, box):
        """Прижать подпись внутрь рамки: за краем её не прочтут."""
        width = box[2] - box[0]
        nx = x
        if box[0] < self.x0:
            nx += self.x0 - box[0]
        elif box[2] > self.x1:
            nx -= box[2] - self.x1
        ny = y
        if box[1] < self.y0:
            ny += self.y0 - box[1]
        elif box[3] > self.y1:
            ny -= box[3] - self.y1
        return nx, ny, self._box(text, nx, ny, size, anchor)

    def _clamp_box(self, x: float, box):
        nx = x
        if box[0] < self.x0:
            nx += self.x0 - box[0]
        elif box[2] > self.x1:
            nx -= box[2] - self.x1
        return nx, (box[0] + (nx - x), box[1], box[2] + (nx - x), box[3])

    def add_block(self, lines: list[str], x: float, y: float, *, size: float = 15,
                  colour: str = "#1d1a16", halo: float = 3.0, leader: bool = True) -> None:
        """Подпись в две строки: уже по ширине, поэтому влезает у боковых стражей."""
        if not lines:
            return
        width = max(text_width(s, size) for s in lines)
        step = size * 1.15
        top_off = size * 0.78
        bottom_off = step * (len(lines) - 1) + size * 0.22
        candidates: list[tuple[float, float]] = [(0.0, 0.0)]
        for ring in (1, 2, 3, 4, 5, 6, 7, 8):
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1),
                           (0, -2), (0, 2), (-2, 0), (2, 0)):
                candidates.append((dx * ring * step * 1.6, dy * ring * step))
        chosen = None
        for dx, dy in candidates:
            box = (x + dx - width / 2, y + dy - top_off, x + dx + width / 2, y + dy + bottom_off)
            if self._free(box):
                chosen = (x + dx, y + dy, box)
                break
        if chosen is None:
            box = (x - width / 2, y - top_off, x + width / 2, y + bottom_off)
            chosen = (x, y, box)
            self.failed += 1
            self.failed_texts.append(" / ".join(lines))
        tx, ty, box = chosen
        tx, box = self._clamp_box(tx, box)
        self.boxes.append(box)
        self.placed += 1
        if (tx, ty) != (x, y):
            self.moved += 1
            if leader:
                self.items.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{tx:.1f}" y2="{ty - size:.1f}" '
                                  f'stroke="{colour}" stroke-width="0.8" stroke-opacity="0.5"/>')
        for i, line in enumerate(lines):
            self.items.append(f'<text x="{tx:.0f}" y="{ty + i * step:.0f}" font-size="{size}" '
                              f'fill="{colour}" text-anchor="middle" paint-order="stroke" '
                              f'stroke="#fffdf7" stroke-width="{halo}">{_esc(line)}</text>')

    def render(self) -> list[str]:
        return self.items

    def stats(self) -> dict:
        return {"placed": self.placed, "moved": self.moved, "failed": self.failed,
                "failed_texts": self.failed_texts}


def _esc(text) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ── растр ───────────────────────────────────────────────────────────────────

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


def _dedupe(feats: list[dict]) -> list[dict]:
    """Один объект OSM может прийти и из water.geojson, и из water25.geojson."""
    seen: set = set()
    out: list[dict] = []
    for f in feats:
        props = f["props"]
        key = props.get("id")
        if key is None:
            first = (f["geom"].get("coordinates") or [[None]])[0]
            key = (props.get("kind"), props.get("name"), str(first)[:40])
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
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


# ── слои ─────────────────────────────────────────────────────────────────────

def _draw_water(frame: Frame, feats: list[dict], *, labels: "Labeler | None",
                font: float, max_labels: int = 8) -> tuple[list[str], dict]:
    svg: list[str] = []
    stats = {"river": 0, "canal": 0, "stream": 0, "hidden": 0, "areas": 0, "labelled": 0}
    named: set[str] = set()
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
        if labels is None or stats["labelled"] >= max_labels:
            continue
        name = _name_of(props)
        if not name or name in named or props.get("kind") in ("stream", "culvert", "dock"):
            continue
        lines = _lines(f["geom"])
        if not lines:
            continue
        mid = lines[0][len(lines[0]) // 2]
        x, y = frame.xy(mid[1], mid[0])
        if not (frame.x + 8 < x < frame.x + frame.side - 8 and frame.y + 8 < y < frame.y + frame.side - 8):
            continue
        named.add(name)
        stats["labelled"] += 1
        labels.add(name, x, y, size=font, colour="#15496b", cadence=font * 1.1)
    return svg, stats


def _draw_flow(frame: Frame, feats: list[dict], *, uid: str = "", min_px: float = 14.0,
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


def _draw_mountains(frame: Frame, *, font: float, labels: Labeler) -> list[str]:
    svg: list[str] = []
    cx, cy = frame.xy(frame.lat0, frame.lon0)
    sc = frame.scale()
    for i, name in enumerate(geo.MOUNTAINS):
        # середина сектора через 0°: у 子 границы 352.5…7.5, наивное (lo+hi)/2 даёт юг
        bearing = geo.mountain_center(name)
        a = math.radians(90 - bearing)
        r0, r1 = frame.R * 0.16, frame.R * 0.46
        svg.append(f'<line x1="{cx + math.cos(a) * r0 * sc:.1f}" y1="{cy - math.sin(a) * r0 * sc:.1f}" '
                   f'x2="{cx + math.cos(a) * r1 * sc:.1f}" y2="{cy - math.sin(a) * r1 * sc:.1f}" '
                   f'stroke="#a99570" stroke-width="0.8"/>')
        # подпись ставится у самого края и прижимается внутрь рамки движком
        lr = frame.R * (0.975 if i % 2 == 0 else 0.93)
        x, y = cx + math.cos(a) * lr * sc, cy - math.sin(a) * lr * sc
        anchor = "end" if math.cos(a) < -0.45 else "start" if math.cos(a) > 0.45 else "middle"
        labels.add(f"{name} ({geo.side8(bearing)})", x, y, size=font, colour="#7a6a52", anchor=anchor,
                   cadence=font * 1.15)
    return svg


def _draw_vein(frame: Frame, grid, x0: float, y0: float, z0: float,
               labels: Labeler, *, label_km: float | None = None,
               path: list[list[float]] | None = None, uid: str = "",
               ) -> tuple[list[str], object]:
    """Линия жилы. Если в пакете есть `dragon_vein.path` — рисуем его, а не считаем заново:
    карта и пакет показывают один и тот же путь (рельеф карты сглажен иначе)."""
    vein = None
    if path and len(path) >= 2:
        pts = [frame.xy(lat, lon) for lon, lat in path]
    else:
        try:
            vein = terrain.dragon_vein(grid, x0, y0, z0)
        except Exception:
            return [], None
        if len(vein.path) < 2:
            return [], vein
        cx, cy = frame.xy(frame.lat0, frame.lon0)
        sc = frame.scale()
        pts = [(cx + (x - x0) * sc, cy - (y - y0) * sc) for x, y in vein.path]
    d = "".join(f"{'M' if i == 0 else ' L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
    # линия обрезается рамкой, подпись остаётся (её ставим по точке внутри рамки)
    svg = [f'<path d="{d}" fill="none" stroke="#a8621b" stroke-width="2.4" stroke-opacity="0.85" '
           f'stroke-linejoin="round" clip-path="url(#plot{uid})"/>']
    inside = [pt for pt in pts if frame.x <= pt[0] <= frame.x + frame.side
              and frame.y <= pt[1] <= frame.y + frame.side]
    mid = inside[len(inside) // 2] if inside else pts[len(pts) // 2]
    mx, my = (min(max(mid[0], frame.x + 8), frame.x + frame.side - 8),
              min(max(mid[1], frame.y + 8), frame.y + frame.side - 8))
    _km = vein.length_km if label_km is None else label_km
    labels.add(f"龍 {_km:.1f} км".replace(".", ","), mx, my, size=14, colour="#a8621b", cadence=14)
    return svg, vein


def _draw_spirits(frame: Frame, facing: float, spirits: dict, *, font: float,
                  labels: Labeler, uid: str = "") -> list[str]:
    svg: list[str] = []
    cx, cy = frame.xy(frame.lat0, frame.lon0)
    sc = frame.scale()
    for key, bearing, label in (("back", facing + 180, "玄武"), ("front", facing, "朱雀"),
                                ("left", facing - 90, "青龍"), ("right", facing + 90, "白虎")):
        block = spirits.get(key)
        if not block:
            continue
        # ревью #96: стрелка стража — по измеренному azimuth_deg, ось сектора только запасной
        if block.get("azimuth_deg") is not None:
            bearing = float(block["azimuth_deg"])
        dist = float(block.get("dist_km") or 0) * 1000 * sc
        a = math.radians(90 - bearing)
        x, y = cx + math.cos(a) * dist, cy - math.sin(a) * dist
        value = float(block.get("rel_elev_m") or 0)
        colour = "#1f7a4d" if value > 0 else "#a3402c"
        svg.append(f'<line x1="{cx + math.cos(a) * dist * 0.55:.1f}" y1="{cy - math.sin(a) * dist * 0.55:.1f}" '
                   f'x2="{x:.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="2" '
                   f'marker-end="url(#arr{colour[1:]}{uid})"/>')
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{colour}"/>')
        # две строки вместо одной и сдвиг вбок: у боковых стражей длинная строка шире
        # просвета до рамки, а по центру луча её перечёркивает собственная стрелка
        perp = a + math.pi / 2
        off = font * 1.9 * (1 if key in ("back", "right") else -1)
        lx = cx + math.cos(a) * dist * 0.84 + math.cos(perp) * off
        ly = cy - math.sin(a) * dist * 0.84 - math.sin(perp) * off - font * 0.5
        labels.add_block([f'{label} {value:+.0f} м', f'{block.get("dist_km")} км'],
                         lx, ly, size=font, colour=colour)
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



def _ink_cells(frame: "Frame", feats: list[dict], *, cell: float = 8.0) -> set[tuple[int, int]]:
    """Грубая карта занятости: в какие клетки попала геометрия (здания, дороги, вода)."""
    cells: set[tuple[int, int]] = set()
    for f in feats:
        for line in _lines(f["geom"]):
            pts = []
            for lon, lat in line:
                try:
                    pts.append(frame.xy(lat, lon))
                except Exception:
                    continue
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1] if len(pts) > 2 else pts):
                # рёбра
                steps = max(1, int(math.hypot(x1 - x0, y1 - y0) / 3.0))
                for i in range(steps + 1):
                    px = x0 + (x1 - x0) * i / steps
                    py = y0 + (y1 - y0) * i / steps
                    cells.add((int(px // cell), int(py // cell)))
            if len(pts) > 2:                        # заливка: подпись не должна лечь внутрь контура
                ys = [y for _, y in pts]
                for row in range(int(min(ys)), int(max(ys)) + 1, int(cell)):
                    xs = []
                    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                        if (y0 <= row < y1) or (y1 <= row < y0):
                            xs.append(x0 + (row - y0) * (x1 - x0) / (y1 - y0))
                    xs.sort()
                    for a, b in zip(xs[::2], xs[1::2]):
                        for cx in range(int(a // cell), int(b // cell) + 1):
                            cells.add((cx, row // int(cell)))
    return cells


def _ink_in(box, cells: set[tuple[int, int]], *, cell: float = 8.0) -> int:
    x0, y0, x1, y1 = box
    hit = 0
    for cx in range(int(x0 // cell), int(x1 // cell) + 1):
        for cy in range(int(y0 // cell), int(y1 // cell) + 1):
            if (cx, cy) in cells:
                hit += 1
    return hit

HEIGHT_FILLS = ((10.0, "#efe7d4"), (30.0, "#e3d2ae"), (60.0, "#d4b680"), (None, "#c19150"))


def _height_fill(height_m) -> str:
    if height_m is None:
        return "url(#hatch)"
    try:
        h = float(height_m)
    except (TypeError, ValueError):
        return "url(#hatch)"
    for limit, colour in HEIGHT_FILLS:
        if limit is None or h < limit:
            return colour
    return "#c19150"


def _draw_buildings(frame: Frame, feats: list[dict], *, uid: str = ""
                    ) -> tuple[list[str], int, list[tuple[float, str, float, float]]]:
    """Дома ближней карты: с высотой — заливка по высоте, без — штриховка."""
    svg: list[str] = []
    count = 0
    tops: list[tuple[float, str, float, float]] = []
    for f in feats:
        props = f["props"]
        if props.get("kind") != "building":
            continue
        height = props.get("height_m")          # только разобранная высота; сырой тег — нет
        fill = _height_fill(height).replace("#hatch", f"#hatch{uid}")
        for line in _lines(f["geom"]):
            if len(line) < 3 or not _in_frame(line, frame, 1.05):
                continue
            svg.append(f'<path d="{frame.path(line, close=True)}" fill="{fill}" fill-opacity="0.85" '
                       f'stroke="#a99b80" stroke-width="0.7"/>')
            count += 1
            name = props.get("name_ru") or props.get("name")
            if name and height is not None:
                try:
                    h = float(height)
                except (TypeError, ValueError):
                    continue
                mx = sum(pt[0] for pt in line) / len(line)
                my = sum(pt[1] for pt in line) / len(line)
                x, y = frame.xy(my, mx)
                tops.append((h, str(name), x, y))
    tops.sort(key=lambda t: -t[0])
    # одинаковые имена рядом не подписываем дважды
    seen: set[str] = set()
    unique = []
    for item in tops:
        if item[1] in seen:
            continue
        seen.add(item[1])
        unique.append(item)
    return svg, count, unique[:60]


# ── сборка ───────────────────────────────────────────────────────────────────

def _raster_rect(grid, frame: Frame, x0: float, y0: float) -> tuple[float, float, float, float]:
    """Куда класть растр в SVG: по его настоящему размеру, без сжатия в рамку.

    `dtm.grid` даёт запас 2 % (растр ±9,18 км на охват ±9 км) — если растянуть его в рамку
    9 км, холм в 5 км встанет на 4,90 км. Лишнее сверх рамки срежет clip-path.
    """
    tr = grid.transform
    cols, rows = grid.data.shape[1], grid.data.shape[0]
    left, right = tr.c, tr.c + cols * tr.a
    top, bottom = tr.f, tr.f + rows * tr.e
    s = frame.scale()
    ix = frame.x + (left - (x0 - frame.R)) * s
    iy = frame.y + ((y0 + frame.R) - top) * s
    return ix, iy, (right - left) * s, (top - bottom) * s


def _wrap_svg(text: str, size: float, max_w: float) -> list[str]:
    """Разбить строку по словам, чтобы влезла в max_w (без обрезки по краю листа)."""
    words = text.split()
    lines: list[str] = []
    cur = ""
    for word in words:
        cand = f"{cur} {word}".strip()
        if cur and text_width(cand, size) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _inset_caption(water: list[dict]) -> str:
    """Подпись врезки — из данных: река с наибольшей суммой длин по имени (главная, не рукав)."""
    def _km(geom: dict) -> float:
        total = 0.0
        for line in _lines(geom):
            for (x0, y0), (x1, y1) in zip(line[:-1], line[1:]):
                total += math.hypot((x1 - x0) * math.cos(math.radians(y0)), y1 - y0) * 111.32
        return total

    lengths: dict[str, float] = {}
    for w in water:
        name = w["props"].get("name")
        if w["props"].get("kind") == "river" and name:
            lengths[str(name)] = lengths.get(str(name), 0.0) + _km(w["geom"])
    if not lengths:
        return "окрестность"
    name = max(lengths, key=lengths.get)
    return TRANSLIT.get(name, name)


def render(pack_dir: Path, *, mode: str = "landscape", radius_km: float | None = None,
           out_svg: Path | None = None, width: int = 1040, epoch: str = "now",
           legend: bool = True, inset_km: float = 25.0) -> dict:
    """Карта основных элементов. Врезка 25 км стоит справа, за рамкой основной карты."""
    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    lat0, lon0 = pack["site"]["lat"], pack["site"]["lon"]
    facing = float((pack.get("orientation") or {}).get("facing_true_deg") or 0.0)
    # карта всегда в местной азимутальной сетке (aeqd): север растра = истинный север,
    # иначе в UTM рельеф Гизы повёрнут на сходимость 0,93°, Лондона — 2,27° (ревью #88).
    # Жила 龍 считается по тому же растру — значит, тоже в aeqd.
    from pyproj import Transformer

    crs = geo.AEQD.format(lat=lat0, lon=lon0)
    x0, y0 = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon0, lat0)

    radius_km = radius_km or (9.0 if mode == "landscape" else 0.5)
    # основная карта — ровно свой охват (±9 км), иначе растр 25 км сжимается в рамку 9 км
    grid, info = dtm.grid(lat0, lon0, crs=crs, radius_km=radius_km, resolution_m=30.0)
    if grid is None:
        raise SystemExit(f"нет DTM для карты: {info.get('reason')}")
    grid_s = terrain.smooth(grid, 60.0 if mode == "landscape" else 20.0)
    grid_inset = None
    if mode == "landscape":
        grid_inset, info_in = dtm.grid(lat0, lon0, crs=crs, radius_km=inset_km, resolution_m=30.0)
        if grid_inset is not None:
            grid_inset = terrain.smooth(grid_inset, 60.0)

    pad_top, pad_side, gap = 50, 50, 26
    has_inset = mode == "landscape"
    if has_inset:
        inner = width - 2 * pad_side - gap
        inset_side = inner * 0.30 / 1.30          # врезка ~30 % ширины карты, не больше
        plot = inner - inset_side
    else:
        inset_side = 0.0
        plot = width - 2 * pad_side
    pad_bottom = 400 if legend else 96
    height = pad_top + plot + pad_bottom
    # id внутри SVG: в одном HTML живут две карты, и повтор id="plot" обрезал
    # ближнюю карту рамкой ландшафтной — 672 вместо 900
    uid = "-land" if mode == "landscape" else f"-{mode}"
    frame = Frame(lat0=lat0, lon0=lon0, radius_m=radius_km * 1000, x=pad_side, y=pad_top, side=plot)
    labels = Labeler((pad_side + 2, pad_top + 2, pad_side + plot - 2, pad_top + plot - 2))

    water_raw = _features(pack_dir, ("water25.geojson", "water.geojson"))
    water = _dedupe(_features(pack_dir, ("water.geojson", "water25.geojson")))
    if mode == "landscape":
        roads = _features(pack_dir, ("roads25.geojson",))
    else:
        # ближняя карта: дома — из buildings.geojson (там высоты и досье), если он есть;
        # старый near.geojson (контуры без высот) остаётся только для дорог и как запасной
        near_all = _features(pack_dir, ("near.geojson",))
        # руины в buildings.geojson не входят (это не дома с высотой): рисуем их тонким контуром
        ruins = [f for f in near_all if f["props"].get("kind") == "building"
                 and f["props"].get("class") == "ruins"]
        if (Path(pack_dir) / "buildings.geojson").exists():
            roads = [f for f in near_all if f["props"].get("kind") != "building"]
            roads += _features(pack_dir, ("buildings.geojson",))
        else:
            roads = near_all

    # занятость геометрии нужна раньше колец: подписи колец ставятся на свободное место
    ink = _ink_cells(frame, roads + water, cell=8.0)

    parts: list[str] = []
    add = parts.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" font-family="DejaVu Sans, Arial, sans-serif">')
    add('<defs>'
        + "".join(f'<marker id="arr{c}{uid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                  f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#{c}"/></marker>' for c in ("1f7a4d", "a3402c"))
        + f'<pattern id="hatch{uid}" width="6" height="6" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">'
          '<line x1="0" y1="0" x2="0" y2="6" stroke="#a8841c" stroke-width="2.2" stroke-opacity="0.65"/></pattern>'
        + f'<clipPath id="plot{uid}"><rect x="{pad_side}" y="{pad_top}" width="{plot}" height="{plot}"/></clipPath>'
        + '</defs>')
    add(f'<rect width="{width}" height="{height}" fill="#fffdf7"/>')
    add(f'<rect x="{pad_side}" y="{pad_top}" width="{plot}" height="{plot}" fill="#fbf7ec"/>')
    r_x, r_y, r_w, r_h = _raster_rect(grid_s, frame, x0, y0)
    add(f'<image x="{r_x:.1f}" y="{r_y:.1f}" width="{r_w:.1f}" height="{r_h:.1f}" clip-path="url(#plot{uid})" '
        f'href="{relief_uri(grid_s, contours=(mode != "near"))}" preserveAspectRatio="none"/>')
    add(f'<rect x="{pad_side}" y="{pad_top}" width="{plot}" height="{plot}" fill="none" stroke="#c9bda8"/>')
    add(f'<g clip-path="url(#plot{uid})">')

    road_svg, road_count = _draw_roads(frame, roads, quiet=(mode == "landscape"))
    if road_svg:
        add('<g id="layer-roads">')
        parts.extend(road_svg)
        add("</g>")
    buildings = 0
    if mode == "near":
        if mode == "near" and ruins:
            ruin_svg = []
            for f in ruins:
                for line in _lines(f["geom"]):
                    if len(line) >= 3 and _in_frame(line, frame, 1.05):
                        ruin_svg.append(f'<path d="{frame.path(line, close=True)}" fill="none" '
                                        'stroke="#b6a894" stroke-width="0.6" stroke-dasharray="2 1.5"/>')
            add('<g id="layer-ruins">' + "".join(ruin_svg) + '</g>')
        bsvg, buildings, tops = _draw_buildings(frame, roads, uid=uid)
        add('<g id="layer-buildings">')
        parts.extend(bsvg)
        add("</g>")
        for h, name, x, y in tops[:3]:
            labels.add(name, x, y - 6, size=11, colour="#5b4c39", leader=True)

    water_svg, water_stats = _draw_water(frame, water, labels=labels,
                                         font=15 if mode == "landscape" else 11)
    add('<g id="layer-water">')
    parts.extend(water_svg)
    add("</g>")

    flow_svg, flow_count = _draw_flow(frame, water, uid=uid)
    add('<g id="layer-flow">')
    parts.extend(flow_svg)
    add("</g>")

    add('<g id="layer-rings">')
    rc = (pad_side + plot / 2, pad_top + plot / 2)
    ring_set = [(0.5, "0,5"), (2, "2"), (4, "4"), (8, "8")]
    if all(abs(r - radius_km) > 1e-9 for r, _ in ring_set):     # радиус рамки — своим кольцом
        ring_set.append((radius_km, f"{radius_km:g}".replace(".", ",")))
    for r_km, text in [(r, t) for r, t in ring_set if r <= radius_km * 1.001]:
        rr = r_km * 1000 * plot / (2 * frame.R)
        dash = ' stroke-dasharray="6 4"' if r_km in (2, radius_km) else ' stroke-dasharray="2 3"'
        add(f'<circle cx="{rc[0]:.1f}" cy="{rc[1]:.1f}" r="{rr:.1f}" fill="none" '
            f'stroke="#6f5f47" stroke-width="1.1" stroke-opacity="0.85"{dash}/>')
        # подпись кольца — на свободный участок: 135° по умолчанию, но если там
        # стоит контур постройки (пирамида Хефрена на ближней карте), берём другой угол
        best = None
        for ang in (135, 120, 150, 105, 165, 195, 90, 210, 75, 240, 60, 30):
            a = math.radians(ang)
            lx, ly = rc[0] + math.cos(a) * rr, rc[1] + math.sin(a) * rr
            box = labels._box(f"{text} км", lx, ly, 13, "middle")
            score = _ink_in(box, ink)
            if best is None or score < best[0]:
                best = (score, lx, ly)
            if score == 0:
                break
        labels.add(f"{text} км", best[1], best[2], size=13,
                   colour="#6f5f47", halo=2.5, cadence=13)
    add("</g>")

    add('<g id="layer-mountains">')
    if mode == "landscape":          # на 500 м лучи 24 гор meaningless: масштаб другой
        parts.extend(_draw_mountains(frame, font=15, labels=labels))
    add("</g>")

    vein = None
    if mode == "landscape":
        cx, cy = rc
        a0, a1 = math.radians(90 - (facing - 22.5)), math.radians(90 - (facing + 22.5))
        r = 2000 * plot / (2 * frame.R)
        d = (f"M{cx:.1f},{cy:.1f} L{cx + math.cos(a0) * r:.1f},{cy - math.sin(a0) * r:.1f} "
             f"A{r:.1f},{r:.1f} 0 0 0 {cx + math.cos(a1) * r:.1f},{cy - math.sin(a1) * r:.1f} Z")
        add('<g id="layer-mingtang">')
        add(f'<path d="{d}" fill="#c9a227" fill-opacity="0.26" stroke="#a8841c" stroke-width="1.4"/>')
        add(f'<path d="{d}" fill="url(#hatch{uid})"/>')
        add("</g>")
        labels.add("明堂", cx + math.cos(math.radians(90 - facing)) * 1450 * plot / (2 * frame.R),
                   cy - math.sin(math.radians(90 - facing)) * 1450 * plot / (2 * frame.R),
                   size=16, colour="#7d6416", family="Noto Serif CJK SC, serif", cadence=16)
        _vein_pack = pack.get("dragon_vein") or {}
        _vein_km = _vein_pack.get("length_km")
        vein_svg, vein = _draw_vein(frame, grid_s, x0, y0, float(grid_s.point_value(x0, y0)), labels,
                                    label_km=float(_vein_km) if _vein_km is not None else None,
                                    path=_vein_pack.get("path"), uid=uid)
        add('<g id="layer-vein">')
        parts.extend(vein_svg)
        add("</g>")

    add('<g id="layer-spirits">')
    if mode == "landscape":          # стражи стоят в 5–8 км: на ближней карте их нет
        parts.extend(_draw_spirits(frame, facing, pack.get("four_spirits") or {}, uid=uid,
                                   font=15, labels=labels))
    add("</g>")

    paleo_drawn = False
    if epoch == "then" and (pack_dir / "paleo.geojson").exists():
        add('<g id="layer-paleo">')
        for f in _features(pack_dir, ("paleo.geojson",)):
            for line in _lines(f["geom"]):
                add(f'<path d="{frame.path(line)}" fill="none" stroke="#1f6fb2" stroke-width="7" '
                    f'stroke-opacity="0.3" stroke-dasharray="10 6" stroke-linecap="round"/>')
                add(f'<path d="{frame.path(line)}" fill="none" stroke="#1f6fb2" stroke-width="1.6" '
                    f'stroke-opacity="0.8" stroke-dasharray="8 5"/>')
                paleo_drawn = True
        add("</g>")

    cx, cy = rc
    a = math.radians(90 - facing)
    add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="#b03a2e" stroke="#fffdf7" stroke-width="1.6"/>')
    add(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + math.cos(a) * 1600 * plot / (2 * frame.R):.1f}" '
        f'y2="{cy - math.sin(a) * 1600 * plot / (2 * frame.R):.1f}" stroke="#b03a2e" stroke-width="2.4"/>')
    labels.add("穴", cx + 13, cy - 8, size=18, colour="#b03a2e", anchor="start",
               family="Noto Serif CJK SC, serif", cadence=18)
    arrow_px = min(1800 * plot / (2 * frame.R), plot * 0.42)
    labels.add(f"向 {facing:.0f}°", cx + math.cos(a) * arrow_px, cy - math.sin(a) * arrow_px,
               size=15, colour="#b03a2e", cadence=15)

    parts.extend(labels.render())
    add("</g>")                                    # закрывается группа clip-path

    # врезка 25 км — справа, за рамкой основной карты
    if has_inset:
        iw = inset_side
        ix, iy = pad_side + plot + gap, pad_top + 6
        iframe = Frame(lat0=lat0, lon0=lon0, radius_m=inset_km * 1000, x=ix, y=iy, side=iw)
        add('<g id="layer-inset">')
        add(f'<rect x="{ix:.0f}" y="{iy:.0f}" width="{iw:.0f}" height="{iw:.0f}" fill="#fdfaf1" '
            f'stroke="#8d7a5c" stroke-width="1.4"/>')
        # растр врезки — по настоящему размеру (в нём те же 2 % запаса), обрезка clip-path
        rtr = (grid_inset or grid_s).transform
        icols, irows = (grid_inset or grid_s).data.shape[1], (grid_inset or grid_s).data.shape[0]
        ileft, iright = rtr.c, rtr.c + icols * rtr.a
        itop, ibottom = rtr.f, rtr.f + irows * rtr.e
        isc = iframe.scale()
        imx = iframe.x + (ileft - (x0 - iframe.R)) * isc
        imy = iframe.y + ((y0 + iframe.R) - itop) * isc
        add(f'<image x="{imx:.1f}" y="{imy:.1f}" width="{(iright - ileft) * isc:.1f}" '
            f'height="{(itop - ibottom) * isc:.1f}" clip-path="url(#insetClip{uid})" '
            f'href="{relief_uri(grid_inset or grid_s, contours=False, shade_alpha=0.13)}" preserveAspectRatio="none"/>')
        add(f'<clipPath id="insetClip{uid}"><rect x="{ix:.0f}" y="{iy:.0f}" width="{iw:.0f}" height="{iw:.0f}"/></clipPath>')
        add(f'<g clip-path="url(#insetClip{uid})">')
        big = [w for w in water if w["props"].get("kind") in ("river", "canal")]
        mini_svg, _ = _draw_water(iframe, big, labels=None, font=10)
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
        add(f'<text x="{ix:.0f}" y="{iy - 8:.0f}" font-size="14" fill="#5b4c39">Врезка 25 км</text>')
        cap_lines = _wrap_svg(f'{_inset_caption(water_raw)}; красный пунктир — охват основной карты '
                              f'({radius_km:g} км)', 12.5, width - ix - 8)
        for k, line in enumerate(cap_lines):
            add(f'<text x="{ix:.0f}" y="{iy + iw + 18 + 16 * k:.0f}" font-size="12.5" '
                f'fill="#6b6154">{_esc(line)}</text>')
        add("</g>")

    # север — в правом нижнем углу рамки, чтобы не спорить с врезкой
    nx, ny = pad_side + plot - 40, pad_top + plot - 46
    add(f'<g transform="translate({nx},{ny})"><path d="M0,-24 L8,11 L0,5 L-8,11 Z" fill="#1d1a16" '
        f'stroke="#fffdf7" stroke-width="0.8"/><text x="0" y="28" font-size="15" text-anchor="middle" '
        f'fill="#1d1a16" paint-order="stroke" stroke="#fffdf7" stroke-width="3">С</text></g>')

    # масштабная линейка: подпись над линией, чтобы её не срезало краем листа
    bar_m = 2000.0 if mode == "landscape" else 100.0
    bar_px = bar_m * plot / (2 * frame.R)
    by = pad_top + plot + 26
    add(f'<line x1="{pad_side}" y1="{by}" x2="{pad_side + bar_px:.1f}" y2="{by}" stroke="#1d1a16" stroke-width="2.5"/>')
    add(f'<line x1="{pad_side}" y1="{by - 6}" x2="{pad_side}" y2="{by + 6}" stroke="#1d1a16" stroke-width="2"/>')
    add(f'<line x1="{pad_side + bar_px:.1f}" y1="{by - 6}" x2="{pad_side + bar_px:.1f}" y2="{by + 6}" '
        f'stroke="#1d1a16" stroke-width="2"/>')
    bar_label = f"{bar_m / 1000:.0f} км" if mode == "landscape" else f"{bar_m:.0f} м"
    add(f'<text x="{pad_side}" y="{by - 10}" font-size="15" fill="#1d1a16">{bar_label}</text>')

    rows = [] if not legend else [
        # строки не длиннее половины карты (336 px при 1000): иначе колонки слипаются
        ("рельеф — отмывка, 20 м", "DTM, 30 м"),
        ("3,4 / 2,1 / 1,3 / 0,7 — вода по типу", "water.kind, width"),
        ("暗水 — скрытая вода, пунктир", "water.hidden_share"),
        ("來水 / 去水 — стрелки течения", "порядок точек OSM"),
        ("жила 龍 — оранжевая линия", "terrain.vein"),
        ("24 горы — лучи у края", "sectors[].from_deg"),
        ("四神 — стрелки от центра", "four_spirits.*"),
        ("明堂 — жёлтый сектор, штрих", "terrain + water"),
        ("穴 и ось фасада — точка и луч", "site.lat/lon, facing"),
        ("дороги: motorway/trunk/primary", "roads25.geojson"),
    ]
    ly = pad_top + plot + 96
    if rows:
        add(f'<text x="{pad_side}" y="{ly - 16}" font-size="18" font-weight="700" fill="#1d1a16">'
            f'Условные обозначения</text>')
        col = plot / 2
        for i, (text, field) in enumerate(rows):
            cxr, cyr = pad_side + (i % 2) * col, ly + (i // 2) * 52
            add(f'<text x="{cxr}" y="{cyr}" font-size="13" fill="#8d7a5c">{_esc(field)}</text>')
            add(f'<text x="{cxr}" y="{cyr + 18}" font-size="15.5" fill="#1d1a16">{_esc(text)}</text>')

    add(f'<text x="{pad_side}" y="{height - 32}" font-size="13" fill="#6b6154">'
        f'Источник: пакет vector-geo-site (DTM GEDTM30 30 м, вода и дороги OSM), '
        f'{_esc(pack.get("algo", {}).get("date") or "дата сборки пакета")}.</text>')
    add(f'<text x="{pad_side}" y="{height - 12}" font-size="13" fill="#6b6154">'
        f'Подложек нет; каждый элемент подписан полем пакета.</text>')
    add("</svg>")

    svg = "\n".join(parts)
    if out_svg:
        Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
        Path(out_svg).write_text(svg, encoding="utf-8")
    return {"mode": mode, "radius_km": radius_km, "water": water_stats, "flow_arrows": flow_count,
            "roads": road_count, "buildings": buildings,
            "vein_km": (pack.get("dragon_vein") or {}).get("length_km"),
            "paleo": paleo_drawn, "fields": FIELD, "svg_bytes": len(svg.encode()),
            "label_stats": labels.stats(), "out": str(out_svg) if out_svg else None}
