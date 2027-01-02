"""Схемы пакета: роза 24 гор, профиль горизонта, отмывка рельефа.

Без внешних зависимостей: PNG пишется напрямую (zlib + struct), схемы — SVG.
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

import numpy as np

from . import geo


def _png_gray(path: Path, array: np.ndarray) -> None:
    """Записать 8-битный grayscale PNG без PIL."""
    h, w = array.shape
    raw = b"".join(b"\x00" + array[y].tobytes() for y in range(h))
    comp = zlib.compress(raw, 6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", comp) + chunk(b"IEND", b""))


def hillshade_png(grid, path: Path, *, azimuth: float = 315.0, altitude: float = 45.0,
                  site_px: tuple[int, int] | None = None) -> Path:
    """Отмывка рельефа: тени по уклону и экспозиции, точка участка — белым крестом."""
    z = np.array(grid.data, dtype="float64")
    z = np.where(np.isnan(z), np.nanmin(z), z)
    dy, dx = np.gradient(z, grid.resolution_m)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az = math.radians(360.0 - azimuth + 90.0)
    alt = math.radians(altitude)
    shade = (np.sin(alt) * np.cos(slope)
             + np.cos(alt) * np.sin(slope) * np.cos(az - aspect))
    shade = np.clip(shade, 0, 1)
    # нормализация контраста по процентилям
    lo, hi = np.percentile(shade, 2), np.percentile(shade, 98)
    shade = np.clip((shade - lo) / max(hi - lo, 1e-6), 0, 1)
    img = (shade * 255).astype("uint8")
    if site_px:
        cx, cy = site_px
        for d in range(-6, 7):
            for (yy, xx) in ((cy + d, cx), (cy, cx + d)):
                if 0 <= yy < img.shape[0] and 0 <= xx < img.shape[1]:
                    img[yy, xx] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    _png_gray(path, img)
    return path


def rose24_svg(sectors: list[dict], site: dict, path: Path, *, size: int = 640) -> Path:
    """Роза 24 гор: длина луча — максимум превышения в кольце 2–8 км, подпись — гора."""
    cx = cy = size / 2
    radius = size * 0.36
    max_elev = max([s["rings"][2]["max_rel_elev_m"] or 0.0 for s in sectors] + [1.0])
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">',
        f'<rect width="{size}" height="{size}" fill="#fbf7ec"/>',
        f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="#d8cdb8"/>',
        f'<circle cx="{cx}" cy="{cy}" r="{radius/2:.1f}" fill="none" stroke="#e0d5c0"/>',
        f'<text x="{cx}" y="20" fill="#5b5448" font-size="14" text-anchor="middle" font-family="sans-serif">'
        f'24 горы · {site.get("place", "")}</text>',
    ]
    for s in sectors:
        idx = geo.MOUNTAINS.index(s["mountain"])
        center = idx * 15.0
        ring = s["rings"][2]
        length = max(4.0, (ring["max_rel_elev_m"] or 0.0) / max_elev * radius)
        a = math.radians(90.0 - center)
        x1, y1 = cx + length * math.cos(a), cy - length * math.sin(a)
        color = "#2f6fb3" if (ring["max_rel_elev_m"] or 0.0) > 5 else "#b9ad98"
        if (ring["horizon_deg"] or 0.0) > 1.0:
            color = "#b07d12"
        parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{color}" stroke-width="6" stroke-linecap="round"/>')
        lx, ly = cx + (radius + 22) * math.cos(a), cy - (radius + 22) * math.sin(a)
        parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#3f3a32" font-size="13" text-anchor="middle" dominant-baseline="middle" font-family="sans-serif">{s["mountain"]}</text>')
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="4" fill="#2b2620"/>')
    facing = site.get("facing_true_deg")
    if facing is not None:
        a = math.radians(90.0 - facing)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{cx + radius * math.cos(a):.1f}" y2="{cy - radius * math.sin(a):.1f}" stroke="#b03a3a" stroke-width="2" stroke-dasharray="6 4"/>')
        parts.append(f'<text x="{cx}" y="{size - 12}" fill="#b03a3a" font-size="13" text-anchor="middle" font-family="sans-serif">фасад {facing:.0f}° · {geo.mountain_name(facing)}</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def horizon_svg(sectors: list[dict], path: Path, *, width: int = 900, height: int = 260) -> Path:
    """Профиль горизонта 360°: угол по кольцу 2–8 км."""
    pad = 40
    # E-029: пустое кольцо — `null`; профиль строится по измеренным, а пустые не рисуются
    max_h = max([s["rings"][2]["horizon_deg"] or 0.0 for s in sectors] + [0.5]) or 0.5
    scale = (height - 2 * pad) / max_h
    pts = []
    for s in sectors:
        idx = geo.MOUNTAINS.index(s["mountain"])
        x = pad + (idx + 0.5) * (width - 2 * pad) / 24
        horizon = s["rings"][2]["horizon_deg"]
        if horizon is None:            # не измерено — не рисуем: линия через ноль соврала бы
            continue
        y = height - pad - max(0.0, horizon) * scale
        pts.append(f"{x:.1f},{y:.1f}")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#fbf7ec"/>',
        f'<polyline points="{" ".join(pts)}" fill="none" stroke="#2f6fb3" stroke-width="2"/>',
        f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#d8cdb8"/>',
    ]
    for s in sectors:
        idx = geo.MOUNTAINS.index(s["mountain"])
        x = pad + (idx + 0.5) * (width - 2 * pad) / 24
        parts.append(f'<text x="{x:.1f}" y="{height - pad + 16}" fill="#7a7163" font-size="10" text-anchor="middle" font-family="sans-serif">{s["mountain"]}</text>')
    parts.append(f'<text x="{pad}" y="24" fill="#5b5448" font-size="13" font-family="sans-serif">Угол горизонта по 24 горам, кольцо 2–8 км (макс. {max_h:.1f}°)</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def _polar(cx: float, cy: float, r: float, az: float) -> tuple[float, float]:
    a = math.radians(az)
    return cx + r * math.sin(a), cy - r * math.cos(a)


def _ru(value: float, digits: int = 1) -> str:
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",").replace("-", "−")


def site_scheme_svg(pack: dict, path: Path, *, size: int = 640) -> Path:
    """Схема участка: кольца 0,5 / 2 / 8 км, 24 горы, стражи по azimuth_deg, ось фасада."""
    site = pack.get("site") or {}
    sectors = pack.get("sectors") or []
    spirits = pack.get("four_spirits") or {}
    orient = pack.get("orientation") or {}
    cx = cy = size / 2
    radius = size * 0.36
    rings = [(0.5, 0.26), (2.0, 0.55), (8.0, 1.0)]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}" font-family="sans-serif">',
        f'<rect width="{size}" height="{size}" fill="#fbf7ec"/>',
    ]
    for km, frac in rings:
        r = radius * frac
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r:.1f}" fill="none" stroke="#d8cdb8" stroke-width="1"/>')
        parts.append(f'<text x="{cx + 4}" y="{cy - r + 12:.1f}" fill="#7a7163" font-size="11">{_ru(km)} км</text>')
    for idx, s in enumerate(sectors):
        name = s.get("mountain")
        if not name:
            continue
        az = idx * 15.0
        x1, y1 = _polar(cx, cy, radius * 0.94, az)
        x2, y2 = _polar(cx, cy, radius, az)
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#cbbfa8" stroke-width="1"/>')
        lx, ly = _polar(cx, cy, radius + 20, az)
        parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#3f3a32" font-size="13" text-anchor="middle" dominant-baseline="middle">{name}</text>')
        # самые высокие секторы кольца 2–8 км — короткой чертой внутри
        try:
            rel = (s.get("rings") or [])[2].get("max_rel_elev_m") or 0.0
        except (IndexError, TypeError):
            rel = 0.0
        if rel > 5.0:
            mx1, my1 = _polar(cx, cy, radius * 0.56, az)
            mx2, my2 = _polar(cx, cy, radius * (0.56 + min(1.0, rel / 100.0) * 0.17), az)
            parts.append(f'<line x1="{mx1:.1f}" y1="{my1:.1f}" x2="{mx2:.1f}" y2="{my2:.1f}" stroke="#2f6fb3" stroke-width="4" stroke-linecap="round"/>')
    facing = orient.get("facing_true_deg")
    if facing is not None:
        x1, y1 = _polar(cx, cy, radius, float(facing))
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#b03a3a" stroke-width="2" stroke-dasharray="6 4"/>')
        parts.append(f'<text x="{cx}" y="{size - 14}" fill="#b03a3a" font-size="12" text-anchor="middle">фасад {_ru(float(facing), 0)}° · {geo.mountain_name(float(facing))}</text>')
    colors = {"back": "#6b5a9e", "front": "#c0562b", "left": "#2f6fb3", "right": "#b07d12"}
    for key, name in (("back", "玄武"), ("front", "朱雀"), ("left", "青龍"), ("right", "白虎")):
        it = spirits.get(key) or {}
        az = it.get("azimuth_deg")
        dist = it.get("dist_km")
        if az is None or dist is None:
            continue
        r = min(radius, radius * float(dist) / 8.0) if float(dist) <= 8.0 else radius
        gx, gy = _polar(cx, cy, r, float(az))
        parts.append(f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="5" fill="{colors[key]}"/>')
        parts.append(f'<text x="{gx + 8:.1f}" y="{gy - 6:.1f}" fill="{colors[key]}" font-size="12">{name}</text>')
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="4" fill="#2b2620"/>')
    parts.append(f'<text x="{cx + 10}" y="{cy + 16}" fill="#3f3a32" font-size="12">穴</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def guards_svg(pack: dict, path: Path, *, width: int = 720, height: int = 460) -> Path:
    """Стражи стрелками: направление — azimuth_deg, длина — расстояние, подпись — всё."""
    spirits = pack.get("four_spirits") or {}
    orient = pack.get("orientation") or {}
    facing = float(orient.get("facing_true_deg") or 0.0)
    cx, cy = width / 2, height / 2
    radius = min(width, height) * 0.34
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#fbf7ec"/>',
    ]
    for km in (2, 4, 6, 8):
        r = radius * km / 8.0
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r:.1f}" fill="none" stroke="#e0d5c0"/>')
        parts.append(f'<text x="{cx + 3}" y="{cy - r + 12:.1f}" fill="#7a7163" font-size="10">{km} км</text>')
    # ось сектора фасада (тонкая) — видно, насколько азимут стража от неё отходит
    for rel in (0.0, 180.0, -90.0, 90.0):
        az = (facing + rel) % 360.0
        x1, y1 = _polar(cx, cy, radius * 0.06, az)
        x2, y2 = _polar(cx, cy, radius, az)
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#cbbfa8" stroke-width="1" stroke-dasharray="3 5"/>')
    meta = (("back", "玄武", 180.0, "#6b5a9e"), ("front", "朱雀", 0.0, "#c0562b"),
            ("left", "青龍", -90.0, "#2f6fb3"), ("right", "白虎", 90.0, "#b07d12"))
    for key, name, rel, color in meta:
        it = spirits.get(key) or {}
        az = it.get("azimuth_deg")
        if az is None:
            az = (facing + rel) % 360.0
        az = float(az)
        dist = it.get("dist_km")
        elev = it.get("rel_elev_m")
        cont = it.get("continuity")
        if dist is None and elev is None:
            continue
        r = radius * min(1.0, float(dist or 0.0) / 8.0)
        tip_x, tip_y = _polar(cx, cy, r, az)
        # стрелка от участка к измеренной вершине
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{tip_x:.1f}" y2="{tip_y:.1f}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<circle cx="{tip_x:.1f}" cy="{tip_y:.1f}" r="5" fill="{color}"/>')
        center = (facing + rel) % 360.0
        diff = abs(((az - center + 180.0) % 360.0) - 180.0)
        edge = ", у края сектора" if diff >= 40.0 else ""
        line1 = f"{name} ({geo.side8(az)}, {_ru(az, 1)}°{edge})"
        line2 = f"{_ru(float(elev), 1) if elev is not None else '—'} м · {_ru(float(dist), 2) if dist is not None else '—'} км · непр. {_ru(float(cont), 2) if cont is not None else '—'}"
        tx, ty = _polar(cx, cy, radius + 26, az)
        anchor = "start" if math.sin(math.radians(az)) >= -0.1 else "end"
        parts.append(f'<text x="{tx:.1f}" y="{ty:.1f}" fill="{color}" font-size="13" text-anchor="{anchor}">{line1}</text>')
        parts.append(f'<text x="{tx:.1f}" y="{ty + 16:.1f}" fill="#3f3a32" font-size="12" text-anchor="{anchor}">{line2}</text>')
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="4" fill="#2b2620"/>')
    parts.append(f'<text x="{cx + 8}" y="{cy + 16}" fill="#3f3a32" font-size="12">穴</text>')
    parts.append(f'<text x="12" y="{height - 12}" fill="#7a7163" font-size="11">стрелка — к самой высокой точке сектора 90° (азимут из пакета); длина — расстояние</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def _declination(date_text: str) -> float:
    """Склонение солнца по дате (день года, Cooper): ±23,44° — для рисунка путей."""
    import datetime as dt

    d = dt.date.fromisoformat(date_text[:10])
    n = d.timetuple().tm_yday
    return 23.44 * math.sin(math.radians(360.0 * (284 + n) / 365.0))


def sun_svg(pack: dict, path: Path, *, width: int = 900, height: int = 300) -> Path:
    """Путь солнца над горизонтом по сезонам: дуги по датам из пакета (sun.noons)."""
    sun = pack.get("sun") or {}
    noons = sun.get("noons") or []
    lat = sun.get("latitude_abs")
    if lat is None:
        lat = abs(float((pack.get("site") or {}).get("lat") or 0.0))
    if not noons:
        raise ValueError("в пакете нет sun.noons — путь солнца не построен")
    pad_x, pad_y = 50.0, 40.0
    horizon = height - pad_y
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#fbf7ec"/>',
        f'<line x1="{pad_x - 10}" y1="{horizon}" x2="{width - pad_x + 10}" y2="{horizon}" stroke="#7a7163" stroke-width="1.5"/>',
    ]
    for az in range(0, 361, 45):
        x = pad_x + (width - 2 * pad_x) * az / 360.0
        parts.append(f'<line x1="{x:.1f}" y1="{horizon}" x2="{x:.1f}" y2="{horizon + 5}" stroke="#7a7163"/>')
        parts.append(f'<text x="{x:.1f}" y="{horizon + 19}" fill="#7a7163" font-size="10" text-anchor="middle">{geo.side8(az)}</text>')
    colors = {"june_solstice": "#b07d12", "equinox": "#3f7fbf", "december_solstice": "#c0562b"}
    for item in noons:
        event = str(item.get("event"))
        date_text = item.get("date") or "2026-03-20"
        dec = _declination(date_text)
        color = colors.get(event, "#3f7fbf")
        pts = []
        for hh in range(0, 145):
            hour_angle = -180.0 + hh * 2.5
            sin_alt = (math.sin(math.radians(lat)) * math.sin(math.radians(dec))
                       + math.cos(math.radians(lat)) * math.cos(math.radians(dec))
                       * math.cos(math.radians(hour_angle)))
            alt = math.degrees(math.asin(max(-1.0, min(1.0, sin_alt))))
            if alt < 0:
                continue
            az = math.degrees(math.atan2(
                math.sin(math.radians(hour_angle)),
                math.cos(math.radians(hour_angle)) * math.sin(math.radians(lat))
                - math.tan(math.radians(dec)) * math.cos(math.radians(lat)))) + 180.0
            az %= 360.0
            x = pad_x + (width - 2 * pad_x) * az / 360.0
            y = horizon - (height - pad_y - 28.0) * alt / 90.0
            pts.append(f"{x:.1f},{y:.1f}")
        if pts:
            parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        noon = item.get("altitude_deg")
        parts.append(f'<text x="{width - pad_x}" y="{24 + (0 if event == "june_solstice" else 16 if event == "equinox" else 32)}" '
                     f'fill="{color}" font-size="12" text-anchor="end">'
                     f'{EVENT_NAMES.get(event, event)}: полдень {_ru(float(noon), 1) if noon is not None else "—"}°</text>')
    parts.append(f'<text x="{pad_x}" y="18" fill="#5b5448" font-size="12">высота солнца над горизонтом, ° (широта {_ru(float(lat), 2)}°); по горизонтали — азимут от севера</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


EVENT_NAMES = {"june_solstice": "21 июня", "equinox": "равноденствие", "december_solstice": "21 декабря"}


def wind_svg(pack: dict, path: Path, *, size: int = 420) -> Path:
    """Роза ветров: год, зима, лето (откуда дует) и ось фасада пунктиром."""
    exp = pack.get("exposure") or {}
    orient = pack.get("orientation") or {}
    year = exp.get("wind_prevailing_deg")
    if year is None:
        raise ValueError("в пакете нет exposure.wind_prevailing_deg — роза ветров не построена")
    cx = cy = size / 2
    radius = size * 0.37
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}" font-family="sans-serif">',
        f'<rect width="{size}" height="{size}" fill="#fbf7ec"/>',
        f'<circle cx="{cx}" cy="{cy}" r="{radius:.1f}" fill="none" stroke="#d8cdb8"/>',
        f'<circle cx="{cx}" cy="{cy}" r="{radius / 2:.1f}" fill="none" stroke="#e0d5c0"/>',
    ]
    for az, name in ((0, "С"), (90, "В"), (180, "Ю"), (270, "З")):
        x, y = _polar(cx, cy, radius + 18, az)
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="#3f3a32" font-size="13" text-anchor="middle" dominant-baseline="middle">{name}</text>')
    for az in range(0, 360, 22):
        x1, y1 = _polar(cx, cy, radius * 0.92, az)
        x2, y2 = _polar(cx, cy, radius, az)
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#cbbfa8"/>')
    arrows = [
        ("год", float(year), exp.get("wind_speed_ms"), "#b07d12"),
    ]
    for season, name in (("winter", "зима"), ("summer", "лето")):
        it = (exp.get("wind_seasonal") or {}).get(season) or {}
        if it.get("prevailing_from_deg") is not None:
            arrows.append((name, float(it["prevailing_from_deg"]), it.get("mean_speed_ms"), "#3f7fbf" if season == "winter" else "#c0562b"))
    for i, (name, az, speed, color) in enumerate(arrows):
        # ветер «откуда дует»: стрелка идёт с края к центру
        x0, y0 = _polar(cx, cy, radius * (0.95 - i * 0.09), az)
        x1, y1 = _polar(cx, cy, radius * (0.35 - i * 0.05), az)
        parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<circle cx="{x0:.1f}" cy="{y0:.1f}" r="4" fill="{color}"/>')
        # подписи — столбиком в свободном верхнем левом углу: близкие румбы не налезают
        speed_text = f" ({_ru(float(speed), 2)} м/с)" if speed is not None else ""
        parts.append(f'<rect x="12" y="{12 + i * 17}" width="9" height="9" fill="{color}"/>')
        parts.append(f'<text x="26" y="{21 + i * 17}" fill="{color}" font-size="12">{name} {_ru(az, 0)}°{speed_text}</text>')
    facing = orient.get("facing_true_deg")
    if facing is not None:
        x1, y1 = _polar(cx, cy, radius, float(facing))
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#b03a3a" stroke-width="2" stroke-dasharray="6 4"/>')
        parts.append(f'<text x="{cx}" y="{size - 14}" fill="#b03a3a" font-size="12" text-anchor="middle">ось фасада {_ru(float(facing), 0)}° · {geo.mountain_name(float(facing))}</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
