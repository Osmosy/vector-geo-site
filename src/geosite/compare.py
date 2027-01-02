"""Сравнение участков (блок Г): таблица различий и профили в одном масштабе.

Общего балла и мест «1–2–3» нет: весов, подтверждённых специалистом, не существует.
Лучший/худший по строке не выделяется, пока правило «лучше» не записано в
docs/calc/compare.md с источником. Разница меньше порога — «одинаково».
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

COMPARE_VERSION = "1.0.0"
SIDE8 = ["С", "СВ", "В", "ЮВ", "Ю", "ЮЗ", "З", "СЗ"]
KIND_RU = {
    "river": "река", "stream": "ручей", "canal": "канал", "lake": "озеро",
    "pond": "пруд", "reservoir": "водохранилище", "dock": "причал",
    "culvert": "водопропуск", "spring": "родник", "well": "колодец",
    "basin": "бассейн", "drain": "канава", "ditch": "канава",
}
WATER_RU = {"Пахра": "Пахра", "Десна": "Десна"}

# Пороги «одинаково» — те же, что в docs/calc/compare.md.
THRESHOLDS = {
    "height": 6.0,      # GEDTM30 p95; при застройке ≥30 % и лидар — из профиля пакета
    "dist_km": 0.5, "dist_m": 500.0, "cont": 0.25, "count": 0.5,
    "slope": 1.0, "sun_h": 100.0, "wind_deg": 22.5, "share": 0.05,
    "water_m": 50.0,
}


class CompareError(RuntimeError):
    """Сравнение невозможно: разные условия расчёта или не хватает данных."""


def _num(pack: dict, key: str) -> float | None:
    value = pack.get(key)
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _azimuth(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    y = math.sin(math.radians(lon2 - lon1)) * math.cos(math.radians(lat2))
    x = (math.cos(math.radians(lat1)) * math.sin(math.radians(lat2))
         - math.sin(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.cos(math.radians(lon2 - lon1)))
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _ang_diff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "нет данных"
    if isinstance(value, str):
        return value
    try:
        text = f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",").replace("-", "−")


def _load(pack_dir: Path) -> dict:
    pack_dir = Path(pack_dir)
    path = pack_dir / "site_pack.json"
    if not path.exists():
        raise CompareError(f"нет пакета: {path}")
    pack = json.loads(path.read_text(encoding="utf-8"))
    pack["_dir"] = str(pack_dir)
    prof_path = pack_dir / "profiles.json"
    pack["_profiles"] = json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.exists() else None
    return pack


def _label(pack: dict) -> str:
    site = pack.get("site") or {}
    query = pack.get("query") or {}
    return str(site.get("label") or query.get("place") or query.get("input")
               or f"{site.get('lat')}, {site.get('lon')}")


def _facade(pack: dict) -> tuple[float | None, str, str]:
    """Настоящий фасад, а не ориентация по модели.

    У пустого участка фасада нет: `geosite pack` без `--facing` пишет модель с
    уверенностью low. Такой фасад не считаем заданным — иначе строки «сзади / спереди /
    бока» выдали бы догадку за измерение.
    """
    orient = pack.get("orientation") or {}
    facing = orient.get("facing_true_deg")
    source = str(orient.get("source") or "none")
    conf = str(orient.get("confidence") or "none")
    if facing is not None and source == "model":
        return None, source, conf
    return (None if facing is None else float(facing)), source, conf


def _sector_values(pack: dict, az: float, ring: int) -> tuple[float | None, float | None]:
    """Максимальный подъём и непрерывность по секторам в 90° вокруг азимута."""
    sectors = pack.get("sectors") or []
    vals: list[float] = []
    horizons: list[float] = []
    for s in sectors:
        center = s.get("center_deg")
        if center is None:
            fr, to = float(s.get("from_deg") or 0.0), float(s.get("to_deg") or 0.0)
            center = (fr + ((to - fr) % 360.0) / 2.0) % 360.0
        if abs(_ang_diff(float(center), az)) > 45.0:
            continue
        rings = s.get("rings") or []
        if ring >= len(rings):
            continue
        value = rings[ring].get("max_rel_elev_m")
        if value is not None:
            vals.append(float(value))
        horizon = rings[-1].get("horizon_deg")
        if horizon is not None:
            horizons.append(float(horizon))
    elev = max(vals) if vals else None
    cont = None
    if vals:
        cont = round(sum(1 for v in vals if v > 0) / len(vals), 2)
    return elev, cont


def _spirits(pack: dict, facing: float | None, variant: bool) -> dict:
    if facing is None:
        return {}
    fs = pack.get("four_spirits") or {}
    base_facing, _, _ = _facade(pack)
    if fs and not variant and base_facing is not None and abs(_ang_diff(base_facing, facing)) < 0.05:
        return fs
    out: dict[str, dict] = {}
    for key, delta in (("back", 180.0), ("front", 0.0), ("left", -90.0), ("right", 90.0)):
        az = (facing + delta) % 360.0
        elev, cont = _sector_values(pack, az, 2)       # кольцо 2–8 км, как у стражей
        out[key] = {"rel_elev_m": elev, "dist_km": None, "continuity": cont,
                    "azimuth_deg": az}
    out["left_vs_right"] = ((out["left"]["rel_elev_m"] - out["right"]["rel_elev_m"])
                            if out["left"]["rel_elev_m"] is not None and out["right"]["rel_elev_m"] is not None
                            else None)
    return out


def _ring_max(pack: dict, facing: float | None, ring: int) -> float | None:
    if facing is None:
        return None
    elev, _ = _sector_values(pack, facing, ring)
    return elev


def _sky_share(pack: dict) -> float | None:
    """Доля неба по горизонту 24 секторов: 1 − среднее sin²(h)."""
    sectors = pack.get("sectors") or []
    if not sectors:
        return None
    hs: list[float] = []
    for s in sectors:
        rings = s.get("rings") or []
        if not rings:
            continue
        h = rings[-1].get("horizon_deg")
        if h is not None and float(h) > 0:
            hs.append(float(h))
        else:
            hs.append(0.0)
    if not hs:
        return None
    return round(1.0 - sum(math.sin(math.radians(h)) ** 2 for h in hs) / len(hs), 3)


def _water(pack: dict) -> dict | None:
    items = [w for w in pack.get("water") or [] if w.get("nearest_m") is not None]
    if not items:
        return None
    return min(items, key=lambda w: float(w["nearest_m"]))


def _built(pack: dict, side: str) -> tuple[int | None, float | None]:
    if not pack.get("built_forms"):
        return None, None
    rows = ((pack.get("built_forms") or {}).get("by_side") or {}).get(side) or []
    heights = [float(r["height_m"]) for r in rows if r.get("height_m") is not None]
    return len(rows), (max(heights) if heights else None)


def _dem_label(pack: dict) -> str:
    q = pack.get("quality") or {}
    return f"{q.get('dem') or '—'} ({q.get('dem_kind') or '—'})"


def _wind_relative(pack: dict, facing: float | None) -> tuple[str, float | None]:
    wind = (pack.get("exposure") or {}).get("wind_prevailing_deg")
    if wind is None:
        return "нет данных", None
    wind = float(wind)
    if facing is None:
        return f"{_fmt(wind, 0)}° (фасад не задан)", None
    delta = _ang_diff(wind, facing)
    side = ("спереди" if abs(delta) <= 45 else "справа" if 45 < delta <= 135
            else "сзади" if abs(delta) > 135 else "слева")
    return f"{_fmt(wind, 0)}° от фасада {_fmt(delta, 0)}° ({side})", delta


def _columns(pack: dict, name: str, facings: list[float] | None) -> list[dict]:
    base, source, conf = _facade(pack)
    if base is None:
        variants = facings or [None]
    else:
        variants = [base]
    cols: list[dict] = []
    for facing in variants:
        # при нескольких вариантах фасада профиль пакета остаётся своим (по модели),
        # таблица — по секторам вокруг заданного азимута
        variant = bool(base is None and facing is not None)
        title = name
        if facing is not None:
            title += f" · фасад {_fmt(facing, 0)}°"
        else:
            title += " · фасад не задан"
        spirits = _spirits(pack, facing, variant)
        back = spirits.get("back") or {}
        front = spirits.get("front") or {}
        left = spirits.get("left") or {}
        right = spirits.get("right") or {}
        w = _water(pack)
        wind_txt, wind_rel = _wind_relative(pack, facing)
        sun = ((pack.get("sun") or {}).get("illumination") or {})
        sun_hours = sum(float(v) for v in (sun.get("hours_by_side") or {}).values())
        back_houses, back_h = _built(pack, "back")
        front_houses, _front_h = _built(pack, "front")
        # дома спереди «выше 5°» — по списку built_forms (там порог 5° уже применён)
        point = pack.get("point") or {}
        w_info = "нет данных"
        w_dist = w_bend = w_flow = None
        if w:
            az = w.get("nearest_azimuth_deg")
            side = f"{w.get('nearest_mountain') or '—'} ({SIDE8[int(((float(az or 0) + 22.5) % 360.0) // 45.0)]})"
            w_info = f"{KIND_RU.get(str(w.get('kind')), w.get('kind') or 'вода')} «{w.get('name') or 'без названия'}», {_fmt(w.get('nearest_m'), 0)} м, {side}"
            w_dist = float(w["nearest_m"]) if w.get("nearest_m") is not None else None
            w_bend = str(w.get("bend") or "нет данных")
            if w.get("in_mountain") and w.get("out_mountain"):
                w_flow = f"{w['in_mountain']} → {w['out_mountain']}"
            else:
                w_flow = "не определено"
        cols.append({
            "title": title, "pack": pack["_dir"], "facing": facing, "variant": variant,
            "facade_source": source, "facade_conf": conf,
            "back_houses": back_houses, "back_h": back_h,
            "front_houses": front_houses,
            "point": point, "w_info": w_info, "w_dist": w_dist, "w_bend": w_bend,
            "w_flow": w_flow, "wind_txt": wind_txt, "wind_rel": wind_rel,
            "sun_hours": round(sun_hours, 1),
            "spirits": spirits,
            "back_elev": back.get("rel_elev_m"), "back_dist": back.get("dist_km"),
            "back_cont": back.get("continuity"),
            "left_elev": left.get("rel_elev_m"), "right_elev": right.get("rel_elev_m"),
            "front_500": _ring_max(pack, facing, 0), "front_2k": _ring_max(pack, facing, 1),
            "sky": _sky_share(pack), "diff": spirits.get("left_vs_right"),
            "dem": _dem_label(pack), "warnings": len((pack.get("quality") or {}).get("warnings") or []),
            "facing_set_txt": ("не задан" if facing is None else
                               (f"{_fmt(facing, 0)}° (задан вариантом; в пакете {source}, {conf})"
                                if variant else f"{_fmt(facing, 0)}° ({source}, {conf})")),
        })
    return cols


def _rows(cols: list[dict]) -> list[dict]:
    def numeric(label: str, key: str, thr: str | float, digits: int = 1, unit: str = "") -> dict:
        return {"label": label, "group": None, "values": [c.get(key) for c in cols],
                "text": [(_fmt(c.get(key), digits) + (f" {unit}" if unit and c.get(key) is not None else ""))
                         for c in cols],
                "thr": THRESHOLDS[thr] if isinstance(thr, str) else float(thr)}
    def text(label: str, getter) -> dict:
        vals = [getter(c) for c in cols]
        return {"label": label, "group": None, "values": [None] * len(vals),
                "text": [v if v not in (None, "") else "нет данных" for v in vals], "thr": 0.0,
                "same_text": [str(v) for v in vals]}
    rows: list[dict] = []
    rows.append(numeric("Опора сзади: подъём, м", "back_elev", "height"))
    rows.append(numeric("Опора сзади: расстояние, км", "back_dist", "dist_km", 2))
    rows.append(numeric("Опора сзади: непрерывность", "back_cont", "cont", 2))
    rows.append(text("Опора сзади: высокие дома", lambda c: (
        "нет данных" if c["back_houses"] is None
        else f"{c['back_houses']} (высший {_fmt(c['back_h']) if c['back_h'] is not None else '—'} м)")))
    rows.append(numeric("Открытость спереди: перепад на 500 м, м", "front_500", "height"))
    rows.append(numeric("Открытость спереди: перепад на 2 км, м", "front_2k", "height"))
    rows.append(numeric("Открытость спереди: доля неба", "sky", "share", 3))
    rows.append(numeric("Открытость спереди: дома выше 5°", "front_houses", "count", 0))
    rows.append(numeric("Дракон (слева), м", "left_elev", "height"))
    rows.append(numeric("Тигр (справа), м", "right_elev", "height"))
    rows.append(numeric("Бока: разница Дракон − Тигр, м", "diff", "height"))
    rows.append(text("Вода: ближайшая", lambda c: c["w_info"]))
    rows.append(numeric("Вода: расстояние, м", "w_dist", "water_m", 0))
    rows.append(text("Вода: изгиб (bend)", lambda c: c["w_bend"]))
    rows.append(text("Вода: приход → уход", lambda c: c["w_flow"]))
    rows.append(numeric("Точка: уклон, °", "slope", "slope"))
    rows.append(text("Точка: форма", lambda c: str((c.get("point") or {}).get("shape") or "нет данных")))
    rows.append(numeric("Точка: высота над окружением, м", "lift", "height"))
    rows.append(text("Ветер: господствующий", lambda c: c["wind_txt"]))
    rows.append(numeric("Ветер: угол от фасада, °", "wind_rel", "wind_deg", 0))
    rows.append(numeric("Солнце: часы (направление на солнце), ч/год", "sun_hours", "sun_h", 0))
    rows.append(text("Данные: рельеф", lambda c: c["dem"]))
    rows.append(text("Данные: фасад", lambda c: c["facing_set_txt"]))
    rows.append(numeric("Данные: предупреждения, шт.", "warnings", "count", 0))
    # значения point вынесены в отдельные ключи для numeric()
    for c in cols:
        c["slope"] = (c.get("point") or {}).get("slope_deg")
        c["lift"] = (c.get("point") or {}).get("lift_over_200m_m")
    # пересобрать числовые строки точки после заполнения ключей
    rows = [r for r in rows if not r["label"].startswith(("Точка: уклон", "Точка: высота над"))]
    idx = next(i for i, r in enumerate(rows) if r["label"] == "Точка: форма")
    rows.insert(idx, numeric("Точка: уклон, °", "slope", "slope"))
    rows.insert(idx + 2, numeric("Точка: высота над окружением, м", "lift", "height"))
    return rows


def _equal(row: dict) -> bool:
    """Все значения в пределах порога — «одинаково»."""
    vals = [v for v in row.get("values") or [] if v is not None]
    if row.get("same_text") is not None:
        texts = [v for v in row["same_text"] if v]
        if not texts:
            return False
        return len(set(texts)) == 1
    if len(vals) < 2:
        return False
    if max(vals) - min(vals) < float(row.get("thr") or 0.0):
        return True
    return max(vals) == min(vals)


def _guard(packs: list[dict]) -> None:
    """Одинаковые условия: те же версии алгоритмов и слой рельефа."""
    problems: list[str] = []
    layers = {(p.get("profiles") or {}).get("dem_layer") or (p.get("point") or {}).get("dem_layer")
              or (p.get("quality") or {}).get("dem_kind") for p in packs}
    if len(layers) > 1:
        problems.append("слой рельефа: " + ", ".join(str(x) for x in sorted(layers, key=str)))
    algo_keys = sorted({k for p in packs for k in (p.get("algo") or {})})
    for key in algo_keys:
        vals = {str((p.get("algo") or {}).get(key)) for p in packs}
        if len(vals) > 1:
            problems.append(f"алгоритм {key}: " + ", ".join(sorted(vals)))
    if problems:
        raise CompareError(
            "участки посчитаны в разных условиях — сравнение остановлено:\n  "
            + "\n  ".join(problems)
            + "\nПересчитайте пакеты одной версией geosite (pack, profile, buildings) "
              "и тем же слоем рельефа, затем повторите compare.")


def _map_svg(cols: list[dict]) -> str:
    pts = []
    for c in cols:
        p = json.loads(Path(c["pack"], "site_pack.json").read_text(encoding="utf-8"))
        site = p.get("site") or {}
        if site.get("lat") is None:
            continue
        pts.append((c, float(site["lat"]), float(site["lon"])))
    # один пакет с несколькими фасадами — одна точка на карте
    seen: dict[str, tuple] = {}
    for c, lat, lon in pts:
        seen.setdefault(c["pack"], (c, lat, lon))
    uniq = list(seen.values())
    if not uniq:
        return ""
    lat0 = sum(x[1] for x in uniq) / len(uniq)
    lon0 = sum(x[2] for x in uniq) / len(uniq)
    kx = math.cos(math.radians(lat0)) * 111.32
    ky = 110.57
    xy = [(c, (lon - lon0) * kx, (lat - lat0) * ky) for c, lat, lon in uniq]
    span = max(1.0, max(max(abs(x), abs(y)) for _, x, y in xy) * 2.4)
    w, h = 620, 360
    cx, cy = w / 2, h / 2
    scale = min(w, h) / (span * 1.15)
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Общая карта точек">',
             f'<rect width="{w}" height="{h}" fill="#fbf7ec" stroke="#d8cdb8" rx="6"/>']
    # сетка 1 км
    for i in range(int(span) + 1):
        for sign in (-1, 1):
            v = sign * i
            parts.append(f'<line x1="{cx + v * scale}" y1="0" x2="{cx + v * scale}" y2="{h}" stroke="#e4d9c4"/>')
            parts.append(f'<line x1="0" y1="{cy + v * scale}" x2="{w}" y2="{cy + v * scale}" stroke="#e4d9c4"/>')
    colours = ["#b03a3a", "#2f6fb3", "#2f7d4f", "#b07d12", "#6b5a9e", "#c0562b"]
    for i, (c, x, y) in enumerate(xy):
        px, py = cx + x * scale, cy - y * scale
        col = colours[i % len(colours)]
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{col}"/>')
        label = html.escape(c["title"].split(" · фасад")[0])
        parts.append(f'<text x="{px + 9:.1f}" y="{py - 7:.1f}" font-size="13" fill="#3f3a32">{label}</text>')
    # масштабная линейка 1 км
    bar = max(20.0, scale)
    parts.append(f'<line x1="18" y1="{h - 20}" x2="{18 + bar:.1f}" y2="{h - 20}" stroke="#3f3a32" stroke-width="3"/>')
    parts.append(f'<text x="18" y="{h - 7}" font-size="12" fill="#3f3a32">1 км</text>')
    parts.append(f'<text x="{w - 18}" y="22" font-size="12" fill="#3f3a32" text-anchor="end">север вверх</text>')
    parts.append("</svg>")
    return "".join(parts)


def _profiles(cols: list[dict]) -> str:
    """Профили «тыл — фасад» (±2 км) в одном вертикальном масштабе."""
    blocks: list[tuple[dict, list[tuple[float, float]]]] = []
    seen: set[str] = set()
    for c in cols:
        if c["pack"] in seen:
            continue
        seen.add(c["pack"])
        pack = json.loads(Path(c["pack"], "site_pack.json").read_text(encoding="utf-8"))
        prof = pack.get("_profiles")
        if prof is None:
            p = Path(c["pack"], "profiles.json")
            prof = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        if not prof:
            continue
        axes = [a for a in prof.get("axes") or [] if float(a.get("half_km") or 0) == 2.0]
        axis = next((a for a in axes if a.get("id") == "back_front"), axes[0] if axes else None)
        line = [(float(s), float(r)) for s, r in (axis or {}).get("_profile") or []]
        if line:
            blocks.append((c, line))
    if not blocks:
        return '<p class="meta">Профили не посчитаны: в пакетах нет profiles.json.</p>'
    ymin = min(r for _, line in blocks for _, r in line)
    ymax = max(r for _, line in blocks for _, r in line)
    if ymax - ymin < 1e-6:
        ymax = ymin + 1
    w, h, pad = 700, 150, 18
    out = [f'<p class="meta">Профиль «тыл — фасад» ±2 км по осям пакета; вертикальная шкала у всех '
           f'одна: от {_fmt(ymin)} до {_fmt(ymax)} м относительно точки.</p>']
    for c, line in blocks:
        sx = lambda s: pad + (s + 2000.0) / 4000.0 * (w - 2 * pad)
        sy = lambda r: pad + (ymax - r) / (ymax - ymin) * (h - 2 * pad)
        pts = " ".join(f"{sx(s):.1f},{sy(r):.1f}" for s, r in line)
        title = html.escape(c["title"].split(" · фасад")[0])
        out.append(f'<div class="prof"><div class="prof-title">{title}</div>'
                   f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Профиль {title}">'
                   f'<rect width="{w}" height="{h}" fill="#fbf7ec" stroke="#e4d9c4"/>'
                   f'<line x1="{pad}" y1="{sy(0):.1f}" x2="{w - pad}" y2="{sy(0):.1f}" stroke="#b9ad98" stroke-dasharray="4 3"/>'
                   f'<polyline points="{pts}" fill="none" stroke="#2f6fb3" stroke-width="1.6"/>'
                   f'<circle cx="{sx(0):.1f}" cy="{sy(0):.1f}" r="3.4" fill="#b03a3a"/>'
                   f'<text x="{pad}" y="13" font-size="11" fill="#5b5448">тыл ←</text>'
                   f'<text x="{w - pad}" y="13" font-size="11" fill="#5b5448" text-anchor="end">→ фасад</text>'
                   f'<text x="{w - pad}" y="{h - 5}" font-size="11" fill="#5b5448" text-anchor="end">±2 км</text>'
                   f'</svg></div>')
    return "".join(out)


def build(packs: list[str | Path], out_dir: str | Path, *, names: list[str] | None = None,
          facings: list[float] | None = None) -> dict:
    dirs = [Path(p) for p in packs]
    if not 2 <= len(dirs) <= 8:
        raise CompareError("нужно от 2 до 8 участков")
    loaded = [_load(d) for d in dirs]
    _guard(loaded)
    cols: list[dict] = []
    for i, p in enumerate(loaded):
        name = names[i] if names and i < len(names) and names[i] else _label(p)
        cols.extend(_columns(p, name, facings))
    rows = _rows(cols)
    for r in rows:
        r["equal"] = _equal(r)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    map_svg = _map_svg(cols)
    profiles = _profiles(cols)
    # HTML
    head = ("<!doctype html><html lang=\"ru\"><head><meta charset=\"utf-8\">"
            "<title>Сравнение участков</title><style>"
            "body{font:15px/1.45 system-ui,sans-serif;color:#2b2620;background:#fffdf7;margin:0;padding:24px}"
            "h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:26px 0 8px}"
            "table{border-collapse:collapse;width:100%;font-size:13px}"
            "th,td{border:1px solid #d8cdb8;padding:5px 7px;text-align:left;vertical-align:top}"
            "th{background:#f3ead8;font-weight:600}td{background:#fffdf7}"
            ".grp td{background:#f8f1e2;font-weight:600}.eq{color:#2f7d4f;font-size:11px;margin-left:6px}"
            ".meta{color:#6b6152;font-size:12px}.wrap{overflow-x:auto}"
            ".prof{margin:8px 0}.prof-title{font-size:13px;color:#3f3a32;margin-bottom:2px}"
            "</style></head><body>")
    parts = [head, "<h1>Сравнение участков</h1>",
             '<p class="meta">Таблица различий по признакам. Суммарной оценки и мест нет: весов, '
             'подтверждённых специалистом, не существует. «Одинаково» — разница меньше порога '
             'из docs/calc/compare.md; строки без правила «лучше» нейтральны.</p>']
    parts.append("<h2>Общая карта</h2>" + map_svg)
    parts.append("<h2>Профили «тыл — фасад»</h2>" + profiles)
    parts.append("<h2>Таблица различий</h2><div class=\"wrap\"><table><tr><th>Признак</th>"
                 + "".join(f"<th>{html.escape(c['title'])}</th>" for c in cols) + "</tr>")
    groups = [
        ("Опора сзади", ("Опора сзади:",)),
        ("Открытость спереди", ("Открытость спереди:",)),
        ("Бока", ("Дракон", "Тигр", "Бока:")),
        ("Вода", ("Вода:",)),
        ("Точка", ("Точка:",)),
        ("Ветер и солнце", ("Ветер:", "Солнце:")),
        ("Данные", ("Данные:",)),
    ]
    for gname, prefixes in groups:
        parts.append(f'<tr class="grp"><td colspan="{len(cols) + 1}">{gname}</td></tr>')
        for r in rows:
            if not any(r["label"].startswith(pref) for pref in prefixes):
                continue
            badge = '<span class="eq">одинаково</span>' if r.get("equal") else ""
            cells = "".join(f"<td>{html.escape(str(t))}</td>" for t in r["text"])
            parts.append(f"<tr><td>{html.escape(r['label'])}{badge}</td>{cells}</tr>")
    parts.append("</table></div>")
    parts.append('<p class="meta">Пустые строки у участка без фасада означают «нет данных»: '
                 'пока фасад не задан, стороны «сзади / спереди / бока» не измеряются. '
                 'Для вариантов фасада расстояния и непрерывность стражей не пересчитываются '
                 '(сектора дают только подъём). Солнце — направление на солнце, а не '
                 'освещённость фасада.</p>')
    parts.append("</body></html>")
    page = "\n".join(parts)
    (out / "compare.html").write_text(page, encoding="utf-8")
    payload = {
        "schema": "compare/1", "version": COMPARE_VERSION,
        "packs": [str(d) for d in dirs],
        "facings": facings, "columns": [{k: v for k, v in c.items() if k not in ("spirits",)}
                                       for c in cols],
        "rows": [{"group": r["label"].split(":")[0], "label": r["label"],
                  "values": r["values"], "text": r["text"], "equal": bool(r.get("equal")),
                  "threshold": r.get("thr")} for r in rows],
        "best_worst": {"rules": [], "note": "правил «лучше/хуже» нет: направления не подтверждены источником"},
    }
    (out / "compare.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"html": str(out / "compare.html"), "json": str(out / "compare.json"),
            "columns": len(cols), "rows": len(rows)}
