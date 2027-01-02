"""Сборка отчёта по объекту из пакета: ``geosite report`` (блок О).

Пакет измеряет, отчёт показывает: числа, таблицы и рисунки берутся только из
``site_pack.json`` и файлов пакета, выводы — из ``text.yaml``. Генератор своих
выводов не сочиняет: нет текста раздела — в разделе стоит «толкование не
подготовлено», данные при этом выводятся.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

from .textbook import ReportError, TextBook, _fmt, flatten

TEMPLATE_VERSION = "v1.4"
FONTS_ENV = "GEOSITE_REPORT_FONTS"
SECTION_ORDER = (
    "verdict", "object", "method", "form", "water", "time", "liqi",
    "microclimate", "recommendations", "limits", "todo", "appendix",
)
SIDE_NAMES = {
    "N": "С", "NE": "СВ", "E": "В", "SE": "ЮВ", "S": "Ю", "SW": "ЮЗ", "W": "З", "NW": "СЗ",
}
CAPTIONS = {
    "map-landscape": ("Карта ландшафта: отмывка и горизонтали, вода, дороги, кольца 0,5 / 2 / 8 км, "
                      "стражи и 24 горы. Север сверху, масштаб — линейка внизу, легенда внутри рисунка."),
    "map-near": ("Ближняя карта 0–500 м: вода, дороги, контуры построек, кольца, секторы. "
                 "Север сверху, масштаб — линейка, легенда внутри рисунка."),
    "rose24": ("Роза 24 гор: длина луча — максимум превышения в кольце 2–8 км, подпись — гора. "
               "Север сверху (луч 子), масштаб — общее максимальное превышение."),
    "horizon": ("Профиль горизонта 360°: угол по кольцу 2–8 км, север слева направо по кругу. "
                "Масштаб по вертикали — общий максимум горизонта."),
    "rings": ("Схема участка: кольца 0,5 / 2 / 8 км, 24 горы, короткие синие черты — превышение "
              "секторов в кольце 2–8 км, точки — четыре стража на их измеренных азимутах, "
              "красный пунктир — ось фасада."),
    "guards": ("Четыре стража: стрелка идёт от участка к самой высокой точке сектора 90° по "
               "azimuth_deg из пакета; длина стрелки — расстояние; в подписи — подъём, расстояние, "
               "непрерывность и пометка «у края сектора», если азимут дальше 40° от оси."),
    "sun": ("Солнце над горизонтом по сезонам: высота в градусах по азимуту от севера; дуги по "
            "датам из пакета (sun.noons), полдень каждой даты подписан."),
    "wind": ("Роза ветров и ось фасада: стрелки показывают, откуда дует ветер (год, зима, лето) "
             "из exposure; красный пунктир — ось фасада."),
}
SPIRITS = {
    "back": "тыл 玄武", "front": "фасад 朱雀", "left": "лев 青龍", "right": "прав 白虎",
}
# Критерии жилы (R1.6): порог «пологой» — перепад меньше 100 м на 50 км
VEIN_FLAT_DROP_M = 100.0
KINDS_RU = {
    "lake": "озеро", "river": "река", "stream": "ручей", "canal": "канал",
    "dock": "причал", "culvert": "водопропуск", "sea": "море", "bay": "залив",
    "harbour": "гавань", "strait": "пролив", "pond": "пруд", "reservoir": "водохранилище",
}
SOURCES_RU = {
    "model": "модель", "user_compass": "компас пользователя", "compass": "компас",
    "literature": "литература", "osm": "OSM", "manual": "вручную",
}
CONF_RU = {"low": "низкая", "medium": "средняя", "high": "высокая"}
YEARS_RU = {"current_year": "текущий год", "user": "задан пользователем", "ask": "спрошен у пользователя"}
EVENTS_RU = {"june_solstice": "июньское солнцестояние", "december_solstice": "декабрьское солнцестояние",
             "equinox": "равноденствие", "march_equinox": "весеннее равноденствие"}
# написания одного водного объекта, которые OSM даёт по-разному
NAME_ALIASES = {"ترعة الماريوطية": "ترعة المريوطية"}
WATER_NAMES_RU = {
    "ترعة المنصورية": "Теръат-эль-Мансурия",
    "Mariotya Canal": "канал Мариутия",
    "ترعة المريوطية": "Теръат-эль-Мариутия",
    "Bahr el Libeini": "Бахр-эль-Либини",
    "ترعة الاسماعلية": "Теръат-эль-Исмаилия",
    "Tereet Al-Sharqaweya": "Теръат-эш-Шаркавия",
    "ترعة الشرقاوية": "Теръат-эш-Шаркавия",
    "سور مجرى العيون": "Акведук Маджра-эль-Уюн",
    "قناة الإسماعيلية": "канал Исмаилия",
    "ترعة بحر شبين": "Теръат-Бахр-Шебин",
    "بحيرة الفسطاط": "озеро Фустат",
    "نهر النيل": "Нил",
    "فرع رشيد": "рукав Рашид",
    "فرع دمياط": "рукав Думьят",
    "قنات": "канал",
}


ROAD_CLASSES_RU = {
    "primary": "главная улица", "secondary": "второстепенная улица",
    "tertiary": "улица районного значения", "trunk": "магистраль",
    "residential": "жилая улица", "unclassified": "местная дорога",
    "living_street": "жилая зона", "service": "служебный проезд",
    "track": "грунтовая дорога", "path": "тропа", "footway": "пешеходная дорожка",
    "steps": "лестница", "pedestrian": "пешеходная зона", "cycleway": "велодорожка",
    "corridor": "служебный проход", "construction": "строящаяся дорога",
    "motorway": "автомагистраль", "motorway_link": "съезд магистрали",
}


def _road_class_ru(cls: str) -> str:
    return ROAD_CLASSES_RU.get(cls, cls or "дорога")


def _ru_count(n: int, one: str, few: str, many: str) -> str:
    """Русская форма после числа: 1 участок, 2 участка, 5 участков."""
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        form = one
    elif 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        form = few
    else:
        form = many
    return f"{n} {form}"


def _water_name(name: Any) -> str:
    """Русское имя водного объекта, если оно известно (иначе — как в OSM)."""
    if not name:
        return "без названия"
    return WATER_NAMES_RU.get(str(name), str(name))
SIDE8 = ("С", "СВ", "В", "ЮВ", "Ю", "ЮЗ", "З", "СЗ")
RING_WIDE_KM = 25.0


def _mark(conf: Any) -> str:
    """Класс метки уверенности: И — измерено, О — с оговоркой."""
    return "I" if str(conf) == "high" else "O"


def _kind_ru(kind: Any) -> str:
    return KINDS_RU.get(str(kind), str(kind or "—"))


def _source_ru(src: Any) -> str:
    return SOURCES_RU.get(str(src), str(src or "—"))


def _conf_ru(conf: Any) -> str:
    return CONF_RU.get(str(conf), str(conf or "—"))


def _side8(azimuth: float | None) -> str:
    """Сторона света по азимуту — из geo.side8 (одна функция для карт и отчёта)."""
    from .. import geo

    return geo.side8(azimuth)


def _sector_side(sector: dict) -> str:
    """Сторона света сектора 24 гор: по середине его дуги."""
    lo, hi = sector.get("from_deg"), sector.get("to_deg")
    if lo is None or hi is None:
        return "—"
    width = (hi - lo) % 360 or 360
    return _side8((lo + width / 2) % 360)


def _esc(text: Any) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _num(value: Any, digits: int = 1) -> str:
    """Число с заданным числом знаков: «0,96» при digits=2, «7,45» при digits=2.

    Ноль в целом числе не срезается: 1730 м остаётся 1730 м, а не 173 м.
    """
    if value is None:
        return "—"
    text = f"{float(value):.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",").replace("-", "−")


def _metre(value: Any, digits: int = 1) -> str:
    return "—" if value is None else f"{_num(value, digits)} м"


def _table(headers: list[str], rows: list[list[Any]], *, cls: str = "") -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = []
    for row in rows:
        cells = []
        for cell in row:
            if isinstance(cell, tuple):            # (текст, css-класс)
                cells.append(f'<td class="{cell[1]}">{cell[0]}</td>')
            else:
                cells.append(f"<td>{cell}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<table{(" class=" + chr(34) + cls + chr(34)) if cls else ""}>'
            f"<tr>{head}</tr>" + "".join(body) + "</table>")


def _num_cell(text: str) -> tuple[str, str]:
    return (text, "n")


def _figure(fig_id: str, title: str, svg: str, caption: str, meta: dict) -> str:
    body = svg if svg.lstrip().startswith("<svg") else f'<img src="{svg}" alt="{_esc(title)}">'
    return (f'<figure class="mt-fig" id="fig-{fig_id}">{body}'
            f"<figcaption><b>{_esc(title)}.</b> {caption}</figcaption></figure>")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- разделы

def _sec_verdict(tb: TextBook, _pack: dict) -> str:
    parts = []
    lead = tb.get("verdict.lead")
    if lead:
        parts.append(f'<p class="lead">{lead}</p>')
    strong, weak = tb.get_list("verdict.strong"), tb.get_list("verdict.weak")
    if strong or weak:
        col_s = "".join(f"<li>{x}</li>" for x in strong) or "<li>—</li>"
        col_w = "".join(f"<li>{x}</li>" for x in weak) or "<li>—</li>"
        parts.append(
            '<table><tr><th>Сильно</th><th>Слабо</th></tr>'
            f'<tr><td><ul>{col_s}</ul></td><td><ul>{col_w}</ul></td></tr></table>')
    caves = tb.get_list("verdict.caveat")
    if caves:
        items = "".join(f"<li>{x}</li>" for x in caves)
        parts.append(f'<div class="box"><b>Главные оговорки.</b><ul>{items}</ul></div>')
    if not parts:
        parts.append(tb.or_missing("verdict.lead"))
    return "".join(parts)


def _sec_object(tb: TextBook, pack: dict) -> str:
    site, orient = pack.get("site") or {}, pack.get("orientation") or {}
    point, year = pack.get("point") or {}, pack.get("chart_year") or {}
    rows: list[list[Any]] = [
        ["Координаты точки", _num_cell(f'{_num(site.get("lat"), 6)} / {_num(site.get("lon"), 6)}')],
        ["Высота точки", _num_cell(f'{_metre(site.get("elev_m"))}'
                                   f'{" (" + str(point.get("dem_layer")) + ", GEDTM30/лидар)" if point.get("dem_layer") else ""}')],
        ["Фасад", _num_cell("—" if orient.get("facing_true_deg") is None
                            else f'{_num(orient.get("facing_true_deg"))}° (истинный)')],
        ["Горный знак: фасад / тыл",
         f'{_esc(orient.get("facing_mountain") or "—")} / {_esc(orient.get("sitting_mountain") or "—")}'],
        ["Откуда фасад",
         f'{_esc(_source_ru(orient.get("source")))}, уверенность {_esc(_conf_ru(orient.get("confidence")))}'],
        ["Магнитное склонение",
         _num_cell("—" if orient.get("declination_deg") is None
                   else f'{_num(orient.get("declination_deg"))}° ({orient.get("declination_year")}, '
                        f'WMM, {_conf_ru(orient.get("declination_confidence"))})')],
        ["Магнитный азимут фасада",
         _num_cell("—" if orient.get("facing_mag_deg") is None else f'{_num(orient.get("facing_mag_deg"))}°')],
        ["Сетка", _grid_label(site)],
        ["Год карты", f'{_esc(year.get("value") or "—")} ({_esc(YEARS_RU.get(str(year.get("source")), year.get("source") or "—"))})'],
        ["Форма точки",
         f'{_esc(point.get("shape") or "—")}, уклон {_num(point.get("slope_deg"))}°, '
         f'экспозиция {_num(point.get("aspect_deg"))}°'],
        ["Превышение над окружением 200 м", _num_cell(_metre(point.get("lift_over_200m_m")))],
    ]
    table = _table(["Параметр", "Значение"], rows)
    text = tb.get("object")
    return table + (f"<p>{text}</p>" if text else "")


def _sec_method(tb: TextBook, pack: dict) -> str:
    files = pack.get("files") or {}
    rows: list[list[Any]] = []
    for key, label in (("dtm", "Рельеф (DTM)"), ("dem", "Рельеф (DSM)")):
        item = files.get(key) or {}
        if not item:
            continue
        rows.append([label,
                     f'{_esc(item.get("source"))}, {item.get("kind")}, {item.get("resolution_m")} м, '
                     f'{_esc(item.get("license") or "—")}, вертикаль {_esc(item.get("vertical_datum") or "—")}'])
    land = files.get("land_cover") or {}
    if land:
        rows.append(["Покров", f'{_esc(land.get("source"))}, {land.get("resolution_m")} м, '
                               f'{_esc(land.get("license") or "—")}'])
    algs = pack.get("algo") or {}
    alg_text = ", ".join(f"{k} {v}" for k, v in sorted(algs.items()))
    table = _table(["Слой", "Источник"], rows) if rows else ""
    alg = f'<p class="meta">Версии расчёта: {_esc(alg_text)}</p>' if algs else ""
    attrib = "".join(f"<li>{_esc(x)}</li>" for x in (pack.get("attribution") or []))
    attr_html = f"<ul>{attrib}</ul>" if attrib else ""
    text = tb.get("method")
    return table + alg + attr_html + (f"<p>{text}</p>" if text else "")


def _sec_form(tb: TextBook, pack: dict) -> str:
    parts = []
    sectors = pack.get("sectors") or []
    if sectors:
        rings = sectors[0].get("rings") or []
        labels = ["–".join(_num(x, 1) for x in (r.get("r_km") or [])) + " км" for r in rings]
        rows = []
        for sec in sectors:
            row: list[Any] = [f'{_esc(sec.get("mountain"))} ({_esc(_sector_side(sec))})',
                              _num_cell(f'{_num(sec.get("from_deg"))}–{_num(sec.get("to_deg"))}°')]
            for ring in sec.get("rings") or []:
                row.append(_num_cell(_metre(ring.get("max_rel_elev_m"))))
            rows.append(row)
        parts.append("<h3>3.1. Рельеф по кольцам</h3>")
        parts.append(_table(["Гора (сторона)", "Азимут"] + labels, rows))
    spirits = pack.get("four_spirits") or {}
    if spirits:
        rows = []
        facing_now = (pack.get("orientation") or {}).get("facing_true_deg")
        for key, name in SPIRITS.items():
            item = spirits.get(key) or {}
            az = item.get("azimuth_deg")
            az_txt = "—"
            if az is not None:
                az_txt = f"{_num(az)}°"
                if facing_now is not None:
                    rel = {"back": 180.0, "front": 0.0, "left": -90.0, "right": 90.0}[key]
                    center = (float(facing_now) + rel) % 360.0
                    if abs(((float(az) - center + 180.0) % 360.0) - 180.0) >= 40.0:
                        az_txt += ", у края сектора"
            rows.append([name, _num_cell(_metre(item.get("rel_elev_m"))),
                         _num_cell(_num(item.get("dist_km"), 2) + " км"),
                         _num_cell(_num(item.get("continuity"), 2)),
                         az_txt])
        parts.append("<h3>3.2. Четыре стража 四神</h3>")
        parts.append(_table(["Страж", "Подъём", "Расстояние", "Непрерывность", "Азимут"], rows))
        if spirits.get("left_vs_right") is not None:
            parts.append(f'<p>Дракон против тигра: <b class="n">{_metre(spirits.get("left_vs_right"), 1)}</b>.</p>')
    vein = pack.get("dragon_vein") or {}
    if vein:
        alive = bool(vein.get("alive"))
        note = ""
        if alive and (vein.get("drop_m") or 0) < VEIN_FLAT_DROP_M:
            note = " Пометка: жила пологая (перепад меньше 100 м на 50 км)."
        parts.append("<h3>3.3. Жила 龍</h3>")
        saddles = vein.get("saddles")
        saddles_txt = "сёдел не измеряется" if saddles is None else f"сёдел {saddles}"
        parts.append(
            '<p>Длина <b class="n">{:}</b>, подъём <b class="n">{:}</b>, изгибов {}, {}. '
            'Критерий: длина, перепад, непрерывность, изгибы.{}</p>'.format(
                _num(vein.get("length_km"), 1) + " км", _metre(vein.get("drop_m")),
                _esc(vein.get("bends", "—")), saddles_txt, note))
    point = pack.get("point") or {}
    if point:
        parts.append("<h3>3.4. 穴 — точка</h3>")
        parts.append(
            f'<p>Уклон <b class="n">{_num(point.get("slope_deg"))}°</b>, экспозиция '
            f'<b class="n">{_num(point.get("aspect_deg"))}°</b>, форма «{_esc(point.get("shape"))}».</p>')
    land = pack.get("landforms") or {}
    if land:
        validated = bool(land.get("validated"))
        mark = "" if validated else ' <span class="c cO">О</span> предварительно, не сверено'
        parts.append("<h3>3.5. Формы рельефа</h3>")
        parts.append(f'<p class="meta">Инструмент {_esc(land.get("tool"))} {_esc(land.get("tool_version"))}.{mark}</p>')
    block = pack.get("_profiles") or {}
    axes = block.get("axes") or []
    if axes:
        from . import profiles_view
        rows = []
        for a in axes:
            if a.get("half_km") != 2.0 and a.get("half_km") != 10.0:
                continue
            far = a["half_km"] > 5
            mark = "в пределах точности" if a.get("within_noise") else "—"
            if a.get("id") == "back_front":
                sides = (f'тыл {_metre((a.get("back_max") or {}).get("rel_m"))} на '
                         f'{_num((a.get("back_max") or {}).get("dist_m"), 0)} м; низшая точка фасада '
                         f'{_metre((a.get("front_min") or {}).get("rel_m"))} на '
                         f'{_num((a.get("front_min") or {}).get("dist_m"), 0)} м')
            else:
                sides = (f'Дракон {_metre((a.get("left_max") or {}).get("rel_m"))} на '
                         f'{_num((a.get("left_max") or {}).get("dist_m"), 0)} м; Тигр '
                         f'{_metre((a.get("right_max") or {}).get("rel_m"))} на '
                         f'{_num((a.get("right_max") or {}).get("dist_m"), 0)} м')
            rows.append([_esc("тыл — фасад" if a.get("id") == "back_front" else "Дракон — Тигр")
                         + (" (10 км)" if far else " (2 км)"),
                         _num_cell(_metre(a.get("relief_m"))), _num_cell(mark), _esc(sides)])
        parts.append("<h3>3.6. Профили по осям 坐向 и 龍虎</h3>")
        parts.append(_table(["Ось", "Перепад", "Точность", "Стороны"], rows))
        parts.append(f'<p class="meta">Шаг {block.get("step_m"):g} м при источнике '
                     f'{block.get("source_resolution_m"):g} м; порог погрешности '
                     f'{block.get("noise_threshold_m"):g} м — {_esc(block.get("noise_reason"))}.</p>')
        orient = pack.get("orientation") or {}
        if orient.get("confidence") == "low":
            parts.append('<p class="meta">Фасад определён по модели, уверенность низкая.</p>')
        if (pack.get("site") or {}).get("convergence_deg") is not None:
            parts.append('<p class="meta">Азимуты истинные; сходимость меридианов '
                         f'{_num(pack["site"]["convergence_deg"], 2)}° учтена.</p>')
        bounds_by_half: dict[float, tuple[float, float]] = {}
        for a in axes:
            k = a.get("half_km") or 0.0
            rels = [r for _, r in a.get("_profile") or [] if r is not None] + [0.0]
            for bar in a.get("buildings") or []:
                rels += [float(bar.get("base_rel_m") or 0.0), float(bar.get("top_rel_m") or 0.0)]
            lo, hi = min(rels), max(rels)
            old = bounds_by_half.get(k)
            bounds_by_half[k] = (min(lo, old[0]), max(hi, old[1])) if old else (lo, hi)
        p_diff = None
        if block.get("point_elev_m") is not None and block.get("reference_elev_m") is not None:
            p_diff = abs(float(block["point_elev_m"]) - float(block["reference_elev_m"]))
        if p_diff is not None and p_diff > float(block.get("noise_threshold_m") or 6.0):
            parts.append('<p class="meta">Высота точки по сырому DTM '
                         f'{_num(block["point_elev_m"])} м, опорная — {_num(block["reference_elev_m"])} м '
                         f'(разница {_num(p_diff)} м больше порога {_num(block.get("noise_threshold_m"))} м): '
                         'в точке возможен след сооружения; профили считаны от опорной высоты.</p>')
        if ((pack.get("files") or {}).get("dtm") or (pack.get("files") or {}).get("dem")
                or {}).get("kind") != "dtm":
            parts.append('<p class="meta">Опорная высота взята из модели поверхности (DSM), '
                         'а профиль — из модели земли (DTM): разница может включать крыши.</p>')
        for a in axes:
            title = ("Профиль «тыл — фасад»" if a.get("id") == "back_front"
                     else "Профиль «Дракон — Тигр»") + f', ±{a.get("half_km"):g} км'
            parts.append(profiles_view.profile_widget(
                a, title, bounds=bounds_by_half.get(a.get("half_km") or 0.0),
                reference=block.get("reference_elev_m"), point=block.get("point_elev_m")))
    bf = pack.get("built_forms") or {}
    if bf.get("count"):
        parts.append("<h3>3.7. Здания как 砂</h3>")
        rows = []
        historic_seen = False
        for side_name, rows_side in (("back", "тыл 玄武"), ("front", "фасад 朱雀"),
                                     ("left", "лев 青龍"), ("right", "прав 白虎")):
            for r in (bf.get("by_side") or {}).get(side_name) or []:
                source = {"osm_height": "тег height", "osm_levels": "оценка по этажам",
                          "literature": "литература", "unknown": "неизвестно"}.get(
                              str(r.get("height_source")), str(r.get("height_source")))
                if r.get("source_ref"):
                    source += f' ({r["source_ref"]})'
                height_cell = _metre(r.get("height_m"))
                if r.get("height_kind") == "historical":
                    height_cell += " *"
                    historic_seen = True
                elif r.get("height_kind") == "original":
                    height_cell += " (исходная)"
                side_cell = rows_side
                if r.get("side_boundary"):
                    side_cell += f' (у границы: {r["side_boundary"]})'
                rows.append([_esc(side_cell),
                             _esc(r.get("name_ru") or r.get("name") or "без названия"),
                             _num_cell(height_cell), _esc(source),
                             _num_cell(_metre(r.get("dist_m"))),
                             _num_cell(_num(r.get("angle_deg")) + "°")])
        if rows:
            parts.append(_table(["Сторона", "Дом", "Высота", "Откуда", "Расстояние", "Угол"], rows))
        else:
            parts.append('<p class="meta">Соседей с известной высотой и углом ≥ '
                         f'{_num(bf.get("min_angle_deg") or 5, 0)}° нет.</p>')
        if historic_seen:
            parts.append('<p class="meta">* у исторического объекта высота в OSM может быть '
                         'исходной (до разрушения), а не нынешней.</p>')
        share = float(bf.get("height_known_share") or 0.0)
        parts.append(f'<p class="meta">Высота известна у {bf.get("with_height")} из '
                     f'{bf.get("count")} домов ({share * 100:.0f}%).</p>')
        if share < 0.5:
            parts.append('<p class="meta">Список высоких соседей может быть неполным.</p>')
        if bf.get("host_building"):
            host = bf["host_building"]
            host_src = ""
            if host.get("source_ref"):
                host_src = f' — {_esc(str(host.get("source_ref")))}'
            parts.append(f'<p class="meta">Точка стоит внутри здания '
                         f'{_esc(host.get("name_ru") or host.get("name") or "без названия")} '
                         f'(высота {_metre(host.get("height_m"))}{host_src}) — из 砂 исключено.</p>')
        axes_b = block.get("axes") or []
        if any(a.get("buildings") for a in axes_b):
            caps: list[str] = []
            seen_titles: set[str] = set()
            for a in axes_b:
                if not a.get("buildings"):
                    continue
                title = "тыл — фасад" if a.get("id") == "back_front" else "Дракон — Тигр"
                if title in seen_titles:
                    continue
                seen_titles.add(title)
                shown, total = len(a.get("buildings")), int(a.get("buildings_total") or 0)
                line = f"«{title}»: показаны"
                if total > shown:
                    line += f" {shown} самых высоких из {total}"
                else:
                    line += f" все {shown}"
                caps.append(line)
            parts.append('<p class="meta">Столбики на профилях — дома с известной высотой '
                         'не дальше 25 м от оси; основание — земля вокруг контура. '
                         + _esc("; ".join(caps)) + '.</p>')
        if ((pack.get("files") or {}).get("dtm") or (pack.get("files") or {}).get("dem")
                or {}).get("kind") != "dtm":
            parts.append('<p class="meta">Опорная высота взята из модели поверхности (DSM), '
                         'а земля под домами — из модели земли (DTM): разница может включать крыши.</p>')
        if bf.get("note"):
            parts.append(f'<p class="meta">{_esc(bf.get("note"))}.</p>')
    artificial = pack.get("_artificial") or []
    artificial_text = tb.get("artificial")
    if artificial and artificial_text:
        parts.append("<h3>3.8. Искусственные формы рядом</h3>")
        arows = []
        for r in artificial:
            side = r.get("side") or "—"
            height = _metre(r.get("height_m"))
            arows.append([_esc(r.get("name") or "без названия"), _esc(side),
                          _num_cell(_metre(r.get("m"))), _num_cell(height)])
        parts.append(_table(["Постройка", "Сторона", "Расст.", "Высота"], arows))
        parts.append(f'<p>{artificial_text}</p>')
    text = tb.get("form")
    return "".join(parts) + (f"<p>{text}</p>" if text else "")


def _sec_water(tb: TextBook, pack: dict) -> str:
    parts = []
    items = pack.get("water") or []
    wide = pack.get("wide_water") or []          # считается в build() из water25.geojson
    if items or wide:
        scaled: list[tuple[float, list[Any]]] = []
        for w in items[:40]:
            inc, out = w.get("in_mountain"), w.get("out_mountain")
            mark = _mark(w.get("flow_confidence"))
            # труба/канал (flow_chosen нет, правило 0) и русло вне круга 2 км течения не имеют
            measured = (inc and out and w.get("flow_chosen")
                        and (w.get("length_2km_m") or 0) > 0)
            flow = (f'{_esc(inc)} → {_esc(out)} <span class="c c{mark}">{"И" if mark == "I" else "О"}</span>'
                    if measured else '<span class="meta">не определено</span>')
            row = [_esc(_kind_ru(w.get("kind"))),
                   _esc(_water_name(w.get("name"))),
                   _num_cell(_metre(w.get("nearest_m"))),
                   f'{_esc(w.get("nearest_mountain") or "—")} ({_esc(_side8(w.get("nearest_azimuth_deg")))})',
                   _num_cell(_num(w.get("nearest_azimuth_deg")) + "°"),
                   flow,
                   _esc("да" if w.get("tidal") else "—")]
            scaled.append((float(w.get("nearest_m") or 1e12), row))
        for w in wide:
            row = [_esc(_kind_ru(w.get("kind"))),
                   _esc(_water_name(w.get("name"))) + (" (за кольцом 8 км)" if (w.get("m") or 0) > 8000 else ""),
                   _num_cell(_metre(w.get("m"))),
                   _esc(w.get("mountain") or "—") + f' ({_esc(_side8(w.get("azimuth")))})',
                   _num_cell(_num(w.get("azimuth")) + "°"),
                   '<span class="meta">не определено</span>', "—"]
            scaled.append((float(w.get("m") or 1e12), row))
        scaled.sort(key=lambda pair: pair[0])          # по расстоянию, а не по порядку пакета
        rows = [row for _, row in scaled]
        parts.append(_table(["Вид", "Название", "Ближайшая точка", "Сектор", "Азимут",
                             "來水 → 去水", "Прилив"], rows))
    summary = pack.get("summary") or {}
    if summary:
        by_kind = ", ".join(f"{_kind_ru(k)} {v}" for k, v in (summary.get("by_kind") or {}).items())
        parts.append(f'<p class="meta">Воды в пакете: {summary.get("total")} объектов, в отчёт '
                     f'взято {summary.get("kept")}: {_esc(by_kind)}.</p>')
    sea = pack.get("sea") or {}
    if sea:
        present = {True: "есть", False: "нет", None: "не знаю"}.get(sea.get("present"), "не знаю")
        parts.append(
            f'<p><b>Море:</b> {present}, ближайший признак {_metre(sea.get("nearest_m"))}, '
            f'уверенность {_esc(_conf_ru(sea.get("confidence")))}.</p>')
    gsw = pack.get("water_gsw") or {}
    share = gsw.get("share_permanent") or gsw.get("permanent")
    if share is not None:
        percent = share * 100 if share <= 1 else share
        parts.append(f'<p class="meta">Постоянная вода по снимку: {_num(percent)} %.</p>')
    road_rows = pack.get("_roads") or []
    roads_text = tb.get("roads")
    if roads_text:
        parts.append("<h3>4.1. Дороги — 虛水 («мнимая вода»)</h3>")
        rr = []
        for r in road_rows:
            rr.append([_esc(r.get("kind") or "дорога"),
                       _esc(r.get("name") or "без названия"),
                       _num_cell(_metre(r.get("m"))),
                       _esc(SIDE8[int(((float(r.get("rel_azimuth") or 0) + 22.5) % 360.0) // 45.0)]),
                       _num_cell(_num(r.get("rel_azimuth")) + "°")])
        if rr:
            parts.append(_table(["Класс", "Улица", "Расстояние", "Сторона фасада", "Угол от фасада"], rr))
            total = int(pack.get("_roads_total") or len(road_rows))
            parts.append(f'<p class="meta">В 500 м — {_ru_count(total, "участок", "участка", "участков")} '
                         f'дорог (near.geojson); показана ближайшая дорога каждого класса.</p>')
        else:
            parts.append('<p class="meta">В 500 м от участка дорог нет (near.geojson).</p>')
        parts.append(f'<p>{roads_text}</p>')
    text = tb.get("water")
    return "".join(parts) + (f"<p>{text}</p>" if text else "")


def _sec_liqi(tb: TextBook, pack: dict) -> str:
    text = tb.get("liqi")
    if not text:
        return ""                     # нет текста — раздела нет, строка уйдёт в «Что уточнить»
    year = pack.get("chart_year") or {}
    lead = (f'<p class="meta">Год карты: {_esc(year.get("value") or "—")} '
            f'({_esc(YEARS_RU.get(str(year.get("source")), year.get("source") or "—"))}).</p>')
    return lead + f"<p>{text}</p>"


def _sec_microclimate(tb: TextBook, pack: dict) -> str:
    parts = []
    sun = pack.get("sun") or {}
    noons = sun.get("noons") or []
    if noons:
        rows = []
        for n in noons:
            rows.append([_esc(EVENTS_RU.get(str(n.get("event")), n.get("event"))), _esc(n.get("date")),
                         _num_cell(_num(n.get("altitude_deg")) + "°"),
                         _num_cell(_num(n.get("azimuth_deg")) + "°"),
                         f'{_esc(n.get("mountain"))} ({_esc(SIDE_NAMES.get(n.get("side8"), n.get("side8") or "—"))})'])
        parts.append("<h3>Солнце в полдень</h3>")
        parts.append(_table(["Событие", "Дата", "Высота", "Азимут", "Сектор"], rows))
        parts.append(f'<p class="meta">Полдень на севере: {sun.get("days_noon_north")} дней, '
                     f'на юге: {sun.get("days_noon_south")}.</p>')
    illum = sun.get("illumination") or {}
    hours = illum.get("hours_by_side") or {}
    if hours:
        rows = [[SIDE_NAMES.get(s, s), _num_cell(_num(v, 0) + " ч")] for s, v in hours.items()]
        parts.append("<h3>Откуда светит солнце (часы за год)</h3>")
        parts.append(_table(["Сектор солнца", "Часов"], rows))
        parts.append(f'<p class="meta">Часы, когда солнце выше горизонта и не закрыто рельефом: '
                     f'всего {_num(illum.get("total_hours"), 0)} ч, закрыто {_num(illum.get("blocked_hours"), 0)} ч '
                     f'(слой {_esc(illum.get("dem_layer"))}). Это направление на солнце, а не освещённость '
                     'фасада; высота точки и горизонта берётся из одной модели.</p>')
    exp = pack.get("exposure") or {}
    if exp:
        parts.append("<h3>Ветер</h3>")
        parts.append(
            f'<p>Господствующий ветер <b class="n">{_num(exp.get("wind_prevailing_deg"))}°</b> '
            f'({_esc(exp.get("wind_prevailing_mountain") or "—")}), средняя скорость '
            f'<b class="n">{_num(exp.get("wind_speed_ms"), 2)} м/с</b>, штиль '
            f'{_num((exp.get("wind_calm_share") or 0) * 100)} %, дней {exp.get("wind_days")}.</p>')
        cold = exp.get("cold_wind") or {}
        if cold:
            parts.append(f'<p class="meta">Холодный ветер ({_esc(cold.get("season"))}): '
                         f'{_num(cold.get("prevailing_from_deg"))}° '
                         f'({_esc(cold.get("prevailing_from_mountain") or "—")}), '
                         f'{_num(cold.get("mean_speed_ms"), 2)} м/с, '
                         f'{_num((cold.get("share_of_days") or 0) * 100)} % дней.</p>')
    text = tb.get("microclimate")
    return "".join(parts) + (f"<p>{text}</p>" if text else "")


def _sec_limits(tb: TextBook, pack: dict) -> str:
    quality = pack.get("quality") or {}
    parts = []
    warns = quality.get("warnings") or []
    if warns:
        import re as _re
        clean = [_re.sub(r"osm-#\d+(?:-[a-z]+)?", "объект OSM", w) for w in warns]
        parts.append("<ul>" + "".join(f"<li>{_esc(w)}</li>" for w in clean) + "</ul>")
    notes = quality.get("notes") or []
    if notes:
        parts.append('<p class="meta">' + _esc("; ".join(notes)) + "</p>")
    parts.append(f'<p class="meta">Рельеф: {_esc(quality.get("dem"))}, '
                 f'{_esc(quality.get("dem_kind"))}, шаг {quality.get("dem_resolution_m")} м, '
                 f'уверенность {_esc(quality.get("dem_confidence"))}.</p>')
    text = tb.get("limits")
    return "".join(parts) + (f"<p>{text}</p>" if text else "")


def _sec_todo(tb: TextBook, _pack: dict, missing_notes: list[str] | None = None) -> str:
    parts: list[str] = []
    text = tb.get("todo")
    if text:
        parts.append(f"<p>{text}</p>")
    if missing_notes:
        parts.append("<p><b>Не заполнено в text.yaml:</b></p><ul>" +
                     "".join(f"<li>{_esc(x)}</li>" for x in missing_notes) + "</ul>")
    if not parts:
        return ""
    return "".join(parts)


def _md_lite(text: str) -> str:
    """Совсем немного markdown: заголовки, списки, абзацы. Без «#» и звёздочек на странице."""
    out: list[str] = []
    items: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if items:
                out.append("<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>")
                items = []
            continue
        if line.startswith("# "):
            if items:
                out.append("<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>")
                items = []
            out.append(f"<p><b>{_esc(line[2:])}</b></p>")
        elif line.startswith(("- ", "* ")):
            items.append(_esc(line[2:].replace("**", "")))
        else:
            if items:
                out.append("<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>")
                items = []
            out.append(f"<p>{_esc(line.replace('**', ''))}</p>")
    if items:
        out.append("<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>")
    return "".join(out)


def _grid_label(site: dict) -> str:
    """Читаемая строка о сетке; полная запись — в приложении."""
    crs = str(site.get("grid_crs") or f'EPSG:{site.get("utm_epsg")}')
    kind = str(site.get("grid_crs_kind") or "")
    if kind == "aeqd" or (crs.startswith("+proj=aeqd")):
        return "местная сетка с центром в точке (aeqd)"
    if kind == "utm" or crs.startswith("EPSG:326") or crs.startswith("EPSG:327"):
        num = crs.split(":")[1] if ":" in crs else ""
        zone = ""
        if num.isdigit():
            zone = f' {int(num) - 32600} с. ш.' if num.startswith("326") else f' {int(num) - 32700} ю. ш.'
        return f"UTM{zone} (EPSG:{num})" if num else "UTM"
    return "UTM" if kind == "utm" else crs


def _sec_appendix(tb: TextBook, pack: dict) -> str:
    parts: list[str] = []
    appendix_text = tb.get("appendix")
    if appendix_text:
        parts.append(f"<p>{appendix_text}</p>")
    for name, text in pack.get("_dossier") or []:
        parts.append(f'<div class="box"><b>Досье: {_esc(name)}</b>{_md_lite(text)}</div>')
    files = pack.get("files") or {}
    rows = [[_esc(k), _esc(str(v))] for k, v in files.items() if not isinstance(v, dict)]
    if rows:
        parts.append(_table(["Файл", "Значение"], rows))
    site = pack.get("site") or {}
    crs = str(site.get("grid_crs") or f'EPSG:{site.get("utm_epsg")}')
    parts.append(_table(["Сетка координат (полная запись)"], [[_esc(crs)]]))
    return "".join(parts)


# ---------------------------------------------------------------- рисунки

def _figures(pack_dir: Path, out_dir: Path, pack: dict, enabled: bool) -> list[dict]:
    """Рисунки из пакета. Нет рельефа в кеше — рисунок не строится, причина в отчёт."""
    figs: list[dict] = []
    sectors = pack.get("sectors") or []
    site = pack.get("site") or {}
    svg_dir = out_dir / "figures"
    svg_dir.mkdir(parents=True, exist_ok=True)

    if not enabled:
        return [{"id": "maps", "title": "Карты основных элементов", "built": False,
                 "reason": "рисунки отключены ключом --no-figures"}]

    # розы и горизонт строятся из пакета, сеть и кеш рельефа не нужны
    from .. import figures as figmod
    for fid, title, call in (
            ("rings", "Схема участка: кольца 0,5 / 2 / 8 км",
             lambda path: figmod.site_scheme_svg(pack, path)),
            ("guards", "Четыре стража стрелками",
             lambda path: figmod.guards_svg(pack, path)),
            ("sun", "Солнце над горизонтом по сезонам",
             lambda path: figmod.sun_svg(pack, path)),
            ("wind", "Роза ветров и ось фасада",
             lambda path: figmod.wind_svg(pack, path)),
            ("rose24", "Роза 24 гор", lambda path: figmod.rose24_svg(sectors, site, path)),
            ("horizon", "Профиль горизонта 360°", lambda path: figmod.horizon_svg(sectors, path))):
        path = svg_dir / f"{fid}.svg"
        try:
            call(path)
            figs.append({"id": fid, "title": title, "built": True, "caption": CAPTIONS.get(fid, ""),
                         "svg": path.read_text(encoding="utf-8")})
        except Exception as exc:                   # noqa: BLE001 — причина нужна в отчёте
            figs.append({"id": fid, "title": title, "built": False,
                         "reason": f"{type(exc).__name__}: {exc}"})

    try:
        from .. import cartography
        for fid, mode, radius, title in (("map-landscape", "landscape", None, "Карта основных элементов, 8–25 км"),
                                         ("map-near", "near", None, "Ближняя карта, 0–500 м")):
            path = svg_dir / f"{fid}.svg"
            info = cartography.render(pack_dir, mode=mode, radius_km=radius, out_svg=path)
            figs.append({"id": fid, "title": title, "built": True, "info": info,
                         "caption": CAPTIONS.get(fid, ""), "svg": path.read_text(encoding="utf-8")})
    except BaseException as exc:                   # noqa: BLE001 — SystemExit от dtm.grid
        figs.append({"id": "maps", "title": "Карты основных элементов", "built": False,
                     "reason": str(exc).strip() or type(exc).__name__})
    return figs


def _fonts(out_dir: Path, notes: list[str]) -> bool:
    src = os.environ.get(FONTS_ENV)
    candidates = [Path(src)] if src else []
    candidates.append(Path(__file__).resolve().parents[3] / "docs" / "etalon" / "fonts")
    for cand in candidates:
        if cand.is_dir():
            target = out_dir / "fonts"
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(cand, target)
            return True
    notes.append("шрифты не найдены: положите fonts/ в папку отчёта или задайте "
                 f"{FONTS_ENV} (в эталоне — docs/etalon/fonts)")
    return False


def _pdf(out_dir: Path, html_path: Path) -> dict:
    exe = next((shutil.which(n) for n in ("chromium", "chromium-browser", "google-chrome",
                                          "chromium-headless-shell") if shutil.which(n)), None)
    if not exe:
        return {"built": False, "reason": "headless Chromium не найден: HTML собран, PDF — нет"}
    pdf_path = out_dir / "report.pdf"
    try:
        subprocess.run([exe, "--headless", "--disable-gpu", f"--print-to-pdf={pdf_path}",
                        "--no-pdf-header-footer", html_path.as_uri()],
                       check=True, capture_output=True, timeout=180)
    except Exception as exc:                       # noqa: BLE001
        return {"built": False, "reason": f"Chromium не отдал PDF: {exc}"}
    if not pdf_path.exists():
        return {"built": False, "reason": "Chromium завершился без файла PDF"}
    return {"built": True, "path": pdf_path.name}


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    from math import asin, cos, radians, sin, sqrt
    p1, p2 = radians(lat1), radians(lat2)
    dp, dl = p2 - p1, radians(lon2 - lon1)
    a = sin(dp / 2) ** 2 + cos(p1) * cos(p2) * sin(dl / 2) ** 2
    return 2 * 6371008.8 * asin(sqrt(a))


def _mountain_of(sectors: list[dict], azimuth: float) -> str:
    """Гора 24 гор, в чей сектор попадает азимут."""
    for sec in sectors:
        lo, hi = sec.get("from_deg"), sec.get("to_deg")
        if lo is None or hi is None:
            continue
        width = (hi - lo) % 360 or 360
        if (azimuth - lo) % 360 < width:
            return str(sec.get("mountain") or "—")
    return "—"


def wide_water(pack_dir: Path, pack: dict) -> list[dict]:
    """Крупная вода вне таблицы пакета из water25.geojson: Нил, каналы, озёра.

    Имена одного объекта OSM пишет по-разному (два написания канала Мариутия) — сводятся
    через NAME_ALIASES. Ближайшая точка ищется среди ВСЕХ участков имени, и только потом
    проверяется, за кольцом ли она: иначе ближний участок отбрасывался и в отчёт попадал
    дальний (10 167 м вместо 1,84 км).
    """
    path = pack_dir / "water25.geojson"
    if not path.exists():
        return []
    site = pack.get("site") or {}
    lat0, lon0 = site.get("lat"), site.get("lon")
    if lat0 is None or lon0 is None:
        return []
    from math import atan2, cos, degrees, radians
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                  # noqa: BLE001
        return []
    shown = set()
    for w in pack.get("water") or []:
        for key in ("name", "name_ru", "name_en"):
            if w.get(key):
                shown.add(str(w[key]))
        shown |= {str(x) for x in (w.get("names") or [])}
    best: dict[str, dict] = {}
    for feat in data.get("features") or []:
        props = feat.get("properties") or {}
        kind = str(props.get("kind") or "")
        if kind not in ("river", "sea", "bay", "canal", "lake"):
            continue
        raw_name = props.get("name")                     # исходное имя OSM, до русского и английского
        if not raw_name:
            continue
        name = NAME_ALIASES.get(str(raw_name), str(raw_name))
        if str(raw_name) in shown or name in shown:
            continue
        display = props.get("name_ru") or props.get("name_en") or name
        geom = feat.get("geometry") or {}
        coords: list[list[float]] = []
        if geom.get("type") == "LineString":
            coords = geom.get("coordinates") or []
        elif geom.get("type") == "MultiLineString":
            for part in geom.get("coordinates") or []:
                coords.extend(part)
        elif geom.get("type") == "Polygon":
            coords = (geom.get("coordinates") or [[]])[0]
        elif geom.get("type") == "MultiPolygon":
            for part in geom.get("coordinates") or []:
                coords.extend((part or [[]])[0])
        if not coords:
            continue
        near, near_pt = None, None
        for lon, lat in coords:
            d = _haversine_m(lat0, lon0, lat, lon)
            if near is None or d < near:
                near, near_pt = d, (lat, lon)
        if near is None:
            continue
        key = name                                       # вид в ключ не входит: озеро и канал одного имени — один объект
        if key in best and best[key]["m"] <= near:
            continue
        dlat, dlon = near_pt[0] - lat0, near_pt[1] - lon0
        az = degrees(atan2(dlon * cos(radians(lat0)), dlat)) % 360
        best[key] = {"kind": kind, "name": display, "m": round(near), "azimuth": round(az),
                     "mountain": _mountain_of(pack.get("sectors") or [], az)}
    out = sorted(best.values(), key=lambda x: x["m"])
    major = [x for x in out if x["kind"] in ("river", "sea", "bay")][:2]
    other = [x for x in out if x not in major][:1]
    return sorted(major + other, key=lambda x: x["m"])


def _claims_match(got: str, want: Any) -> bool:
    """Совпадает ли значение пакета с утверждением текста: числа — с допуском 0.05."""
    got_plain = got.replace("\u2212", "-").strip()
    try:
        return abs(float(str(want).replace(",", ".")) - float(got_plain.replace(",", "."))) <= 0.05 + 1e-9
    except ValueError:
        return str(want).strip() == got_plain


def _page(body: str) -> str:
    return f'<section class="page">{body}</section>'


GLOSSARY = (
    ("形勢 · 理氣", "синши · лици", "«форма и положение» · «принцип и ци» — две школы"),
    ("穴 · 明堂", "сюэ · минтан", "«место силы» · «светлый зал», открытое место перед ним"),
    ("龍 · 砂", "лун · ша", "«дракон», горная жила · «песок», холмы-стражи вокруг"),
    ("四神", "сышэнь", "четыре стража: 玄武 черепаха, 朱雀 птица, 青龍 дракон, 白虎 тигр"),
    ("暗水", "аньшуй", "«скрытая вода» — в трубах и под землёй"),
    ("玄空飛星", "сюанькун фэйсин", "«летящие звёзды сокровенного пространства» — расчётная школа"),
    ("虛水", "сюйшуй", "«мнимая вода» — дороги и искусственные водотоки"),
    ("坐 · 向", "цзо · сян", "«сидение» (тыл) · «обращение» (фасад)"),
    ("水", "шуй", "вода"),
)


def _visible_text(html: str) -> str:
    """Текст страницы без тегов и скриптов — для словаря «только встречающиеся знаки»."""
    import re as _re

    clean = _re.sub(r"<script.*?</script>|<style.*?</style>", " ", html, flags=_re.S)
    clean = _re.sub(r"<[^>]+>", " ", clean)
    return _re.sub(r"\s+", " ", clean)


def _road_rows(pack_dir: Path, pack: dict) -> dict:
    """Ближние дороги из near.geojson в 500 м: класс, расстояние, сторона, азимут."""
    path = pack_dir / "near.geojson"
    if not path.exists():
        return {"rows": [], "total": 0}
    site, orient = pack.get("site") or {}, pack.get("orientation") or {}
    lat0, lon0 = float(site.get("lat") or 0.0), float(site.get("lon") or 0.0)
    facing = float(orient.get("facing_true_deg") or 0.0)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                       # noqa: BLE001
        return {"rows": [], "total": 0}
    rows: list[dict] = []
    for f in data.get("features") or []:
        props = f.get("properties") or {}
        if props.get("kind") != "road":
            continue
        cls = str(props.get("class") or "дорога")
        # ревью #96: лаз/проход внутри здания — не дорога (Robbers' Tunnel — corridor)
        if cls == "corridor" or props.get("indoor") == "yes":
            continue
        if props.get("tunnel") and cls in {"footway", "path", "steps", "pedestrian", "corridor"}:
            continue
        geom = f.get("geometry") or {}
        lines: list[list[list[float]]] = []
        if geom.get("type") == "LineString":
            lines = [geom.get("coordinates") or []]
        elif geom.get("type") == "MultiLineString":
            lines = geom.get("coordinates") or []
        for line in lines:
            best: tuple[float, float] | None = None
            for lon, lat in line:
                d = _haversine_m(lat0, lon0, lat, lon)
                if best is None or d < best[0]:
                    best = (d, lon)
            if not best or best[0] > 500.0:
                continue
            lon = best[1]
            # азимут ближайшей точки
            lat_near = min(line, key=lambda pt: _haversine_m(lat0, lon0, pt[1], pt[0]))[1]
            az = (math.degrees(math.atan2(
                math.sin(math.radians(lon - lon0)) * math.cos(math.radians(lat_near)),
                math.cos(math.radians(lat0)) * math.sin(math.radians(lat_near))
                - math.sin(math.radians(lat0)) * math.cos(math.radians(lat_near))
                * math.cos(math.radians(lon - lon0)))) + 360.0) % 360.0
            rows.append({"kind": _road_class_ru(cls),
                         "name": props.get("name"), "m": round(best[0], 1),
                         "azimuth": round(az, 1), "rel_azimuth": round((az - facing) % 360.0, 1)})
    total = len(rows)
    rows.sort(key=lambda r: r["m"])
    seen: set[str] = set()
    out: list[dict] = []
    for r in rows:
        if r["kind"] in seen:
            continue
        seen.add(r["kind"])
        out.append(r)
    return {"rows": out[:12], "total": total}


def _artificial_rows(pack_dir: Path, pack: dict, *, radius_m: float = 2000.0,
                     min_height_m: float = 20.0) -> list[dict]:
    """Искусственные формы рядом: все постройки от 20 м в радиусе 2 км.

    Источник — buildings.geojson (высоты, догадок нет); здание-хозяин исключается.
    Расстояние — от точки участка до центра контура (как в built_forms).
    """
    site = pack.get("site") or {}
    lat0, lon0 = float(site.get("lat") or 0.0), float(site.get("lon") or 0.0)
    orient = pack.get("orientation") or {}
    facing = float(orient.get("facing_true_deg") or 0.0)
    bf = pack.get("built_forms") or {}
    host = (bf.get("host_building") or {}).get("osm_id")
    known: dict[str, dict] = {}
    for rows in (bf.get("by_side") or {}).values():
        for r in rows or []:
            if r.get("osm_id"):
                known[str(r["osm_id"])] = r
    path = pack_dir / "buildings.geojson"
    out: list[dict] = []
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:                                   # noqa: BLE001
            data = {}
        for f in data.get("features") or []:
            props = f.get("properties") or {}
            h = props.get("height_m")
            if h is None or float(h) < min_height_m:
                continue
            if host and props.get("osm_id") == host:
                continue
            geom = f.get("geometry") or {}
            coords = geom.get("coordinates") or []
            ring: list[list[float]] = []
            if geom.get("type") == "Polygon":
                ring = coords[0] if coords else []
            elif geom.get("type") == "MultiPolygon":
                ring = coords[0][0] if coords and coords[0] else []
            if not ring:
                continue
            row = known.get(str(props.get("osm_id")))
            if row is not None and row.get("dist_m") is not None:
                dist = float(row["dist_m"])       # то же расстояние, что в 3.7 (built_forms)
                az = float(row.get("azimuth_deg") or 0.0)
                name = row.get("name_ru") or row.get("name") or props.get("name_ru") or props.get("name") or "без названия"
            else:
                lon_c = sum(pt[0] for pt in ring) / len(ring)
                lat_c = sum(pt[1] for pt in ring) / len(ring)
                dist = _haversine_m(lat0, lon0, lat_c, lon_c)
                az = (math.degrees(math.atan2(
                    math.sin(math.radians(lon_c - lon0)) * math.cos(math.radians(lat_c)),
                    math.cos(math.radians(lat0)) * math.sin(math.radians(lat_c))
                    - math.sin(math.radians(lat0)) * math.cos(math.radians(lat_c))
                    * math.cos(math.radians(lon_c - lon0)))) + 360.0) % 360.0
                name = props.get("name_ru") or props.get("name") or "без названия"
            if dist > radius_m:
                continue
            side = SIDE8[int(((az + 22.5) % 360.0) // 45.0)]
            out.append({"name": name, "m": round(dist, 1), "height_m": float(h),
                        "side": side, "azimuth": round(az, 1)})
    if not out:
        # запасной путь: старые пакеты без buildings.geojson
        for side_name, rows in ((pack.get("built_forms") or {}).get("by_side") or {}).items():
            for r in rows or []:
                if r.get("height_m") is None or float(r["height_m"]) < min_height_m:
                    continue
                if (r.get("dist_m") or 0) > radius_m:
                    continue
                az = r.get("azimuth_deg")
                if az is None:
                    az = (facing + {"back": 180.0, "front": 0.0, "left": -90.0, "right": 90.0}.get(side_name, 0.0)) % 360.0
                out.append({"name": r.get("name_ru") or r.get("name") or "без названия",
                            "m": float(r["dist_m"]), "height_m": float(r["height_m"]),
                            "side": SIDE8[int(((float(az) % 360.0 + 22.5) % 360.0) // 45.0)],
                            "azimuth": float(az)})
    out.sort(key=lambda r: (-r["height_m"], r["m"]))
    return out[:20]


def _sec_time(tb: TextBook, _pack: dict) -> str:
    then, now = tb.get_list("time.then"), tb.get_list("time.now")
    parts: list[str] = []
    if then or now:
        rows = []
        for i in range(max(len(then), len(now))):
            rows.append([then[i] if i < len(then) else "—", now[i] if i < len(now) else "—"])
        parts.append(_table(["Эпоха постройки", "Сейчас"], rows))
    for key, title in (("time.water_epoch", "Вода по ландшафту эпохи"),
                       ("time.water_now", "Вода сегодня"),
                       ("time.applicability", "Применимость метода")):
        text = tb.get(key)
        if text:
            parts.append(f"<h3>{_esc(title)}</h3><p>{text}</p>")
    lead = tb.get("time.lead")
    if lead:
        parts.insert(0, f'<p class="lead">{lead}</p>')
    return "".join(parts)


def _sec_recommendations(tb: TextBook, _pack: dict) -> str:
    parts: list[str] = []
    zone = tb.get("zoning")
    if zone:
        parts.append(f"<h3>Зонирование</h3><p>{zone}</p>")
    reco = tb.get("recommendations")
    if reco:
        parts.append(f"<h3>Рекомендации</h3><p>{reco}</p>")
    note = tb.get("recommendations.note")
    if note:
        parts.append(f'<p class="meta">{note}</p>')
    return "".join(parts)


def _sec_dictionary(visible: str) -> str:
    rows = []
    for term, reading, meaning in GLOSSARY:
        keys = [k.strip() for k in term.split("·")]
        if any(k and k in visible for k in keys):
            rows.append([f'<span class="zh">{_esc(term)}</span>', _esc(reading), _esc(meaning)])
    if not rows:
        return ""
    return _table(["Знак", "Чтение", "Перевод"], rows)


def build(pack_dir: str | Path, out_dir: str | Path, *, text: str | Path | None = None,
          dossier: str | Path | None = None, pdf: bool = False,
          view3d: bool = False, figures: bool = True) -> dict:
    """Собрать отчёт. Возвращает содержимое report.json."""
    pack_dir, out_dir = Path(pack_dir), Path(out_dir)
    pack_path = pack_dir / "site_pack.json"
    if not pack_path.exists():
        raise ReportError(f"нет пакета: {pack_path}")
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # крупная вода за кольцом 8 км (Нил) — из water25.geojson, если он есть
    pack["wide_water"] = wide_water(pack_dir, pack)
    # ближние дороги (虛水) — из near.geojson; искусственные формы — из built_forms
    road_info = _road_rows(pack_dir, pack)
    pack["_roads"] = road_info["rows"]
    pack["_roads_total"] = road_info["total"]
    pack["_artificial"] = _artificial_rows(pack_dir, pack)

    # профили по осям (блок А): полные данные с линией — из profiles.json, если посчитаны
    prof_path = pack_dir / "profiles.json"
    if prof_path.exists():
        try:
            pack["_profiles"] = json.loads(prof_path.read_text(encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            pack["_profiles"] = pack.get("profiles")
    elif pack.get("profiles"):
        pack["_profiles"] = pack["profiles"]

    # досье: файлы перечисляются в report.json, текст попадает в приложения
    dossier_info = None
    if dossier:
        dpath = Path(dossier)
        if not dpath.is_dir():
            raise ReportError(f"нет папки досье: {dpath}")
        dossier_info = {"path": str(dpath),
                        "files": sorted(p.name for p in dpath.iterdir())}
        pack["_dossier"] = [(f.name, f.read_text(encoding="utf-8"))
                            for f in sorted(dpath.iterdir()) if f.suffix in (".md", ".txt")]

    ctx = flatten(pack)
    # производные числа для текста: вода по видам (ближайшая и число объектов)
    water = pack.get("water") or []
    ctx["water.count"] = str(len(water))
    for kind in {str(w.get("kind")) for w in water}:
        near = [w.get("nearest_m") for w in water if w.get("kind") == kind and w.get("nearest_m") is not None]
        if near:
            ctx[f"water.near.{kind}_m"] = str(round(min(near)))
        ctx[f"water.count.{kind}"] = str(sum(1 for w in water if w.get("kind") == kind))
    tb = TextBook(None, ctx)
    text_info: dict | None = None
    if text:
        text_path = Path(text)
        if not text_path.exists():
            raise ReportError(f"нет файла текста: {text_path}")
        raw = yaml.safe_load(text_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ReportError(f"text.yaml: ожидался словарь «ключ раздела → текст», {text_path}")
        claims = raw.pop("claims", None) or {}
        for path_key, want in claims.items():
            got = ctx.get(str(path_key))
            if got is None:
                raise ReportError(f"text.yaml: claims ссылается на путь {{ {path_key} }}, "
                                  "которого в пакете нет")
            if not _claims_match(got, want):
                raise ReportError(
                    "text.yaml расходится с пакетом: claims." + str(path_key) +
                    f" = {want!r}, а в пакете {path_key} = «{got}». "
                    "Текст собран под другое описание объекта — сборка остановлена")
        tb = TextBook(raw, ctx)
        text_info = {"path": str(text_path), "sha256": _sha256(text_path)}

    title = tb.get("title") or pack_dir.name
    meta = tb.get("meta") or ""

    renderers = {
        "verdict": ("Вывод", _sec_verdict), "object": ("Объект", _sec_object),
        "method": ("Данные и метод", _sec_method), "form": ("Форма 形勢", _sec_form),
        "water": ("Вода 水", _sec_water),
        "time": ("Время: ландшафт тогда и сейчас", _sec_time),
        "liqi": ("Расчёт 理氣", _sec_liqi),
        "microclimate": ("Микроклимат", _sec_microclimate),
        "recommendations": ("Для эксплуатируемых объектов: зонирование и рекомендации", _sec_recommendations),
        "limits": ("Ограничения", _sec_limits), "todo": ("Что уточнить", _sec_todo),
        "appendix": ("Приложения", _sec_appendix),
    }
    notes: list[str] = []
    fonts_ok = _fonts(out_dir, notes)

    figs = _figures(pack_dir, out_dir, pack, figures)
    fig_html = {}
    for f in figs:
        if f.get("built") and f.get("svg"):
            cap = f.get("caption") or ""
            fig_html[f["id"]] = _figure(f["id"], f["title"], f["svg"], cap,
                                        {k: v for k, v in f.items() if k != "svg"})

    # 3D-вид: собираем рядом с отчётом; не собрался — отчёт без ссылки, причина в report.json
    if view3d:
        try:
            from .. import view3d as view3d_mod
            v3d_info = view3d_mod.build(pack_dir, out_dir / "view3d.html")
            v3d = {"built": True, "path": "view3d.html", "bytes": v3d_info.get("bytes"),
                   "under_10mb": v3d_info.get("under_10mb")}
        except Exception as exc:                           # noqa: BLE001
            v3d = {"built": False, "reason": f"3D-вид не собрался: {exc}"}
    else:
        v3d = {"built": False, "reason": "3D-вид не собирался (--no-view3d или view3d=False)"}

    parts: list[str] = []
    link_3d = ('<p class="meta"><a href="view3d.html">Посмотреть место в 3D</a></p>'
               if v3d.get("built") else "")
    head = (f'<p class="meta">vector-geo-site · отчёт по объекту · шаблон {TEMPLATE_VERSION}</p>'
            f"<h1>{_esc(title)}</h1>"
            + (f'<p class="meta">{meta}</p>' if meta else "") + link_3d)

    has_verdict = any(str(k).startswith("verdict") for k in tb.data)
    has_time = any(str(k).startswith("time.") for k in tb.data)
    has_reco = bool(tb.get("zoning") or tb.get("recommendations"))
    historical = bool(pack.get("_dossier")) or has_time
    missing_notes: list[str] = []
    if not has_verdict:
        missing_notes.append("Вывод: сильные и слабые стороны — текст в text.yaml не заполнен")
    if historical and not has_time:
        missing_notes.append("Время: ландшафт тогда и сейчас — текст в text.yaml не заполнен")
    if not has_reco:
        missing_notes.append("Рекомендации и зонирование — текст в text.yaml не заполнен")
    if not tb.get("liqi"):
        missing_notes.append("Расчёт 理氣 — текст в text.yaml не заполнен")
    if pack.get("_roads") and not tb.get("roads"):
        missing_notes.append("Дороги (虛水) — текст в text.yaml не заполнен")
    if pack.get("_artificial") and not tb.get("artificial"):
        missing_notes.append("Искусственные формы рядом — текст в text.yaml не заполнен")
    if tb.empty:
        missing_notes.insert(0, "Тексты выводов не заданы (text.yaml не передан): в отчёте только измерения")

    verdict_html = _sec_verdict(tb, pack) if has_verdict else ""
    parts.append(_page(head + (f"<h2>Вывод</h2>{verdict_html}" if verdict_html else "")
                       + fig_html.get("map-landscape", "")))
    rendered_sections: list[str] = ["verdict"] if has_verdict else []
    number = 0
    for sid in SECTION_ORDER[1:]:
        label, fn = renderers[sid]
        if sid == "time" and not has_time:
            continue
        if sid == "recommendations" and not has_reco:
            continue
        extra = ""
        if sid == "form":
            extra = (fig_html.get("rings", "") + fig_html.get("guards", "")
                     + fig_html.get("map-near", "") + fig_html.get("rose24", "") + fig_html.get("horizon", ""))
        if sid == "microclimate":
            extra = fig_html.get("sun", "") + fig_html.get("wind", "")
        content = fn(tb, pack, missing_notes) if sid == "todo" else fn(tb, pack)
        if not content:
            continue
        if sid == "appendix":
            heading = label
        else:
            number += 1
            heading = f"{number}. {label}"
        parts.append(_page(f"<h2>{_esc(heading)}</h2>" + content + extra))
        rendered_sections.append(sid)
    missing = "".join(
        f'<p class="meta">рисунок «{_esc(f["title"])}» не построен: {_esc(f.get("reason") or "—")}</p>'
        for f in figs if not f.get("built"))
    if missing:
        parts.append(_page(f"<h2>Рисунки</h2>{missing}"))
    if dict_html := _sec_dictionary(_visible_text("".join(parts))):
        parts.append(_page(f"<h2>Приложение Г. Словарь</h2>{dict_html}"))
        rendered_sections.append("dictionary")

    style = (Path(__file__).with_name("style.css")).read_text(encoding="utf-8")
    fonts_link = '<link rel="stylesheet" href="fonts/fonts.css">' if fonts_ok else ""
    slider_js = """<script>
document.querySelectorAll('input.prof-pos').forEach(function(el){
  var data = JSON.parse(el.getAttribute('data-profile') || '[]');
  var out = document.getElementById(el.getAttribute('data-target'));
  function show(){
    var i = parseInt(el.value, 10);
    if (!data.length || !out) { return; }
    var d = data[i][0], r = data[i][1];
    var ref = el.getAttribute('data-ref');
    out.textContent = 'положение ' + Math.round(d) + ' м, высота ' +
      (r === null || ref === null ? 'нет данных' : (parseFloat(ref) + r).toFixed(1) + ' м') +
      ', разница с точкой ' + (r === null ? '—' : (r > 0 ? '+' : '') + r.toFixed(1) + ' м');
  }
  el.addEventListener('input', show); show();
});
</script>
"""
    html = (
        "<!DOCTYPE html>\n<html lang=\"ru\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{_esc(title)}</title>\n{fonts_link}\n<style>\n{style}</style>\n</head>\n"
        f"<body>\n<main id=\"doc\">\n" + "\n".join(parts) +
        f"\n</main>\n{slider_js}<footer class=\"meta\">шаблон {TEMPLATE_VERSION} · vector-geo-site</footer>\n"
        "</body>\n</html>\n")
    html_path = out_dir / "report.html"
    html_path.write_text(html, encoding="utf-8")

    pdf_info = _pdf(out_dir, html_path) if pdf else {"built": False, "reason": "ключ --pdf не задан"}
    report = {
        "template": TEMPLATE_VERSION,
        "pack": {"dir": str(pack_dir), "sha256": _sha256(pack_path)},
        "text": text_info,
        "dossier": dossier_info,
        "sections": rendered_sections,
        "figures": [{k: v for k, v in f.items() if k != "svg"} for f in figs],
        "pdf": pdf_info, "view3d": v3d, "fonts": fonts_ok, "notes": notes,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report
