"""Заполнить таблицу воды в эталоне: сторона и течение из пакета (R6.1).

Три строки, которые в макете стояли с пометкой «нет в пакете», получают значения
из `site_pack.json` и `water.geojson`:

* сторона — по азимуту ближайшей точки водотока относительно фасада (8 румбов);
* течение — по порядку точек OSM: совпадает с направлением на участок → 來水 (к точке),
  противоположно → 去水 (от точки). Уверенность низкая: OSM не гарантирует порядок узлов,
  и это подписано в таблице.

Скрипт идемпотентен: повторный запуск даёт тот же результат.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

SIDES = ["спереди", "спереди справа", "справа", "сзади справа",
         "сзади", "сзади слева", "слева", "спереди слева"]
DIRS = ["С", "СВ", "В", "ЮВ", "Ю", "ЮЗ", "З", "СЗ"]

# строка таблицы → как искать водоток в пакете
ROWS = [
    {"label": "Теръат-эль-Мансурия", "suffix": " (под землёй)", "name": "ترعة المنصورية",
     "kind": "culvert", "note": "скрытая вода 暗水"},
    {"label": "Бахр-эль-Либини", "suffix": "", "name": "Bahr el Libeini",
     "kind": "river", "note": "канал (в OSM как река)"},
    {"label": "Теръат-эль-Мариутия", "suffix": "", "name": "ترعة المريوطية",
     "kind": "lake", "note": "канал"},
]


def nearest_point(site: tuple[float, float], coords: list) -> tuple[int, float, float]:
    lat0, lon0 = site
    k = 111_320.0
    best_i, best_d = 0, float("inf")
    for i, c in enumerate(coords):
        dx = (c[0] - lon0) * k * math.cos(math.radians(lat0))
        dy = (c[1] - lat0) * k
        d = math.hypot(dx, dy)
        if d < best_d:
            best_i, best_d = i, d
    az = (math.degrees(math.atan2((coords[best_i][0] - lon0) * math.cos(math.radians(lat0)),
                                  coords[best_i][1] - lat0)) + 360) % 360
    return best_i, best_d, az


def describe(site, facing, coords, closed: bool) -> dict:
    i, dist, az = nearest_point(site, coords)
    side = SIDES[int((((az - facing) % 360) + 22.5) % 360 // 45)]
    out = {"dist_m": dist, "azimuth": az, "side": side, "flow": None, "flow_head": None}
    if closed or len(coords) < 3:
        return out
    j0, j1 = max(0, i - 1), min(len(coords) - 1, i + 1)
    (x0, y0), (x1, y1) = coords[j0], coords[j1]
    vx = (x1 - x0) * math.cos(math.radians(site[0]))
    vy = y1 - y0
    tx = (site[1] - coords[i][0]) * math.cos(math.radians(site[0]))
    ty = site[0] - coords[i][1]
    toward = vx * tx + vy * ty > 0
    out["flow"] = "к точке · 來水" if toward else "от точки · 去水"
    out["flow_head"] = DIRS[int(((math.degrees(math.atan2(vy, vx)) + 22.5) % 360) // 45)]
    return out


def main(argv: list[str]) -> int:
    repo = Path(__file__).resolve().parents[1]
    pack_dir = Path(argv[1]) if len(argv) > 1 else repo / "out" / "giza-khufu-north"
    html_path = Path(argv[2]) if len(argv) > 2 else repo / "docs" / "etalon" / "index.html"

    pack = json.loads((pack_dir / "site_pack.json").read_text(encoding="utf-8"))
    site = (pack["site"]["lat"], pack["site"]["lon"])
    facing = float((pack.get("orientation") or {}).get("facing_true_deg") or 0.0)
    water = json.loads((pack_dir / "water.geojson").read_text(encoding="utf-8"))

    found = {}
    for row in ROWS:
        for f in water["features"]:
            props = f.get("properties") or {}
            if (props.get("name") or "").strip() != row["name"] or props.get("kind") != row["kind"]:
                continue
            geom = f["geometry"]
            coords = geom["coordinates"]
            closed = geom["type"] == "Polygon"
            if closed:
                coords = coords[0]
            found[row["name"]] = describe(site, facing, coords, closed)
            break

    html = html_path.read_text(encoding="utf-8")
    changed = 0
    for row in ROWS:
        info = found.get(row["name"])
        if not info:
            print(f"нет в пакете: {row['name']}", file=sys.stderr)
            continue
        cells = f'<td>{row["label"]}{row["suffix"]}</td><td class="n">{info["dist_m"]:.0f} м</td>' \
                f'<td>{info["side"]}</td><td>{info["flow"] or "стоячая вода"}' \
                f'<span class="c cI">О</span></td><td>{row["note"]} <span class="c cI">И</span></td>'
        # заменяем всю строку таблицы, где первая ячейка — старое название
        old_names = {"Теръат-эль-Мансурия": ("Подземный канал", "Теръат-эль-Мансурия"),
                     "Бахр-эль-Либини": ("Bahr el Libeini", "Бахр-эль-Либини"),
                     "Теръат-эль-Мариутия": ("Канал Мариутия", "Теръат-эль-Мариутия")}
        pattern = re.compile(
            r"<tr><td>(?:" + "|".join(re.escape(n) for n in old_names[row["label"]]) + r")"
            r"(?:[^<]*)?</td>.*?</tr>", re.S)
        new_row = f"<tr>{cells}</tr>"
        html, n = pattern.subn(new_row, html, count=1)
        changed += n
        if not n:
            print(f"строка не найдена: {row['label']}", file=sys.stderr)

    # подпись под таблицей: объясняем источник и уверенность
    note_old = re.compile(r'<p class="meta">Три строки с пометкой «нет в пакете».*?</p>', re.S)
    note_new = ('<p class="meta">Сторона — по азимуту ближайшей точки водотока относительно фасада '
                '(8 румбов, поле <code>water[].nearest_azimuth_deg</code>). Течение — по порядку точек '
                'линии OSM: совпадает с направлением на участок — 來水, противоположно — 去水 '
                '(<span class="c cI">О</span> — оценка, OSM не гарантирует порядок узлов). '
                'Числа пересчитываются <code>scripts/etalon_water.py</code> из пакета.</p>')
    html, note_n = note_old.subn(note_new, html, count=1)

    html_path.write_text(html, encoding="utf-8")
    for row in ROWS:
        info = found.get(row["name"])
        if info:
            print(f'{row["label"]}: {info["dist_m"]:.0f} м, {info["side"]}, '
                  f'{info["flow"] or "стоячая вода"}, OSM на {info["flow_head"] or "—"}')
    print(f"строк заменено: {changed}, подпись под таблицей: {note_n}")
    return 0 if changed == len(ROWS) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
