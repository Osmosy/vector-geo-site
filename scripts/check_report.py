"""Проверка вёрстки карт и эталона: подписи, рамка, внешние ссылки, шрифты (R6.9, R7).

Читает SVG (или HTML с встроенными SVG) как текст и считает геометрию так же,
как ``cartography.Labeler``: ширина = 0.55 em на латиницу, 1.0 em на иероглиф.

Проверяет:

* пересечения рамок подписей между собой (пара «кто с кем»);
* выход подписи за рамку карты (по ``clipPath id="plot…"``);
* совпадение рамки, области обрезки и отмывки рельефа (иначе карта обрезана уже кадра);
* уникальность id внутри ``<defs>``: две карты в одном HTML делят пространство id,
  и ``url(#plot)`` из второй карты попадает на первую;
* внешние ссылки (отчёт должен открываться без сети);
* покрытие иероглифов локальным подмножеством шрифта.

Запуск: ``python scripts/check_report.py docs/etalon/index.html``.
Код выхода 1 — есть замечания, 0 — чисто.
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

SVG_NS = "{http://www.w3.org/2000/svg}"
CJK = re.compile(r"[\u2e80-\u9fff\uff00-\uffef]")
EXTERNAL = re.compile(r"https?://(?!www\.w3\.org/)[^\s\"'<>)]+")
DEF_TAGS = ("clipPath", "marker", "pattern", "linearGradient", "radialGradient", "filter")


def text_width(text: str, size: float) -> float:
    cjk = len(CJK.findall(text))
    return (len(text) - cjk) * size * 0.55 + cjk * size


def parse_size(value: str | None, default: float = 15.0) -> float:
    try:
        return float(str(value).replace("px", ""))
    except (TypeError, ValueError):
        return default


def svg_blocks(source: str) -> list[str]:
    if "<svg" not in source:
        return []
    return re.findall(r"<svg\b.*?</svg>", source, flags=re.S)


def labels_of(svg: str) -> tuple[list[dict], tuple[float, float, float, float] | None]:
    """Подписи с оценёнными рамками и рамка карты (из ``clipPath id="plot…"``)."""
    root = ET.fromstring(svg)
    plot = None
    for clip in root.iter(f"{SVG_NS}clipPath"):
        if (clip.get("id") or "").startswith("plot"):
            for rect in clip.iter(f"{SVG_NS}rect"):
                x, y = float(rect.get("x", 0)), float(rect.get("y", 0))
                plot = (x, y, x + float(rect.get("width", 0)), y + float(rect.get("height", 0)))
    out: list[dict] = []
    for node in root.iter(f"{SVG_NS}text"):
        text = "".join(node.itertext()).strip()
        if not text:
            continue
        size = parse_size(node.get("font-size"))
        try:
            x, y = float(node.get("x", 0)), float(node.get("y", 0))
        except ValueError:
            continue
        anchor = node.get("text-anchor", "start")
        w = text_width(text, size)
        left = x if anchor == "start" else x - w / 2 if anchor == "middle" else x - w
        out.append({"text": text, "box": (left, y - size * 0.78, left + w, y + size * 0.22),
                    "size": size, "colour": node.get("fill")})
    return out, plot


def find_collisions(labels: list[dict], plot, *, pad: float = 0.0) -> dict:
    clashes, outside_plot = [], []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            if not (a["box"][2] + pad < b["box"][0] or a["box"][0] - pad > b["box"][2]
                    or a["box"][3] + pad < b["box"][1] or a["box"][1] - pad > b["box"][3]):
                clashes.append((a["text"], b["text"]))
        if plot:
            x0, y0, x1, y1 = plot
            b = a["box"]
            inside = b[0] >= x0 - 1 and b[3] <= y1 + 1 and b[1] >= y0 - 1 and b[2] <= x1 + 1
            fully_out = b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1
            # вне рамки по замыслу (легенда, врезка, линейка) — не замечание;
            # замечание — подпись, которая пересекает границу рамки
            if not inside and not fully_out:
                outside_plot.append(a["text"])
    return {"labels": len(labels), "clashes": clashes, "outside_plot": outside_plot}


def frame_problems(svg: str) -> list[str]:
    """Рамка и обрезка обязаны совпадать, а отмывка — покрывать обрезку.

    `dtm.grid` даёт запас 2 %: растр ставится по своему настоящему размеру (без сжатия в
    рамку; иначе холм в 5 км вставал на 4,90 км), лишнее сверх рамки срезает clip-path.
    Поэтому отмывка должна быть не меньше рамки, а не равна ей.
    """
    root = ET.fromstring(svg)
    clip_rect = None
    for clip in root.iter(f"{SVG_NS}clipPath"):
        if (clip.get("id") or "").startswith("plot"):
            for rect in clip.iter(f"{SVG_NS}rect"):
                clip_rect = tuple(round(float(rect.get(k, 0)), 1)
                                  for k in ("x", "y", "width", "height"))
    frame_rects = [tuple(round(float(r.get(k, 0)), 1) for k in ("x", "y", "width", "height"))
                   for r in root.iter(f"{SVG_NS}rect")
                   if r.get("fill") == "none" and (r.get("stroke") or "").lower() == "#c9bda8"]
    # только отмывка основной карты: у врезки своя область обрезки
    image_rects = [tuple(round(float(i.get(k, 0)), 1) for k in ("x", "y", "width", "height"))
                   for i in root.iter(f"{SVG_NS}image")
                   if "plot" in (i.get("clip-path") or "")]
    out = []
    if clip_rect is None:
        return out                      # схема без карты: clipPath не нужен
    for rect in frame_rects:
        if rect != clip_rect:
            out.append(f"рамка {rect} ≠ обрезка {clip_rect}")
    cx, cy, cw, ch = clip_rect
    for rect in image_rects:
        x, y, w, h = rect
        covers = (x <= cx + 0.5 and y <= cy + 0.5
                  and x + w >= cx + cw - 0.5 and y + h >= cy + ch - 0.5)
        if not covers:
            out.append(f"отмывка {rect} не покрывает обрезку {clip_rect}")
    return out


def duplicate_ids(blocks: list[str]) -> list[str]:
    """id внутри <defs> уникален на документ: две карты не должны ссылаться
    на один и тот же clipPath/marker."""
    seen: Counter[str] = Counter()
    refs: set[str] = set()
    for block in blocks:
        refs |= set(re.findall(r"url\(#([^)]+)\)", block))
        root = ET.fromstring(block)
        for tag in DEF_TAGS:
            for node in root.iter(f"{SVG_NS}{tag}"):
                node_id = node.get("id")
                if node_id:
                    seen[node_id] += 1
    return [f"id={i} встречается {n} раз" for i, n in seen.items() if n > 1 and i in refs]


def external_links(source: str) -> list[str]:
    urls = []
    for url in EXTERNAL.findall(source):
        if url.startswith(("http://www.w3.org", "https://www.w3.org")):
            continue
        urls.append(url)
    return sorted(set(urls))


def cjk_missing(source: str, font: Path) -> list[str]:
    """Иероглифы документа, которых нет в подмножестве шрифта, выйдут «тофу».

    Чтение woff2 требует fontTools + brotli (extra ``report``). Если их нет,
    это не дефект отчёта, а незакрытая зависимость — говорим об этом прямо,
    а не роняем проверку трассировкой.
    """
    if not font.exists():
        return []
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        print("  шрифт: пропущено — нет fontTools/brotli "
              "(pip install -e '.[report]')", file=sys.stderr)
        return []
    best = None
    try:
        best = TTFont(font).getBestCmap() or {}
    except Exception as exc:        # woff2 распаковывает brotli; без него чтение падает
        print(f"  шрифт: пропущено — {exc} (pip install -e '.[report]')", file=sys.stderr)
        return []
    cmap = set(best)
    used = {ch for ch in source if CJK.match(ch)}
    return sorted(ch for ch in used if ord(ch) not in cmap)


FACADE_ROW = re.compile(r"<td>Фасад</td><td[^>]*>\s*([\u2212\-]?\d+(?:,\d+)?)°")
SPIRIT_ROW = re.compile(r"<td>(тыл|фасад|лев|прав)[^<]*</td><td[^>]*>\s*([\u2212\-]?\d+(?:,\d+)?) м")
TEXT_WORDS = {
    "слева": "лев", "справа": "прав", "сзади": "тыл", "перед фасадом": "фасад",
}


def _num(text: str) -> float:
    return float(text.replace("\u2212", "-").replace(",", "."))


def text_table_conflicts(source: str) -> list[str]:
    """Числа в тексте против таблиц: фасад и четыре стража (R1.2, R6.11).

    Ищет в тексте «фасад N°» и «слева … подъём X м», сверяет с таблицей «Объект»
    и «Четыре стража». Расхождение — замечание, а не молчаливый отчёт.
    """
    plain = re.sub(r"<[^>]+>", " ", re.sub(r"<svg\b.*?</svg>", " ", source, flags=re.S))
    plain = re.sub(r"\s+", " ", plain)
    out: list[str] = []
    facade = FACADE_ROW.search(source)
    if facade:
        want = _num(facade.group(1))
        for hit in re.findall(r"фасад\s+([\u2212\-]?\d+(?:,\d+)?)°", plain, flags=re.I):
            if abs(_num(hit) - want) > 0.051:
                out.append(f"текст: фасад {hit}°, таблица: {facade.group(1)}°")
    rows = {name: _num(val) for name, val in SPIRIT_ROW.findall(source)}
    for word, key in TEXT_WORDS.items():
        if key not in rows:
            continue
        for m in re.finditer(word + r"[^.]{0,80}?подъём\s+([\u2212\-]?\d+(?:,\d+)?) м", plain, flags=re.I):
            if abs(_num(m.group(1)) - rows[key]) > 0.051:
                out.append(f"текст: {word} подъём {m.group(1)} м, таблица ({key}): {rows[key]:g} м")
    return out


def main(argv: list[str]) -> int:
    path = Path(argv[1] if len(argv) > 1 else "docs/etalon/index.html")
    if not path.exists():
        print(f"нет файла: {path}", file=sys.stderr)
        return 2
    source = path.read_text(encoding="utf-8")
    blocks = svg_blocks(source)
    if not blocks:
        print(f"{path.name}: SVG не найден", file=sys.stderr)
        return 2
    bad = 0
    print(f"{path.name}: SVG-блоков {len(blocks)}")
    for i, block in enumerate(blocks, 1):
        labels, plot = labels_of(block)
        res = find_collisions(labels, plot)
        frames = frame_problems(block)
        status = "чисто" if not res["clashes"] and not res["outside_plot"] and not frames else "ЕСТЬ ЗАМЕЧАНИЯ"
        print(f"  карта {i}: подписей {res['labels']}, наложений {len(res['clashes'])}, "
              f"вне рамки {len(res['outside_plot'])}, рамка {'ok' if not frames else 'НЕ СОВПАЛА'} — {status}")
        for a, b in res["clashes"][:10]:
            print(f"    ✗ «{a}» ↔ «{b}»")
        for t in res["outside_plot"][:10]:
            print(f"    ✗ вне рамки: «{t}»")
        for t in frames[:4]:
            print(f"    ✗ {t}")
        bad += len(res["clashes"]) + len(res["outside_plot"]) + len(frames)

    conflicts = text_table_conflicts(source) if path.suffix.lower() in (".html", ".htm") else []
    print(f"  текст против таблиц: {'чисто' if not conflicts else 'РАСХОЖДЕНИЕ'}")
    for c in conflicts[:6]:
        print(f"    ✗ {c}")
    bad += len(conflicts)

    dup = duplicate_ids(blocks)
    is_html = path.suffix.lower() in (".html", ".htm")
    ext = external_links(source) if is_html else []
    missing = cjk_missing(source, path.parent / "fonts" / "noto-serif-sc-400.woff2") if is_html else []
    print(f"  id в <defs>: {'уникальны' if not dup else 'ДУБЛИ'}")
    for d in dup[:6]:
        print(f"    ✗ {d}")
    print(f"  внешние ссылки: {len(ext)}" + ("" if not ext else " — " + ", ".join(ext[:4])))
    if missing:
        print(f"  иероглифов вне шрифта: {len(missing)} — {''.join(missing[:20])}")
    bad += len(dup) + len(ext) + len(missing)
    print("  итог:", "чисто" if not bad else f"замечаний {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
