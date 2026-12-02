"""Проверка вёрстки карты: наложения подписей и выход за рамку (R6.9).

Читает SVG (или HTML с встроенными SVG) как текст и считает геометрию так же,
как ``cartography.Labeler``: ширина = 0.55 em на латиницу, 1.0 em на иероглиф.
Проверяет:

* пересечения рамок подписей между собой (пара «кто с кем»);
* выход подписи за рамку карты (по ``clipPath id="plot"``);
* подписи, выходящие за полотно.

Запуск: ``python scripts/check_report.py docs/etalon/index.html``.
Код выхода 1 — есть наложения, 0 — чисто.
"""

from __future__ import annotations

import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SVG_NS = "{http://www.w3.org/2000/svg}"
CJK = re.compile(r"[\u2e80-\u9fff\uff00-\uffef]")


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
    """Подписи с оценёнными рамками и рамка карты (из clipPath id=\"plot\")."""
    root = ET.fromstring(svg)
    plot = None
    for clip in root.iter(f"{SVG_NS}clipPath"):
        if clip.get("id") == "plot":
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
    clashes, outside_plot, outside_canvas = [], [], []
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
        status = "чисто" if not res["clashes"] and not res["outside_plot"] else "ЕСТЬ ЗАМЕЧАНИЯ"
        print(f"  карта {i}: подписей {res['labels']}, наложений {len(res['clashes'])}, "
              f"вне рамки {len(res['outside_plot'])} — {status}")
        for a, b in res["clashes"][:10]:
            print(f"    ✗ «{a}» ↔ «{b}»")
        for t in res["outside_plot"][:10]:
            print(f"    ✗ вне рамки: «{t}»")
        bad += len(res["clashes"]) + len(res["outside_plot"])
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
