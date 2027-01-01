"""Рисунок и таблица профилей по осям (блок А, А5) для отчёта."""

from __future__ import annotations

import json
from typing import Any


WIDTH = 900
HEIGHT = 230
PAD_L, PAD_R, PAD_T, PAD_B = 58, 58, 26, 40


def _esc(text) -> str:
    from .build import _esc as esc
    return esc(text)


def _num(value, digits: int = 1) -> str:
    from .build import _num as num
    return num(value, digits)


def _scale_label(entry: dict, relief: float | None = None) -> str:
    """Вертикальное увеличение: подписывается на рисунке («×10»).

    `relief` — общий перепад для осей одной длины: у «тыл — фасад» и «Дракон — Тигр»
    одного масштаба вертикальное увеличение должно быть одинаковым.
    """
    half_m = entry.get("half_km", 2.0) * 1000
    plot_w = WIDTH - PAD_L - PAD_R
    plot_h = HEIGHT - PAD_T - PAD_B
    relief = relief or entry.get("relief_m") or 1.0
    real_ratio = relief / (2 * half_m)
    drawn_ratio = plot_h / plot_w
    x = drawn_ratio / real_ratio if real_ratio > 0 else 1.0
    return f"×{x:.0f}" if x >= 1 else f"×{x:.1f}"


def axis_svg(entry: dict, relief: float | None = None, *, reference: float | None = None,
             point: float | None = None) -> str:
    """Профиль одной оси: линия земли, точка 穴, вода, подписи сторон и масштаб.

    `relief` — общий перепад осей одной длины: он идёт в `span`, по которому считается `py`,
    поэтому пикселей на метр у обеих осей одинаково, а не только подпись масштаба.
    """
    profile = entry.get("_profile") or []
    if not profile:
        return ""
    half_m = entry.get("half_km", 2.0) * 1000
    rels = [r for _, r in profile if r is not None] or [0.0]
    lo, hi = min(rels + [0.0]), max(rels + [0.0])
    span = max(hi - lo, float(relief or 0.0), 1e-6)
    plot_w, plot_h = WIDTH - PAD_L - PAD_R, HEIGHT - PAD_T - PAD_B

    def px(d: float) -> float:
        return PAD_L + (d + half_m) / (2 * half_m) * plot_w

    def py(rel: float) -> float:
        return PAD_T + (hi - rel) / span * plot_h

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
             f'width="{WIDTH}" height="{HEIGHT}" font-family="DejaVu Sans, Arial, sans-serif" '
             f'role="img" aria-label="Профиль {_esc(entry.get("id"))}">',
             f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#fffdf7"/>']
    # нулевая линия и линия земли (с разрывами)
    parts.append(f'<line x1="{PAD_L}" y1="{py(0):.1f}" x2="{WIDTH - PAD_R}" y2="{py(0):.1f}" '
                 'stroke="#c9bda8" stroke-width="1"/>')
    seg: list[str] = []
    for d, rel in profile:
        if rel is None:
            if len(seg) > 1:
                parts.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="#8a6d3b" stroke-width="1.6"/>')
            seg = []
        else:
            seg.append(f"{px(d):.1f},{py(rel):.1f}")
    if len(seg) > 1:
        parts.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="#8a6d3b" stroke-width="1.6"/>')

    # точка 穴
    parts.append(f'<line x1="{px(0):.1f}" y1="{PAD_T}" x2="{px(0):.1f}" y2="{HEIGHT - PAD_B}" '
                 'stroke="#1b1e22" stroke-width="1" stroke-dasharray="3 3"/>')
    parts.append(f'<circle cx="{px(0):.1f}" cy="{py(0):.1f}" r="3.2" fill="#1b1e22"/>')

    # вода на линии: подписываем ближайшие, ряд выбирается без наложения на уже подписанное
    placed: list[tuple[float, float, float]] = []
    for c in entry.get("crossings") or []:
        d = c.get("dist_m") or 0
        sign = -1 if c.get("side") in ("back", "left") else 1
        x = px(sign * d)
        parts.append(f'<line x1="{x:.1f}" y1="{PAD_T}" x2="{x:.1f}" y2="{HEIGHT - PAD_B}" '
                     'stroke="#1f5f9e" stroke-width="1.2"/>')
        text = f'\u2068{(c.get("name") or "вода")[:18]}\u2069 — {round(d)} м'
        width = sum(10.0 if ord(ch) > 0x2E80 else 5.5 for ch in text)
        x0, x1 = x + 3, x + 3 + width
        for row in range(4):
            y = PAD_T + 12 + 12 * row
            if all(not (x0 < px1 and x1 > px0 and abs(y - py0) < 12) for px0, px1, py0 in placed):
                placed.append((x0, x1, y))
                parts.append(f'<text x="{x0:.1f}" y="{y}" font-size="10" fill="#1f5f9e" '
                             f'direction="ltr" unicode-bidi="isolate">{_esc(text)}</text>')
                break

    if reference is not None:
        note = f"опорная высота {_num(float(reference))} м"
        if point is not None and float(point) - float(reference) > 0.5:
            note += f" · сырой DTM в точке +{_num(float(point) - float(reference))} м — след сооружения"
        parts.append(f'<text x="{px(0):.1f}" y="{HEIGHT - 12}" font-size="10" fill="#4f555c" '
                     f'text-anchor="middle" direction="ltr" unicode-bidi="isolate">'
                     f'{_esc(note)}</text>')
    labels = entry.get("labels") or ("", "")
    parts.append(f'<text x="{PAD_L}" y="{HEIGHT - 12}" font-size="13" fill="#1b1e22" '
                 f'direction="ltr" unicode-bidi="isolate">{_esc(labels[0])}</text>')
    parts.append(f'<text x="{WIDTH - PAD_R}" y="{HEIGHT - 12}" font-size="13" fill="#1b1e22" '
                 f'text-anchor="end" direction="ltr" unicode-bidi="isolate">{_esc(labels[1])}</text>')
    parts.append(f'<text x="{PAD_L + 4}" y="{PAD_T - 8}" font-size="12" fill="#4f555c">'
                 f'вертикальный масштаб {_scale_label(entry, relief)}</text>')
    parts.append(f'<text x="{WIDTH - PAD_R}" y="{PAD_T - 8}" font-size="11" fill="#4f555c" '
                 f'text-anchor="end">±{entry.get("half_km", 2.0):g} км</text>')
    parts.append("</svg>")
    return "".join(parts)


def profile_widget(entry: dict, title: str, *, relief: float | None = None,
                   reference: float | None = None, point: float | None = None) -> str:
    """Рисунок профиля и ползунок: положение, высота, разница с точкой (A5)."""
    svg = axis_svg(entry, relief, reference=reference, point=point)
    if not svg:
        return ""
    data = json.dumps([[d, r] for d, r in entry.get("_profile") or []], ensure_ascii=False)
    ref = "" if reference is None else f' data-ref="{reference}"' 
    widget_id = f"prof-{entry.get('id')}-{str(entry.get('half_km', 2)).replace('.', '_')}"
    note = ""
    if entry.get("within_noise"):
        note = (f'<p class="meta" id="{widget_id}-note">перепад {_num(entry.get("relief_m"))} м — '
                "в пределах точности модели, вывода о форме не делать.</p>")
    return (
        f'<figure class="mt-fig" id="{widget_id}">{svg}'
        f'<figcaption><b>{_esc(title)}.</b> {_esc(entry.get("labels") and " · ".join(entry["labels"]) or "")}'
        f'</figcaption>'
        f'<p class="meta"><label for="{widget_id}-pos">положение</label> '
        f'<input id="{widget_id}-pos" class="prof-pos" type="range" min="0" max="{max(len(entry.get("_profile") or []) - 1, 0)}" '
        f'value="{(len(entry.get("_profile") or []) - 1) // 2 if entry.get("_profile") else 0}" '
        f'data-profile=\'{data}\'{ref} data-target="{widget_id}-out" style="width:60%"> '
        f'<output id="{widget_id}-out">—</output></p>{note}</figure>')
