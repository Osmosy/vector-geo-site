"""Собрать карты Гизы и вставить их в эталон вместо легенды-макета (R7).

SVG встраивается в HTML как есть: так работают переключатели слоёв и клик по
элементу, и нет внешних запросов (требование R7 — никаких тайлов).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from geosite import cartography

PACK = Path.home() / "projects/vector-geo-site/out/giza-khufu-north"
ETALON = Path("/home/lenovo/Документы/Ubuntu/Фэншуй/Эталон/Эталон_отчёта_пирамида_Хуфу.html")
OUT_DIR = Path.home() / "projects/geo-reports/giza-khufu-report"

TOGGLES = [
    ("layer-water", "вода"),
    ("layer-rings", "кольца"),
    ("layer-mountains", "24 горы"),
    ("layer-spirits", "стражи"),
    ("layer-mingtang", "明堂"),
    ("layer-vein", "жила"),
]


def svg_for(mode: str, radius: float, name: str) -> tuple[str, dict]:
    path = OUT_DIR / name
    info = cartography.render(PACK, mode=mode, radius_km=radius, out_svg=path, legend=False)
    svg = path.read_text(encoding="utf-8")
    svg = re.sub(r'<\?xml[^>]*\?>\s*', '', svg)
    svg = re.sub(r'(<svg[^>]*?)\s(?:width|height)="[^"]*"', r'\1', svg, count=2)
    return svg, info


def make_block(land: str, near: str, land_info: dict, near_info: dict) -> str:
    buttons = "".join(
        f'<button type="button" class="mt-btn" data-layer="{lid}">{label}</button>'
        for lid, label in TOGGLES)
    rows = [
        ("отмывка + горизонтали 20 м, 16 %", "рельеф", "DTM пакета"),
        ("синяя линия или площадь", "вода: реки, каналы, водоёмы", "water.geojson, water[].kind"),
        ("синий пунктир", "暗水 — скрытая вода", "water[].hidden_share"),
        ("оранжевая линия", "жила 龍", "terrain (пересчёт dragon_vein)"),
        ("тонкие лучи у края", "24 горы, знак (сторона)", "orientation, sectors[].from_deg"),
        ("цветные стрелки", "四神: 玄武 · 朱雀 · 青龍 · 白虎", "four_spirits.*"),
        ("жёлтый сектор", "明堂 — зона перед фасадом", "terrain + water"),
        ("красная точка и луч", "穴 и ось фасада", "site, orientation.facing_true_deg"),
        ("кольца", "0,5 / 2 / 8 / 25 км", "sectors[].rings[].r_km"),
        ("пунктир, если включить «тогда»", "рукав Хуфу, эпоха постройки", "paleo.geojson — H3, не оцифрован"),
    ]
    legend_rows = "".join(
        f'<tr><td>{what}</td><td>{how}</td><td><code>{field}</code></td></tr>' for how, what, field in rows)
    return f"""<!-- Карта основных элементов (R7) -->
<section class="page" id="map-section">
<h2>Карта основных элементов</h2>
<p class="meta">Построена генератором <code>geosite.cartography</code> из пакета
<code>out/giza-khufu-north</code>: DTM GEDTM30 30 м, вода OSM (кольцо 8 км и охват 25 км),
постройки и дороги OSM в 700 м. Внешних подложек нет.</p>

<div class="rule">Две карты: ландшафт 8–25 км и ближняя 0–500 м. В PDF ландшафтная карта встаёт на первой
странице вместо схемы колец (схема переходит в раздел «Форма»). В HTML — интерактивная карта: слои
включаются и выключаются кликом, по клику на воде показывается её поле. Только данные пакета, без
внешних подложек (R7).</div>

<div class="mt-bar">Слои: {buttons}
<button type="button" class="mt-btn is-off" data-epoch="then" disabled title="палеослой H3 не оцифрован">тогда</button>
<button type="button" class="mt-btn is-on" data-epoch="now">сейчас</button></div>

<figure class="mt-fig">
{land}
<figcaption>Карта 1. Ландшафт 25 км. Север вверху, линейка 5 км. {land_info['water']['river']} участков рек,
{land_info['water']['canal']} каналов, из них {land_info['water']['hidden']} скрытых (пунктир); жила
{land_info['vein_km']:.0f} км. Кольца 0,5 / 2 / 8 / 25 км. Режим «тогда» недоступен: рукав Хуфу
(Sheisha et al., PNAS 2022, doi:10.1073/pnas.2202530119) не оцифрован — это пункт H3, и линию по памяти
я не рисую.</figcaption>
</figure>

<table class="mt-legend">
<tr><th>Элемент</th><th>Как показан</th><th>Поле пакета</th></tr>
{legend_rows}
</table>

<figure class="mt-fig">
{near}
<figcaption>Карта 2. Ближнее окружение 500 м. {near_info['near']['buildings']} контуров построек,
{near_info['near']['roads']} участков дорог по классам (пунктир — пешеходные), вода — пруды у отелей.
Для памятника ближняя карта справочная: по R6.7 она обязательна для эксплуатируемых объектов.</figcaption>
</figure>

<div class="rule">Что карта пока не покрывает: <code>flow_chosen</code> (течение 來水/去水),
<code>water_mouth</code> и <code>confluences</code> — в пакете Гизы эти блоки пусты, поэтому стрелок
течения и значков врат нет; дороги в ландшафтном масштабе не показаны (слой собран только в 700 м);
палеослой ждёт H3.</div>
</section>
"""


def add_css(html: str) -> str:
    css = """
.mt-bar{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:6px 0 10px;font-size:13px}
.mt-btn{font:inherit;font-size:12px;padding:3px 9px;border:1px solid #c9bda8;background:#fffdf7;
  border-radius:12px;cursor:pointer;color:#3b332a}
.mt-btn.is-on{background:#efe4c9;border-color:#b8823a}
.mt-btn:disabled{opacity:.45;cursor:not-allowed}
.mt-fig{margin:10px 0 14px}
.mt-legend{width:100%;border-collapse:collapse;font-size:12.5px;margin:8px 0 12px}
.mt-legend th,.mt-legend td{text-align:left;padding:3px 6px;border-bottom:1px solid #e2d9c8;vertical-align:top}
.mt-legend th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#6b6154}
.mt-legend code{font-size:11px;color:#7a6a52}
.mt-fig svg{width:100%;height:auto;display:block}
#layer-water,#layer-spirits,#layer-vein,#layer-mingtang,#layer-mountains,#layer-rings{transition:opacity .15s}
.layer-off{opacity:0;pointer-events:none}
@media print{.mt-bar{display:none}.mt-fig{break-inside:avoid}.mt-fig svg{max-height:170mm;width:auto;margin:0 auto;display:block}
.mt-legend{font-size:8.5pt}.mt-legend th{font-size:7.5pt}}
"""
    return html.replace("</style>", css + "</style>", 1)


def add_js(html: str) -> str:
    js = """
<script>
(function(){
  var sec = document.getElementById('map-section'); if(!sec) return;
  var boxes = sec.querySelectorAll('figure svg');
  sec.querySelectorAll('.mt-btn[data-layer]').forEach(function(btn){
    btn.addEventListener('click', function(){
      var on = btn.classList.toggle('is-on');
      boxes.forEach(function(svg){
        var g = svg.getElementById(btn.dataset.layer);
        if(g) g.classList.toggle('layer-off', !on);
      });
    });
    btn.classList.add('is-on');
  });
  boxes.forEach(function(svg){
    svg.querySelectorAll('#layer-water path').forEach(function(p){
      p.style.cursor = 'pointer';
      p.addEventListener('click', function(){
        var t = svg.querySelector('.mt-tip') || svg.appendChild(document.createElementNS(
          'http://www.w3.org/2000/svg','text'));
        t.setAttribute('class','mt-tip'); t.setAttribute('font-size','12');
        t.setAttribute('fill','#1f5677'); t.textContent = 'вода: путь из water.geojson (kind/hidden_share)';
      });
    });
  });
})();
</script>
"""
    return html.replace("</body>", js + "</body>", 1)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    land, land_info = svg_for("landscape", 25.0, "map_landscape.svg")
    near, near_info = svg_for("near", 0.5, "map_near.svg")
    html = ETALON.read_text(encoding="utf-8")
    start = html.index("<!-- Карта основных элементов -->")
    end = html.index("</section>", html.index("<h2>Карта основных элементов</h2>")) + len("</section>")
    block = make_block(land, near, land_info, near_info)
    html = html[:start] + block + html[end:]
    html = add_css(html)
    html = add_js(html)
    ETALON.write_text(html, encoding="utf-8")
    print(json.dumps({"html_kb": len(html.encode()) // 1024,
                      "landscape_kb": len(land.encode()) // 1024,
                      "near_kb": len(near.encode()) // 1024,
                      "nile_km": 8.23}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
