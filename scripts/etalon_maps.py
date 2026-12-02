"""Собрать карты Гизы и влить их в эталон из репозитория (R7).

Источник эталона — обновлённый файл пользователя (Нил 8,23 км, вёрстка первой
страницы), приёмник — `docs/etalon/index.html` репозитория: дальше правки только
через PR, одна версия вместо двух.

SVG встраивается как есть: работают переключатели слоёв, нет внешних запросов.
Палеослой рисуется сразу (epoch="then"), но по умолчанию скрыт — кнопка «тогда»
его показывает, «сейчас» — прячет.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from geosite import cartography

REPO = Path(__file__).resolve().parents[1]
PACK = REPO / "out" / "giza-khufu-north"
SRC = Path.home() / "Загрузки" / "Эталон_отчёта_пирамида_Хуфу (1).html"
DST = REPO / "docs" / "etalon" / "index.html"
MAPS = Path.home() / "projects" / "geo-reports" / "giza-khufu-report"

TOGGLES = [
    ("layer-water", "вода"),
    ("layer-flow", "течение"),
    ("layer-roads", "дороги"),
    ("layer-rings", "кольца"),
    ("layer-mountains", "24 горы"),
    ("layer-spirits", "стражи"),
    ("layer-mingtang", "明堂"),
    ("layer-vein", "жила"),
]


def svg_for(mode: str, radius: float, name: str, *, epoch: str = "now") -> tuple[str, dict]:
    path = MAPS / name
    info = cartography.render(PACK, mode=mode, radius_km=radius, out_svg=path,
                              legend=False, epoch=epoch, width=1000)
    svg = path.read_text(encoding="utf-8")
    svg = re.sub(r'<\?xml[^>]*\?>\s*', '', svg)
    svg = re.sub(r'(<svg[^>]*?)\s(?:width|height)="[^"]*"', r'\1', svg, count=2)
    # палеослой виден по умолчанию: в PDF переключателей нет, а «тогда» — часть
    # исторического отчёта; кнопка «сейчас» его прячет

    return svg, info


def make_block(land: str, near: str, land_info: dict, near_info: dict) -> str:
    buttons = "".join(f'<button type="button" class="mt-btn" data-layer="{lid}">{label}</button>'
                      for lid, label in TOGGLES)
    w = land_info["water"]
    rows = [
        ("отмывка + горизонтали 20 м", "рельеф", "DTM пакета"),
        ("3,4 / 2,1 / 1,3 / 0,7", "река · крупный канал · канал · ручей", "water.geojson, water[].kind/width"),
        ("синий пунктир", "暗水 — скрытая вода", "water[].hidden_share"),
        ("стрелки по течению", "來水 / 去水, Нил: юг → север", "порядок точек OSM, уверенность низкая"),
        ("оранжевая линия", "жила 龍", "terrain (пересчёт dragon_vein)"),
        ("лучи у края", "24 горы, знак (сторона)", "orientation, sectors[].from_deg"),
        ("цветные стрелки", "四神: 玄武 · 朱雀 · 青龍 · 白虎", "four_spirits.*"),
        ("жёлтый сектор в штрих", "明堂 — зона перед фасадом", "terrain + water"),
        ("красная точка и луч", "穴 и ось фасада", "site, orientation.facing_true_deg"),
        ("серые линии", "дороги motorway / trunk / primary", "roads25.geojson"),
        ("синий пунктир", "рукав Хуфу, эпоха постройки", "paleo.geojson — приблизительно, ±500 м"),
    ]
    legend_rows = "".join(f'<tr><td>{what}</td><td>{how}</td><td><code>{field}</code></td></tr>'
                          for how, what, field in rows)
    return f"""<!-- Карта основных элементов (R7) -->
<section class="page" id="map-section">
<h2>Карта основных элементов</h2>
<p class="meta">Построена генератором <code>geosite.cartography</code> из пакета
<code>out/giza-khufu-north</code>: DTM GEDTM30 30 м, вода OSM (кольцо 8 км и охват 25 км),
постройки и дороги OSM в 700 м. Внешних подложек нет.</p>

<div class="rule">Две карты: ландшафт 8–10 км с врезкой 25 км и ближняя 0–500 м. В PDF ландшафтная
карта встаёт на первой странице вместо схемы колец (схема переходит в раздел «Форма»). В HTML —
интерактивная карта: слои включаются и выключаются, для исторического объекта есть «сейчас / тогда».
Только данные пакета, без внешних подложек (R7).</div>

<div class="mt-bar">Слои: {buttons}
<button type="button" class="mt-btn is-on" data-epoch="now">сейчас</button>
<button type="button" class="mt-btn" data-epoch="then">тогда</button></div>

<figure class="mt-fig">
{land}
<figcaption>Карта 1. Ландшафт 9 км, в правом верхнем углу — врезка 25 км с Нилом и долиной. Север
вверху, линейка 2 км. {w['river']} участков рек, {w['canal']} каналов, {w['stream']} ручьёв, из них
{w['hidden']} скрытых (пунктир); {land_info['flow_arrows']} стрелок течения; {land_info['roads']} участков
дорог motorway / trunk / primary; жила
{land_info['vein_km']:.0f} км. Кольца 0,5 / 2 / 8 / 9 км. «Тогда» — рукав Хуфу по реконструкции
Sheisha et al., PNAS 2022 (doi:10.1073/pnas.2202530119): линия приблизительная, точность около
±500 м, схема статьи не воспроизводится (CC BY-NC-ND).</figcaption>
</figure>

<table class="mt-legend">
<tr><th>Элемент</th><th>Как показан</th><th>Поле пакета</th></tr>
{legend_rows}
</table>

<figure class="mt-fig">
{near}
<figcaption>Карта 2. Рукав Хуфу сюда не попадает: его ближайшая точка в 536 м от площадки, за краем
кадра 500 м, — он показан на карте 1. Ближнее окружение 500 м: только отмывка, без горизонталей — на этом масштабе
шаг 30 м давал «лесенку». {near_info['buildings']} контуров построек, {near_info['roads']} участков
дорог (пунктир — пешеходные), вода — пруды у отелей. Для памятника карта справочная: по R6.7 она
обязательна для эксплуатируемых объектов.</figcaption>
</figure>

<div class="rule">Что пока не покрыто: <code>water_mouth</code> и <code>confluences</code> — в пакете
Гизы эти блоки пусты, значков водных врат нет. Дороги собраны не через Overpass (он 02.12 отвечал
502), а из странового PBF Geofabrik — <code>scripts/roads_from_pbf.py</code>. Палеослой —
приблизительная оцифровка H3 (±500 м).</div>
</section>
"""


CSS = """
.mt-bar{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:6px 0 10px;font-size:13px}
.mt-btn{font:inherit;font-size:12px;padding:3px 9px;border:1px solid #c9bda8;background:#fffdf7;
  border-radius:12px;cursor:pointer;color:#3b332a}
.mt-btn.is-on{background:#efe4c9;border-color:#b8823a}
.mt-fig{margin:10px 0 14px}
.mt-legend{width:100%;border-collapse:collapse;font-size:12.5px;margin:8px 0 12px}
.mt-legend th,.mt-legend td{text-align:left;padding:3px 6px;border-bottom:1px solid #e2d9c8;vertical-align:top}
.mt-legend th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#6b6154}
.mt-legend code{font-size:11px;color:#7a6a52}
.mt-fig svg{width:100%;height:auto;display:block}
#layer-water,#layer-flow,#layer-spirits,#layer-vein,#layer-mingtang,#layer-mountains,
#layer-rings,#layer-roads,#layer-paleo{transition:opacity .15s}
.layer-off{opacity:0;pointer-events:none}
@media print{.mt-bar{display:none}.mt-fig{break-inside:avoid}.mt-fig svg{max-height:168mm;
  width:auto;margin:0 auto;display:block}.mt-legend{font-size:8.5pt}.mt-legend th{font-size:7.5pt}
  /* в PDF переключателей нет: палеослой печатается всегда, иначе «тогда» теряется */
  #layer-paleo{opacity:1!important;pointer-events:auto}}
"""

JS = """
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
  sec.querySelectorAll('.mt-btn[data-epoch]').forEach(function(btn){
    btn.addEventListener('click', function(){
      sec.querySelectorAll('.mt-btn[data-epoch]').forEach(function(b){ b.classList.remove('is-on'); });
      btn.classList.add('is-on');
      var then = btn.dataset.epoch === 'then';
      boxes.forEach(function(svg){
        var g = svg.getElementById('layer-paleo');
        if(g) g.classList.toggle('layer-off', !then);
      });
    });
  });
  boxes.forEach(function(svg){
    svg.querySelectorAll('#layer-water path').forEach(function(p){
      p.style.cursor = 'pointer';
      p.addEventListener('click', function(){
        var t = svg.querySelector('.mt-tip') || svg.appendChild(document.createElementNS(
          'http://www.w3.org/2000/svg','text'));
        t.setAttribute('class','mt-tip'); t.setAttribute('font-size','12');
        t.setAttribute('fill','#15496b');
        t.textContent = 'вода: water.geojson, поля kind / width / hidden_share';
      });
    });
  });
})();
</script>
"""


def main() -> int:
    if not SRC.exists():
        raise SystemExit(f"нет исходного эталона: {SRC}")
    MAPS.mkdir(parents=True, exist_ok=True)
    land, land_info = svg_for("landscape", 9.0, "map_landscape.svg", epoch="then")
    # на экране рукав скрыт (режим «сейчас»), в PDF печатается — правило @media print в CSS
    land = land.replace('<g id="layer-paleo">', '<g id="layer-paleo" class="layer-off">')
    # ближняя карта без палеослоя: рукав Хуфу ближайшей точкой в 536 м, за кадром 500 м —
    # слой был бы пустым, а это хуже, чем честная подпись в подрисуночной
    near, near_info = svg_for("near", 0.5, "map_near.svg")
    html = SRC.read_text(encoding="utf-8")
    start = html.index("<!-- Карта основных элементов -->")
    end = html.index("</section>", html.index("<h2>Карта основных элементов</h2>")) + len("</section>")
    html = html[:start] + make_block(land, near, land_info, near_info) + html[end:]
    html = re.sub(r'<link[^>]*fonts\.googleapis\.com[^>]*>',
                  '<link rel="stylesheet" href="fonts/fonts.css">', html)
    html = re.sub(r'<link[^>]*fonts\.gstatic\.com[^>]*>', '', html)
    html = html.replace("</style>", CSS + "</style>", 1)
    html = html.replace("</body>", JS + "</body>", 1)
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(html, encoding="utf-8")

    # таблица воды заполняется из пакета тем же прогоном: иначе после пересборки
    # в ней снова окажется «нет в пакете»
    import subprocess
    import sys as _sys
    subprocess.run([_sys.executable, str(Path(__file__).resolve().parent / "etalon_water.py"),
                    str(PACK), str(DST)], check=False)
    print(json.dumps({"src": SRC.name, "dst": str(DST), "html_kb": len(html.encode()) // 1024,
                      "land_kb": len(land.encode()) // 1024, "near_kb": len(near.encode()) // 1024,
                      "flow": land_info["flow_arrows"], "roads": land_info["roads"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
