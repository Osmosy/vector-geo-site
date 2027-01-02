"""Блок В, слои В2–В5: 3D-вид `view3d.html` из пакета.

Проверяем то, что можно проверить без браузера: кодирование Terrain RGB, размер и состав
страницы (один файл, без внешних ссылок, запасные SVG-карты), отбор домов и подписи.
Работа самой карты (высота по щелчку, переключатели, экраны 400×850 и 1040×800)
проверяется в Chrome — записи в docs/calc/view3d.md.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from geosite import view3d

ROOT = Path(__file__).resolve().parents[1]


def test_terrain_rgb_roundtrip() -> None:
    """Кодирование и обратное чтение Terrain RGB — ошибка не больше 0,1 м (В5)."""
    worst = 0.0
    h = -50.0
    while h < 500.0:
        v = view3d.encode_rgb(h)
        r, g, b = (v >> 16) & 255, (v >> 8) & 255, v & 255
        worst = max(worst, abs(view3d.decode_rgb(r, g, b) - h))
        h += 0.07
    assert worst <= 0.1001, worst


@pytest.fixture(scope="module")
def giza_page(tmp_path_factory):
    out = tmp_path_factory.mktemp("v3d") / "view3d.html"
    info = view3d.build(ROOT / "examples" / "giza-khufu", out)
    return info, out.read_text(encoding="utf-8")


def test_page_is_one_file_under_10mb(giza_page) -> None:
    info, html = giza_page
    assert info["under_10mb"] and info["bytes"] <= view3d.MAX_BYTES
    assert "probe://" in html and "maplibregl" in html
    # внешних ссылок нет: библиотека (maplibre) содержит только строки лицензий, свою часть
    # страницы проверяем без первого <script> (сам maplibre-gl.js)
    own = html.split("<script>", 2)
    own = own[0] + "<script>" + own[2] if len(own) > 2 else html
    ext = [u for u in re.findall(r'https?://[^\s"\'<>]+', own)
           if "maplibre.org" not in u and "openstreetmap.org/copyright" not in u
           and "w3.org/2000/svg" not in u]
    assert not ext, ext[:5]


def test_layers_and_controls_present(giza_page) -> None:
    _, html = giza_page
    for needle in ("cb-water", "cb-buildings", "cb-ruins", "cb-vein", "cb-axis",
                   "topview", "showall", "scale", 'id: "vein"', "flow-arrow", "vein_km"):
        assert needle in html, needle
    assert "© OpenStreetMap contributors, GEDTM30 (30 м)" in html
    assert "шаг около 30 м" in html or "рельеф шаг около 30 м" in html
    assert "вид сверху" in html.lower() or "Вид сверху" in html


def test_click_and_fallback_rules_in_page(giza_page) -> None:
    _, html = giza_page
    assert "Скачайте файл и откройте его в браузере" in html
    assert 'id="fallback"' in html and "<svg" in html
    assert "queryTerrainElevation" in html and "map.transform.elevation" in html
    assert "сектор" in html and "азимут" in html
    # ревью #93: основание 0, верх = h × k (бугор убран из тайлов, а не из дома)
    assert "p.base_k = 0" in html
    assert "p.top_k = p.h * k" in html
    assert "рельеф под зданием выровнен, в DTM было" in html
    assert "dossier_h" in html and "форма условная" in html
    assert "attributionControl: false" in html
    assert 'id="panel-toggle"' in html and "Слои" in html


def test_buildings_subset_and_counts(giza_page) -> None:
    info, html = giza_page
    assert info["buildings"] == 582
    assert 0 < info["shown"] < info["buildings"]
    # скрытые дома в странице есть (по кнопке), а не выброшены
    assert '"total":582' in html or '"total": 582' in html
    assert info["hidden"] == info["buildings"] - info["shown"]


def test_water_areas_are_polygons_and_arrows_repeat(giza_page) -> None:
    """Ревью #93: площади OSM (замкнутые линии geom=area) — полигоны; стрелки течения
    ставятся по всей реке, а не одной на всю."""
    _, html = giza_page
    m = re.search(r"const LAYERS = (\{.*?\});\n", html, re.S)
    layers = json.loads(m.group(1))
    areas = [f for f in layers["water"]["features"] if f["properties"].get("geom") == "area"]
    assert areas and all(f["geometry"]["type"] == "Polygon" for f in areas)
    assert len(layers["flow"]["features"]) >= 2
    assert layers["edge"]["geometry"]["type"] == "Polygon"
    assert len(layers["edge"]["geometry"]["coordinates"]) == 2   # дыра = вшитый рельеф


def test_building_ground_and_center(giza_page) -> None:
    """Земля вокруг контура — как в built_forms (медиана кольца), центр — для поправки верха."""
    _, html = giza_page
    m = re.search(r"const BLD = (\{.*?\});\n", html, re.S)
    bld = json.loads(m.group(1))
    khufu = next(f for f in bld["features"] if f["properties"].get("osm_id") == "way/4420397")
    pr = khufu["properties"]
    assert pr["h"] == 138.8 and pr["ground_m"] is not None and pr["dem_center_m"] is not None
    assert isinstance(pr["ground_m"], float) and pr["ground_m"] != pr["dem_center_m"]
    assert "форма условная" in pr["note"] and "roof:shape=pyramidal" in pr["note"]
    # бугор пирамиды (86,7 м) убран из рельефа, в пакете — пометка и число «до»
    assert pr["flattened"] is True and pr["dem_before_m"] == pr["dem_center_m"]


def test_ruins_stay_out_of_heights(giza_page) -> None:
    """Руины — отдельный слой контуров, в высоты и в счёт домов не входят."""
    _, html = giza_page
    assert '"ruins"' in html
    m = re.search(r"const LAYERS = (\{.*?\});\n", html, re.S)
    assert m
    layers = json.loads(m.group(1))
    assert layers["ruins"]["features"], "руины Гизы должны быть в слое"
    assert "buildings" not in layers, "дома идут отдельным блоком BLD"


def test_flow_arrows_follow_each_segment() -> None:
    """Ревью #93: у стрелок на изогнутой линии разные азимуты, каждый — свой отрезок."""
    line = [(30.0, 30.0), (30.01, 30.0), (30.01, 30.02), (30.03, 30.02)]  # Г-образная линия
    arrows = view3d._flow_arrows(line, "downstream_toward_end", step_m=800.0)
    assert len(arrows) >= 2
    bearings = {a["properties"]["bearing"] for a in arrows}
    assert len(bearings) >= 2, bearings
    for a in arrows:
        lon, lat = a["geometry"]["coordinates"]
        # находим отрезок, на котором стоит стрелка, и сверяем азимут
        exp = None
        for (lo1, la1), (lo2, la2) in zip(line[:-1], line[1:]):
            if min(lo1, lo2) - 1e-6 <= lon <= max(lo1, lo2) + 1e-6 and \
                    min(la1, la2) - 1e-6 <= lat <= max(la1, la2) + 1e-6:
                exp = view3d._azimuth_deg(la1, lo1, la2, lo2)
        assert exp is not None, a
        assert abs(((a["properties"]["bearing"] - exp + 540) % 360) - 180) < 1.0, (a, exp)
