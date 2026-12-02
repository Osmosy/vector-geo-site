"""Карта основных элементов (R7): состав, символы воды, имена, рендер.

Интеграционные проверки требуют пакет Гизы и кеш DTM — без них skip, чтобы CI не ходил в сеть.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from geosite import cartography, geo

GIZA = Path(__file__).resolve().parents[1] / "out" / "giza-khufu-north"


def test_side_covers_all_24_mountains() -> None:
    assert set(cartography.SIDE) == set(geo.MOUNTAINS)
    assert len(cartography.SIDE) == 24


def test_field_map_names_pack_fields() -> None:
    """Каждый элемент фэншуй-слоя обязан ссылаться на поле пакета (R7)."""
    for key in ("site", "facing", "mountains", "spirits", "mingtang", "vein",
                "water", "rings", "paleo", "roads", "flow"):
        assert cartography.FIELD[key].strip()


def test_water_style_follows_type_and_size() -> None:
    """Толщина воды: река > крупный канал > канал > ручей (замечание к первой карте)."""
    river = cartography.water_style({"kind": "river"})
    big = cartography.water_style({"kind": "canal", "width": "18"})
    small = cartography.water_style({"kind": "canal", "width": "4"})
    stream = cartography.water_style({"kind": "stream"})
    widths = [river["width"], big["width"], small["width"], stream["width"]]
    assert widths == sorted(widths, reverse=True)
    assert len({river["stroke"], big["stroke"], small["stroke"]}) == 3
    assert cartography.water_style({"kind": "canal", "hidden_share": 1.0})["hidden"] is True


def test_name_priority_russian_first() -> None:
    """Сначала наш словарь, потом name:ru / name:en, иначе — как в OSM."""
    assert cartography._name_of({"name": "نهر النيل", "name_ru": "Нил"}) == "Нил"
    assert cartography._name_of({"name": "X", "name_ru": "Икс", "name_en": "X"}) == "Икс"
    assert cartography._name_of({"name": "X", "name_en": "Ex"}) == "Ex"


def test_lines_and_closed() -> None:
    line = [[0.0, 0.0], [1.0, 1.0]]
    ring = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]
    assert cartography._lines({"type": "LineString", "coordinates": line}) == [line]
    assert cartography._lines({"type": "Polygon", "coordinates": [ring]}) == [ring]
    assert cartography._lines({}) == []
    assert cartography._closed(ring) is True
    assert cartography._closed(line) is False


def test_water_style_covers_kinds_from_pack() -> None:
    pack_water = GIZA / "site_pack.json"
    if not pack_water.exists():
        pytest.skip("нет пакета Гизы")
    pack = json.loads(pack_water.read_text(encoding="utf-8"))
    for item in pack.get("water") or []:
        style = cartography.water_style(item)
        assert style.get("width") or style.get("fill")


@pytest.mark.parametrize("mode,needle", [
    ("landscape", ["layer-water", "layer-flow", "layer-paleo", "layer-inset",
                   "врезка 25 км", "2 км", "<tspan", "С</text>", "four_spirits"]),
    ("near", ["layer-water", "layer-buildings", "100 м", "С</text>"]),
])
def test_render_svg_has_required_parts(tmp_path: Path, mode: str, needle: list[str]) -> None:
    if not (GIZA / "site_pack.json").exists():
        pytest.skip("нет пакета Гизы")
    out = tmp_path / f"{mode}.svg"
    info = {}
    try:
        info = cartography.render(GIZA, mode=mode, out_svg=out, epoch="then")
    except SystemExit:
        pytest.skip("нет DTM в кеше")
    svg = out.read_text(encoding="utf-8")
    for part in needle:
        assert part in svg, f"нет «{part}» в карте {mode}"
    assert info["water"]["river"] >= 0
    # ни одной внешней ссылки: подложек нет (R7). xmlns — объявление пространства имён, не запрос
    body = svg.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in body and "https://" not in body


def test_landscape_scale_and_near_without_contours(tmp_path: Path) -> None:
    """Основной масштаб — 9 км; на ближней карте горизонталей нет (R6.9)."""
    if not (GIZA / "site_pack.json").exists():
        pytest.skip("нет пакета Гизы")
    try:
        land = cartography.render(GIZA, mode="landscape", out_svg=tmp_path / "l.svg")
        near = cartography.render(GIZA, mode="near", out_svg=tmp_path / "n.svg")
    except SystemExit:
        pytest.skip("нет DTM в кеше")
    assert land["radius_km"] == 9.0
    assert near["radius_km"] == 0.5
    assert land["flow_arrows"] > 0
