"""Карта основных элементов (R7): проверки состава и подписей.

Интеграционная часть требует пакет Гизы и кеш DTM — без них тест помечается skip,
чтобы CI не ходил в сеть.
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
    for key in ("site", "facing", "mountains", "spirits", "mingtang", "vein", "water", "rings"):
        assert key in cartography.FIELD
        assert cartography.FIELD[key].strip()


def test_lines_of_geometry_types() -> None:
    line = [(0.0, 0.0), (1.0, 1.0)]
    ring = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)]
    assert cartography._lines_of({"type": "LineString", "coordinates": line}) == [line]
    assert cartography._lines_of({"type": "MultiLineString", "coordinates": [line, line]}) == [line, line]
    assert cartography._lines_of({"type": "Polygon", "coordinates": [ring]}) == [ring]
    assert cartography._lines_of({"type": "MultiPolygon", "coordinates": [[ring]]}) == [ring]
    assert cartography._lines_of({}) == []


def test_water_style_covers_kinds_from_pack() -> None:
    pack_water = GIZA / "site_pack.json"
    if not pack_water.exists():
        pytest.skip("нет пакета Гизы")
    pack = json.loads(pack_water.read_text(encoding="utf-8"))
    kinds = {w.get("kind") for w in pack.get("water") or []}
    assert kinds <= set(cartography.WATER_STYLE), f"без стиля: {kinds - set(cartography.WATER_STYLE)}"


@pytest.mark.parametrize("mode,radius,needle", [
    ("landscape", 25.0, ["Условные обозначения", "С</text>", "5 км", "four_spirits", "layer-water"]),
    ("near", 0.5, ["layer-water", "100 м", "С</text>"]),
])
def test_render_svg_has_required_parts(tmp_path: Path, mode: str, radius: float, needle: list[str]) -> None:
    if not (GIZA / "site_pack.json").exists():
        pytest.skip("нет пакета Гизы")
    out = tmp_path / f"{mode}.svg"
    info = {}
    try:
        info = cartography.render(GIZA, mode=mode, radius_km=radius, out_svg=out)
    except SystemExit:
        pytest.skip("нет DTM в кеше")
    svg = out.read_text(encoding="utf-8")
    for part in needle:
        assert part in svg, f"нет «{part}» в карте {mode}"
    assert info["water"]["river"] >= 0
    # ни одной внешней ссылки: подложек нет (R7). xmlns — объявление пространства имён, не запрос
    body = svg.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in body and "https://" not in body
