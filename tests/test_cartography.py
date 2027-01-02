"""Карта основных элементов (R7): состав, символы воды, имена, рендер.

Интеграционные проверки требуют пакет Гизы и кеш DTM — без них skip, чтобы CI не ходил в сеть.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from geosite import cartography, geo

pytestmark = pytest.mark.slow

GIZA = Path(__file__).resolve().parents[1] / "out" / "giza-khufu-north"


def test_side_covers_all_24_mountains() -> None:
    """Сторона света — из geo.side8 по середине сектора: по 3 горы на сторону (ревью #88)."""
    sides = {name: geo.side8(geo.mountain_center(name)) for name in geo.MOUNTAINS}
    assert len(sides) == 24
    assert set(sides.values()) <= set(geo.SIDE8_RU)
    from collections import Counter

    assert Counter(sides.values()) == {s: 3 for s in geo.SIDE8_RU}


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
                   "Врезка 25 км", "2 км", "С</text>", "four_spirits", "明堂"]),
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


def test_labels_do_not_collide(tmp_path: Path) -> None:
    """Подписи не налезают друг на друга и не выходят за рамку (R6.9)."""
    if not (GIZA / "site_pack.json").exists():
        pytest.skip("нет пакета Гизы")
    try:
        land = cartography.render(GIZA, mode="landscape", out_svg=tmp_path / "l.svg")
        near = cartography.render(GIZA, mode="near", out_svg=tmp_path / "n.svg")
    except SystemExit:
        pytest.skip("нет DTM в кеше")
    assert land["label_stats"]["failed"] == 0, land["label_stats"]["failed_texts"]
    assert near["label_stats"]["failed"] == 0, near["label_stats"]["failed_texts"]


def test_text_width_counts_cjk_wider() -> None:
    assert cartography.text_width("Нил", 15) < cartography.text_width("明堂", 15)
    assert cartography.text_width("", 15) == 0


def test_labeler_keeps_inside_bounds() -> None:
    lab = cartography.Labeler((0, 0, 100, 100))
    lab.add("подпись", 98, 50, size=12)          # ~57 px: влезает, но у самого края
    assert lab.placed == 1
    assert lab.moved == 1
    box = lab.boxes[0]
    assert box[0] >= 0 and box[2] <= 100 and box[1] >= 0 and box[3] <= 100


def test_near_map_has_no_country_scale_layers(tmp_path: Path) -> None:
    """24 горы и стражи стоят в 5–8 км: на карте 500 м их быть не должно."""
    if not (GIZA / "site_pack.json").exists():
        pytest.skip("нет пакета Гизы")
    try:
        cartography.render(GIZA, mode="near", out_svg=tmp_path / "n.svg")
    except SystemExit:
        pytest.skip("нет DTM в кеше")
    svg = (tmp_path / "n.svg").read_text(encoding="utf-8")
    for text in ("青龍", "白虎", "朱雀", "玄武", "(СВ)"):
        assert text not in svg, f"на ближней карте лишнее: {text}"


def test_etalon_report_is_clean() -> None:
    """Готовый эталон проходит проверку вёрстки: без наложений и выходов за рамку."""
    etalon = Path(__file__).resolve().parents[1] / "docs" / "etalon" / "index.html"
    if not etalon.exists():
        pytest.skip("эталон не собран")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "check_report", Path(__file__).resolve().parents[1] / "scripts" / "check_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    html = etalon.read_text(encoding="utf-8")
    blocks = mod.svg_blocks(html)
    assert blocks, "в эталоне нет SVG"
    for block in blocks:
        labels, plot = mod.labels_of(block)
        res = mod.find_collisions(labels, plot)
        assert not res["clashes"], res["clashes"][:3]
        assert not res["outside_plot"], res["outside_plot"][:3]


def test_north_sector_center_wraps_through_zero() -> None:
    """子 = 352.5…7.5: наивная середина даёт 180° и подпись севера падает на юг."""
    assert geo.mountain_center("子") == 0.0
    assert geo.mountain_center("午") == 180.0
    assert geo.mountain_from_range_deg(352.5, 7.5) == "子"
    assert geo.mountain_from_range_deg(172.5, 187.5) == "午"


def test_mountain_labels_stand_on_their_sides(tmp_path: Path) -> None:
    """子 подписана вверху, 午 внизу, 卯 справа, 酉 слева."""
    if not (GIZA / "site_pack.json").exists():
        pytest.skip("нет пакета Гизы")
    out = tmp_path / "l.svg"
    try:
        cartography.render(GIZA, mode="landscape", out_svg=out, width=1000)
    except SystemExit:
        pytest.skip("нет DTM в кеше")
    import re
    positions = {}
    for m in re.finditer(r'<text x="([\d.\-]+)" y="([\d.\-]+)" font-size="15"[^>]*>([^<]+)</text>',
                         out.read_text(encoding="utf-8")):
        text = m.group(3).strip()
        if text.startswith(("子", "午", "卯", "酉")):
            positions[text[0]] = (float(m.group(1)), float(m.group(2)))
    assert positions["子"][1] < positions["午"][1]
    assert positions["卯"][0] > positions["酉"][0]
    assert positions["子"][1] < 120 and positions["午"][1] > 600


def test_ring_labels_are_unique(tmp_path: Path) -> None:
    """На ближней карте кольцо 0,5 км подписывалось дважды: «0,5» и «0.5»."""
    if not (GIZA / "site_pack.json").exists():
        pytest.skip("нет пакета Гизы")
    out = tmp_path / "n.svg"
    try:
        cartography.render(GIZA, mode="near", out_svg=out)
    except SystemExit:
        pytest.skip("нет DTM в кеше")
    svg = out.read_text(encoding="utf-8")
    assert svg.count("0,5 км") == 1
    assert "0.5 км" not in svg


def test_svg_ids_are_unique_per_map(tmp_path: Path) -> None:
    """Две карты в одном HTML делят пространство id: повтор url(#plot) обрезал
    ближнюю карту рамкой ландшафтной (672 вместо 900)."""
    if not (GIZA / "site_pack.json").exists():
        pytest.skip("нет пакета Гизы")
    try:
        cartography.render(GIZA, mode="landscape", out_svg=tmp_path / "l.svg", width=1000)
        cartography.render(GIZA, mode="near", out_svg=tmp_path / "n.svg", width=1000)
    except SystemExit:
        pytest.skip("нет DTM в кеше")
    land = (tmp_path / "l.svg").read_text(encoding="utf-8")
    near = (tmp_path / "n.svg").read_text(encoding="utf-8")
    import re
    ids_land = set(re.findall(r'id="(plot[^"]*|arr[^"]*|hatch[^"]*|insetClip[^"]*)"', land))
    ids_near = set(re.findall(r'id="(plot[^"]*|arr[^"]*|hatch[^"]*|insetClip[^"]*)"', near))
    assert ids_land and ids_near
    assert not (ids_land & ids_near), ids_land & ids_near
    # рамка, обрезка и отмывка ближней карты совпадают
    clip = re.search(r'<clipPath id="plot-near"><rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" '
                     r'height="([\d.]+)"', near)
    assert clip and abs(float(clip.group(3)) - 900.0) < 0.5


def test_ink_grid_fills_polygon_interior() -> None:
    """Подпись внутри контура постройки — тоже наложение: сетка занятости
    должна заполнять полигон, а не только его рёбра."""
    frame = cartography.Frame(lat0=0.0, lon0=0.0, radius_m=500.0, x=0, y=0, side=900)
    k = 111_320.0
    d = 200.0 / k                                    # ±200 м по широте и долготе
    ring = [[-d, -d], [d, -d], [d, d], [-d, d], [-d, -d]]
    feats = [{"props": {"kind": "building"}, "geom": {"type": "Polygon", "coordinates": [ring]}}]
    cells = cartography._ink_cells(frame, feats)
    cx, cy = frame.xy(0.0, 0.0)
    assert (int(cx // 8), int(cy // 8)) in cells, "центр полигона не помечен занятым"


def test_near_ring_label_stands_on_free_ground() -> None:
    """«0,5 км» не должна лежать на контуре пирамиды Хефрена."""
    if not (GIZA / "site_pack.json").exists():
        pytest.skip("нет пакета Гизы")
    out = Path("/tmp/_ring_check.svg")
    try:
        cartography.render(GIZA, mode="near", out_svg=out, width=1000)
    except SystemExit:
        pytest.skip("нет DTM в кеше")
    import json
    import re
    svg = out.read_text(encoding="utf-8")
    m = re.search(r'<text x="([\d.\-]+)" y="([\d.\-]+)"[^>]*>0,5 км</text>', svg)
    assert m, "нет подписи кольца"
    x, y = float(m.group(1)), float(m.group(2))
    pack = json.loads((GIZA / "site_pack.json").read_text(encoding="utf-8"))
    frame = cartography.Frame(lat0=pack["site"]["lat"], lon0=pack["site"]["lon"],
                              radius_m=500.0, x=50, y=50, side=900)
    cells = cartography._ink_cells(frame, cartography._features(GIZA, ("near.geojson",)))
    box = cartography.Labeler((52, 52, 948, 948))._box("0,5 км", x, y, 13, "middle")
    assert cartography._ink_in(box, cells) == 0, "подпись стоит на застройке"
