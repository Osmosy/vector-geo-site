"""Здания и высоты (блок Б): разбор тегов, углы, DSM-only, повторная сборка."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from geosite import buildings, dem

LAT, LON = 30.0, 31.0
from pyproj import Transformer as _Tr  # noqa: E402

X0, Y0 = _Tr.from_crs("EPSG:4326", "EPSG:32636", always_xy=True).transform(LON, LAT)


def make_grid(kind: str = "dtm") -> dem.DemGrid:
    n = 60
    data = np.full((n, n), 50.0, dtype="float32")
    transform = Affine(30.0, 0.0, X0 - 900.0, 0.0, -30.0, Y0 + 900.0)
    grid = dem.DemGrid(data=data, transform=transform, crs="EPSG:32636", resolution_m=30.0)
    grid.kind = kind
    return grid


def make_pack(tmp: Path) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    pack = {"schema": "site_pack/2",
            "site": {"lat": LAT, "lon": LON, "elev_m": 50.0, "utm_epsg": 32636},
            "orientation": {"facing_true_deg": 0.0},
            "files": {"dtm": {"source": "gedtm30", "kind": "dtm", "resolution_m": 90.0,
                              "source_resolution_m": 30.0}},
            "sectors": []}
    (tmp / "site_pack.json").write_text(json.dumps(pack), encoding="utf-8")
    return tmp


def square(cx: float, cy: float, half: float, inv) -> list[list[float]]:
    pts = [(cx - half, cy - half), (cx + half, cy - half), (cx + half, cy + half),
           (cx - half, cy + half), (cx - half, cy - half)]
    return [list(inv.transform(x, y)) for x, y in pts]


# ── Б5: разбор тегов ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, expected", [("12", 12.0), ("12 m", 12.0), ("12,5", 12.5),
                                           ("40'", 12.2), ("12;15", None), ("abc", None),
                                           ("", None), (None, None), ("-3", None),
                                           ("900", None)])
def test_parse_height(raw, expected) -> None:
    got = buildings.parse_height({"height": raw})
    if expected is None:
        assert got["height_m"] is None and got["height_source"] == "unknown"
    else:
        assert got["height_m"] == pytest.approx(expected, abs=0.1)
        assert got["height_source"] == "osm_height"


def test_parse_levels_with_roof() -> None:
    assert buildings.parse_height({"levels": "5"})["height_m"] == 15.0
    got = buildings.parse_height({"levels": "5", "roof:height": "4"})
    assert got["height_m"] == 19.0 and got["confidence"] == "medium"


def test_no_tags_is_unknown() -> None:
    got = buildings.parse_height({})
    assert got["height_m"] is None and got["reason"]


# ── Б5: углы и стороны ───────────────────────────────────────────────────────

def test_building_30m_at_100m_gives_16_7_deg(tmp_path: Path) -> None:
    from pyproj import Transformer as Tr

    inv = Tr.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    pack = make_pack(tmp_path)
    ring = square(X0, Y0 + 100.0, 10.0, inv)       # дом в 100 м к северу
    feat = {"type": "Feature",
            "properties": {"kind": "building", "name": "Дом", "height": "30", "levels": None,
                           "osm_id": "way/1"},
            "geometry": {"type": "LineString", "coordinates": ring}}
    (pack / "buildings.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "osm_date": "2027-01-01", "features": [feat]}),
        encoding="utf-8")
    block = buildings.build_forms(pack, grid=make_grid())
    rows = block["by_side"]["front"]
    assert len(rows) == 1
    assert rows[0]["angle_deg"] == pytest.approx(16.7, abs=0.1)
    assert rows[0]["height_m"] == 30.0


def test_unknown_height_not_in_by_side(tmp_path: Path) -> None:
    from pyproj import Transformer as Tr

    inv = Tr.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    pack = make_pack(tmp_path)
    feat = {"type": "Feature",
            "properties": {"kind": "building", "name": "Без высоты", "height": None,
                           "levels": None, "osm_id": "way/2"},
            "geometry": {"type": "LineString", "coordinates": square(X0, Y0 + 100, 10, inv)}}
    (pack / "buildings.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": [feat]}), encoding="utf-8")
    block = buildings.build_forms(pack, grid=make_grid())
    assert block["with_height"] == 0
    assert all(not rows for rows in block["by_side"].values())


def test_dsm_only_gives_null_angle(tmp_path: Path) -> None:
    from pyproj import Transformer as Tr

    inv = Tr.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    pack = make_pack(tmp_path)
    feat = {"type": "Feature",
            "properties": {"kind": "building", "name": "Дом", "height": "30", "levels": None,
                           "osm_id": "way/3"},
            "geometry": {"type": "LineString", "coordinates": square(X0, Y0 + 100, 10, inv)}}
    (pack / "buildings.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": [feat]}), encoding="utf-8")
    block = buildings.build_forms(pack, grid=make_grid(kind="dsm_smoothed"))
    assert block["with_height"] == 1
    assert all(not rows for rows in block["by_side"].values())
    assert "DSM" in (block.get("note") or "")


def test_host_building_excluded(tmp_path: Path) -> None:
    from pyproj import Transformer as Tr

    inv = Tr.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    pack = make_pack(tmp_path)
    feat = {"type": "Feature",
            "properties": {"kind": "building", "name": "Свой дом", "height": "40", "levels": None,
                           "osm_id": "way/4"},
            "geometry": {"type": "LineString", "coordinates": square(X0, Y0, 30, inv)}}
    (pack / "buildings.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": [feat]}), encoding="utf-8")
    block = buildings.build_forms(pack, grid=make_grid())
    assert block["host_building"]["name"] == "Свой дом"
    assert all(not rows for rows in block["by_side"].values())


def test_rebuild_from_saved_osm_is_same_file() -> None:
    payload = {"elements": [
        {"type": "way", "id": 2, "tags": {"building": "yes", "height": "12 m"},
         "geometry": [{"lon": LON, "lat": LAT}, {"lon": LON + 0.0001, "lat": LAT},
                      {"lon": LON + 0.0001, "lat": LAT + 0.0001}, {"lon": LON, "lat": LAT}]},
        {"type": "way", "id": 1, "tags": {"building": "construction", "height": "99"},
         "geometry": [{"lon": LON, "lat": LAT}, {"lon": LON + 0.0001, "lat": LAT},
                      {"lon": LON + 0.0001, "lat": LAT + 0.0001}, {"lon": LON, "lat": LAT}]},
    ]}
    first = buildings.to_geojson(payload, osm_date="2027-01-01")
    second = buildings.to_geojson(payload, osm_date="2027-01-01")
    assert json.dumps(first, sort_keys=True, ensure_ascii=False) == \
        json.dumps(second, sort_keys=True, ensure_ascii=False)
    assert len(first["features"]) == 1 and first["features"][0]["properties"]["height_m"] == 12.0


# ── ревью #85: земля вокруг контура, дворы, досье, счёт, карта


def _building_feature(cx, cy, half, inv, **props):
    base = {"kind": "building", "name": "Дом", "osm_id": "way/9"}
    base.update(props)
    return {"type": "Feature", "properties": base,
            "geometry": {"type": "LineString", "coordinates": square(cx, cy, half, inv)}}


def test_ground_around_ignores_bump_under_house(tmp_path: Path) -> None:
    """Бугор под домом (след сооружения) не поднимает основание: угол как на ровном месте."""
    from pyproj import Transformer as Tr

    inv = Tr.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    pack = make_pack(tmp_path)
    feat = _building_feature(X0, Y0 + 100.0, 10.0, inv, height="30", levels=None)
    (pack / "buildings.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "radius_m": 2000, "features": [feat]}),
        encoding="utf-8")
    flat = buildings.build_forms(pack, grid=make_grid())
    grid = make_grid()
    # бугор 20 м под центром дома: одна-две ячейки вокруг (X0, Y0+100)
    tr = Tr.from_crs("EPSG:4326", "EPSG:32636", always_xy=True)
    tr_fwd = grid.transform
    for row in range(grid.data.shape[0]):
        for col in range(grid.data.shape[1]):
            gx, gy = tr_fwd.c + col * tr_fwd.a, tr_fwd.f + row * tr_fwd.e
            if math.hypot(gx - X0, gy - (Y0 + 100.0)) < 25:
                grid.data[row, col] = 70.0
    bump = buildings.build_forms(pack, grid=grid)
    assert flat["by_side"]["front"][0]["angle_deg"] == pytest.approx(16.7, abs=0.1)
    assert bump["by_side"]["front"][0]["angle_deg"] == pytest.approx(16.7, abs=0.1)


def test_holes_kept_and_duplicates_removed() -> None:
    outer = [{"lon": LON, "lat": LAT}, {"lon": LON + 0.001, "lat": LAT},
             {"lon": LON + 0.001, "lat": LAT + 0.001}, {"lon": LON, "lat": LAT + 0.001},
             {"lon": LON, "lat": LAT}]
    inner = [{"lon": LON + 0.0003, "lat": LAT + 0.0003}, {"lon": LON + 0.0006, "lat": LAT + 0.0003},
             {"lon": LON + 0.0006, "lat": LAT + 0.0006}, {"lon": LON + 0.0003, "lat": LAT + 0.0006},
             {"lon": LON + 0.0003, "lat": LAT + 0.0003}]
    payload = {"elements": [
        {"type": "way", "id": 1, "tags": {"building": "yes"}, "geometry": outer},
        {"type": "relation", "id": 2, "tags": {"building": "yes"},
         "members": [{"type": "way", "ref": 1, "role": "outer", "geometry": outer},
                     {"type": "way", "ref": 3, "role": "inner", "geometry": inner}]},
    ]}
    geo = buildings.to_geojson(payload, osm_date="2027-01-01", query_text="q", radius_m=2000)
    assert len(geo["features"]) == 1
    geom = geo["features"][0]["geometry"]
    assert geom["type"] == "Polygon" and len(geom["coordinates"]) == 2      # двор сохранён
    assert geo["osm_date"] == "2027-01-01" and geo["query"] == "q" and geo["radius_m"] == 2000


def test_host_counted_together_with_others(tmp_path: Path) -> None:
    from pyproj import Transformer as Tr

    inv = Tr.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    pack = make_pack(tmp_path)
    feats = [_building_feature(X0, Y0, 30.0, inv, name="Свой дом", height="40", levels=None),
             _building_feature(X0, Y0 + 100.0, 10.0, inv, name="Сосед", height="30", levels=None)]
    (pack / "buildings.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "radius_m": 2000, "features": feats}),
        encoding="utf-8")
    block = buildings.build_forms(pack, grid=make_grid())
    assert block["host_building"]["name"] == "Свой дом"
    assert block["with_height"] == 2 and block["height_known_share"] == 1.0


def test_literature_height_from_dossier(tmp_path: Path) -> None:
    from pyproj import Transformer as Tr

    inv = Tr.from_crs("EPSG:32636", "EPSG:4326", always_xy=True)
    pack = make_pack(tmp_path)
    feat = _building_feature(X0, Y0 + 100.0, 10.0, inv, name="Пирамида", height=None,
                             levels=None, osm_id="way/777")
    (pack / "buildings.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "radius_m": 2000, "features": [feat]}),
        encoding="utf-8")
    (pack / "dossier").mkdir()
    (pack / "dossier" / "heights.yaml").write_text(
        "buildings:\n  - osm_id: way/777\n    height_m: 50\n    kind: original\n"
        "    source: Petrie 1883\n", encoding="utf-8")
    block = buildings.build_forms(pack, grid=make_grid())
    row = block["by_side"]["front"][0]
    assert row["height_m"] == 50.0 and row["height_source"] == "literature"
    assert row["height_kind"] == "original" and row["source_ref"] == "Petrie 1883"


def test_map_uses_only_parsed_height() -> None:
    """height=1000 без height_m — штриховка, а не «высокий» дом."""
    import geosite.cartography as cart

    frame = cart.Frame(lat0=0.0, lon0=0.0, radius_m=200.0, x=0.0, y=0.0, side=400.0)
    ring = [[0.0002, 0.0002], [0.0006, 0.0002], [0.0006, 0.0006], [0.0002, 0.0006],
            [0.0002, 0.0002]]
    geom = {"type": "Polygon", "coordinates": [ring]}
    feats = [{"props": {"kind": "building", "height": "1000", "height_m": None}, "geom": geom},
             {"props": {"kind": "building", "height": "100", "height_m": 100.0}, "geom": geom}]
    svg, count, _ = cart._draw_buildings(frame, feats, uid="")
    assert count == 2
    assert "url(#hatch" in svg[0]
    assert "url(#hatch" not in svg[1]
    assert cart._height_fill(None).startswith("url(#hatch")


# ── ревью #85 (второй заход): сшивка линий, незамкнутые контуры, building=no


def test_split_outer_lines_are_stitched_into_one_house() -> None:
    a = [(LON, LAT), (LON + 0.001, LAT), (LON + 0.001, LAT + 0.001)]
    b = [(LON + 0.001, LAT + 0.001), (LON, LAT + 0.001), (LON, LAT)]
    payload = {"elements": [{"type": "relation", "id": 5, "tags": {"building": "yes", "type": "multipolygon"},
                             "members": [
                                 {"type": "way", "ref": 1, "role": "outer",
                                  "geometry": [{"lon": x, "lat": y} for x, y in a]},
                                 {"type": "way", "ref": 2, "role": "outer",
                                  "geometry": [{"lon": x, "lat": y} for x, y in b]},
                             ]}]}
    geo = buildings.to_geojson(payload, osm_date="2027-01-01")
    assert len(geo["features"]) == 1
    ring = geo["features"][0]["geometry"]["coordinates"][0]
    assert len(ring) == 5 and ring[0] == ring[-1] and not geo.get("skipped")


def test_unclosed_contour_skipped_with_reason() -> None:
    payload = {"elements": [{"type": "way", "id": 7, "tags": {"building": "yes"},
                             "geometry": [{"lon": LON, "lat": LAT},
                                          {"lon": LON + 0.001, "lat": LAT},
                                          {"lon": LON + 0.001, "lat": LAT + 0.001}]}]}
    geo = buildings.to_geojson(payload, osm_date="2027-01-01")
    assert geo["features"] == []
    assert geo["skipped"][0]["osm_id"] == "way/7"
    assert "не замкнут" in geo["skipped"][0]["reason"]


def test_building_no_is_excluded() -> None:
    payload = {"elements": [{"type": "way", "id": 8, "tags": {"building": "no"},
                             "geometry": [{"lon": LON, "lat": LAT},
                                          {"lon": LON + 0.001, "lat": LAT},
                                          {"lon": LON + 0.001, "lat": LAT + 0.001},
                                          {"lon": LON, "lat": LAT}]}]}
    geo = buildings.to_geojson(payload, osm_date="2027-01-01")
    assert geo["features"] == []


def test_rings_are_closed_in_geojson() -> None:
    """GeoJSON-кольцо: первая и последняя точки совпадают."""
    outer = [{"lon": LON, "lat": LAT}, {"lon": LON + 0.001, "lat": LAT},
             {"lon": LON + 0.001, "lat": LAT + 0.001}, {"lon": LON, "lat": LAT + 0.001},
             {"lon": LON, "lat": LAT}]
    payload = {"elements": [{"type": "way", "id": 9, "tags": {"building": "yes"},
                             "geometry": outer}]}
    geo = buildings.to_geojson(payload, osm_date="2027-01-01")
    ring = geo["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]


# ── ревью #85 (4): азимут через саму команду geosite buildings, сетка рельефа aeqd


def test_cmd_buildings_uses_grid_crs_for_azimuth(tmp_path: Path, monkeypatch) -> None:
    """Лондон-подобный пакет: сетка aeqd, рельеф в ней же. Дом в 113 м справа, истинный
    азимут 232,9° — сектор 申, а не 坤 (ошибка на 2,27° давала 坤)."""
    from types import SimpleNamespace

    from pyproj import Transformer as Tr

    from geosite import cli

    lat, lon = 51.5, 0.0
    aeqd = f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs"
    pack = {"schema": "site_pack/2",
            "site": {"lat": lat, "lon": lon, "elev_m": 50.0, "utm_epsg": 32630,
                     "grid_crs": aeqd, "grid_crs_kind": "aeqd"},
            "orientation": {"facing_true_deg": 135.0},
            "files": {"dtm": {"source": "test", "kind": "dtm", "resolution_m": 90.0,
                              "source_resolution_m": 30.0}},
            "sectors": [{"mountain": "坤", "from_deg": 217.5, "to_deg": 232.5},
                        {"mountain": "申", "from_deg": 232.5, "to_deg": 247.5}]}
    (tmp_path / "site_pack.json").write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
    tr_out = Tr.from_crs("EPSG:4326", aeqd, always_xy=True)
    x0, y0 = tr_out.transform(lon, lat)
    fwd = Tr.from_crs(aeqd, "EPSG:4326", always_xy=True)
    az = math.radians(232.9)
    cx, cy = x0 + 113 * math.sin(az), y0 + 113 * math.cos(az)
    ring = [(cx - 4, cy - 4), (cx + 4, cy - 4), (cx + 4, cy + 4), (cx - 4, cy + 4)]
    geom = [{"lon": x, "lat": y} for x, y in (list(fwd.transform(px, py)) for px, py in ring)]
    geom.append(geom[0])
    payload = {"elements": [{"type": "way", "id": 42, "tags": {"building": "yes", "height": "30"},
                             "geometry": geom}],
               "osm3s": {"timestamp_osm_base": "2027-01-01T00:00:00Z"}}

    grid = dem.DemGrid(data=np.full((40, 40), 50.0, dtype="float32"),
                       transform=Affine(30.0, 0.0, x0 - 600.0, 0.0, -30.0, y0 + 600.0),
                       crs=aeqd, resolution_m=30.0)
    grid.kind = "dtm"
    monkeypatch.setattr(buildings, "fetch_raw", lambda *a, **kw: payload)
    monkeypatch.setattr("geosite.dtm.grid", lambda *a, **kw: (grid, {"source": "test"}))
    rc = cli.cmd_buildings(SimpleNamespace(pack=str(tmp_path), offline=True))
    assert rc == 0
    block = json.loads((tmp_path / "site_pack.json").read_text(encoding="utf-8"))["built_forms"]
    rows = [r for side in block["by_side"].values() for r in side]
    assert len(rows) == 1, rows
    assert rows[0]["mountain"] == "申" and rows[0]["side"] == "right", rows[0]
