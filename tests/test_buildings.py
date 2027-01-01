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
                      {"lon": LON + 0.0001, "lat": LAT + 0.0001}]},
        {"type": "way", "id": 1, "tags": {"building": "construction", "height": "99"},
         "geometry": [{"lon": LON, "lat": LAT}, {"lon": LON + 0.0001, "lat": LAT},
                      {"lon": LON + 0.0001, "lat": LAT + 0.0001}]},
    ]}
    first = buildings.to_geojson(payload, osm_date="2027-01-01")
    second = buildings.to_geojson(payload, osm_date="2027-01-01")
    assert json.dumps(first, sort_keys=True, ensure_ascii=False) == \
        json.dumps(second, sort_keys=True, ensure_ascii=False)
    assert len(first["features"]) == 1 and first["features"][0]["properties"]["height_m"] == 12.0
