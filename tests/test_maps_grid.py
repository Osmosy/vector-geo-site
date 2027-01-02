"""Карты и QGIS — в той же сетке, что рельеф (issue #86): aeqd у Лондона."""

from __future__ import annotations

import json

import pytest

from geosite import cartography, gridframe, qgis_project


def _london_like(tmp_path):
    aeqd = ("+proj=aeqd +lat_0=51.5138 +lon_0=-0.0984 +datum=WGS84 +units=m +no_defs")
    pack = {"schema": "site_pack/2",
            "site": {"lat": 51.5138, "lon": -0.0984, "elev_m": 26.3, "utm_epsg": 32630,
                     "grid_crs": aeqd, "grid_crs_kind": "aeqd"},
            "orientation": {"facing_true_deg": 135.0},
            "files": {"dtm": {"source": "test", "kind": "dtm", "resolution_m": 90.0,
                              "source_resolution_m": 30.0}},
            "sectors": [{"mountain": "申", "from_deg": 232.5, "to_deg": 247.5,
                         "rings": [{"r_km": [0.0, 2.0], "max_rel_elev_m": 10.0}]}],
            "four_spirits": {}}
    (tmp_path / "site_pack.json").write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
    return pack


def test_map_builds_relief_in_grid_crs_not_utm(tmp_path, monkeypatch) -> None:
    """Карта: рельеф и векторы в aeqd, а не в utm_epsg — иначе сектора повёрнуты."""
    pack = _london_like(tmp_path)
    seen = {}

    def fake_grid(lat, lon, *, crs, radius_km, resolution_m=30.0):
        seen["crs"] = str(crs)
        return None, {"reason": "тест"}

    monkeypatch.setattr("geosite.dtm.grid", fake_grid)
    with pytest.raises(SystemExit):
        cartography.render(tmp_path, mode="landscape")
    assert seen["crs"] == pack["site"]["grid_crs"]
    assert gridframe.is_utm(seen["crs"]) is False


def test_qgis_crs_is_grid_crs(tmp_path) -> None:
    pack = _london_like(tmp_path)
    crs = qgis_project._crs_of(pack)
    assert "aeqd" in crs.to_proj4()
    crs_giza = qgis_project._crs_of({"site": {"utm_epsg": 32636, "grid_crs": "EPSG:32636",
                                               "lat": 30.0, "lon": 31.0}})
    assert crs_giza.to_epsg() == 32636
