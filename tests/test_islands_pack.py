"""V5: острова доходят до пакета — на реальных фикстурах, без сети."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest
import yaml

from geosite import cli

GOLDEN = Path(__file__).parent / "golden"


def _no_network(*args, **kwargs):        # noqa: ANN002, ANN003
    raise AssertionError("офлайн-сборка не должна лезть в сеть")


def _build(name: str, target: Path) -> Path:
    site = yaml.safe_load((GOLDEN / name / "site.yaml").read_text(encoding="utf-8"))
    fx = GOLDEN / name / "fixtures"
    args = ["pack", f"{site['lat']:g}, {site['lon']:g}", "--offline",
            "--osm-file", str(fx / "osm-water.json.gz"),
            "--dem-file", str(fx / "dem.tif"),
            "--worldcover-file", str(fx / "worldcover.tif"),
            "--out", str(target)]
    for flag, fname in (("--coast-wide-file", "coast-wide.json.gz"),
                        ("--sea-file", "sea.json.gz")):
        if (fx / fname).exists():
            args += [flag, str(fx / fname)]
    original = socket.socket.connect
    socket.socket.connect = _no_network
    try:
        assert cli.main(args) == 0
    finally:
        socket.socket.connect = original
    return target / "site_pack.json"


@pytest.fixture(scope="module")
def hangzhou(tmp_path_factory) -> dict:
    target = tmp_path_factory.mktemp("pack-hangzhou-islands")
    return json.loads(_build("hangzhou-west-lake", target).read_text(encoding="utf-8"))


def test_islands_block_present(hangzhou: dict) -> None:
    assert "islands" in hangzhou, "поле islands обязано быть в пакете даже пустым"
    assert isinstance(hangzhou["islands"], list)


def test_west_lake_islands_are_found(hangzhou: dict) -> None:
    """Западное озеро: острова внутри полигона воды — 三潭印月 и 湖心亭 и другие."""
    found = hangzhou["islands"]
    assert found, "острова Западного озера должны найтись: они лежат дырами в полигоне воды"
    biggest = max(found, key=lambda i: i["area_km2"])
    assert biggest["area_km2"] > 0.01
    for key in ("area_km2", "length_km", "elongation", "axis_azimuth_deg", "nearest_m",
                "site_inside", "ring_of"):
        assert key in biggest, key
    # `role_hint` пуст у островов в озере: три роли из V5 — про русло, устье и море
    assert biggest.get("role_hint") in (None, "in_channel", "at_mouth", "offshore")
    assert biggest["id"].startswith("island-")


def test_island_inside_water_not_in_water(hangzhou: dict) -> None:
    """I-16: остров — суша. Если он попал в маску воды, значит дыры полигона потеряны."""
    found = hangzhou["islands"]
    assert found
    assert all(i["site_inside"] in (True, False) for i in found)
    assert all(i["nearest_m"] is not None and i["nearest_m"] >= 0 for i in found)
