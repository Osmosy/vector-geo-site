"""V1: проект QGIS рядом с пакетом — слои, стили, `site.qgz`.

Проверки офлайн на реальном пакете Лондона: файлы на месте, GeoPackage читается SQLite,
геометрия в блобах GPKG, проект — валидный zip с XML, все пути относительные и существуют.
Открытие проекта самим QGIS проверяется отдельно в образе `qgis/qgis`
(`scripts/qgis_validate_project.py`), потому что PyQGIS в пакет не входит.
"""

from __future__ import annotations

import json
import re
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from geosite import qgis_project

ROOT = Path(__file__).resolve().parents[1]
LONDON = ROOT / "examples" / "london-city" / "site_pack.json"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("qgis-london")
    summary = qgis_project.build(LONDON, out)
    return out, summary


def test_project_is_a_zip_with_valid_xml(built):
    out, summary = built
    qgz = out / summary["project"]
    assert qgz.exists() and qgz.suffix == ".qgz"
    with zipfile.ZipFile(qgz) as archive:
        names = archive.namelist()
        assert "site.qgs" in names
        xml = archive.read("site.qgs")
    root = ET.fromstring(xml)
    assert root.tag == "qgis"


def test_all_layer_paths_are_relative_and_exist(built):
    out, summary = built
    with zipfile.ZipFile(out / summary["project"]) as archive:
        root = ET.fromstring(archive.read("site.qgs"))
    sources = [node.text for node in root.iter("datasource")]
    assert len(sources) == len(summary["layers"])
    for source in sources:
        path_part = source.split("|")[0]
        assert not Path(path_part).is_absolute(), f"{source}: путь абсолютный"
        assert (out / path_part).exists(), f"{source}: файла нет"


def test_every_gpkg_opens_and_layers_are_declared(built):
    out, summary = built
    gpkg_files = sorted((out / "layers").glob("*.gpkg"))
    assert gpkg_files, "нет ни одного GeoPackage"
    for path in gpkg_files:
        con = sqlite3.connect(path)
        try:
            contents = {row[0] for row in con.execute("select table_name from gpkg_contents")}
            geometries = {row[0] for row in con.execute(
                "select table_name from gpkg_geometry_columns")}
            assert contents == geometries, path.name
            for table in contents:
                count = con.execute(f'select count(*) from "{table}"').fetchone()[0]
                assert count > 0, f"{path.name}:{table} пуст"
                blob = con.execute(f'select geom from "{table}" limit 1').fetchone()[0]
                assert blob[:2] == b"GP", f"{path.name}:{table} — не GPKG-заголовок"
                assert blob[2:3] == b"\x00", "версия заголовка GPKG должна быть 0"
        finally:
            con.close()


def test_rings_and_sectors_match_the_pack(built):
    out, summary = built
    pack = json.loads(LONDON.read_text(encoding="utf-8"))
    con = sqlite3.connect(out / "layers" / "rings.gpkg")
    try:
        rings = con.execute("select count(*) from rings").fetchone()[0]
        sectors = con.execute("select count(*) from sectors").fetchone()[0]
        labels = con.execute("select count(*) from sector_labels").fetchone()[0]
    finally:
        con.close()
    assert rings == len(qgis_project.RING_RADII_M)
    assert sectors == len(pack["sectors"]) == 24
    assert labels == 24


def test_summary_lists_groups_and_skips_with_reasons(built):
    _out, summary = built
    groups = {layer["group"] for layer in summary["layers"]}
    assert groups <= set(qgis_project.GROUPS)
    assert {"Вода", "24 горы", "Ось и стороны", "Солнце"} <= groups
    for item in summary["skipped"]:
        assert item["reason"], "пропуск обязан нести причину"


def test_no_qgis_import_inside_src():
    """`import qgis_project` — наш модуль; запрещён именно PyQGIS, поэтому совпадение по слову."""
    forbidden = re.compile(r"(^|\s)(import\s+qgis|from\s+qgis)(\.|\s|$)")
    for path in (ROOT / "src").rglob("*.py"):
        assert not forbidden.search(path.read_text(encoding="utf-8")), \
            f"{path}: пакет не должен импортировать PyQGIS (GPL)"
