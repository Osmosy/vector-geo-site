"""Минимальный писатель GeoPackage: только то, что нужно слоям QGIS.

Зависимостей нет: GeoPackage — это SQLite со своим набором таблиц, а геометрия — WKB с
заголовком GPKG. Своя запись выбрана потому, что fiona/pyogrio/osgeo в окружении нет, а
тянуть GDAL ради семи слоёв не хочется.

Что поддерживается: точки, линии, полигоны (в том числе с дырами), один SRS на файл,
атрибуты — строки, целые и вещественные. Чего нет и что поэтому не обещается: пространственных
индексов (QGIS работает и без них), стилей внутри файла (стили лежат отдельными `.qml`) и
чтения — писатель одноразовый, читает QGIS.
"""

from __future__ import annotations

import sqlite3
import struct
from dataclasses import dataclass, field
from pathlib import Path

GEOM_TYPES = {"point": 1, "linestring": 2, "polygon": 3}

_APPLICATION_ID = 0x47504B47          # 'GPKG'
_USER_VERSION = 10200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS gpkg_spatial_ref_sys (
    srs_name TEXT NOT NULL,
    srs_id INTEGER NOT NULL PRIMARY KEY,
    organization TEXT NOT NULL,
    organization_coordsys_id INTEGER NOT NULL,
    definition TEXT NOT NULL,
    description TEXT
);
CREATE TABLE IF NOT EXISTS gpkg_contents (
    table_name TEXT NOT NULL PRIMARY KEY,
    data_type TEXT NOT NULL,
    identifier TEXT UNIQUE,
    description TEXT DEFAULT '',
    last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE,
    srs_id INTEGER
);
CREATE TABLE IF NOT EXISTS gpkg_geometry_columns (
    table_name TEXT NOT NULL,
    column_name TEXT NOT NULL,
    geometry_type_name TEXT NOT NULL,
    srs_id INTEGER NOT NULL,
    z TINYINT NOT NULL,
    m TINYINT NOT NULL,
    CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name)
);
"""

_SQL_TYPES = {str: "TEXT", int: "INTEGER", float: "REAL", bool: "INTEGER"}


def wkb_point(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def wkb_line(points: list[tuple[float, float]]) -> bytes:
    body = b"".join(struct.pack("<dd", x, y) for x, y in points)
    return struct.pack("<BII", 1, 2, len(points)) + body


def wkb_polygon(rings: list[list[tuple[float, float]]]) -> bytes:
    out = struct.pack("<BII", 1, 3, len(rings))
    for ring in rings:
        closed = list(ring)
        if closed[0] != closed[-1]:
            closed.append(closed[0])
        out += struct.pack("<I", len(closed))
        out += b"".join(struct.pack("<dd", x, y) for x, y in closed)
    return out


def gpkg_blob(wkb: bytes, srs_id: int) -> bytes:
    """Заголовок GPKG: 'GP', версия 0, флаги (little-endian, без конверта), srs_id, WKB."""
    return b"GP" + struct.pack("<BBi", 0, 0x01, srs_id) + wkb


@dataclass
class Layer:
    name: str
    geometry: str
    fields: dict[str, type]
    description: str = ""
    rows: list[tuple[bytes, dict]] = field(default_factory=list)
    extent: list[float] | None = None


class GeoPackage:
    """Писатель одного GeoPackage-файла с несколькими слоями."""

    def __init__(self, path: Path, *, srs_id: int, srs_name: str, srs_wkt: str,
                 organization: str = "EPSG"):
        self.path = Path(path)
        self.srs_id = srs_id
        self.srs_name = srs_name
        self.srs_wkt = srs_wkt
        self.organization = organization
        self.layers: dict[str, Layer] = {}

    # --- описание слоёв -------------------------------------------------
    def layer(self, name: str, geometry: str, fields: dict[str, type], *,
              description: str = "") -> Layer:
        if geometry not in GEOM_TYPES:
            raise ValueError(f"{name}: геометрия {geometry!r} вне {sorted(GEOM_TYPES)}")
        reserved = {"geom", "fid"} & set(fields)
        if reserved:
            raise ValueError(f"{name}: поля {sorted(reserved)} заняты геометрией и ключом")
        if name in self.layers:
            raise ValueError(f"слой {name} уже объявлен")
        layer = Layer(name=name, geometry=geometry, fields=fields, description=description)
        self.layers[name] = layer
        return layer

    def add(self, name: str, wkb: bytes, props: dict, *, extent: tuple[float, ...] | None = None):
        layer = self.layers[name]
        clean = {k: props.get(k) for k in layer.fields}
        layer.rows.append((gpkg_blob(wkb, self.srs_id), clean))
        if extent:
            if layer.extent is None:
                layer.extent = list(extent)
            else:
                layer.extent = [min(layer.extent[0], extent[0]), min(layer.extent[1], extent[1]),
                                max(layer.extent[2], extent[2]), max(layer.extent[3], extent[3])]

    # --- запись ---------------------------------------------------------
    def write(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        con = sqlite3.connect(self.path)
        try:
            con.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
            con.execute(f"PRAGMA user_version = {_USER_VERSION}")
            con.executescript(_SCHEMA)
            con.execute(
                "INSERT OR REPLACE INTO gpkg_spatial_ref_sys "
                "(srs_name, srs_id, organization, organization_coordsys_id, definition, description)"
                " VALUES (?,?,?,?,?,'')",
                (self.srs_name, self.srs_id, self.organization, self.srs_id, self.srs_wkt))
            for layer in self.layers.values():
                self._write_layer(con, layer)
            con.commit()
        finally:
            con.close()
        return self.path

    def _write_layer(self, con: sqlite3.Connection, layer: Layer) -> None:
        columns = ", ".join(f'"{name}" {_SQL_TYPES[typ]}' for name, typ in layer.fields.items())
        con.execute(f'CREATE TABLE "{layer.name}" (fid INTEGER PRIMARY KEY AUTOINCREMENT, '
                    f'geom BLOB{", " + columns if columns else ""})')
        placeholders = ", ".join("?" for _ in layer.fields)
        names = ", ".join(f'"{name}"' for name in layer.fields)
        insert = f'INSERT INTO "{layer.name}" (geom{", " + names if names else ""}) ' \
                 f'VALUES (?{", " + placeholders if placeholders else ""})'
        for blob, props in layer.rows:
            con.execute(insert, [blob, *[props.get(k) for k in layer.fields]])
        con.execute(
            "INSERT INTO gpkg_contents (table_name, data_type, identifier, description, "
            "min_x, min_y, max_x, max_y, srs_id) VALUES (?,?,?,?,?,?,?,?,?)",
            (layer.name, "features", layer.name, layer.description,
             *(layer.extent or (None, None, None, None)), self.srs_id))
        con.execute(
            "INSERT INTO gpkg_geometry_columns (table_name, column_name, geometry_type_name, "
            "srs_id, z, m) VALUES (?, 'geom', ?, ?, 0, 0)",
            (layer.name, layer.geometry.upper(), self.srs_id))
