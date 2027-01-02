"""QGIS, сквозная проверка: луч 子 на проекте Гизы идёт по истинному северу (ревью #88)."""

from __future__ import annotations

import math
import sqlite3
import struct
from pathlib import Path

from geosite import gridframe, qgis_project

ROOT = Path(__file__).resolve().parents[1]
GIZA = ROOT / "examples" / "giza-khufu" / "site_pack.json"


def _gpkg_line(blob: bytes) -> list[tuple[float, float]]:
    """Точки LineString из GPKG-блоба (заголовок GPKG + WKB)."""
    flags = blob[3]
    env = (flags >> 1) & 7
    off = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env]
    bo = "<" if blob[off] == 1 else ">"
    off += 1
    gtype = struct.unpack(bo + "I", blob[off:off + 4])[0]
    off += 4
    assert gtype == 2, gtype
    n = struct.unpack(bo + "I", blob[off:off + 4])[0]
    off += 4
    pts = []
    for _ in range(n):
        x, y = struct.unpack(bo + "dd", blob[off:off + 16])
        off += 16
        pts.append((x, y))
    return pts


def test_giza_zi_ray_follows_true_north(tmp_path) -> None:
    """Сквозной: собрать проект Гизы, взять слой sectors (GPKG), луч 子.

    В UTM 36 истинный север — это −γ в сетке (γ ≈ −0,93°), поэтому луч 子 отклонён на +0,93°.
    Если поправка потеряется (например, EPSG зоны не распознан — γ молча 0), тест упадёт.
    """
    qgis_project.build(GIZA, tmp_path)
    con = sqlite3.connect(tmp_path / "layers" / "rings.gpkg")
    try:
        blob = con.execute("select geom from sectors where mountain = '子'").fetchone()[0]
    finally:
        con.close()
    pts = _gpkg_line(blob)
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    grid_az = math.degrees(math.atan2(x1 - x0, y1 - y0))
    conv = gridframe.convergence_deg(29.979098, 31.134238, "EPSG:32636")
    assert abs(conv) > 0.5, conv
    assert abs(grid_az - (-conv)) < 0.1, (grid_az, conv)
    assert abs(grid_az) > 0.5        # не «просто ноль»: прежняя ошибка в UTM давала 0°
