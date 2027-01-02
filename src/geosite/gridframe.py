"""Одна сетка и поправка сходимости для пакета (грабли ревью #84-#85).

Рельеф, профили, здания, карты и 3D считают в одной сетке — `site.grid_crs`
(UTM или aeqd) — и берут одну поправку сходимости меридианов. Поправка выводится из
самой сетки (UTM), а не из метки `grid_crs_kind` в пакете: метка может разойтись с
реальным рельефом (Лондон: в пакете aeqd, рельеф считался в UTM — ось уходила на 2,27°).
"""

from __future__ import annotations

import math
from typing import Any


def grid_crs(pack: dict, grid: Any = None) -> str:
    """CRS, в котором построен рельеф: grid.crs, иначе site.grid_crs, иначе utm_epsg."""
    crs = getattr(grid, "crs", None) if grid is not None else None
    if crs:
        return str(crs)
    site = pack.get("site") or {}
    return str(site.get("grid_crs") or f"EPSG:{site['utm_epsg']}")


def _epsg(crs: str) -> int | None:
    low = str(crs).lower()
    if low.startswith("epsg:"):
        try:
            return int(low.split(":")[1])
        except ValueError:
            return None
    return None


def is_utm(crs: str) -> bool:
    low = str(crs).lower()
    if "+proj=utm" in low:
        return True
    epsg = _epsg(crs)
    return epsg is not None and (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760)


def convergence_deg(lat: float, lon: float, crs: str) -> float:
    """Сходимость меридианов γ = atan(tan(λ−λ0)·sin φ): 0 для aeqd, формула UTM для UTM."""
    from pyproj import CRS

    if not is_utm(crs):
        return 0.0
    crs_obj = CRS.from_user_input(crs)
    epsg = crs_obj.to_epsg()
    lon0: float | None = None
    if epsg is not None and (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        base = 32600 if epsg <= 32660 else 32700
        lon0 = (epsg - base - 1) * 6.0 - 180.0 + 3.0
    if lon0 is None:
        for token in crs_obj.to_proj4().split():
            if token.startswith("+lon_0="):
                lon0 = float(token.split("=")[1])
                break
    if lon0 is None:
        return 0.0
    dlon = math.radians(lon - lon0)
    return math.degrees(math.atan(math.tan(dlon) * math.sin(math.radians(lat))))


def frame(pack: dict, grid: Any = None) -> dict:
    """Сетка, переходник lon/lat → сетка, начало координат точки и поправка."""
    from pyproj import Transformer

    site = pack.get("site") or {}
    crs = grid_crs(pack, grid)
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x0, y0 = tr.transform(site["lon"], site["lat"])
    return {"crs": crs, "transformer": tr, "x0": x0, "y0": y0,
            "conv": convergence_deg(site["lat"], site["lon"], crs)}
