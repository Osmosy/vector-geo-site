"""Проба 3D-страницы (В1): MapLibre одним файлом, без сервера и интернета.

Собирает `view3d_probe.html`: MapLibre GL JS + worker + Terrain RGB тайлы рельефа
вшиты в один файл. Проверка — вручную/через браузер: страница открывается двойным
щелчком, внешних запросов ноль, высота по щелчку совпадает с DTM.

Запуск: python scripts/probe_view3d.py --pack examples/london-city --out /tmp/probe3d.html
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geosite import dtm, gridframe  # noqa: E402
from geosite.cartography import _png_rgba  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "geosite" / "view3d_assets"
ZOOM = 13


def _tile_x(lon: float, z: int) -> int:
    return int((lon + 180.0) / 360.0 * (2 ** z))


def _tile_y(lat: float, z: int) -> int:
    r = math.radians(lat)
    return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * (2 ** z))


def _pixel_lonlat(tx: int, ty: int, z: int) -> tuple[np.ndarray, np.ndarray]:
    """lon/lat центров пикселей тайла 256×256 (Web Mercator)."""
    n = 2 ** z
    size = 256
    xs = (tx + (np.arange(size) + 0.5) / size) / n * 360.0 - 180.0
    ys = (ty + (np.arange(size) + 0.5) / size) / n
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * ys))))
    lon, lat = np.meshgrid(xs, lat)
    return lon, lat


def _sample_grid(grid, lon: np.ndarray, lat: np.ndarray, to_grid) -> np.ndarray:
    gx, gy = to_grid.transform(lon.ravel(), lat.ravel())
    cols, rows = ~grid.transform @ (gx, gy)
    cols = np.clip(cols, 0, grid.data.shape[1] - 1.001)
    rows = np.clip(rows, 0, grid.data.shape[0] - 1.001)
    c0, r0 = cols.astype(int), rows.astype(int)
    fc, fr = cols - c0, rows - r0
    z = np.asarray(grid.data, dtype="float32")
    z = np.where(np.isnan(z), np.nanmin(z), z)
    v = (z[r0, c0] * (1 - fc) * (1 - fr) + z[r0, c0 + 1] * fc * (1 - fr)
         + z[r0 + 1, c0] * (1 - fc) * fr + z[r0 + 1, c0 + 1] * fc * fr)
    return v.reshape(lon.shape)


def terrain_tiles(grid, site: dict, radius_km: float, z: int = ZOOM) -> dict[str, str]:
    """Terrain RGB тайлы рельефа вокруг точки: {z/x/y: base64 PNG}."""
    from pyproj import Transformer

    to_grid = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    lat, lon = site["lat"], site["lon"]
    dlon = radius_km * 1000 / (111_320.0 * math.cos(math.radians(lat)))
    dlat = radius_km * 1000 / 110_540.0
    x0, x1 = _tile_x(lon - dlon, z), _tile_x(lon + dlon, z)
    y0, y1 = _tile_y(lat + dlat, z), _tile_y(lat - dlat, z)
    tiles: dict[str, str] = {}
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            plon, plat = _pixel_lonlat(tx, ty, z)
            h = _sample_grid(grid, plon, plat, to_grid)
            v = np.clip(np.round((h + 10000.0) * 10.0), 0, 0xFFFFFF).astype(np.uint32)
            rgba = np.zeros((*h.shape, 4), dtype="uint8")
            rgba[..., 0] = (v >> 16) & 255
            rgba[..., 1] = (v >> 8) & 255
            rgba[..., 2] = v & 255
            rgba[..., 3] = 255
            tiles[f"{z}/{tx}/{ty}"] = base64.b64encode(_png_rgba(rgba)).decode()
    return tiles


def tile_bounds(tiles: dict[str, str]) -> list[float]:
    """Границы вшитых тайлов [запад, юг, восток, север] — за ними запросов быть не должно."""
    xs, ys = [], []
    z = ZOOM
    for key in tiles:
        zz, tx, ty = key.split("/")
        xs.append(int(tx))
        ys.append(int(ty))
    n = 2 ** z
    west = min(xs) / n * 360.0 - 180.0
    east = (max(xs) + 1) / n * 360.0 - 180.0
    south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (max(ys) + 1) / n))))
    north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * min(ys) / n))))
    return [round(west, 6), round(south, 6), round(east, 6), round(north, 6)]


def build_html(tiles: dict[str, str], point: dict, *, maplibre_js: str, maplibre_css: str,
               worker_js: str, bounds: list[float], service: bool = True) -> str:
    data = json.dumps(tiles, separators=(",", ":"))
    point_json = json.dumps(point)
    bounds_json = json.dumps(bounds)
    worker_b64 = base64.b64encode(worker_js.encode("utf-8")).decode()
    probe_css = ("" if service else "#probe{display:none;}")
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>3D-проба места</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>{maplibre_css}
html,body{{margin:0;height:100%;height:100dvh;overflow:hidden;}}
#map{{position:absolute;inset:0;}}
#probe{{position:absolute;left:8px;top:8px;z-index:5;background:#fffdf7;padding:6px 10px;
font:13px sans-serif;border:1px solid #c9bda8;max-width:calc(100% - 36px);
max-height:35vh;overflow-y:auto;}}
#probe pre{{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;}}
.maplibregl-ctrl-attrib{{font-size:11px;}}
{probe_css}
</style></head>
<body><div id="map"></div><div id="probe">загрузка…</div>
<script>{maplibre_js}</script>
<script>
(function() {{
  const WORKER_B64 = "{worker_b64}";
  const workerCode = new TextDecoder().decode(Uint8Array.from(atob(WORKER_B64), c => c.charCodeAt(0)));
  maplibregl.setWorkerUrl(URL.createObjectURL(new Blob([workerCode], {{type: "text/javascript"}})));
  const TILES = {data};
  const BOUNDS = {bounds_json};
  maplibregl.addProtocol("probe", (params) => {{
    const key = params.url.replace("probe://", "");
    const b64 = TILES[key];
    if (!b64) return Promise.reject(new Error("нет тайла " + key));
    const bin = atob(b64);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return Promise.resolve({{data: arr.buffer}});
  }});
  const point = {point_json};
  const show = (obj) => {{
    window.__probe = obj;
    document.title = JSON.stringify(obj);
    document.getElementById("probe").innerHTML = '<pre id="probe-json">PROBE_JSON ' +
      JSON.stringify(obj) + '</pre>';
  }};
  const ATTRIB = '© OpenStreetMap contributors, GEDTM30 (30 м)';
  const demSource = (id) => ({{type: "raster-dem", tiles: ["probe://{{z}}/{{x}}/{{y}}"],
      tileSize: 256, minzoom: {ZOOM}, maxzoom: {ZOOM}, encoding: "mapbox",
      bounds: BOUNDS, attribution: ATTRIB}});
  let map;
  try {{
    map = new maplibregl.Map({{
      container: "map", center: [point.lon, point.lat], zoom: 14, pitch: 55,
      bearing: point.bearing, maxBounds: BOUNDS, attributionControl: true, hash: false,
      style: {{
        version: 8,
        // рельеф и отмывка — из двух отдельных источников (рекомендация MapLibre: чище картинка)
        sources: {{demTerrain: demSource("demTerrain"), demHill: demSource("demHill")}},
        layers: [{{id: "bg", type: "background", paint: {{"background-color": "#fffdf7"}}}},
                 {{id: "hill", type: "hillshade", source: "demHill",
                   paint: {{"hillshade-exaggeration": 0.6}}}}],
        terrain: {{source: "demTerrain", exaggeration: 1}}
      }}
    }});
  }} catch (e) {{
    show({{ok: false, error: String(e)}});
    return;
  }}
  const errors = [];
  map.on("error", (e) => errors.push(String(e && e.error ? e.error.message : e)));
  map.once("idle", () => {{
    setTimeout(() => {{
      let rel = null, abs = null;
      try {{
        rel = map.queryTerrainElevation([point.lon, point.lat]);
        // queryTerrainElevation возвращает высоту относительно центра экрана; абсолютная —
        // это результат плюс map.transform.elevation (ревью #89)
        abs = (rel === null || rel === undefined) ? null : rel + map.transform.elevation;
      }} catch (e) {{ errors.push(String(e)); }}
      let terrain = null;
      try {{ terrain = map.getTerrain() ? map.getTerrain().exaggeration : null; }} catch (e) {{ errors.push(String(e)); }}
      show({{ok: errors.length === 0, errors, elev_rel: rel, elev_abs: abs, terrain,
             bearing: map.getBearing(), bounds: BOUNDS,
             gl: !!map.painter && !!map.painter.context,
             tilesLoaded: map.areTilesLoaded(), version: maplibregl.version || null,
             page_w: window.innerWidth, scroll_w: document.documentElement.scrollWidth,
             resources: performance.getEntriesByType("resource").map(r => r.name)
                          .filter(n => !n.startsWith("blob:") && !n.startsWith("data:"))}});
    }}, 800);
  }});
}})();
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", default="/tmp/probe3d.html")
    ap.add_argument("--radius-km", type=float, default=3.0)
    ap.add_argument("--final", action="store_true", help="готовая страница: без служебной строки")
    args = ap.parse_args()
    pack = json.loads((Path(args.pack) / "site_pack.json").read_text(encoding="utf-8"))
    site = pack["site"]
    fr = gridframe.frame(pack)
    grid, info = dtm.grid(site["lat"], site["lon"], crs=fr["crs"],
                          radius_km=args.radius_km + 0.5, resolution_m=30.0)
    if grid is None:
        print("нет DTM:", info.get("reason"))
        return 1
    tiles = terrain_tiles(grid, site, args.radius_km)
    # камера смотрит на точку со стороны фасада: bearing = facing + 180 (Лондон 135° → 315°)
    facing = float((pack.get("orientation") or {}).get("facing_true_deg") or 0.0)
    html = build_html(
        tiles, {"lat": site["lat"], "lon": site["lon"], "bearing": (facing + 180.0) % 360.0,
                "facing": facing},
        maplibre_js=(ASSETS / "maplibre-gl.js").read_text(encoding="utf-8"),
        maplibre_css=(ASSETS / "maplibre-gl.css").read_text(encoding="utf-8"),
        worker_js=(ASSETS / "maplibre-gl-csp-worker.js").read_text(encoding="utf-8"),
        bounds=tile_bounds(tiles), service=not args.final)
    out = Path(args.out)
    out.write_text(html, encoding="utf-8")
    print(f"проба: {out} ({out.stat().st_size / 1e6:.1f} МБ, тайлов {len(tiles)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
