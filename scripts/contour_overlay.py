"""Горизонтали рельефа с водой и вершинами эталона — для глаз, а не для теста.

Зачем: ожидания `expect.yaml` по хребтам и воде проверяются числами, но увидеть, что хребет
действительно там, где написано, можно только картинкой. Скрипт рисует:

- горизонтали DTM (GEDTM30 через COG, первый путь `dtm`), шаг подбирается по рельефу;
- воду из фикстуры OSM эталона: линии русел и заливку водоёмов;
- вершины из `terrain.ring_max` — точка в расстоянии и азимуте с подписью высоты;
- участок (красный крест) и кольца 0.5 и 2 км.

Ничего не утверждает и не пишет в репозиторий: результат — PNG для ручной сверки.

    python scripts/contour_overlay.py hangzhou-west-lake --out /tmp/hangzhou.png
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict:
    if path.suffix == ".gz":
        return json.loads(gzip.open(path, "rt", encoding="utf-8").read())
    return json.loads(path.read_text(encoding="utf-8"))


def _peaks(expect: dict) -> list[dict]:
    """Вершины из эталона: имя, высота, расстояние, азимут — как записано в `from`."""
    out = []
    pattern = re.compile(r"(?P<name>[^\s,]+)\s+(?P<h>\d+)\s*м,\s*(?P<d>[\d.]+)\s*км,\s*(?P<az>\d+)°")
    # у классических эталонов `terrain` лежит внутри `world`, у мировых — на верхнем уровне
    terrain = (expect.get("world") or {}).get("terrain") or expect.get("terrain") or {}
    for row in (terrain.get("ring_max") or []):
        match = pattern.search(str(row.get("from") or ""))
        if not match:
            continue
        out.append({"mountain": row.get("mountain"), "name": match["name"],
                    "height": float(match["h"]), "dist_km": float(match["d"]),
                    "azimuth": float(match["az"]), "min": row.get("min")})
    return out


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # подписи вершин — китайские; без CJK-шрифта matplotlib рисует пустые прямоугольники
    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "Noto Serif CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    from pyproj import Transformer

    from geosite import dtm, geo, water

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", help="каталог эталона в tests/golden")
    parser.add_argument("--out", required=True, help="куда писать PNG")
    parser.add_argument("--radius", type=float, default=8.0, help="радиус, км (по умолчанию 8)")
    parser.add_argument("--step", type=float, default=None, help="шаг горизонталей, м")
    args = parser.parse_args()

    golden = ROOT / "tests" / "golden" / args.site
    site = yaml.safe_load((golden / "site.yaml").read_text(encoding="utf-8"))
    expect = yaml.safe_load((golden / "expect.yaml").read_text(encoding="utf-8")) or {}
    lat, lon = float(site["lat"]), float(site["lon"])
    radius_km = float(site.get("radius_km") or args.radius)

    crs = geo.crs_str(geo.grid_crs(lat, lon, 20)["crs"])
    grid, info = dtm.grid(lat, lon, crs=crs, radius_km=radius_km)
    if grid is None:
        print("DTM не получен:", info.get("reason"))
        return 1

    data = grid.data
    tr = grid.transform
    rows, cols = data.shape
    xs = tr.c + (np.arange(cols) + 0.5) * tr.a
    ys = tr.f + (np.arange(rows) + 0.5) * tr.e
    filled = np.where(np.isfinite(data), data, np.nan)

    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x0, y0 = to_utm.transform(lon, lat)

    payload = _load(golden / "fixtures" / "osm-water.json.gz")
    features = water.parse_features(payload, lat=lat, lon=lon, radius_m=radius_km * 1000.0)

    fig, ax = plt.subplots(figsize=(11, 11), dpi=220)
    vmin, vmax = float(np.nanmin(filled)), float(np.nanmax(filled))
    step = args.step or (10.0 if vmax - vmin < 200 else 25.0)
    levels = np.arange(math.floor(vmin / step) * step, vmax + step, step)
    shade = ax.contourf(xs, ys, filled, levels=60, cmap="Greys", alpha=0.35)
    lines = ax.contour(xs, ys, filled, levels=levels, colors="#555", linewidths=0.6)
    ax.clabel(lines, levels=levels[::max(1, len(levels) // 12)], inline=True, fontsize=6,
              fmt="%d")
    fig.colorbar(shade, ax=ax, shrink=0.6, label="высота, м")

    for feature in features:
        if feature.kind == "sea":
            continue
        xy = [to_utm.transform(px, py) for px, py in feature.coords]
        if not xy:
            continue
        fx, fy = zip(*xy)
        if feature.geom == "area":
            ax.fill(fx, fy, color="#3b7dd8", alpha=0.45, linewidth=0)
        else:
            ax.plot(fx, fy, color="#2a6fd6", linewidth=1.0, alpha=0.8)
        if feature.name and feature.geom == "area":
            ax.annotate(feature.name, (np.mean(fx), np.mean(fy)), fontsize=6, color="#12386b")

    for peak in _peaks(expect):
        az = math.radians(peak["azimuth"])
        px = x0 + peak["dist_km"] * 1000.0 * math.sin(az)
        py = y0 + peak["dist_km"] * 1000.0 * math.cos(az)
        ax.plot([px], [py], marker="^", color="#111", markersize=7)
        ax.annotate(f"{peak['name']} {peak['height']:.0f} м\n{peak['dist_km']:.2f} км, "
                    f"{peak['azimuth']:.0f}°",
                    (px, py), xytext=(6, 4), textcoords="offset points", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))

    ax.plot([x0], [y0], marker="+", color="#c0392b", markersize=16, mew=2.2)
    ax.annotate("участок", (x0, y0), xytext=(8, -12), textcoords="offset points",
                fontsize=8, color="#c0392b")
    for ring in (0.5, 2.0):
        circle = plt.Circle((x0, y0), ring * 1000.0, fill=False, lw=1.5,
                            ls=(0, (5, 3)), color="#8e44ad", alpha=0.9, zorder=5)
        ax.add_patch(circle)
        ax.annotate(f"кольцо {ring:g} км", (x0 + ring * 1000.0 * 0.71, y0 + ring * 1000.0 * 0.71),
                    fontsize=7, color="#5b2c6f", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))

    # север и масштаб: сетка север-верх (азимутальная и UTM), но сказать это надо явно
    span = max(xs.max() - xs.min(), ys.max() - ys.min())
    ax.annotate("", xy=(xs.min() + span * 0.06, ys.max() - span * 0.02),
                xytext=(xs.min() + span * 0.06, ys.max() - span * 0.12),
                arrowprops=dict(arrowstyle="-|>", color="#111", lw=1.4))
    ax.annotate("N", (xs.min() + span * 0.06, ys.max() - span * 0.005), fontsize=10,
                ha="center")
    ax.plot([xs.min() + span * 0.05, xs.min() + span * 0.05 + 1000.0],
            [ys.min() + span * 0.04] * 2, color="#111", lw=2.4)
    ax.annotate("1 км", (xs.min() + span * 0.05 + 500.0, ys.min() + span * 0.05), fontsize=8,
                ha="center")

    ax.set_aspect("equal")
    ax.set_title(f"{args.site}: рельеф {info.get('source')} ({info.get('name')}), "
                 f"горизонтали через {step:.0f} м\n"
                 f"вода — OSM (ODbL), вершины — из expect.yaml, участок {lat:.4f}, {lon:.4f}",
                 fontsize=9, loc="left")
    ax.set_xlabel(f"x, м ({crs})")
    ax.set_ylabel("y, м")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(labelsize=7)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    print(f"{args.site}: {out}  вершин {len(_peaks(expect))}, водных объектов {len(features)}, "
          f"DTM {info.get('source')} {vmin:.0f}…{vmax:.0f} м")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
