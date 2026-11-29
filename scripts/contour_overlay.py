"""Горизонтали рельефа с водой и вершинами эталона — для глаз, а не для теста.

Зачем: ожидания `expect.yaml` по хребтам и воде проверяются числами, но увидеть, что хребет
действительно там, где написано, можно только картинкой. Скрипт рисует:

- горизонтали DTM (GEDTM30 через COG, первый путь `dtm`), шаг подбирается по рельефу;
- воду из фикстуры OSM эталона: линии русел и заливку водоёмов;
- вершины из `terrain.ring_max` **и из строк `source:`** — точка в расстоянии и азимуте
  с подписью высоты; вершина без высоты — пустой треугольник с именем;
- участок (красный крест) и кольца 0.5 и 2 км.

Всё обрезается кругом выборки: и рельеф, и границы. Раньше границы брались по данным, и у
Чунцина длинная Янцзы растягивала картинку на десятки километров — участок терялся.

Ничего не утверждает и не пишет в репозиторий: результат — PNG для ручной сверки.
Нужен `matplotlib` (в проектный venv не входит, ставится отдельно).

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

# Вершина в `ring_max`: «九华山 116 м, 1.79 км, 169° — OSM natural=peak ...»
RING_PEAK = re.compile(r"(?P<name>[^\s,()]+)\s+(?P<h>\d+(?:\.\d+)?)\s*м,\s*"
                       r"(?P<d>[\d.]+)\s*км,\s*(?P<az>\d+)°")
# Вершина в `source:`: «吴山 74 м в 0.90 км (117°)»
TEXT_PEAK = re.compile(r"(?P<name>[^\s,;()]+)\s+(?P<h>\d+(?:\.\d+)?)\s*м\s+в\s+"
                       r"(?P<d>[\d.]+)\s*км\s*\((?P<az>[\d.]+)°\)")
# То же без высоты: «枇杷山 в 2.2 км (268°)»
TEXT_PEAK_NO_HEIGHT = re.compile(r"(?P<name>[^\s,;()]+)\s+в\s+(?P<d>[\d.]+)\s*км\s*"
                                 r"\((?P<az>[\d.]+)°\)")

STOP_NAMES = {"OSM", "к", "в", "на", "и"}


def _load(path: Path) -> dict:
    if path.suffix == ".gz":
        return json.loads(gzip.open(path, "rt", encoding="utf-8").read())
    return json.loads(path.read_text(encoding="utf-8"))


def _peaks(expect: dict) -> list[dict]:
    """Вершины: из `terrain.ring_max` и из строк `source:`, без повторов по имени."""
    out: list[dict] = []
    seen: set[str] = set()

    def add(name: str, height: float | None, dist: float, azimuth: float) -> None:
        if not name or name in STOP_NAMES or name in seen:
            return
        if not re.search(r"[\u3400-\u9fff]|[A-Za-z]", name):
            return
        seen.add(name)
        out.append({"name": name, "height": height, "dist_km": dist, "azimuth": azimuth})

    # у классических эталонов `terrain` лежит внутри `world`, у мировых — на верхнем уровне
    terrain = (expect.get("world") or {}).get("terrain") or expect.get("terrain") or {}
    for row in (terrain.get("ring_max") or []):
        match = RING_PEAK.search(str(row.get("from") or ""))
        if match:
            add(match["name"], float(match["h"]), float(match["d"]), float(match["az"]))

    for line in (expect.get("source") or []):
        text = str(line)
        for match in TEXT_PEAK.finditer(text):
            add(match["name"], float(match["h"]), float(match["d"]), float(match["az"]))
        for match in TEXT_PEAK_NO_HEIGHT.finditer(text):
            add(match["name"], None, float(match["d"]), float(match["az"]))
    return out


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from pyproj import Transformer

    from geosite import dtm, geo, water

    # подписи вершин — китайские; без CJK-шрифта matplotlib рисует пустые прямоугольники
    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "Noto Serif CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", help="каталог эталона в tests/golden")
    parser.add_argument("--out", required=True, help="куда писать PNG")
    parser.add_argument("--radius", type=float, default=None,
                        help="радиус круга, км (по умолчанию из site.yaml, не больше 8)")
    parser.add_argument("--step", type=float, default=None, help="шаг горизонталей, м")
    parser.add_argument("--min-area", type=float, default=0.02,
                        help="водоёмы мельче, км², не заливать (по умолчанию 0.02)")
    args = parser.parse_args()

    golden = ROOT / "tests" / "golden" / args.site
    site = yaml.safe_load((golden / "site.yaml").read_text(encoding="utf-8"))
    expect = yaml.safe_load((golden / "expect.yaml").read_text(encoding="utf-8")) or {}
    lat, lon = float(site["lat"]), float(site["lon"])
    radius_km = min(float(args.radius or site.get("radius_km") or 8.0), 8.0)
    radius_m = radius_km * 1000.0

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
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x0, y0 = to_utm.transform(lon, lat)

    # Круг выборки: всё вне него — не «нет данных», а «не смотрели». Маска честнее обрезки.
    xx, yy = np.meshgrid(xs - x0, ys - y0)
    outside = np.hypot(xx, yy) > radius_m
    filled = np.ma.masked_where(outside | ~np.isfinite(data), data)

    payload = _load(golden / "fixtures" / "osm-water.json.gz")
    features = water.parse_features(payload, lat=lat, lon=lon, radius_m=radius_m)

    fig, ax = plt.subplots(figsize=(11, 11), dpi=220)
    vmin, vmax = float(filled.min()), float(filled.max())
    step = args.step or (10.0 if vmax - vmin < 200 else 25.0)
    levels = np.arange(math.floor(vmin / step) * step, vmax + step, step)
    shade = ax.contourf(xs, ys, filled, levels=60, cmap="Greys", alpha=0.35)
    lines = ax.contour(xs, ys, filled, levels=levels, colors="#555", linewidths=0.6)
    ax.clabel(lines, levels=levels[::max(1, len(levels) // 10)], inline=True, fontsize=6,
              fmt="%d")
    fig.colorbar(shade, ax=ax, shrink=0.6, label="высота, м")

    drawn_areas = 0
    for feature in features:
        if feature.kind == "sea" or not feature.coords:
            continue
        xy = [to_utm.transform(px, py) for px, py in feature.coords]
        fx, fy = zip(*xy)
        if feature.geom == "area":
            # мелкие пруды в застройке дают тёмное пятно и ничего не объясняют
            area_km2 = abs(sum(fx[i] * fy[i + 1] - fx[i + 1] * fy[i]
                               for i in range(len(fx) - 1))) / 2.0 / 1e6
            if area_km2 < args.min_area:
                continue
            ax.fill(fx, fy, color="#3b7dd8", alpha=0.45, linewidth=0)
            drawn_areas += 1
            if feature.name:
                ax.annotate(feature.name, (np.mean(fx), np.mean(fy)), fontsize=6,
                            color="#12386b")
        else:
            ax.plot(fx, fy, color="#2a6fd6", linewidth=1.0, alpha=0.8)

    # Подписи всех объектов — в одном расчёте: участок, кольца и вершины. Подпись участка
    # ставится первой, ей уступают остальные; кольца — вторыми, вершины — третьими.
    placed: list[tuple[float, float]] = []
    label_dx = radius_m * 0.06
    label_dy = radius_m * 0.05
    label_step = radius_m * 0.12

    def place(px: float, py: float, text: str, *, color: str = "#111", size: int = 7) -> None:
        lx, ly = px + label_dx, py
        for step_i in range(8):
            ang = math.radians(45.0 * step_i)
            cand = (px + label_dx * math.cos(ang), py + label_dy * math.sin(ang))
            if all(math.hypot(cand[0] - ax_, cand[1] - ay_) > label_step
                   for ax_, ay_ in placed):
                lx, ly = cand
                break
        placed.append((lx, ly))
        ax.annotate(text, (lx, ly), fontsize=size, va="center", color=color, zorder=8,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.6, shrinkA=0, shrinkB=5),
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))

    ax.plot([x0], [y0], marker="+", color="#c0392b", markersize=16, mew=2.2, zorder=7)
    place(x0, y0, "участок", color="#c0392b", size=8)

    for ring in (0.5, 2.0):
        if ring > radius_km:
            continue
        ax.add_patch(Circle((x0, y0), ring * 1000.0, fill=False, lw=1.5,
                            ls=(0, (5, 3)), color="#8e44ad", alpha=0.9, zorder=5))
        place(x0, y0 + ring * 1000.0, f"кольцо {ring:g} км", color="#5b2c6f")

    for peak in sorted(_peaks(expect), key=lambda p: p["dist_km"]):
        az = math.radians(peak["azimuth"])
        px = x0 + peak["dist_km"] * 1000.0 * math.sin(az)
        py = y0 + peak["dist_km"] * 1000.0 * math.cos(az)
        hollow = peak["height"] is None
        ax.plot([px], [py], marker="^", markersize=7,
                markerfacecolor=("none" if hollow else "#111"), markeredgecolor="#111")
        if hollow:
            place(px, py, f"{peak['name']}\n{peak['dist_km']:.2f} км, {peak['azimuth']:.0f}°")
        else:
            place(px, py, f"{peak['name']} {peak['height']:.0f} м\n"
                          f"{peak['dist_km']:.2f} км, {peak['azimuth']:.0f}°")

    # север и масштаб: сетка север-верх, но сказать это надо явно
    ax.annotate("", xy=(x0 - radius_m * 0.9, y0 + radius_m * 0.95),
                xytext=(x0 - radius_m * 0.9, y0 + radius_m * 0.75),
                arrowprops=dict(arrowstyle="-|>", color="#111", lw=1.4))
    ax.annotate("N", (x0 - radius_m * 0.9, y0 + radius_m * 0.99), fontsize=10, ha="center")
    ax.plot([x0 - radius_m * 0.95, x0 - radius_m * 0.95 + 1000.0],
            [y0 - radius_m * 0.95] * 2, color="#111", lw=2.4)
    ax.annotate("1 км", (x0 - radius_m * 0.95 + 500.0, y0 - radius_m * 0.87), fontsize=8,
                ha="center")

    ax.set_xlim(x0 - radius_m * 1.03, x0 + radius_m * 1.03)
    ax.set_ylim(y0 - radius_m * 1.03, y0 + radius_m * 1.03)
    ax.set_aspect("equal")
    ax.set_title(f"{args.site}: рельеф {info.get('source')} ({info.get('name')}) в круге "
                 f"{radius_km:g} км, горизонтали через {step:.0f} м\n"
                 f"вода — OSM (ODbL), вершины — из expect.yaml (пустой треугольник — высоты "
                 f"в источнике нет), участок {lat:.4f}, {lon:.4f}",
                 fontsize=9, loc="left")
    ax.set_xlabel(f"x, м ({crs})")
    ax.set_ylabel("y, м")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(labelsize=7)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    peaks = _peaks(expect)
    print(f"{args.site}: {out}  вершин {len(peaks)} (без высоты "
          f"{sum(1 for p in peaks if p['height'] is None)}), водоёмов залито {drawn_areas}, "
          f"DTM {info.get('source')} {vmin:.0f}…{vmax:.0f} м в круге {radius_km:g} км")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
