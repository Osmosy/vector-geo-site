#!/usr/bin/env python3
"""Сверка наших уклонов и экспозиции средствами QGIS/GDAL (V2).

Запуск в образе QGIS, рядом с проектом V1:

    docker run --rm -v "$PWD/examples/london-city:/data" -v "$PWD/scripts:/scripts:ro" \\
        qgis/qgis:3.34 sh -c "QT_QPA_PLATFORM=offscreen python3 /scripts/qgis_crosscheck.py \\
            /data/site_pack.json /data/layers/dsm.tif /data/qgis_crosscheck.md"

Считается чужим инструментом (`gdal:slope`, `gdal:aspect` через QGIS Processing) и сравнивается
с нашими числами из пакета. Наши расчёты не заменяются: это проверка, а не расчёт.

Что не сверяется и почему — пишется в таблицу отдельными строками, чтобы «не смотрели» не
превращалось в «совпало».
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

TOLERANCES = {"slope_deg": 1.0, "aspect_deg": 10.0}
FLAT_SLOPE_DEG = 2.0


def main(pack_path: str, dem_path: str, out_md: str) -> int:
    # плагин processing в образе qgis/qgis лежит отдельно от site-packages
    for candidate in ("/usr/share/qgis/python/plugins", "/usr/lib/python3/dist-packages/qgis/plugins"):
        if Path(candidate).exists() and candidate not in sys.path:
            sys.path.append(candidate)

    from qgis.core import QgsApplication

    pack = json.loads(Path(pack_path).read_text(encoding="utf-8"))
    point = pack.get("point") or {}
    site = pack.get("site") or {}
    rows: list[tuple[str, str, str, str]] = []

    app = QgsApplication([], False)
    app.initQgis()
    try:
        from qgis.analysis import QgsNativeAlgorithms
        from qgis.core import QgsApplication as App
        from qgis.core import QgsProcessingFeedback

        App.processingRegistry().addProvider(QgsNativeAlgorithms())
        from processing.core.Processing import Processing

        Processing.initialize()

        from qgis.core import Qgis

        qgis_version = f"{Qgis.version()} ({Qgis.releaseName()})"
        dem = Path(dem_path)
        if not dem.exists():
            rows.append(("slope_deg", _fmt(point.get("slope_deg")), "—",
                         "растр рельефа не положен в проект (другая СК DEM) — сверять нечего"))
            rows.append(("aspect_deg", _fmt(point.get("aspect_deg")), "—",
                         "то же: нужен dsm.tif в СК пакета"))
            _write(out_md, rows, qgis_version, pack_path, dem_path)
            return 0

        import processing

        tmp = Path(tempfile.mkdtemp(prefix="qgis-crosscheck-"))
        slope_tif = tmp / "slope.tif"
        aspect_tif = tmp / "aspect.tif"
        # GDAL по умолчанию даёт проценты; нам нужны градусы, как в пакете
        processing.run("gdal:slope", {"INPUT": str(dem), "BAND": 1, "SCALE": 1.0,
                                      "AS_PERCENT": False, "COMPUTE_EDGES": False,
                                      "Z_FACTOR": 1.0, "OUTPUT": str(slope_tif)},
                       feedback=QgsProcessingFeedback())
        processing.run("gdal:aspect", {"INPUT": str(dem), "BAND": 1, "Z_FACTOR": 1.0,
                                       "TRIG_ANGLE": False, "ZERO_FLAT": False,
                                       "COMPUTE_EDGES": False, "OUTPUT": str(aspect_tif)},
                       feedback=QgsProcessingFeedback())

        slope_qgis, aspect_qgis = _sample(slope_tif, aspect_tif, float(site["lat"]),
                                          float(site["lon"]))
        slope_ours = point.get("slope_deg")
        aspect_ours = point.get("aspect_deg")
        rows.append(("slope_deg", _fmt(slope_ours), _fmt(slope_qgis),
                     _verdict_linear(slope_ours, slope_qgis, TOLERANCES["slope_deg"])))
        # на почти плоском месте экспозиция не определена: азимут нормали гуляет от шума DEM,
        # и «расхождение 135°» здесь значит только то, что сверять нечего
        flat = slope_ours is not None and float(slope_ours) < FLAT_SLOPE_DEG
        rows.append(("aspect_deg", _fmt(aspect_ours), _fmt(aspect_qgis),
                     ("уклон < 2° — экспозиция не определена, сверка не имеет смысла" if flat
                      else _verdict_aspect(aspect_ours, aspect_qgis, TOLERANCES["aspect_deg"]))))
        rows.append(("hillshade", "figures/hillshade", "—",
                     "визуальная сверка: снимок отмывки кладётся артефактом, глазами специалиста"))
        rows.append(("D8 flow direction", "flow_choice по воде", "—",
                     "GRASS r.watershed не запускался: без него сравнение было бы выдумкой"))
        rows.append(("positive/negative openness", "видимость и горизонт", "—",
                     "слой открытости берётся из GEDTM30 (C3) — сверка после подключения LSP"))
        rows.append(("contours", "contours.gpkg", "—",
                     "горизонтали в пакет V1 не пишутся: нет слоя, нечего сравнивать"))

        _write(out_md, rows, qgis_version, pack_path, dem_path)
        return 0
    finally:
        app.exitQgis()


def _sample(slope_tif: Path, aspect_tif: Path, lat: float, lon: float):
    """Значения в точке участка — средствами QGIS: rasterio в образе нет и не нужен."""
    from qgis.core import (QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsPointXY,
                           QgsProject, QgsRasterLayer)

    def value(path: Path) -> float:
        layer = QgsRasterLayer(str(path), path.stem)
        if not layer.isValid():
            return float("nan")
        to_layer = QgsCoordinateTransform(QgsCoordinateReferenceSystem("EPSG:4326"), layer.crs(),
                                          QgsProject.instance())
        point = to_layer.transform(QgsPointXY(lon, lat))
        sampled, ok = layer.dataProvider().sample(point, 1)
        return float(sampled) if ok else float("nan")

    return value(slope_tif), value(aspect_tif)


def _fmt(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}"


def _verdict_linear(ours, qgis, tolerance: float) -> str:
    if ours is None or qgis is None:
        return "нет одного из значений"
    delta = abs(float(ours) - float(qgis))
    return f"Δ {delta:.1f} {'≤' if delta <= tolerance else '>'} {tolerance:g}"


def _verdict_aspect(ours, qgis, tolerance: float) -> str:
    if ours is None or qgis is None:
        return "нет одного из значений"
    delta = abs((float(ours) - float(qgis) + 180.0) % 360.0 - 180.0)
    return f"Δ {delta:.1f}° {'≤' if delta <= tolerance else '>'} {tolerance:g}°"


def _write(out_md: str, rows, qgis_version: str, pack_path: str, dem_path: str) -> None:
    from datetime import date

    lines = [f"# Сверка средствами QGIS — {Path(pack_path).parent.name}", "",
             f"Дата: {date.today().isoformat()}. QGIS: `{qgis_version}`. "
             f"Пакет: `{pack_path}`. Рельеф: `{dem_path}`.", "",
             "| Слой | у нас | QGIS/GDAL | вывод |", "|---|---|---|---|"]
    lines += [f"| {name} | {ours} | {qgis} | {verdict} |" for name, ours, qgis, verdict in rows]
    lines += ["", "Наши расчёты не заменяются: сверка показывает, где инструмент и наш код "
                  "расходятся, и где сверять было нечего."]
    text = "\n".join(lines) + "\n"
    Path(out_md).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3
                          else "qgis_crosscheck.md"))
