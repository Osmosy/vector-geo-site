#!/usr/bin/env python3
"""Снимок проекта QGIS без экрана (V1/V2): PNG для проверки глазами и артефактов CI.

Запуск в образе:

    docker run --rm -v "$PWD/examples/london-city:/data" -v "$PWD/scripts:/scripts:ro" \\
        qgis/qgis:3.34 sh -c "QT_QPA_PLATFORM=offscreen python3 /scripts/qgis_render.py \\
            /data/site.qgz /data/qgis.png 1200"

Скрипт живёт вне пакета: PyQGIS — GPL, `geosite` его не импортирует.
"""

from __future__ import annotations

import sys


def main(project_path: str, out_png: str, size: int = 1200) -> int:
    from qgis.PyQt.QtCore import QSize
    from qgis.PyQt.QtGui import QColor
    from qgis.core import (Qgis, QgsApplication, QgsCoordinateReferenceSystem,
                           QgsCoordinateTransform, QgsMapRendererSequentialJob, QgsMapSettings,
                           QgsProject, QgsRectangle)

    app = QgsApplication([], False)
    app.initQgis()
    try:
        project = QgsProject.instance()
        project.read(project_path)
        layers = [layer for layer in project.mapLayers().values() if layer.isValid()]
        if not layers:
            print("в проекте нет валидных слоёв", file=sys.stderr)
            return 1
        # combineExtentWith в PyQt меняет прямоугольник на месте и возвращает None
        extent = QgsRectangle()
        first = True
        for layer in layers:
            layer_extent = layer.extent()
            if layer_extent.isNull():
                continue
            # растр может быть в другой СК (DEM в aeqd, слои в UTM): охват переводим в СК проекта
            if layer.crs() != project.crs():
                transform = QgsCoordinateTransform(layer.crs(), project.crs(), project)
                layer_extent = transform.transformBoundingBox(layer_extent)
            if first:
                extent = QgsRectangle(layer_extent)
                first = False
            else:
                extent.combineExtentWith(layer_extent)
        settings = QgsMapSettings()
        settings.setLayers(layers)
        settings.setDestinationCrs(project.crs())
        settings.setExtent(extent)
        settings.setOutputSize(QSize(size, size))
        settings.setBackgroundColor(QColor("#f4efe2"))
        job = QgsMapRendererSequentialJob(settings)
        job.start()
        job.waitForFinished()
        image = job.renderedImage()
        if not image.save(out_png):
            print(f"не удалось сохранить {out_png}", file=sys.stderr)
            return 1
        print(f"QGIS {Qgis.version()}: снимок {out_png} ({size}×{size}), слоёв {len(layers)}, "
              f"охват {extent.toString(0)}")
        return 0
    finally:
        app.exitQgis()


if __name__ == "__main__":
    args = sys.argv[1:]
    raise SystemExit(main(args[0] if args else "site.qgz",
                          args[1] if len(args) > 1 else "qgis.png",
                          int(args[2]) if len(args) > 2 else 1200))
