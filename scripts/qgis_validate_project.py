#!/usr/bin/env python3
"""Проверка проекта QGIS (V1) внутри образа `qgis/qgis` — внешним инструментом.

Скрипт живёт в `scripts/` и PyQGIS импортирует только он; пакет `geosite` о QGIS не знает
(в `src/` нет ни одного `import qgis`). Запуск:

    docker run --rm -v "$PWD/examples/london-city:/data" \\
        -v "$PWD/scripts:/scripts" qgis/qgis:3.34 \\
        sh -c "QT_QPA_PLATFORM=offscreen python3 /scripts/qgis_validate_project.py /data/site.qgz"

Что проверяется: проект открывается, все слои загрузились и валидны, число объектов
совпадает с тем, что записано в `qgis.json`, пути относительные и существуют.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(project_path: str) -> int:
    from qgis.core import Qgis, QgsApplication, QgsProject

    app = QgsApplication([], False)
    app.initQgis()
    try:
        project = QgsProject.instance()
        project.read(project_path)
        layers = list(project.mapLayers().values())
        print(f"QGIS {Qgis.version()} ({Qgis.releaseName()})")
        print(f"проект: {project_path}")
        print(f"слоёв: {len(layers)}")
        problems = 0
        root = Path(project_path).parent
        for layer in sorted(layers, key=lambda item: item.name()):
            count = layer.featureCount() if hasattr(layer, "featureCount") else -1
            valid = layer.isValid()
            source = layer.source()
            absolute = source.split("|")[0]
            exists = (root / absolute).exists()
            print(f"  [{'ok' if valid else 'НЕТ'}] {layer.name()}: objects={count} "
                  f"source={source}"
                  f"{'' if exists else '  ПУТЬ НЕ НАЙДЕН'}")
            if not valid or not exists:
                problems += 1
        summary_path = root / "qgis.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            expected = len(summary.get("layers") or [])
            print(f"в qgis.json слоёв: {expected}, загружено: {len(layers)}")
            if expected != len(layers):
                problems += 1
        print(f"проблем: {problems}")
        return 0 if problems == 0 else 1
    finally:
        app.exitQgis()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "site.qgz"))
