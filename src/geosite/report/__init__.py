"""Отчёт по объекту из пакета: ``geosite report`` (блок О).

Сборка: пакет → таблицы и рисунки, ``text.yaml`` → выводы, ключи ``--pdf`` и
``--no-view3d`` управляют необязательными частями.
"""

from .build import TEMPLATE_VERSION, build
from .textbook import ReportError

__all__ = ["build", "TEMPLATE_VERSION", "ReportError"]
