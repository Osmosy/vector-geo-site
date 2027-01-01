"""Текстовая часть отчёта: ``text.yaml`` и подстановка чисел пакета (О2).

Числа в тексте пишутся ссылкой на путь в пакете: ``{{ four_spirits.back.rel_elev_m }}``.
Неизвестный путь — ошибка сборки, а не пустая строка: иначе опечатка молча
превращается в «толкование без числа».
"""

from __future__ import annotations

import re
from typing import Any

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_.]+)\s*\}\}")
MISSING = "толкование не подготовлено"


class ReportError(Exception):
    """Ошибка сборки отчёта: её видит человек, а не трассировка."""


def _fmt(value: Any) -> str:
    """Число в русской записи: десятичная запятая, без хвостовых нулей."""
    if isinstance(value, bool) or value is None:
        return "да" if value is True else "нет" if value is False else "—"
    if isinstance(value, float):
        # нули срезаются только в дробной части: 1730.0 → «1730», а не «173»
        text = f"{value:.6f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text.replace(".", ",").replace("-", "−")
    return str(value).replace("-", "−") if isinstance(value, int) and value < 0 else str(value)


def flatten(pack: dict, prefix: str = "") -> dict[str, str]:
    """Плоский словарь скалярных значений: ``four_spirits.back.rel_elev_m`` → «97,4»."""
    out: dict[str, str] = {}
    for key, value in pack.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, path + "."))
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, dict):
                    out.update(flatten(item, f"{path}.{i}."))
                elif not isinstance(item, (list, dict)):
                    out[f"{path}.{i}"] = _fmt(item)
        else:
            out[path] = _fmt(value)
    return out


class TextBook:
    """Ключ раздела → текст. Ключи плоские, через точку: ``verdict.lead``."""

    def __init__(self, data: dict | None, ctx: dict[str, str] | None = None):
        self.data = data or {}
        self.ctx = ctx or {}

    @property
    def empty(self) -> bool:
        return not self.data

    def _sub(self, text: str, key: str) -> str:
        def one(match: re.Match) -> str:
            path = match.group(1)
            if path not in self.ctx:
                raise ReportError(
                    f"text.yaml: неизвестный путь {{{{{path}}}}} в ключе «{key}» — "
                    "такого поля в пакете нет")
            return self.ctx[path]
        return PLACEHOLDER.sub(one, text)

    def get(self, key: str) -> str | None:
        """Текст раздела или None. Списки не принимаются — для них get_list."""
        raw = self.data.get(key)
        if raw is None:
            return None
        if isinstance(raw, (list, dict)):
            raise ReportError(f"text.yaml: ключ «{key}» должен быть строкой")
        return self._sub(str(raw), key)

    def get_list(self, key: str) -> list[str]:
        raw = self.data.get(key)
        if raw is None:
            return []
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list):
            raise ReportError(f"text.yaml: ключ «{key}» должен быть списком строк")
        return [self._sub(str(x), key) for x in raw]

    def or_missing(self, key: str) -> str:
        text = self.get(key)
        return text if text else f'<span class="meta">{MISSING}</span>'
