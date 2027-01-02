"""Снимок и сверка пакета при пересборке примеров (ревью #94).

Снимок — плоские пары «путь → значение» без тяжёлых списков (вода — числом).
Сверка: изменение или удаление значения — ошибка, если путь не разрешён
(--allow — регулярное выражение; algo.* и four_spirits.*.azimuth_deg разрешены всегда);
добавленные поля печатаются как «добавлено» и не считаются ошибкой.
"""
from __future__ import annotations

import json
import re
import sys

ALLOW_ALWAYS = (r"^algo\.", r"^four_spirits\..*\.azimuth_deg$")
LIST_LEN_KEYS = {"water"}


def flatten(obj, prefix="", out=None):
    out = {} if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else k
            if k in LIST_LEN_KEYS and isinstance(v, list):
                out[key + ".__len__"] = len(v)
            else:
                flatten(v, key, out)
    elif isinstance(obj, list):
        if all(isinstance(x, (int, float, str, bool)) or x is None for x in obj) and len(obj) <= 8:
            out[prefix] = obj
        else:
            out[prefix + ".__len__"] = len(obj)
            for i, x in enumerate(obj):
                if len(obj) <= 30:
                    flatten(x, f"{prefix}[{i}]", out)
    else:
        out[prefix] = obj
    return out


def main() -> int:
    mode, before, after = sys.argv[1], sys.argv[2], sys.argv[3]
    allow = sys.argv[4] if len(sys.argv) > 4 else ""
    if mode == "snapshot":
        with open(before, encoding="utf-8") as f:
            data = flatten(json.load(f))
        with open(after, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        return 0
    with open(before, encoding="utf-8") as f:
        a = json.load(f)
    with open(after, encoding="utf-8") as f:
        b = json.load(f)
    pats = list(ALLOW_ALWAYS) + ([allow] if allow else [])
    def allowed(key):
        return any(re.search(p, key) for p in pats)
    bad = []
    for k in sorted(set(a) | set(b)):
        if k not in b:
            if not allowed(k):
                bad.append(f"удалено {k}: было {a[k]!r}")
        elif k not in a:
            print(f"  добавлено {k} = {b[k]!r}")
        elif a[k] != b[k]:
            if allowed(k):
                print(f"  изменено (разрешено) {k}: {a[k]!r} → {b[k]!r}")
            else:
                bad.append(f"изменено {k}: {a[k]!r} → {b[k]!r}")
    if bad:
        print("НЕОЖИДАННЫЕ ИЗМЕНЕНИЯ (останов):")
        for line in bad[:20]:
            print("  " + line)
        if len(bad) > 20:
            print(f"  … ещё {len(bad) - 20}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
