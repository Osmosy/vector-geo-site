#!/usr/bin/env bash
# Единственный правильный путь пересборки трёх примеров (ревью #94).
#
# Не запускать `geosite pack` руками: без --osm-file и --coast-wide-file у Лондона
# «море» становится null (present: null — «не смотрели»), без profile/buildings —
# пропадают блоки built_forms/profiles. Только этот скрипт.
#
# Останавливается, если изменилось то, чего не ждали: значения до/после сверяются
# по снимку (scripts/rebuild_guard.py). Разрешены изменения algo.*, появление
# four_spirits.*.azimuth_deg и новые поля. Для намеренного изменения другого поля
# передать ALLOW='регулярка' (например ALLOW='^sea\\.').
set -euo pipefail
cd "$(dirname "$0")/.."

GEOSITE="${GEOSITE:-}"
if [ -z "$GEOSITE" ]; then
  if [ -x .venv/bin/geosite ]; then GEOSITE=.venv/bin/geosite; else GEOSITE=geosite; fi
fi
PY="${PYTHON:-python3}"
FIX=tests/golden/london-city/fixtures
GIZA="29.979098, 31.134238"
LONDON="51.5138, -0.0984"
ALLOW="${ALLOW:-}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

run() { env -u PYTHONPATH "$GEOSITE" "$@"; }
snap() { "$PY" scripts/rebuild_guard.py snapshot "$1" "$2"; }
check() { "$PY" scripts/rebuild_guard.py compare "$1" "$2" "$ALLOW"; }

for name in giza-khufu london-city london-city-compass; do
  snap "examples/$name/site_pack.json" "$TMP/$name.before.json"
done

echo "→ giza-khufu"
run pack "$GIZA" --facing 0 --offline --out examples/giza-khufu
run profile --pack examples/giza-khufu --offline
run buildings --pack examples/giza-khufu --offline

echo "→ london-city"
run pack "$LONDON" --year 2018 --osm-file "$FIX/osm-water.json.gz" \
    --coast-wide-file "$FIX/coast-wide.json.gz" --offline --out examples/london-city
run profile --pack examples/london-city --offline
run buildings --pack examples/london-city --offline

echo "→ london-city-compass"
run pack "$LONDON" --facing 180 --year 2018 --osm-file "$FIX/osm-water.json.gz" \
    --coast-wide-file "$FIX/coast-wide.json.gz" --offline --out examples/london-city-compass
run profile --pack examples/london-city-compass --offline
run buildings --pack examples/london-city-compass --offline

failed=0
for name in giza-khufu london-city london-city-compass; do
  echo "→ проверка $name"
  snap "examples/$name/site_pack.json" "$TMP/$name.after.json"
  check "$TMP/$name.before.json" "$TMP/$name.after.json" || failed=1
  run validate "examples/$name/site_pack.json" >/dev/null
done

"$PY" - <<'EOF' || failed=1
import json
for n in ("giza-khufu", "london-city", "london-city-compass"):
    p = json.load(open(f"examples/{n}/site_pack.json", encoding="utf-8"))
    sea = p.get("sea") or {}
    if sea.get("present") is None:
        raise SystemExit(f"СТОП {n}: sea.present = null (забыт --coast-wide-file?)")
    if p.get("built_forms", {}).get("count") is None:
        raise SystemExit(f"СТОП {n}: нет built_forms (забыт geosite buildings?)")
    print(f"  {n}: море {sea.get('present')} ({sea.get('confidence')}), "
          f"вода {len(p.get('water') or [])}, домов {p.get('built_forms', {}).get('count')}")
EOF

if [ "$failed" -ne 0 ]; then
  echo "ПЕРЕСБОРКА ОСТАНОВЛЕНА: неожиданные изменения или провал проверки." >&2
  exit 1
fi
echo "готово: три примера пересобраны и проверены"
