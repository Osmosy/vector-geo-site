# Локальные проверки. Сеть не нужна: эталоны собираются из офлайн-фикстур.

QGIS_IMAGE ?= qgis/qgis:3.34
HANGZHOU_OUT ?= out/hangzhou
PY ?= .venv/bin/python

.PHONY: test qgis-crosscheck qgis-project lsp-crosscheck clean

test:
	$(PY) -m pytest -q -m "not network"

# Пакет собирается в локальном venv, а сверка идёт в образе qgis/qgis без экрана (V1, V2).
# Так, а не всё в контейнере, потому что окружения несовместимы: `geosite` требует numpy>=2,
# в образе scipy 1.11.4 под numpy<1.28 и pyproj из apt — pip его не переустановит
# (`RECORD file not found`). В контейнер пакет не ставится: скрипты читают JSON и GeoPackage.
qgis-crosscheck:
	$(PY) -m geosite.cli pack "30.2594, 120.1440" --out $(HANGZHOU_OUT) \
	  --osm-file tests/golden/hangzhou-west-lake/fixtures/osm-water.json.gz \
	  --osm-file-wide tests/golden/hangzhou-west-lake/fixtures/coast-wide.json.gz \
	  --sea-file tests/golden/hangzhou-west-lake/fixtures/sea.json.gz \
	  --dem-file tests/golden/hangzhou-west-lake/fixtures/dem.tif --qgis
	docker run --rm \
	  -v "$(CURDIR):/work" -w /work \
	  -e QT_QPA_PLATFORM=offscreen \
	  $(QGIS_IMAGE) sh -c "python3 scripts/qgis_validate_project.py $(HANGZHOU_OUT)/site.qgz && \
	    python3 scripts/qgis_render.py $(HANGZHOU_OUT)/site.qgz $(HANGZHOU_OUT)/qgis.png 1100 && \
	    python3 scripts/qgis_crosscheck.py $(HANGZHOU_OUT)/site_pack.json \
	      $(HANGZHOU_OUT)/layers/dsm.tif $(HANGZHOU_OUT)/qgis_crosscheck.md"

# Сверка наших слоёв рельефа со слоями GEDTM30 (C3, шаг 2). Нужна сеть: читаются COG OpenGeoHub.
lsp-crosscheck:
	$(PY) scripts/compare_lsp.py --radius-km 3 --out docs/calc/lsp_crosscheck.md

# Только проект QGIS, без сверки: локальный venv, без Docker.
qgis-project:
	$(PY) -m geosite.cli qgis examples/london-city/site_pack.json

clean:
	rm -rf out
