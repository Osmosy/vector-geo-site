# Локальные проверки. Сеть не нужна: эталоны собираются из офлайн-фикстур.

QGIS_IMAGE ?= qgis/qgis:3.34
HANGZHOU_OUT ?= out/hangzhou

.PHONY: test qgis-crosscheck qgis-project clean

test:
	.venv/bin/python -m pytest -q -m "not network"

# Проект QGIS и сверка средствами QGIS — в образе qgis/qgis, без экрана (V1, V2).
# Образ и PyQGIS лицензии GPL: внутрь пакета geosite ничего не попадает.
qgis-crosscheck:
	docker run --rm \
	  -v "$(CURDIR):/work" -w /work \
	  -e QT_QPA_PLATFORM=offscreen \
	  $(QGIS_IMAGE) sh -c "python3 -m pip install --break-system-packages -q -e . pytest && \
	    python3 -m geosite.cli pack '30.2594, 120.1440' --out $(HANGZHOU_OUT) \
	      --osm-file tests/golden/hangzhou-west-lake/fixtures/osm-water.json.gz \
	      --osm-file-wide tests/golden/hangzhou-west-lake/fixtures/coast-wide.json.gz \
	      --sea-file tests/golden/hangzhou-west-lake/fixtures/sea.json.gz \
	      --dem-file tests/golden/hangzhou-west-lake/fixtures/dem.tif --qgis && \
	    python3 scripts/qgis_validate_project.py $(HANGZHOU_OUT)/site.qgz && \
	    python3 scripts/qgis_render.py $(HANGZHOU_OUT)/site.qgz $(HANGZHOU_OUT)/qgis.png 1100 && \
	    python3 scripts/qgis_crosscheck.py $(HANGZHOU_OUT)/site_pack.json \
	      $(HANGZHOU_OUT)/layers/dsm.tif $(HANGZHOU_OUT)/qgis_crosscheck.md"

# Только проект QGIS, без сверки: локальный venv, без Docker.
qgis-project:
	.venv/bin/python -m geosite.cli qgis examples/london-city/site_pack.json

clean:
	rm -rf out
