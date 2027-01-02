# Карты и QGIS: сетка координат (issue #86)

Рельеф, вода, дома, сектора и стрелка фасада на карте и в слоях QGIS считаются в одной
сетке — `site.grid_crs` (через `gridframe.frame(pack)`): у Гизы UTM, у Лондона `aeqd`.

- `cartography.render`: `dtm.grid(..., crs=gridframe.grid_crs(pack))`, точка 穴 в той же
  сетке. Раньше рельеф строился в `utm_epsg` (Лондон: UTM 30), а сектора 24 гор и фасад —
  по истинному азимуту; картинка места была повёрнута на сходимость 2,27° (79 м на краю
  ±2 км, 396 м на 9 км), хотя отдельные слои выглядели соосными.
- `qgis_project._crs_of`: CRS проекта — `gridframe.grid_crs(pack)`.
- Проверка: `tests/test_maps_grid.py` — карта просит рельеф в aeqd для лондонского пакета,
  QGIS-CRS — aeqd; для Гизы остаётся EPSG:32636.

До/после (Лондон): `docs/review/pr4-maps/london-city-before.png`,
`london-city-after.png`, усиленная разница `london-city-crop-diff.png`.
Гиза (`giza-khufu.png`): её сетка и раньше была UTM, карта не изменилась.
