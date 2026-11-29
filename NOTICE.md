# NOTICE — данные, лицензии и атрибуция

Код и документация этого репозитория — MIT (`LICENSE`).

Модуль скачивает чужие данные; у них свои лицензии и свои требования к атрибуции:

| Слой | Источник | Лицензия | Атрибуция |
|---|---|---|---|
| Рельеф (DEM 30 м) | Copernicus DEM GLO-30, зеркало AWS Open Data | свободная лицензия Copernicus | «produced using Copernicus WorldDEM-30 © DLR e.V.» |
| Геокодер | Nominatim (OpenStreetMap) | ODbL, политика использования Nominatim | «© OpenStreetMap contributors» |
| Вода, застройка (этап 3) | OpenStreetMap / Overpass | ODbL | «© OpenStreetMap contributors» |
| Гидрография (этап 3) | HydroRIVERS (HydroSHEDS) | свободно, в том числе коммерчески | по требованию HydroSHEDS |
| Рельеф — земля (DTM) | AHN4 (Rijkswaterstaat / PDOK), Нидерланды | CC BY 4.0 | «AHN4, Rijkswaterstaat» |
| Рельеф — земля (DTM) | GEDTM30, OpenGeoHub — глобальный COG `https://s3.opengeohub.org/global/dtm/v1.2/gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif` (проверено 28.11.2026; OpenTopography — запасной путь) | CC BY 4.0 | «GEDTM30, OpenGeoHub» |
| Рельеф — земля (DTM) | Environment Agency LIDAR Composite DTM, Англия (подключён: WCS 2.0.1, доступен из Великобритании) | Open Government Licence v3 | «© Environment Agency» |
| Вода — частота и сезонность | JRC Global Surface Water v1.4 (2021), 30 м, плитки 10° | свободно с указанием | «JRC Global Surface Water, Pekel et al. 2016» |
| Рельеф (AHN) | AHN4 DTM 0.5 м, Нидерланды, через PDOK | CC BY 4.0 | «© AHN, in samenwerking met de partners van het AHN» |
| Море | OpenStreetMap: `natural=coastline`, `natural=bay`, `water=bay\|harbour`, `place=sea` | ODbL 1.0 | «© OpenStreetMap contributors» |
| Земля (DTM) | GEDTM30 v1.2.0 (OpenGeoHub), 30 м, глобально; чтение окна из COG на `s3.opengeohub.org`, запасной путь — OpenTopography GlobalDEM | CC BY 4.0 | «GEDTM30, OpenGeoHub» |
| Параметры поверхности (LSP) | GEDTM30 land surface parameters v1.2 (`dtm/v1.2.0/`): уклон, отмывка, кривизны, DME, SSDN, LS, SCA, TWI, D8, 30…960 м, проверено 29.11.2026; формы рельефа и открытость — только в EDTM v3 (`dtm/v3/`, 30.12.2024), пока не используются | CC BY 4.0 | «GEDTM30 land surface parameters, OpenGeoHub» |
| Формы рельефа (геоморфоны) | WhiteboxTools 2.4.0 + Python-пакет `whitebox` 2.3.6 — инструмент `Geomorphons`, открытая сборка (не платная Whitebox Workflows Professional), проверено 29.11.2026; MIT разрешает встраивание | MIT | «WhiteboxTools, Copyright (c) 2017-2021 John Lindsay» |
| Покров (этап 3) | ESA WorldCover 2021 v200, 10 м, тайлы 3° | CC BY 4.0 | «ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium» |

Требования, которые модуль соблюдает сам:

- Nominatim — не больше одного запроса в секунду, собственный User-Agent, кеш ответов;
- строки атрибуции пишутся в каждый `site_pack.json` в поле `attribution`;
- вырезки WorldCover (16 км вокруг эталона) лежат в `tests/golden/*/fixtures/worldcover.tif`
  как CC BY 4.0 — с этой пометкой в `NOTICE` и в `tests/golden/README.md`;
- тайлы и ответы геокодера кешируются, чтобы не дёргать сервисы повторно.

Почему не FABDEM и не FathomDEM. Оба — готовые DTM, и оба распространяются под
**CC BY-NC** (некоммерческая лицензия). Приёмка раздела 4 требует, чтобы источников с запретом
коммерческого использования в цепочке не было, поэтому они не используются: лицензия — часть
контракта, а не мелкий шрифт. GEDTM30 выбран именно потому, что он CC BY 4.0.

Скачанные данные в репозиторий не попадают: кеш живёт в `~/.cache/vector-geo-site`.


## OpenTopography: условия использования API (проверено 27.11.2026)

Источник: https://opentopography.org/developers (страница Developers, раздел NOTES) и
https://portal.opentopography.org/apidocs/.

- Площадь одного запроса: **450 000 км²** для всех 30-метровых наборов (GEDTM30 в их числе).
  Наш максимум — круг 32 км, это тысячные доли лимита.
- Частота: бесплатный ключ — **50 запросов в сутки** для неакадемических пользователей и
  **200** для академических. Выше — подписка OpenTopography Plus.
- Коммерческое использование: интеграция API в коммерческий продукт требует **Enterprise API key**
  (по API Agreement в Terms of Use). Лицензии самих данных остаются открытыми (GEDTM30 — CC BY 4.0).
- Ключ нельзя передавать другим и нельзя встраивать в приложение так, чтобы третьи лица
  обходили правило «один пользователь — один ключ». Поэтому ключ живёт вне репозитория
  (`~/.config/vector-geo-site/opentopography.key`, права 600) и передаётся пользователем.
- Ответ 429 обрабатывается паузой и повтором, затем отказом с кодом `dtm_quota`.
