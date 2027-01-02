# 3D-вид места (`view3d.html`)

## Проба В1 — результат

Собрано `scripts/probe_view3d.py`: один HTML-файл без сервера и интернета.

- MapLibre GL JS **4.7.1** (BSD-3) лежит в `src/geosite/view3d_assets/`:
  `maplibre-gl.js` (0,80 МБ), `maplibre-gl.css`, `maplibre-gl-csp-worker.js` и
  `LICENSE-maplibre.txt`. Версия — в имени файла в этом документе и в `CHANGELOG-CALC.md`.
- Рельеф — тайлы Terrain RGB (encoding `mapbox`), вшиты в HTML как base64 PNG
  (9 тайлов z13 на радиус 3 км, шаг 30 м), отдаются через `maplibregl.addProtocol("probe", …)`.
- Worker — из blob: код воркера лежит в HTML, `maplibregl.setWorkerUrl(URL.createObjectURL(new Blob(...)))`.
- Выбор: **одним файлом** (запасной вариант «папка + `geosite view --open`» не понадобился).

Проверка (Chrome, headless, программный WebGL SwiftShader):

- `chrome --headless=new --use-angle=swiftshader --enable-unsafe-swiftshader --dump-dom file:///tmp/probe3d.html`:
  `{"ok":true,"errors":[],"tilesLoaded":true,"gl":true,"terrain":1,"resources":[]}` — рельеф
  отрисован, ошибок нет, внешних запросов ноль (`resources: []`).
- Скриншот: холмистый рельеф виден.
- `map.queryTerrainElevation()` в headless вернул 0 при отрисованном рельефе — проверку высоты
  по щелчку (В5, допуск 1 м) делать отдельным тестом на реальном рендере, не по этой пробе.

Ограничения проверки здесь: Firefox в headless на этой машине не создаёт WebGL-контекст
(ошибка `webglcontextcreationerror`) — нужна проверка в обычном окне; Safari на Linux
недоступен. Страница рассчитана на них по составу (один файл, blob-воркер, без внешних
запросов), но фактом не проверена.

## Дальше (В2–В5)

Слои: рельеф (уже), горизонтали, вода и течение, здания (`buildings.geojson`: известная
высота — объём, неизвестная — плоский контур), 穴 и ось 坐向, 24 горы и стражи, `paleo.geojson`.
Радиус 5 км, начальный вид со стороны фасада на тыл, наклон 55°. Масштаб 1×/2×/3× общий для
рельефа и домов; высота зданий — из `built_forms`/досье, основание — земля вокруг контура,
след сооружения в точке (Гиза 17,8 м, Лондон 13,0 м) срезать под домом или подписать.
Вес страницы — до 10 МБ: ближние 500 м и самые высокие, остальное по кнопке.
