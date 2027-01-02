"""Кеш ответов OSM: пустой ответ — измерение, ответ с `remark` — сбой сервера, не пишем."""


def test_empty_coast_is_cached_but_remark_is_not(tmp_path, monkeypatch) -> None:
    from geosite import sea, water

    monkeypatch.setattr(water, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("GEOSITE_CACHE", str(tmp_path))

    # пустой ответ без remark — «смотрели, берега нет»: кешируем
    monkeypatch.setattr(water, "_ask", lambda *a, **k: {"elements": []})
    assert water.fetch_coast(29.98, 31.13, 8000) == {"elements": []}
    assert list(tmp_path.glob("coast-*.json"))

    # ответ с remark (перегрузка/таймаут Overpass) — не измерение и в кеш не идёт
    monkeypatch.setattr(water, "_ask", lambda *a, **k: {"elements": [], "remark": "runtime error: Query timed out"})
    assert water.fetch_coast(10.0, 20.0, 8000) is None
    assert not list(tmp_path.glob("coast-*.json"))[1:]

    # то же для моря
    bad = {"elements": [], "remark": "runtime error: Query timed out"}
    monkeypatch.setattr(water, "_ask", lambda *a, **k: bad)
    assert sea.fetch_payload(10.0, 20.0, 8000) is None
    osm = tmp_path / "osm"
    assert not (osm.exists() and list(osm.glob("sea-*.json")))
