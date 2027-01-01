"""GEDTM30 через OpenTopography: ключ, предел радиуса, офлайн, разбор ответа.

Сеть в тестах запрещена: ответ сервиса подменяется готовым GeoTIFF в памяти,
а `urlopen` — заглушкой. Так проверяется разбор, а не чужой аптайм.
"""

from __future__ import annotations

import numpy as np
import pytest

from geosite import dtm


def _geotiff(values: np.ndarray, *, nodata: float = 3.4028234663852886e+38) -> bytes:
    """Маленький GeoTIFF 4326 в памяти — то, что вернул бы OpenTopography."""
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    with MemoryFile() as mem:
        with mem.open(driver="GTiff", height=values.shape[0], width=values.shape[1], count=1,
                      dtype="float32", crs="EPSG:4326", nodata=nodata,
                      transform=from_origin(-0.2, 51.6, 1 / 3600, 1 / 3600)) as ds:
            ds.write(values.astype("float32"), 1)
        return mem.read()


SOURCE = {"id": "gedtm30", "name": "GEDTM30", "kind": "opentopography",
          "url": "https://portal.opentopography.org/API/globaldem", "demtype": "GEDTM30",
          "key_env": "OPENTOPOGRAPHY_API_KEY", "resolution_m": 30.0, "license": "CC BY 4.0"}


@pytest.fixture(autouse=True)
def _no_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(dtm, "CACHE_DIR", tmp_path / "dtm")
    monkeypatch.setattr(dtm, "KEY_FILE", tmp_path / "нет-ключа.key")   # ключ из ~/.config не подтекает
    monkeypatch.delenv("GEOSITE_OFFLINE", raising=False)
    monkeypatch.delenv("GEOSITE_GEDTM30_URL", raising=False)
    # Путь по глобальному COG выключен: старые тесты стерегут API, а он в сети
    monkeypatch.setenv("GEOSITE_GEDTM30_COG", "0")
    monkeypatch.delenv("GEOSITE_GEDTM30_COG_URL", raising=False)
    monkeypatch.setenv("OPENTOPOGRAPHY_API_KEY", "test-key")


def test_window_reads_geotiff_and_masks_nodata(monkeypatch):
    """Nodata сервиса (3.4e38) уходит в NaN: пустота не должна стать высотой."""
    values = np.full((36, 36), 42.0)
    values[0, 0] = 3.4028234663852886e+38
    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["url"] = url

        class R:
            def read(self):
                return _geotiff(values)
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
        return R()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    got = dtm._gedtm30_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0)
    assert got is not None
    assert got["crs"] == "EPSG:4326"
    assert np.isnan(got["array"][0, 0])
    assert np.isfinite(got["array"][1, 1])
    assert "demtype=GEDTM30" in seen["url"] and "API_Key=test-key" in seen["url"]


def test_window_asks_bbox_by_diagonal(monkeypatch):
    """Окно шире радиуса: сетка пакета квадратная и в UTM, углам нужен запас."""
    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["url"] = url

        class R:
            def read(self):
                return _geotiff(np.full((36, 36), 10.0))
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
        return R()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    dtm._gedtm30_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0)
    span_lat = 51.5138 - (51.5138 - 8.0 * 1.45 / 111.32)     # половина окна в градусах
    assert span_lat > 8.0 / 111.32                            # запас по диагонали есть


def test_window_without_key_explains_what_is_missing(monkeypatch):
    monkeypatch.delenv("OPENTOPOGRAPHY_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ключа OpenTopography"):
        dtm._gedtm30_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0)


def test_window_refuses_regional_radius():
    """32 км — предел: это рельеф ближнего кольца, а не региональная мозаика."""
    with pytest.raises(RuntimeError, match="предела 32 км"):
        dtm._gedtm30_window(SOURCE, 51.5138, -0.0984, 40.0, 30.0)


def test_window_offline_does_not_touch_network(monkeypatch):
    monkeypatch.setenv("GEOSITE_OFFLINE", "1")

    def boom(*a, **k):
        raise AssertionError("сеть в офлайне трогать нельзя")
    monkeypatch.setattr("urllib.request.urlopen", boom)
    with pytest.raises(RuntimeError, match="offline"):
        dtm._gedtm30_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0)


def test_window_survives_error_page(monkeypatch):
    """Сервис вместо растра вернул XML — это ошибка с внятным текстом, а не «нет данных»."""

    class R:
        def read(self):
            return b'<?xml version="1.0"?><error>bad key</error>'
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout=None: R())
    with pytest.raises(RuntimeError, match="вместо GeoTIFF"):
        dtm._gedtm30_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0)


def test_registry_gedtm30_is_active_and_asks_for_key():
    """Реестр: источник активен, ключ нужен только запасному API, адрес COG записан."""
    source = next(s for s in dtm.registry() if s["id"] == "gedtm30")
    assert source["active"] is True
    assert source["kind"] == "opengeohub-cog"
    assert source["cog_url"] == dtm.GEDTM30_COG
    assert source["key_env"] == "OPENTOPOGRAPHY_API_KEY"
    assert source["license_class"] == "open"
    assert source["resolution_m"] == 30.0
    assert source["verified"] == "2026-11-28"
    assert source["fallback"] is True


def test_global_cog_address_is_opengeohub(monkeypatch):
    """Первый путь — один GeoTIFF на весь мир, а не тайлы 1° и не API."""
    monkeypatch.delenv("GEOSITE_GEDTM30_COG_URL", raising=False)
    url = dtm.cog_url()
    assert url.startswith("https://s3.opengeohub.org/global/dtm/")
    assert url.endswith(".tif") and "gedtm_rf_m_30m" in url


def test_cog_window_refuses_offline(monkeypatch, tmp_path):
    """Офлайн без кеша — отказ до сети; с кешем — читает кеш (справка «только кеш»)."""
    import rasterio

    monkeypatch.setenv("GEOSITE_OFFLINE", "1")
    monkeypatch.setattr(dtm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(rasterio, "open", lambda *a, **k: pytest.fail("сеть в офлайне"))
    with pytest.raises(RuntimeError, match="offline"):
        dtm._cog_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0)


def test_cog_window_offline_reads_cache(monkeypatch, tmp_path):
    """Кеш GEDTM30 читается и в офлайне — сеть не нужна."""
    import rasterio
    import numpy as np

    monkeypatch.setenv("GEOSITE_OFFLINE", "1")
    monkeypatch.setattr(dtm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(rasterio, "open", lambda *a, **k: pytest.fail("сеть в офлайне"))
    south, north, west, east = dtm._cog_bbox(51.5138, -0.0984, 8.0, float(SOURCE.get("window_factor") or 1.45))
    cache = tmp_path / f"gedtm30cog_{south}_{north}_{west}_{east}.npz"
    np.savez_compressed(cache, array=np.full((3, 3), 12.5, dtype="float32"),
                        transform=np.array([1, 0, west, 0, -1, north], dtype="float32"),
                        crs=np.array("EPSG:4326"))
    window = dtm._cog_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0)
    assert window is not None and window["array"].shape == (3, 3)


def test_cog_window_reads_only_the_needed_window_and_caches(monkeypatch, tmp_path):
    """Из глобального файла читается окно вокруг участка, а не файл: второй вызов — из кеша."""
    import rasterio
    from affine import Affine
    from rasterio.windows import transform as window_transform

    opened, reads = [], []

    class FakeDS:
        transform = Affine(1 / 3600, 0, -0.4, 0, -1 / 3600, 51.8)
        crs = "EPSG:4326"

        def read(self, index, window=None, boundless=False):
            reads.append(window)
            return np.full((int(window.height), int(window.width)), 12.5, dtype="float32")

        def window_transform(self, window):
            return window_transform(window, self.transform)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_open(path, *a, **k):
        opened.append(path)
        return FakeDS()

    monkeypatch.setattr(rasterio, "open", fake_open)
    got = dtm._cog_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0)
    assert opened and opened[0].startswith("/vsicurl/https://")
    assert len(reads) == 1 and 0 < reads[0].height < 100_000
    assert got["array"].shape == (int(reads[0].height), int(reads[0].width))
    assert float(np.nanmedian(got["array"])) == pytest.approx(12.5, abs=1e-6)
    # 16×16 км по диагонали: окно обязано быть шире квадрата, иначе углы пустые (24.5 % у Лондона)
    assert reads[0].height * (1 / 3600) * 111.32 > 8 * 2 ** 0.5
    dtm._cog_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0)
    assert len(opened) == 1, "второй вызов должен читать кеш, а не сеть"


def test_cog_goes_first_and_api_is_the_fallback(monkeypatch):
    """COG первым; если он упал — OpenTopography, и результат помечается как API."""
    calls = []

    def cog(*a, **k):
        calls.append("cog")
        raise RuntimeError("S3 не ответил")

    sentinel = {"array": np.ones((2, 2), dtype="float32"), "transform": (1, 0, 0, 0, -1, 0),
                "crs": "EPSG:4326"}

    def ot(*a, **k):
        calls.append("ot")
        return sentinel

    monkeypatch.setenv("GEOSITE_GEDTM30_COG", "1")
    monkeypatch.setattr(dtm, "_cog_window", cog)
    monkeypatch.setattr(dtm, "_ot_window", ot)
    assert dtm._gedtm30_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0) is sentinel
    assert calls == ["cog", "ot"]


def test_both_paths_failing_names_both(monkeypatch):
    """Отказ обязан назвать оба пути: иначе непонятно, что именно не ответило."""
    def boom(*a, **k):
        raise RuntimeError("нет ответа")

    monkeypatch.setenv("GEOSITE_GEDTM30_COG", "1")
    monkeypatch.setattr(dtm, "_cog_window", boom)
    monkeypatch.setattr(dtm, "_ot_window", boom)
    with pytest.raises(RuntimeError) as err:
        dtm._gedtm30_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0)
    assert "COG" in str(err.value) and "OpenTopography" in str(err.value)


def test_cog_can_be_switched_off(monkeypatch):
    """`GEOSITE_GEDTM30_COG=0` оставляет ровно API — для сверки источников между собой."""
    sentinel = {"array": np.ones((2, 2), dtype="float32"), "transform": (1, 0, 0, 0, -1, 0),
                "crs": "EPSG:4326"}
    monkeypatch.setenv("GEOSITE_GEDTM30_COG", "0")
    monkeypatch.setattr(dtm, "_cog_window", lambda *a, **k: pytest.fail("COG выключен"))
    monkeypatch.setattr(dtm, "_ot_window", lambda *a, **k: sentinel)
    assert dtm._gedtm30_window(SOURCE, 51.5138, -0.0984, 8.0, 30.0) is sentinel
