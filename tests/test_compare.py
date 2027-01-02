"""Сравнение участков (блок Г): таблица, честность, условия, фасад."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from geosite import compare

ROOT = Path(__file__).resolve().parents[1]
GIZA = ROOT / "examples" / "giza-khufu"


def test_same_pack_twice_all_rows_equal(tmp_path: Path) -> None:
    info = compare.build([GIZA, GIZA], tmp_path, names=["A", "B"])
    data = json.loads(Path(info["json"]).read_text(encoding="utf-8"))
    assert data["columns"][0]["title"].startswith("A")
    assert data["rows"] and all(r["equal"] for r in data["rows"]), [
        r["label"] for r in data["rows"] if not r["equal"]
    ]
    html = Path(info["html"]).read_text(encoding="utf-8")
    assert "одинаково" in html
    for bad in ("лучший участок", "рейтинг", "балл"):
        assert bad not in html.lower()


def test_different_algo_stops_with_list(tmp_path: Path) -> None:
    other = tmp_path / "pack2"
    other.mkdir()
    for name in ("site_pack.json", "profiles.json"):
        (other / name).write_text((GIZA / name).read_text(encoding="utf-8"), encoding="utf-8")
    pack = json.loads((other / "site_pack.json").read_text(encoding="utf-8"))
    pack["algo"]["sun"] = "1.0.0"
    (other / "site_pack.json").write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(compare.CompareError) as exc:
        compare.build([GIZA, other], tmp_path / "out")
    msg = str(exc.value)
    assert "алгоритм sun" in msg and "Пересчитайте" in msg


def _empty_pack(path: Path) -> None:
    path.mkdir()
    pack = {
        "site": {"lat": 55.44, "lon": 37.49, "elev_m": 120.0, "label": "пустой участок"},
        "orientation": {"facing_true_deg": None, "source": "none", "confidence": "none"},
        "point": {"slope_deg": 2.0, "shape": "склон", "lift_over_200m_m": 4.0},
        "sectors": [
            {"mountain": "x", "from_deg": i * 15.0, "to_deg": (i + 1) * 15.0, "center_deg": i * 15.0 + 7.5,
             "rings": [{"max_rel_elev_m": float(i - 12), "horizon_deg": 1.0},
                       {"max_rel_elev_m": float(i - 12), "horizon_deg": 2.0},
                       {"max_rel_elev_m": float(i - 12), "horizon_deg": 3.0}]}
            for i in range(24)
        ],
        "water": [], "sun": {"illumination": {"hours_by_side": {"S": 4000.0}}},
        "exposure": {"wind_prevailing_deg": 240.0}, "quality": {"warnings": [], "dem": "GEDTM30", "dem_kind": "dtm"},
        "algo": {"terrain": "3.8.0", "sun": "1.1.0"},
        "profiles": {"dem_layer": "dtm", "axes": []},
    }
    (path / "site_pack.json").write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")


def test_pack_without_facade_blank_and_variants(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _empty_pack(a)
    _empty_pack(b)
    info = compare.build([a, b], tmp_path / "blank", names=["A", "B"])
    data = json.loads(Path(info["json"]).read_text(encoding="utf-8"))
    assert info["columns"] == 2
    back = next(r for r in data["rows"] if r["label"].startswith("Опора сзади: подъём"))
    assert back["text"] == ["нет данных", "нет данных"]
    # варианты фасада: каждый — отдельный столбец, подъём уже считается по секторам
    info2 = compare.build([a], tmp_path / "bad", facings=[90.0]) if False else None
    info2 = compare.build([a, b], tmp_path / "var", names=["A", "B"], facings=[90.0, 135.0, 180.0])
    data2 = json.loads(Path(info2["json"]).read_text(encoding="utf-8"))
    assert info2["columns"] == 6
    assert "фасад 90°" in data2["columns"][0]["title"]
    back2 = next(r for r in data2["rows"] if r["label"].startswith("Опора сзади: подъём"))
    assert back2["text"][0] != "нет данных"


def test_compare_requires_2_to_8(tmp_path: Path) -> None:
    with pytest.raises(compare.CompareError):
        compare.build([GIZA], tmp_path)
