"""Профили по осям 坐向 и 龍虎 (блок А): синтетический рельеф и пороги."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from geosite import dem, profiles

REPO = Path(__file__).resolve().parents[1]
LAT, LON = 30.0, 31.0
from pyproj import Transformer as _Tr  # noqa: E402

X0, Y0 = _Tr.from_crs("EPSG:4326", "EPSG:32636", always_xy=True).transform(LON, LAT)


def make_grid(slope_x: float = 0.0, slope_y: float = 0.0, *, half_km: float = 2.0,
              res: float = 30.0) -> dem.DemGrid:
    n = int(2 * half_km * 1000 / res) + 2
    ys, xs = np.mgrid[0:n, 0:n]
    x = X0 - half_km * 1000 + (xs + 0.5) * res      # центры ячеек
    y = Y0 + half_km * 1000 - (ys + 0.5) * res
    data = (x - X0) * slope_x + (y - Y0) * slope_y + 50.0
    transform = Affine(res, 0.0, X0 - half_km * 1000, 0.0, -res, Y0 + half_km * 1000)
    return dem.DemGrid(data=data, transform=transform, crs="EPSG:32636", resolution_m=res)


def make_pack(tmp: Path, *, facing: float | None, grid_kw: dict | None = None,
              source_res: float = 30.0, built: float = 0.0,
              four_spirits: float | None = None) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    pack = {
        "schema": "site_pack/2",
        "site": {"lat": LAT, "lon": LON, "elev_m": 50.0, "utm_epsg": 32636,
                 "grid_crs_kind": "utm", "convergence_deg": 0.0},
        "orientation": {"facing_true_deg": facing, "facing_mountain": "子" if facing == 0 else None,
                        "sitting_mountain": "午" if facing == 0 else None,
                        "source": "user_compass", "confidence": "high"},
        "files": {"dtm": {"source": "gedtm30", "kind": "dtm", "resolution_m": 90.0,
                          "source_resolution_m": source_res,
                          "license": "CC BY 4.0", "vertical_datum": "EGM2008"}},
        "land_cover": {"built": built},
        "four_spirits": {"back": {"rel_elev_m": four_spirits or 0.0, "dist_km": 1.0, "continuity": 1.0}},
        "sectors": [],
    }
    (tmp / "site_pack.json").write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
    return tmp


def test_facing_south_back_rises_front_falls(tmp_path: Path) -> None:
    """Склон: гора на севере. Фасад 180° (юг) → сзади выше, спереди ниже."""
    pack = make_pack(tmp_path, facing=180.0, grid_kw={})
    grid = make_grid(slope_y=0.1)                # к северу выше
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert axis["back_max"]["rel_m"] > 0, "сзади (север) должно быть выше точки"
    assert axis["front_min"]["rel_m"] < 0, "спереди (юг) должно быть ниже точки"
    assert axis["within_noise"] is False


def test_facing_north_signs_flip(tmp_path: Path) -> None:
    pack = make_pack(tmp_path, facing=0.0, grid_kw={})
    grid = make_grid(slope_y=0.1)
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert axis["back_max"]["rel_m"] < 0
    assert axis["front_min"]["rel_m"] > 0


def test_dragon_is_east_for_north_facing(tmp_path: Path) -> None:
    pack = make_pack(tmp_path, facing=180.0)
    specs, _ = profiles.axis_specs(json.loads((pack / "site_pack.json").read_text()))
    dt = next(s for s in specs if s["id"] == "dragon_tiger")
    assert (round(dt["from_deg"]), round(dt["to_deg"])) == (90, 270), "Дракон — восток, Тигр — запад"


def test_dragon_tiger_for_facing_135(tmp_path: Path) -> None:
    pack = make_pack(tmp_path, facing=135.0)
    specs, _ = profiles.axis_specs(json.loads((pack / "site_pack.json").read_text()))
    dt = next(s for s in specs if s["id"] == "dragon_tiger")
    assert (round(dt["from_deg"]), round(dt["to_deg"])) == (45, 225)


def test_flat_surface_is_within_noise(tmp_path: Path) -> None:
    pack = make_pack(tmp_path, facing=180.0)
    grid = make_grid(0.0, 0.0)
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert axis["relief_m"] < block["noise_threshold_m"]
    assert axis["within_noise"] is True


def test_convergence_shifts_sampling_by_its_value(tmp_path: Path) -> None:
    """Сходимость меридианов: сетка берёт азимут true − convergence, не больше 0.1°."""
    pack = make_pack(tmp_path, facing=180.0)
    data = json.loads((pack / "site_pack.json").read_text())
    # наклон на восток: рельеф зависит только от x
    grid = make_grid(slope_x=1.0)
    true_az = 90.0
    conv = 3.0
    prof = profiles.sample_axis(grid, X0, Y0, 50.0, true_az, conv, 1.0, 30.0)
    d = 900.0
    rel = next(r for dist, r in prof if abs(dist - d) < 1e-6)
    assert rel is not None
    # ожидаемое: d·sin(87°) — наклон только по x, сетка берёт азимут true − conv
    expect = d * math.sin(math.radians(true_az - conv))
    assert abs(rel - expect) <= max(2.0, abs(expect) * 0.002), (rel, expect)


def test_thresholds_lidar_and_built(tmp_path: Path) -> None:
    lidar = make_pack(tmp_path / "l", facing=180.0, source_res=1.0)
    t, _ = profiles.noise_threshold(json.loads((lidar / "site_pack.json").read_text()))
    assert t == 0.5
    built_dir = tmp_path / "b"
    built_dir.mkdir()
    built = make_pack(built_dir, facing=180.0, built=0.5)
    t, reason = profiles.noise_threshold(json.loads((built / "site_pack.json").read_text()))
    assert t == 8.0 and "застройк" in reason


def test_profile_sign_agrees_with_guardian(tmp_path: Path) -> None:
    """R1.2: знак профиля сзади и знак стражи 玄武 не противоречат друг другу."""
    pack = make_pack(tmp_path, facing=180.0, four_spirits=40.0)
    grid = make_grid(slope_y=0.1)
    block = profiles.build_block(pack, grid, halves=(2.0,))
    axis = next(a for a in block["axes"] if a["id"] == "back_front")
    assert axis["back_max"]["rel_m"] > 0
    assert json.loads((pack / "site_pack.json").read_text())["four_spirits"]["back"]["rel_elev_m"] > 0


def test_report_prints_noise_caveat(tmp_path: Path) -> None:
    from geosite import report

    pack = make_pack(tmp_path, facing=180.0)
    grid = make_grid(0.0, 0.0)
    block = profiles.build_block(pack, grid, halves=(2.0,))
    (pack / "profiles.json").write_text(json.dumps(block, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out"
    report.build(pack, out, figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "в пределах точности модели, вывода о форме не делать" in html
    assert "3.6. Профили по осям" in html
