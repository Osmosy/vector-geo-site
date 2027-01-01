"""Отчёт по объекту (блок О): сборка, текст, рисунки, report.json.

Быстрые проверки идут без рисунков (`--no-figures`): они не зависят от кеша рельефа
и сети. Рисунки проверяет медленный тест на Гизе — и пропускается, если рельефа
нет ни в кеше, ни в сети.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from geosite import cli, report
from geosite.report.textbook import ReportError

REPO = Path(__file__).resolve().parents[1]
GIZA = REPO / "examples" / "giza-khufu"
LONDON = REPO / "examples" / "london-city"
ORDER = ["1. Объект", "2. Данные и метод", "3. Форма", "4. Вода", "5. Расчёт",
         "6. Микроклимат", "7. Ограничения", "8. Что уточнить", "Приложения"]


def _build(pack: Path, tmp_path: Path, **kw) -> tuple[Path, dict]:
    out = tmp_path / "out"
    rep = report.build(pack, out, **kw)
    return out, rep


def test_sections_go_in_template_order(tmp_path: Path) -> None:
    out, rep = _build(LONDON, tmp_path, figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "шаблон v1.3" in html
    positions = [html.index(f"<h2>{title}") for title in ORDER]
    assert positions == sorted(positions), "разделы не в порядке R4"
    assert html.index("<h1>") < positions[0], "заголовок объекта должен идти до разделов"
    assert rep["template"] == "v1.3"


def test_report_json_has_sha_and_honest_flags(tmp_path: Path) -> None:
    out, rep = _build(LONDON, tmp_path, figures=False)
    pack = LONDON / "site_pack.json"
    want = hashlib.sha256(pack.read_bytes()).hexdigest()
    assert rep["pack"]["sha256"] == want
    assert rep["text"] is None
    assert "sections" in rep and len(rep["sections"]) >= 9
    assert rep["view3d"]["built"] is False and "причина" or rep["view3d"]["reason"]
    assert rep["pdf"]["built"] is False and rep["pdf"]["reason"]
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["pack"]["sha256"] == want


def test_text_placeholder_takes_number_from_pack(tmp_path: Path) -> None:
    text = tmp_path / "text.yaml"
    text.write_text("title: Проба\nverdict.lead: \"Высота {{ site.elev_m }} м\"\n",
                    encoding="utf-8")
    out, _ = _build(LONDON, tmp_path, text=text, figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    elev = json.loads((LONDON / "site_pack.json").read_text(encoding="utf-8"))["site"]["elev_m"]
    assert f"Высота {round(elev, 1):.1f}".replace(".", ",") in html


def test_unknown_placeholder_stops_build(tmp_path: Path) -> None:
    text = tmp_path / "text.yaml"
    text.write_text("title: Проба\nverdict.lead: \"{{ four_spirits.back.nope }}\"\n",
                    encoding="utf-8")
    with pytest.raises(ReportError) as err:
        _build(LONDON, tmp_path, text=text, figures=False)
    assert "four_spirits.back.nope" in str(err.value)


def test_missing_text_is_named_not_invented(tmp_path: Path) -> None:
    out, _ = _build(LONDON, tmp_path, figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "толкование не подготовлено" in html


def test_no_extra_external_links(tmp_path: Path) -> None:
    out, _ = _build(LONDON, tmp_path, figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    urls = {u for u in re.findall(r"https?://[^\s\"'<>)]+", html) if not u.startswith("http://www.w3.org")}
    assert not urls, f"отчёт должен открываться без сети: {sorted(urls)[:3]}"


def test_fonts_copied_and_linked(tmp_path: Path) -> None:
    out, rep = _build(LONDON, tmp_path, figures=False)
    if not (REPO / "docs" / "etalon" / "fonts").is_dir():
        pytest.skip("в репозитории нет docs/etalon/fonts")
    assert rep["fonts"] is True
    assert (out / "fonts" / "fonts.css").exists()
    assert 'href="fonts/fonts.css"' in (out / "report.html").read_text(encoding="utf-8")


def test_cli_report_command(tmp_path: Path) -> None:
    out = tmp_path / "cli"
    code = cli.main(["report", "--pack", str(LONDON), "--out", str(out),
                     "--no-figures", "--no-view3d"])
    assert code == 0
    assert (out / "report.html").exists() and (out / "report.json").exists()


def test_figures_flag_is_recorded(tmp_path: Path) -> None:
    out, rep = _build(GIZA, tmp_path, text=GIZA / "text.yaml", figures=False)
    figs = rep["figures"]
    assert figs and all(f["built"] is False for f in figs)
    assert any("рисунки отключены" in (f.get("reason") or "") for f in figs)


@pytest.mark.slow
def test_giza_example_builds_with_figures(tmp_path: Path) -> None:
    out, rep = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier")
    skipped = [f for f in rep["figures"] if not f["built"]]
    if skipped:
        pytest.skip("рельефа нет в кеше: " + (skipped[0].get("reason") or ""))
    html = (out / "report.html").read_text(encoding="utf-8")
    assert html.count("<svg") >= 4, "должны быть две карты, роза и горизонт"
    assert html.count("<svg") == html.count("</svg>")
    assert "id=\"plot-land\"" in html, "у карт свои id, иначе вторая обрежется первой"
    assert rep["dossier"] and "time.md" in rep["dossier"]["files"]
    urls = {u for u in re.findall(r"https?://[^\s\"'<>)]+", html) if not u.startswith("http://www.w3.org")}
    assert not urls
