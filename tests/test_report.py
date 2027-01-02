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
ORDER = ["1. Объект", "2. Данные и метод", "3. Форма", "4. Вода",
         "5. Микроклимат", "6. Ограничения", "7. Что уточнить", "Приложения",
         "Приложение Г. Словарь"]


def _build(pack: Path, tmp_path: Path, **kw) -> tuple[Path, dict]:
    out = tmp_path / "out"
    rep = report.build(pack, out, **kw)
    return out, rep


def test_sections_go_in_template_order(tmp_path: Path) -> None:
    out, rep = _build(LONDON, tmp_path, figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "шаблон v1.4" in html
    positions = [html.index(f"<h2>{title}") for title in ORDER]
    assert positions == sorted(positions), "разделы не в порядке R4"
    assert html.index("<h1>") < positions[0], "заголовок объекта должен идти до разделов"
    assert rep["template"] == "v1.4"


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
    # ревью #94: незаполненный раздел не выводится, строка уходит в «Что уточнить»
    assert "толкование не подготовлено" not in html
    assert "Не заполнено в text.yaml" in html
    assert "Вывод: сильные и слабые стороны" in html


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


# ---- правки по ревью: формат чисел, точность, claims, переводы

def test_large_numbers_keep_zeros(tmp_path: Path) -> None:
    from geosite.report.textbook import _fmt
    for raw, want in ((1730.0, "1730"), (2920.0, "2920"), (1000.0, "1000"),
                      (10000.0, "10000"), (97.4, "97,4")):
        assert _fmt(raw) == want, f"{raw} → {_fmt(raw)}"


def test_giza_report_numbers_are_exact(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "1730 м" in html and "173 м" not in html, "1730 м не должен терять ноль"
    assert "2920 м" in html
    assert "0,75" in html and "7,45 км" in html, "непрерывность и расстояние с точностью"


def test_text_must_match_pack_claims(tmp_path: Path) -> None:
    text = tmp_path / "text.yaml"
    text.write_text("title: Проба\nclaims:\n  orientation.facing_true_deg: 105\n",
                    encoding="utf-8")
    with pytest.raises(ReportError) as err:
        _build(GIZA, tmp_path, text=text, figures=False)
    assert "facing_true_deg" in str(err.value)


def test_giza_text_and_tables_agree(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Фасад" in html and "0° (истинный)" in html
    assert "子 (С)" in html, "у знаков 24 гор должна быть сторона света"
    assert "Нил" in html, "крупная вода за кольцом 8 км — в таблице"
    assert "озеро" in html and ">lake<" not in html, "виды воды переведены"


def test_liqi_section_name(tmp_path: Path) -> None:
    """Без text.yaml раздел 5 не выводится (нет толкования), строка — в «Что уточнить»."""
    out, rep = _build(LONDON, tmp_path, figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "5. Расчёт 理氣" not in html
    assert "liqi" not in rep["sections"]
    assert "Расчёт 理氣 — текст в text.yaml не заполнен" in html


def _check_report():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_report", REPO / "scripts" / "check_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow
def test_check_report_clean_and_catches_text_mismatch(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier")
    html = (out / "report.html").read_text(encoding="utf-8")
    mod = _check_report()
    assert mod.text_table_conflicts(html) == [], "текст и таблицы должны сходиться"
    broken = html.replace("подъём 97,4 м", "подъём 20,4 м", 1)
    conflicts = mod.text_table_conflicts(broken)
    assert conflicts and "97,4" in conflicts[0] or conflicts
    assert mod.main([str(REPO / "scripts" / "check_report.py"), str(out / "report.html")]) == 0


# ---- правки по второму ревью #82

def test_header_reads_sitting_then_facing(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "午山子向" in html, "сидит на юге (午), смотрит на север (子)"
    assert "子山午向" not in html


def test_sitting_mountain_is_in_claims(tmp_path: Path) -> None:
    import yaml
    claims = yaml.safe_load((GIZA / "text.yaml").read_text(encoding="utf-8"))["claims"]
    assert claims["orientation.sitting_mountain"] == "午"
    pack = json.loads((GIZA / "site_pack.json").read_text(encoding="utf-8"))
    assert pack["orientation"]["sitting_mountain"] == "午"


def test_wide_water_uses_nearest_segment_and_aliases(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "1840 м" in html, "канал Мариутия — 1,84 км, ближний участок"
    assert "10167 м" not in html, "дальнее написание не должно подменять ближнее"
    assert "Нил (за кольцом 8 км)" in html


def test_water_flow_column(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "來水 → 去水" in html
    assert "甲 → 丑" in html and "не определено" in html


def test_service_words_are_russian(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    for word in ("current_year", "june_solstice", "december_solstice", ">equinox<"):
        assert word not in html, f"осталось служебное слово {word}"


def test_dossier_rendered_without_markdown_noise(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Досье: time.md" in html and "Время объекта (H1–H7)" in html
    assert "# Время" not in html and "отдельным PR" not in html


# ---- правки по третьему заходу ревью #82 (первый коммит PR 2)

def test_water_names_have_no_osm_codes(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    mark = html.index("來水 → 去水")
    table = html[html.rindex("<table", 0, mark):html.index("</table>", mark)]
    assert "osm-#" not in table, "вместо кода объекта — «без названия»"
    assert "без названия" in table


def test_wide_water_rows_have_seven_cells(tmp_path: Path) -> None:
    from html.parser import HTMLParser

    class Rows(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows, self._cells, self._in = [], 0, False

        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self._cells = 0
            elif tag == "td":
                self._cells += 1

        def handle_endtag(self, tag):
            if tag == "tr":
                self.rows.append(self._cells)

    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    mark = html.index("來水 → 去水")
    table = html[html.rindex("<table", 0, mark):html.index("</table>", mark)]
    parser = Rows()
    parser.feed(table)
    body = [n for n in parser.rows if n]
    assert body and set(body) == {7}, f"в таблице воды строки разной ширины: {sorted(set(body))}"
    assert "не определено" in table


def test_canal_marioutia_listed_once(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    mark = html.index("來水 → 去水")
    table = html[html.rindex("<table", 0, mark):html.index("</table>", mark)]
    # ревью #96: имя канала по-русски, два написания — одна строка
    assert table.count("канал Мариутия") == 1
    assert "Mariotya Canal" not in table
    assert "1840 м" in table


def test_report_does_not_promise_absent_appendix(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    for phrase in ("годовые звёзды — в приложении", "вынесен в приложение", "Словарь, файлы"):
        assert phrase.lower() not in html.lower(), f"обещание того, чего нет: {phrase}"


# ---- правки по четвёртому заходу ревью #84

def test_profile_section_shows_reference_caution(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "след сооружения" in html and "опорная — 69,1 м" in html


def test_profile_figures_share_vertical_scale(tmp_path: Path) -> None:
    import re
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier")
    html = (out / "report.html").read_text(encoding="utf-8")
    scales = re.findall(r"вертикальный масштаб ×([0-9.]+)", html)
    assert len(scales) == 4, scales
    assert scales[0] == scales[1], "±2 км: обе оси в одном масштабе"
    assert scales[2] == scales[3], "±10 км: обе оси в одном масштабе"


def test_profile_slider_shows_absolute_height(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert 'data-ref="69.1"' in html
    assert "parseFloat(ref) + r" in html, "высота — абсолютная, не равна разнице"


def test_profile_names_are_bidi_isolated(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert 'unicode-bidi="isolate"' in html


def test_far_profile_has_nile(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Нил" in html


# ---- правки по пятому заходу ревью #84

def test_profile_figures_same_pixels_per_meter(tmp_path: Path) -> None:
    """Общий масштаб — в пикселях: у осей одной длины пикселей на метр одинаково."""
    import re
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier")
    html = (out / "report.html").read_text(encoding="utf-8")
    axes = json.loads((GIZA / "profiles.json").read_text(encoding="utf-8"))["axes"]
    svgs = re.findall(r"<svg[^>]*>.*?</svg>", html, re.S)
    polys = []
    for sv in svgs:
        m = re.search(r'<polyline points="([^"]+)" fill="none" stroke="#8a6d3b"', sv)
        if m:
            ys = [float(pt.split(",")[1]) for pt in m.group(1).split()]
            polys.append(max(ys) - min(ys))
    assert len(polys) == len(axes)
    for half in (2.0, 10.0):
        pairs = [(polys[i], axes[i]["relief_m"]) for i in range(len(axes))
                 if axes[i]["half_km"] == half]
        px_per_m = [px / rel for px, rel in pairs]
        assert abs(px_per_m[0] - px_per_m[1]) < 0.01 * px_per_m[0], (half, px_per_m)


def test_profile_name_isolated_per_name(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "\u2068" in html and "\u2069" in html
    assert "\ufeff" not in html


def test_nile_crossing_not_duplicated(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    text = html.replace("\u2068", "").replace("\u2069", "")
    assert text.count("Нил — 8276 м") == 1, "один объект на одной дистанции — одна строка"
    assert "без названия — 8276" not in text


def test_reference_elevation_noted_on_figure(tmp_path: Path) -> None:
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "опорная высота 69,1 м" in html
    assert "сырой DTM в точке +17,8 м — след сооружения" in html
    assert "низшая точка фасада" in html


def test_london_dsm_reference_note(tmp_path: Path) -> None:
    """Лондон после пересборки: профиль и опорная — из DTM (GEDTM30), а сырой DTM в точке
    на 13,9 м выше опорной (след собора) — в отчёте оговорка про след сооружения."""
    out, _ = _build(LONDON, tmp_path, figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Высота точки по сырому DTM" in html
    assert "след сооружения" in html


def test_report_83_sections_and_dictionary_from_text(tmp_path: Path) -> None:
    """#83: Гиза с text.yaml — все разделы, словарь только из встречающихся знаков."""
    out, rep = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                      figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    for title in ("Вывод", "Время: ландшафт тогда и сейчас", "Вода по ландшафту эпохи",
                  "Вода сегодня", "Применимость метода", "4.1. Дороги — 虛水",
                  "3.8. Искусственные формы рядом",
                  "Для эксплуатируемых объектов: зонирование и рекомендации",
                  "Приложение Г. Словарь"):
        assert title in html, title
    assert "verdict" in rep["sections"] and "time" in rep["sections"]
    assert "recommendations" in rep["sections"] and "dictionary" in rep["sections"]
    assert "у края сектора" in html          # 朱雀 315,9°, а не ось
    assert "315,9" in html
    # словарь: 虛水 встречается (дороги); 暗水 бывает только в легенде карты (здесь no-figures)
    dict_part = html[html.index("Приложение Г. Словарь"):]
    assert "虛水" in dict_part and "坐 · 向" in dict_part
    assert "暗水" not in dict_part
    # без текста незаполненные разделы исчезают, а не пустуют
    assert "Не заполнено в text.yaml" not in html


def test_report_83_london_without_text_has_no_empty_sections(tmp_path: Path) -> None:
    out, rep = _build(LONDON, tmp_path, figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "толкование не подготовлено" not in html
    for title in ("Время", "Для эксплуатируемых объектов", "4.1. Дороги", "Вывод</h2>"):
        assert title not in html, title
    assert "Не заполнено в text.yaml" in html
    assert "Приложение Г. Словарь" in html
    dict_part = html[html.index("Приложение Г. Словарь"):]
    assert "形勢" in dict_part and "玄空飛星" not in dict_part   # второй школы в отчёте без текста нет


def test_report_96_fixes(tmp_path: Path) -> None:
    """Ревью #96: дороги из near.geojson, вода по расстоянию, формы из built_forms, без служебного."""
    out, _ = _build(GIZA, tmp_path, text=GIZA / "text.yaml", dossier=GIZA / "dossier",
                    figures=False)
    html = (out / "report.html").read_text(encoding="utf-8")
    # дороги: 143 участка в 500 м, ближайший 114,6 м (лаз коридора исключён)
    assert "143 участка" in html and "114,6 м" in html
    assert "Robbers" not in html and "пешеходная дорожка" in html
    assert "В 500 м от участка дорог нет" not in html
    # вода: Мариутия (1840 м) раньше 2920 м
    assert html.index("канал Мариутия") < html.index("2920 м")
    # искусственные формы: то же расстояние, что в 3.7 (483 м), а не 508
    assert "508 м" not in html and html.count("483 м") >= 2
    assert "пирамида Микерина" in html and "910,4 м" in html
    # служебные тексты убраны
    assert "Правило H4" not in html and "подраздел обязателен" not in html
    assert "osm-#" not in html
    # «Откуда светит солнце» вместо ложной «освещённости по сторонам»
    assert "Откуда светит солнце" in html and "Освещённость по сторонам" not in html
    # нумерация сквозная: Время — 5, Расчёт — 6, Микроклимат — 7
    for title in ("5. Время:", "6. Расчёт", "7. Микроклимат", "8. Для эксплуатируемых",
                  "9. Ограничения", "10. Что уточнить"):
        assert title in html, title


def test_sun_hours_after_same_model_fix():
    """Ревью #96: у Гизы СВ и СЗ больше не нули (31 и 29 ч)."""
    pack = __import__("json").loads((GIZA / "site_pack.json").read_text(encoding="utf-8"))
    hours = pack["sun"]["illumination"]["hours_by_side"]
    assert hours["NE"] > 20 and hours["NW"] > 20, hours
    assert pack["sun"]["illumination"]["blocked_hours"] < 40
