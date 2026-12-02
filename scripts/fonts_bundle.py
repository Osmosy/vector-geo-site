"""Собрать локальные шрифты для эталона: OFL-шрифты в репозиторий, без Google Fonts.

Отчёт уходит клиентам и должен открываться без сети, поэтому внешняя ссылка на
`fonts.googleapis.com` заменяется локальными woff2:

* PT Sans, PT Serif — обычный и жирный (Cyrillic + Latin);
* Noto Serif SC — подмножество только тех иероглифов, что есть в документе
  (полный шрифт 25 МБ, подмножество — десятки килобайт).

Лицензия всех трёх — SIL Open Font License 1.1, файлы `OFL.txt` кладутся рядом.
Шрифты берутся из официального репозитория Google Fonts (`google/fonts`), сборка
повторяема: `python scripts/fonts_bundle.py`.

Запуск: `python scripts/fonts_bundle.py [путь-к-html]`
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com/google/fonts/main/ofl"
FILES = [
    # (каталог, файл шрифта, локальное имя, начертание, css-семейство)
    ("ptsans", "PT_Sans-Web-Regular.ttf", "pt-sans-400.woff2", "400", "PT Sans"),
    ("ptsans", "PT_Sans-Web-Bold.ttf", "pt-sans-700.woff2", "700", "PT Sans"),
    ("ptserif", "PT_Serif-Web-Regular.ttf", "pt-serif-400.woff2", "400", "PT Serif"),
    ("ptserif", "PT_Serif-Web-Bold.ttf", "pt-serif-700.woff2", "700", "PT Serif"),
    ("notoserifsc", "NotoSerifSC[wght].ttf", "noto-serif-sc-400.woff2", "400", "Noto Serif SC"),
]
OFL = [("ptsans", "OFL-PT-Sans.txt"), ("ptserif", "OFL-PT-Serif.txt"),
       ("notoserifsc", "OFL-Noto-Serif-SC.txt")]

# латиница, кириллица, пунктуация — для текстовых шрифтов
RANGES = "U+0020-007E,U+00A0,U+0400-045F,U+2010-2027,U+2030-203A,U+2116,U+2122"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "hermes-geo/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def subset(src: Path, dst: Path, *, unicodes: str | None = None,
           text: str | None = None) -> None:
    cmd = [sys.executable, "-m", "fontTools.subset", str(src), f"--output-file={dst}",
           "--flavor=woff2", "--layout-features=*", "--name-IDs=*", "--drop-tables+=DSIG"]
    if unicodes:
        cmd.append(f"--unicodes={unicodes}")
    if text:
        cmd.append(f"--text={text}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def main(argv: list[str]) -> int:
    try:                                          # сабсет и woff2 — extra `report`
        import brotli  # noqa: F401
        import fontTools  # noqa: F401
    except ImportError as exc:
        raise SystemExit("нужны fontTools и brotli: pip install -e '.[report]' "
                         f"(нет: {exc.name})") from None
    repo = Path(__file__).resolve().parents[1]
    html = Path(argv[1]) if len(argv) > 1 else repo / "docs" / "etalon" / "index.html"
    out_dir = repo / "docs" / "etalon" / "fonts"
    out_dir.mkdir(parents=True, exist_ok=True)

    # иероглифы, которые реально есть в документе
    doc = html.read_text(encoding="utf-8") if html.exists() else ""
    cjk = "".join(sorted({ch for ch in doc if "\u3400" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f"
                          or "\uff00" <= ch <= "\uffef"}))
    if not cjk:
        cjk = "明堂穴青龍白虎朱雀玄武向山來水去砂"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        made = 0
        for folder, name, local, weight, family in FILES:
            url = f"{RAW}/{folder}/{name.replace('[', '%5B').replace(']', '%5D')}"
            src = tmp_dir / name.replace("[wght]", "")
            src.write_bytes(fetch(url))
            dst = out_dir / local
            if family == "Noto Serif SC":
                subset(src, dst, text=cjk)
            else:
                subset(src, dst, unicodes=RANGES)
            made += 1
            print(f"{family} {weight}: {dst.name} {dst.stat().st_size // 1024} КБ")

        for folder, local in OFL:
            (out_dir / local).write_bytes(fetch(f"{RAW}/{folder}/OFL.txt"))

    css = ["/* Локальные шрифты эталона. SIL Open Font License 1.1 — OFL-*.txt рядом. */"]
    for _, _, local, weight, family in FILES:
        css.append(
            "@font-face{font-family:'%s';font-style:normal;font-weight:%s;font-display:swap;"
            "src:url('%s') format('woff2')}" % (family, weight, local))
    (out_dir / "fonts.css").write_text("\n".join(css) + "\n", encoding="utf-8")
    print(f"иероглифов в подмножестве: {len(set(cjk))}; файлов: {made}; "
          f"весь каталог: {sum(f.stat().st_size for f in out_dir.iterdir()) // 1024} КБ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
