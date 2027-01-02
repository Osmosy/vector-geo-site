#!/usr/bin/env python3
"""Проверка 3D-страниц в настоящем Chrome (ревью #94).

Открывает готовые `view3d.html` в headless Chrome (SwiftShader), ждёт `window.__view3d`,
и смотрит `queryRenderedFeatures` по слоям домов: число нарисованных домов и каждого слоя
отдельно больше нуля. Без этого тест в коде не видит, что фильтр MapLibre спрятал все дома.

Запуск: python scripts/check_view3d_browser.py out/view3d/giza.html out/view3d/london.html
Нужны google-chrome (или CHROME_BIN) и websocket-client.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

try:
    import websocket
except ImportError:  # pragma: no cover - подсказка, а не падение
    print("нужен websocket-client: pip install websocket-client", file=sys.stderr)
    raise SystemExit(2)

W, H = 1040, 800
PORT = int(os.environ.get("CDP_PORT", "9333"))


def chrome_bin() -> str:
    for cand in (os.environ.get("CHROME_BIN"), "google-chrome", "google-chrome-stable",
                 "chromium", "chromium-browser"):
        found = shutil.which(cand) if cand else None
        if found:
            return found
    print("не найден Chrome (google-chrome / chromium); задайте CHROME_BIN", file=sys.stderr)
    raise SystemExit(2)


class Page:
    def __init__(self) -> None:
        subprocess.run(["pkill", "-f", f"remote-debugging-port={PORT}"], capture_output=True)
        self.proc = subprocess.Popen([
            chrome_bin(), "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
            "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
            f"--remote-debugging-port={PORT}", "--remote-allow-origins=*",
            f"--window-size={W},{H}", "--hide-scrollbars", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tabs = None
        for _ in range(80):
            try:
                tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=1).read())
                if tabs:
                    break
            except Exception:
                time.sleep(0.25)
        if not tabs:
            raise RuntimeError("Chrome не поднял DevTools")
        tab = next(t for t in tabs if t.get("type") == "page")
        self.ws = websocket.create_connection(tab["webSocketDebuggerUrl"], timeout=120)
        self.n = 0
        self._send("Page.enable")
        self._send("Runtime.enable")
        self._send("Emulation.setDeviceMetricsOverride",
                   {"width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})

    def _send(self, method: str, params: dict | None = None):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    def evaluate(self, expr: str):
        r = self._send("Runtime.evaluate", {"expression": expr, "returnByValue": True,
                                            "awaitPromise": True})
        res = r.get("result", {})
        if res.get("subtype") == "error":
            raise RuntimeError(res.get("description", "JS error"))
        return res.get("value")

    def open(self, path: str) -> dict:
        url = "file://" + os.path.abspath(path)
        self._send("Page.navigate", {"url": url})
        t0 = time.time()
        state = None
        while time.time() - t0 < 90:
            raw = self.evaluate("window.__view3d ? JSON.stringify(window.__view3d) : null")
            if raw:
                state = json.loads(raw)
                if state.get("ok"):
                    break
            time.sleep(0.5)
        if not state:
            raise RuntimeError(f"{path}: страница не доложила состояние за 90 с")
        if not state.get("ok"):
            raise RuntimeError(f"{path}: страница не готова/ошибки: {state.get('errors')}")
        return state

    def close(self) -> None:
        try:
            self.ws.close()
        finally:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


LAYERS_JS = """
JSON.stringify((() => {
  const out = {per_layer: {}, rendered: 0};
  const ids = new Set();
  for (const id of ["buildings-flat", "buildings-extrude", "roof-steps"]) {
    if (!window.__v3dmap.getLayer(id)) { out.per_layer[id] = null; continue; }
    const fs = window.__v3dmap.queryRenderedFeatures({layers: [id]});
    out.per_layer[id] = fs.length;
    for (const f of fs) if (f.properties && f.properties.osm_id) ids.add(f.properties.osm_id);
  }
  out.rendered = ids.size;
  out.filter_roofs = window.__v3dmap.getFilter("roof-steps");
  out.note = document.getElementById("note") ? document.getElementById("note").textContent : "";
  out.foot = document.getElementById("foot-note") ? document.getElementById("foot-note").textContent : "";
  return out;
})())
"""


def check(page: Page, path: str) -> list[str]:
    bad: list[str] = []
    state = page.open(path)
    if state.get("errors"):
        bad.append(f"errors: {state['errors']}")
    if state.get("resources"):
        bad.append(f"внешние запросы: {state['resources']}")
    name = os.path.basename(path)
    first = json.loads(page.evaluate(LAYERS_JS))
    print(f"  {name}: сначала {first['per_layer']}, нарисовано домов {first['rendered']}")
    # начальный вид: плоские и высотные дома обязаны быть видны
    for layer in ("buildings-flat", "buildings-extrude"):
        if not (first["per_layer"][layer] or 0) > 0:
            bad.append(f"{name}: слой {layer} пуст в начальном виде")
    if not first["rendered"] > 0:
        bad.append(f"{name}: queryRenderedFeatures не вернул ни одного дома")
    if "Выбрано" not in first["note"] or "выбрано" not in first["foot"]:
        bad.append(f"{name}: подпись счётчика не постоянная: {first['note']!r} / {first['foot']!r}")
    # «Показать все дома»: крыши тоже остаются видны, все три слоя не пусты
    page.evaluate("document.getElementById('showall').click(); 1")
    time.sleep(2.0)
    second = json.loads(page.evaluate(LAYERS_JS))
    print(f"  {name}: после «Показать все дома» {second['per_layer']}, домов {second['rendered']}")
    for layer in ("buildings-flat", "buildings-extrude", "roof-steps"):
        if not (second["per_layer"][layer] or 0) > 0:
            bad.append(f"{name}: слой {layer} пуст после «Показать все дома»")
    if second["rendered"] <= first["rendered"]:
        bad.append(f"{name}: после «Показать все дома» домов не прибавилось ({first['rendered']} → {second['rendered']})")
    if "Выбраны все дома" not in second["note"]:
        bad.append(f"{name}: после «Показать все дома» подпись не сменилась: {second['note']!r}")
    return bad


def main() -> int:
    paths = sys.argv[1:]
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    page = Page()
    failed: list[str] = []
    try:
        for p in paths:
            print(f"→ {p}")
            failed += check(page, p)
    finally:
        page.close()
    if failed:
        print("ПРОВАЛ В БРАУЗЕРЕ:", file=sys.stderr)
        for line in failed:
            print("  " + line, file=sys.stderr)
        return 1
    print("Chrome: дома и крыши рисуются, счётчик постоянный")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
