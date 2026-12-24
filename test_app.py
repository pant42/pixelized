"""Сервер приложения: открыть, показать, выгрузить, понятные ошибки. python test_app.py"""
import base64
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
from PIL import Image

import app
import wplace

server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{server.server_port}"
bad = []


def ask(path, body, headers=()):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    try:
        r = urllib.request.urlopen(urllib.request.Request(BASE + path, data, dict(headers)))
        raw = r.read()
        return r.status, json.loads(raw) if "json" in r.headers["Content-Type"] else raw
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def check(name, ok, note=""):
    print("OK  " if ok else "СБОЙ", name, note)
    if not ok:
        bad.append(name)


def picture(raw):
    return np.array(Image.open(io.BytesIO(raw)).convert("RGBA"))


def shown(r):
    return picture(base64.b64decode(r["image"].split(",")[1]))


p = ask("/api/open", open("samples/new/dancer.jpg", "rb").read())[1]
q = {"id": p["id"], "removeBg": True, "holes": [1, 2], "wplace": "free", "swaps": {}}
r = ask("/api/render", q)[1]
one = shown(r)
label = np.frombuffer(base64.b64decode(p["labels"]), "<u2").reshape(p["h"], p["w"])
check("размер", one.shape[:2] == (141, 128) and p["step"] == 2)
check("просветы 1 и 2 прозрачны, 3 нет", not one[np.isin(label, [1, 2])][:, 3].any() and one[label == 3][:, 3].all())
used = {tuple(c) for c in one[one[:, :, 3] > 0][:, :3]}
check("бесплатные: только бесплатные цвета", used <= {tuple(c) for c in wplace.RGB[~wplace.IS_PAID]}, f"{len(used)} цветов")

for n in (1, 2, 3, 4, 7):
    big = picture(ask("/api/export", {**q, "scale": n})[1])
    same = big.shape[:2] == (141 * n, 128 * n) and (big == np.kron(one, np.ones((n, n, 1), np.uint8))).all()
    check(f"экспорт x{n}", same, f"{big.shape[1]}x{big.shape[0]}, каждый пиксель стал квадратом {n}x{n}")

a, b = r["palette"][0]["hex"], "#ed1c24"
two = shown(ask("/api/render", {**q, "swaps": {a: b}})[1])
was = (one[:, :, :3] == wplace.RGB[app.HEX.index(a)]).all(2) & (one[:, :, 3] > 0)
check("замена цвета", (two[was][:, :3] == (0xed, 0x1c, 0x24)).all() and (two[~was] == one[~was]).all(), f"{a} -> {b}")
keep = shown(ask("/api/render", {**q, "removeBg": False, "holes": [], "wplace": "none"})[1])
check("фон можно оставить", (keep[:, :, 3] == 255).all())

small = open("expected/ponyta.png", "rb").read()                 # уже 32x32, с прозрачностью
p1 = ask("/api/open?step=1", small)[1]
back = shown(ask("/api/render", {"id": p1["id"], "removeBg": True, "holes": p1["chosen"], "wplace": "none"})[1])
want = picture(small)
check("пиксель в пиксель: прозрачность и цвета те же", (back[:, :, 3] == want[:, :, 3]).all()
      and np.abs(back[:, :, :3].astype(int) - want[:, :, :3])[want[:, :, 3] > 0].max() <= 8)
grown = io.BytesIO()
Image.fromarray(want.repeat(9, 0).repeat(9, 1)).save(grown, "PNG")
p2 = ask("/api/open", grown.getvalue())[1]
back = shown(ask("/api/render", {"id": p2["id"], "removeBg": True, "holes": p2["chosen"], "wplace": "none"})[1])
check("прозрачный PNG, увеличенный в 9 раз", back.shape == want.shape and (back[:, :, 3] == want[:, :, 3]).all(), f"{p2['w']}x{p2['h']}")

for name, args, code in (
        ("не пиксельная картинка", ("/api/open", open("samples/sphere.jpg", "rb").read()), 400),
        ("не картинка", ("/api/open", b"hello"), 400),
        ("обрезанный файл", ("/api/open", grown.getvalue()[:100]), 400),
        ("плохой размер клетки", ("/api/open?step=abc", small), 400),
        ("слишком большой экспорт", ("/api/export", {**q, "scale": 500}), 400),
        ("забытая картинка", ("/api/render", {"id": "нет"}), 400),
        ("чужой сайт", ("/api/render", q, {"Origin": "http://example.com"}), 403)):
    got, body = ask(*args)
    check("ошибка: " + name, got == code and body.get("error"), str(body.get("error")))
print("сбоев:", len(bad))
sys.exit(bool(bad))
