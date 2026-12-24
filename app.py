"""Локальное приложение: python app.py (или двойной щелчок по start.bat).

Сервер слушает только этот компьютер. Картинки никуда не отправляются и на диск не пишутся.
"""
import base64
import hashlib
import io
import json
import sys
import threading
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from pixelize import crop, enlarge, load, pixelize
from wplace import IS_PAID, RGB, convert

PAGE = Path(__file__).with_name("web") / "index.html"
PORT = 8137
MAX_FILE, MAX_POINTS, MAX_EXPORT = 40 * 2 ** 20, 16_000_000, 120_000_000
HEX = ["#%02x%02x%02x" % tuple(c) for c in RGB]
jobs = OrderedDict()                                     # последние картинки: id -> результат
busy = threading.Lock()                                  # считаем по одной, чтобы не забить процессор


def png(a):
    f = io.BytesIO()
    Image.fromarray(a).save(f, "PNG")
    return f.getvalue()


def url(data):
    return "data:image/png;base64," + base64.b64encode(data).decode()


def open_picture(data, step):
    key = hashlib.sha256(data + repr(step).encode()).hexdigest()[:16]
    if key not in jobs:
        try:
            size = Image.open(io.BytesIO(data)).size
        except Exception:
            raise ValueError("Не получилось открыть файл. Подойдут PNG, JPG, WEBP, GIF и BMP.")
        if size[0] * size[1] > MAX_POINTS:
            raise ValueError(f"Картинка {size[0]}x{size[1]} слишком большая, предел 16 млн точек.")
        if min(size) < 24 and step != 1:
            raise ValueError("Картинка очень маленькая. Скорее всего, она уже пиксель в пиксель: выберите этот режим.")
        try:
            source = load(io.BytesIO(data))[0]
        except OSError:
            raise ValueError("Файл повреждён или скачан не до конца.")
        try:
            _, info, _ = pixelize(io.BytesIO(data), step=step)
        except ValueError as e:
            if str(e).startswith("D"):
                raise ValueError("Это не пиксельная картинка: клеток в ней нет.")
            raise
        label = np.zeros(info["full"].shape[:2], np.uint16)
        for i, r in enumerate(info["holes"], 1):
            label[r] = i
        jobs[key] = {"full": info["full"], "bg": info["bg"], "label": label, "info": info, "wplace": {},
                     "source": url(png(crop(source, info["box"])))}
        while len(jobs) > 6:
            jobs.popitem(last=False)
    jobs.move_to_end(key)
    j = jobs[key]
    i = j["info"]
    warn = [w.split(". Крупнее")[0] for w in i["warnings"]]
    if i["mixed"] > .03:
        warn.append("Сетка, скорее всего, найдена неверно: внутри клеток намешаны разные цвета. Задайте размер клетки сами.")
    return {"id": key, "w": i["cells"][0], "h": i["cells"][1], "type": i["type"][0] if i["type"][1] == ":" else "",
            "step": round(float(i["step"][0]), 2), "loss": i["loss"], "warnings": warn, "source": j["source"],
            "hasBg": bool(j["bg"].any()), "holes": len(i["holes"]), "chosen": sorted(i["chosen"]),
            "labels": base64.b64encode(j["label"].astype("<u2").tobytes()).decode()}


def render(q):
    j = jobs.get(q.get("id"))
    if j is None:
        raise ValueError("Картинка уже выгружена из памяти. Откройте её ещё раз.")
    mode, drop = q.get("wplace"), bool(q.get("removeBg"))
    if mode in ("full", "free"):
        # просветы здесь не учитываем: иначе от каждого щелчка по просвету менялись бы цвета
        if (mode, drop) not in j["wplace"]:
            seen = ~j["bg"] if drop else np.ones_like(j["bg"])
            base = np.dstack([j["full"], np.where(seen, 255, 0).astype(np.uint8)])
            j["wplace"][mode, drop] = convert(base, free=mode == "free")[:, :, :3]
        colour = j["wplace"][mode, drop].copy()
        src = colour.copy()
        for a, b in (q.get("swaps") or {}).items():
            if a in HEX and b in HEX:
                colour[(src == RGB[HEX.index(a)]).all(2)] = RGB[HEX.index(b)]
    else:
        colour, src = j["full"], None
    clear = np.isin(j["label"], [int(h) for h in q.get("holes", []) if int(h) > 0])
    if drop:
        clear |= j["bg"]
    out = np.dstack([colour, np.where(clear, 0, 255).astype(np.uint8)])
    out[clear] = 0
    return out, src, clear


def preview(q):
    out, src, clear = render(q)
    pal, n = np.unique(out[~clear][:, :3], axis=0, return_counts=True)
    res = {"image": url(png(out)), "pixels": int((~clear).sum()), "colors": len(pal), "palette": []}
    if src is not None:                                  # цвета до ручных замен, чтобы замену можно было отменить
        pal, n = np.unique(src[~clear], axis=0, return_counts=True)
        for c, k in sorted(zip(pal, n), key=lambda t: -t[1]):
            res["palette"].append({"hex": "#%02x%02x%02x" % tuple(c), "count": int(k)})
    return res


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json; charset=utf-8", extra=()):
        self.send_response(code)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), *extra):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, code=200):
        self.reply(code, json.dumps(data, ensure_ascii=False).encode())

    def local(self):
        """Чужой сайт, открытый в том же браузере, обращаться сюда не должен."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        return host in ("127.0.0.1", "localhost") and (not origin or urlparse(origin).netloc == self.headers["Host"])

    def do_GET(self):
        if not self.local():
            return self.json({"error": "Доступ только с этого компьютера."}, 403)
        path = urlparse(self.path).path
        if path == "/":
            return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/palette":
            return self.json([{"hex": h, "paid": bool(p)} for h, p in zip(HEX, IS_PAID)])
        self.json({"error": "Нет такой страницы."}, 404)

    def do_POST(self):
        if not self.local():
            return self.json({"error": "Доступ только с этого компьютера."}, 403)
        try:
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_FILE:
                self.close_connection = True
                raise ValueError("Файл больше 40 МБ.")
            body, u = self.rfile.read(size), urlparse(self.path)
            with busy:
                if u.path == "/api/open":
                    step = parse_qs(u.query).get("step", [""])[0]
                    try:
                        step = float(step.replace(",", ".")) if step else None
                    except ValueError:
                        step = 0
                    if step is not None and not (step == 1 or 2 <= step <= 64):
                        raise ValueError("Размер клетки: от 2 до 64 точек.")
                    return self.json(open_picture(body, step))
                if u.path == "/api/render":
                    return self.json(preview(json.loads(body)))
                if u.path == "/api/export":
                    q = json.loads(body)
                    n, out = int(q.get("scale", 1)), render(q)[0]
                    if not 1 <= n <= 64 or out.shape[0] * out.shape[1] * n * n > MAX_EXPORT:
                        raise ValueError("Такой размер слишком большой. Выберите множитель поменьше.")
                    return self.reply(200, png(enlarge(out, n)), "image/png")
            self.json({"error": "Нет такой команды."}, 404)
        except ValueError as e:
            self.json({"error": str(e)}, 400)
        except Exception as e:                           # чтобы страница показала причину, а не зависла
            self.log_error("%r", e)
            self.json({"error": f"Внутренняя ошибка: {type(e).__name__}: {e}"}, 500)

    def log_message(self, *a):
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = False                          # иначе Windows пускает две копии на один порт
    daemon_threads = True


def main():
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:                                      # порт занят, берём любой свободный
        server = Server(("127.0.0.1", 0), Handler)
    link = f"http://127.0.0.1:{server.server_port}/"
    print(f"Приложение открыто: {link}\nЧтобы закончить, закройте это окно или нажмите Ctrl+C.", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(.4, webbrowser.open, [link]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
