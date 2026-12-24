"""Неровные сетки. python test_flex.py

1. Настоящие картинки: размер и потеря не хуже, чем были при проверке глазами.
2. Известный ответ: готовый рисунок рисуем клетками разной ширины, сетка к тому же изогнута.
   Команда должна вернуть те же пиксели. Допустима ошибка в один ряд на всю картинку.
"""
import io
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

from flex_grid import cell_size, flex, sample_flex
from pixelize import pixelize

REAL = {"cat": ("samples/cat.jpg", (125, 124), .09), "knight": ("samples/new/knight.jpg", (121, 120), .055),
        "pinkhair": ("samples/new/pinkhair.jpg", (142, 210), .025),
        "wolfgirl": ("samples/new/wolfgirl.jpg", (184, 185), .03),
        "firemage": ("samples/new/firemage.jpg", (245, 435), .03),
        "umbrella": ("samples/new/umbrella.jpg", (245, 313), .075)}
KNOWN = [(n, p) for n in ("goblin", "greenfox", "lightning", "statue") for p in (5.3, 6.4, 8.2)]


def real(name):
    path, size, limit = REAL[name]
    info = pixelize(path)[1]
    return info["cells"] == size and info["loss"] <= limit, f"{name}: {info['cells']}, потеря {info['loss']:.1%}"


def bent(pic, p, rng):
    """Нарисовать pic клетками около p px: ширина гуляет на 12%, линии плавно изогнуты до четверти клетки."""
    h, w = pic.shape[:2]
    xs, ys = (np.r_[0, np.cumsum(p * (1 + rng.uniform(-.12, .12, n)))] for n in (w, h))
    H, W = int(ys[-1]), int(xs[-1])
    y, x = np.mgrid[:H, :W] + .5
    fx, fy = rng.uniform(0, 6, 2)
    sx = x + .25 * p * np.sin(y / H * 6 + fx) * np.minimum(1, np.minimum(x, W - x) / (4 * p))
    sy = y + .25 * p * np.sin(x / W * 6 + fy) * np.minimum(1, np.minimum(y, H - y) / (4 * p))
    big = pic[np.clip(np.searchsorted(ys, sy) - 1, 0, h - 1), np.clip(np.searchsorted(xs, sx) - 1, 0, w - 1)]
    f = io.BytesIO()
    Image.fromarray(big).save(f, "JPEG", quality=90)
    return np.array(Image.open(f)).astype(float)


def known(job):
    name, p = job
    pic, alpha = np.split(pixelize(f"samples/new/{name}.jpg")[0], [3], axis=2)
    seen = alpha[:, :, 0] > 0                            # пустые поля отрезаем: линий там не видно
    ys, xs = np.flatnonzero(seen.any(1)), np.flatnonzero(seen.any(0))
    pic = np.where(alpha > 0, pic, 255).astype(np.uint8)[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    a = bent(pic, p, np.random.default_rng(int(p * 10)))
    size = cell_size(a)
    if size is None:
        return False, f"{name} {p} px: размер клетки не найден"
    out, _ = sample_flex(a, *flex(a, size))
    text = f"{name} {p} px: {out.shape[1]}x{out.shape[0]} из {pic.shape[1]}x{pic.shape[0]}"
    if out.shape == pic.shape:
        good = (np.abs(out - pic).max(2) < 40).mean()
        return good >= .99, text + f", верных пикселей {good:.1%}"
    off = max(abs(out.shape[k] - pic.shape[k]) for k in (0, 1))
    return off <= 1, text + f", ошибка в {off} ряд"


def run(job):
    return (real if isinstance(job, str) else known)(job)


if __name__ == "__main__":
    with Pool(4) as pool:
        res = pool.map(run, ["umbrella", "firemage", *[k for k in REAL if k not in ("umbrella", "firemage")], *KNOWN], chunksize=1)
    for ok, text in res:
        print("OK  " if ok else "СБОЙ", text)
    print(sum(ok for ok, _ in res), "из", len(res))
    sys.exit(not all(ok for ok, _ in res))
