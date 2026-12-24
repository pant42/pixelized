"""Настоящие картинки с ровной сеткой (samples/new): размер сетки, чистота клеток. Неровные сетки: test_flex.py.

python test_samples.py     Размеры проверены глазами по *_check.png.
"""
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

from pixelize import mixed, pixelize, sample

SIZES = {"blonde": (72, 128), "cthulhu": (128, 128), "dancer": (128, 141), "fairy": (184, 163),
         "flowers_blue": (65, 65), "flowers_orange": (72, 73), "flowers_purple": (62, 63), "goblin": (72, 128),
         "greenfox": (72, 128), "helmet": (18, 24), "lightning": (100, 100), "reaper": (159, 158),
         "redhorns": (200, 200), "snakelady": (135, 202), "statue": (98, 160)}


def check(name):
    path, want = f"samples/new/{name}.jpg", SIZES[name]
    info = pixelize(path)[1]
    # самопроверка обязана ругаться на вдвое более крупную клетку
    a = np.array(Image.open(path).convert("RGB")).astype(float)
    xs, ys = (np.linspace(0, a.shape[1 - k], want[k] // 2 + 1) for k in (0, 1))
    wrong = mixed(a, xs, ys, sample(a, xs, ys))
    ok = info["cells"] == want and info["mixed"] <= .03 < wrong
    return ok, f"{name}: {info['cells']}, пёстрых клеток {info['mixed']:.1%} (при неверной сетке {wrong:.0%})"


if __name__ == "__main__":
    with Pool(3) as pool:
        res = pool.map(check, SIZES, chunksize=1)
    for ok, text in res:
        print("OK  " if ok else "СБОЙ", text)
    sys.exit(not all(ok for ok, _ in res))
