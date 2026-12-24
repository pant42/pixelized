"""Палитра wplace против ручного подбора (expected/wplace). python test_wplace.py

Числа ловят только грубые поломки. Красоту после правок смотреть глазами.
"""
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

from wplace import IS_PAID, RGB, convert, quality

NAMES = "bird cat dragon emblem sphere gryphon".split()


def check(job):
    name, mode = job
    read = lambda f: np.array(Image.open(f"expected/wplace/{f}.png").convert("RGBA"))
    src, hand = read(name), read(f"{name}_{mode}")
    res = convert(src, free=mode == "free")
    used, n = np.unique(res[res[:, :, 3] > 0][:, :3], axis=0, return_counts=True)
    allowed = {tuple(c) for c in (RGB[~IS_PAID] if mode == "free" else RGB)}
    paid = {tuple(c) for c in RGB[IS_PAID]}
    legal = {tuple(c) for c in used} <= allowed and (res[:, :, 3] == src[:, :, 3]).all()
    rare = [tuple(c) for c, k in zip(used, n) if tuple(c) in paid and k < .01 * n.sum()]
    a, h = quality(src, res), quality(src, hand)
    ok = legal and not rare and a["светлота"] <= h["светлота"] + .01 and a["оттенок"] <= h["оттенок"] + .04 \
        and a["слилось"] <= h["слилось"] + .07
    return ok, f"{name} {mode}: цветов {len(used)}; авто/руками: " + ", ".join(
        f"{k} {a[k]:.3f}/{h[k]:.3f}" for k in ("светлота", "оттенок", "слилось"))


if __name__ == "__main__":
    with Pool(3) as pool:
        res = pool.map(check, [(n, m) for n in NAMES for m in ("full", "free")], chunksize=1)
    for ok, text in res:
        print("OK  " if ok else "СБОЙ", text)
    sys.exit(not all(ok for ok, _ in res))
