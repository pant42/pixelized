"""Испытание на испорченных копиях с точно известным ответом: python stress_test.py"""
import io
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from pixelize import pixelize

NAMES = ["ponyta", "ponyta_grid", "dragon", "bird", "emblem"]
# вид порчи: (масштаб, качество JPEG, цвет линий сетки, обрезка px, сглаживание, поля)
CASES = {
    "дробный 7.3": (7.3, 90, None, 0, True, 0),
    "мелкий 4": (4, 85, None, 0, False, 0),
    "сжатие q40": (8, 40, None, 0, False, 0),
    "обрезан край": (9, 90, None, 4, False, 0),
    "тёмные линии": (12, 85, 60, 0, False, 0),
    "светлые линии": (12, 85, 215, 0, False, 0),
    "линии и поля": (12, 85, 60, 0, False, 31),
}


def run(job):
    name, case = job
    scale, q, line, crop, smooth, pad = CASES[case]
    im = Image.open(f"expected/{name}.png").convert("RGBA")
    base = Image.new("RGBA", im.size, "white")
    base.alpha_composite(im)
    truth = np.array(base.convert("RGB")).astype(int)
    h, w = truth.shape[:2]
    W, H = round(w * scale), round(h * scale)
    if smooth:   # дробный масштаб с мягкими краями, как после обычного изменения размера
        a = np.array(base.convert("RGB").resize((w * 16, h * 16), 0).resize((W, H), Image.BOX))
    else:
        a = np.array(base.convert("RGB").resize((W, H), 0))
    if line is not None:
        s = int(scale)
        a[::s] = line
        a[:, ::s] = line
        a = np.pad(a, ((0, 1), (0, 1), (0, 0)), constant_values=line)
    if pad:
        a = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), constant_values=255)
    if crop:
        a = a[crop:, crop:]
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.jpg"
        Image.fromarray(a).save(f, quality=q)
        try:
            out, info, _ = pixelize(f, keep_bg=True)
        except ValueError as e:
            return name, case, False, str(e)[:45]
    if info["cells"] != (w, h):
        return name, case, False, f"размер {info['cells']} вместо {(w, h)}"
    e = np.abs(out[..., :3].astype(int) - truth).max(2)
    bad = (e > 40).mean()
    return name, case, bool(bad < .01), f"неверных клеток {bad:.2%}, цветов {info['colors']}"


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(run, [(n, c) for c in CASES for n in NAMES]))
    for name, case, ok, text in res:
        print("OK  " if ok else "FAIL", f"{case:14} {name:12} {text}")
    good = sum(r[2] for r in res)
    print(f"{good} из {len(res)}")
    sys.exit(good < len(res))
