"""Сверка с картинками, которые проверены глазами: python test_pixelize.py

Просветы выбирает человек, поэтому их номера тест берёт из эталона.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from pixelize import pixelize

# имя: (допуск по цвету для 99% клеток, сколько клеток прозрачности может не совпасть)
GOOD = {"ponyta": (3, 0), "ponyta_grid": (6, 0), "dragon": (12, 0), "emblem": (6, 0),
        "bird": (16, 40)}       # в эталоне птицы вручную убраны 30 белых крошек
REFUSE = {"sphere": "D", "gryphon": "D"}


def run(name):
    if name in REFUSE:
        try:
            pixelize(f"samples/{name}.jpg")
        except ValueError as e:
            return str(e).startswith(REFUSE[name]), f"{name}: отказ, {str(e).split('.')[0]}"
        return False, f"{name}: должен был отказаться"
    ref = np.array(Image.open(f"expected/{name}.png").convert("RGBA")).astype(int)
    size = ref.shape[1], ref.shape[0]

    def pick(holes):
        if holes and holes[0].shape != ref.shape[:2]:
            return []
        return [i for i, r in enumerate(holes, 1) if (ref[r][:, 3] == 0).mean() > .5]

    out, info, _ = pixelize(f"samples/{name}.jpg", holes=pick)
    if info["cells"] != size:
        return False, f"{name}: размер {info['cells']}, нужен {size}"
    both = (out[..., 3] > 0) & (ref[..., 3] > 0)
    alpha = int(((out[..., 3] > 0) != (ref[..., 3] > 0)).sum())
    p99 = np.percentile(np.abs(out[..., :3].astype(int) - ref[..., :3]).max(2)[both], 99)
    tol, miss = GOOD[name]
    return bool(p99 <= tol and alpha <= miss), (f"{name}: {info['cells'][0]}x{info['cells'][1]}, цветов {info['colors']}, цвет 99% до {p99:.0f}, "
                                          f"прозрачность не совпала в {alpha} кл., просветы {sorted(info['chosen'])} из {len(info['holes'])}")


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(run, [*GOOD, *REFUSE]))
    for ok, text in res:
        print("OK  " if ok else "FAIL", text)
    sys.exit(not all(ok for ok, _ in res))
