"""Пиксельная картинка -> PNG, где одна клетка = один пиксель.

python pixelize.py картинка.jpg [-o папка] [--holes all|1,3] [--keep-bg]
                   [--cells 32x32] [--box лево,верх,право,низ] [--tolerance 14] [--step 4]
                   [--wplace full|free] [--scale 3]

Рядом с результатом появляется *_check.png: исходник и результат бок о бок,
спорные просветы отмечены номерами (их и указывают в --holes).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from detect_grid import detect, profile
from flex_grid import cell_size, flex, sample_flex
from wplace import convert

NO_CELL = 3      # шаг, когда общей клетки в картинке нет: мельче остаётся почти копия, крупнее пропадают детали
SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))


MAX_CELLS = 700_000


def load(path):
    """Картинка как RGB. Прозрачное заливаем цветом, которого в рисунке нет: потом он уйдёт как фон."""
    im = Image.open(path)
    if "A" not in im.getbands() and "transparency" not in im.info:
        return np.array(im.convert("RGB")), False
    a = np.array(im.convert("RGBA"))
    clear = a[:, :, 3] < 128
    if not clear.any():
        return a[:, :, :3], False
    used = np.unique(a[~clear][:, :3] // 8, axis=0) * 8.0 if (~clear).any() else np.zeros((1, 3))
    keys = np.array([(255, 255, 255), (255, 0, 255), (0, 255, 0), (0, 0, 0), (0, 255, 255)])
    key = keys[np.array([np.linalg.norm(used - k, axis=1).min() for k in keys]).argmax()]
    a[clear, :3] = key
    return a[:, :, :3], True


def enlarge(out, n):
    """Каждый пиксель становится квадратом n x n."""
    return out.repeat(n, 0).repeat(n, 1)


# ---------- сетка ----------
def refine(d, step, size):
    """Уточнить шаг и сдвиг: ошибка 0.01 px на 200 клетках уводит сетку на 2 px."""
    d = np.r_[0, d, 0]                                   # d[i] = перепад между i-1 и i

    def score(s, o):
        at = np.arange(o, size - 1, s)
        at = at[at >= 1]
        return np.interp(at, np.arange(len(d)), d).mean() if len(at) else 0

    # обычный случай: картинка состоит из целого числа клеток
    n = round(size / step)
    whole = score(size / n, 0) if abs(size / n - step) < .02 * step else 0
    best = max(((score(s, o), s, o) for s in np.linspace(step - .04, step + .04, 41)
                for o in np.arange(0, step, .25)), key=lambda t: t[0])
    if whole >= .93 * best[0]:
        return 0.0, float(size), n
    _, s, o = best                                       # обрезанная картинка
    if o >= s / 2:                                       # крайние клетки берём, если видна половина
        o -= s
    n = int((size - o) / s + .5)
    return float(o), float(o + n * s), n


def sample(a, xs, ys):
    """Цвет клетки = медиана её середины, без линий и размытых краёв."""
    def span(lo, hi, size):
        width = hi - lo
        cut = .3 * width if width >= 8 else .2 * width if width >= 4 else 0
        i, j = max(int(np.ceil(lo + cut - .01)), 0), min(int(np.floor(hi - cut + .01)), size)
        if j <= i:                                       # клетка уже пикселя: берём ближайший
            i = min(max(int((lo + hi) / 2), 0), size - 1)
            j = i + 1
        return i, j
    sx = [span(p, q, a.shape[1]) for p, q in zip(xs, xs[1:])]
    sy = [span(p, q, a.shape[0]) for p, q in zip(ys, ys[1:])]
    return np.array([[np.median(a[t:b, l:r].reshape(-1, 3), axis=0) for l, r in sx] for t, b in sy])


def mixed(a, xs, ys, cells, clear=40):
    """Доля клеток, внутри которых заметно больше одного цвета. Много = шаг неверный."""
    h, w = a.shape[:2]
    ix = np.searchsorted(xs, np.arange(w) + .5) - 1
    iy = np.searchsorted(ys, np.arange(h) + .5) - 1
    nx, ny = len(xs) - 1, len(ys) - 1

    def inner(pos, edges, i, n):                         # без размытых краёв клетки
        i = np.clip(i, 0, n - 1)
        width = edges[1] - edges[0]
        cut = .25 * width if width >= 4 else 0
        return (pos >= edges[i] + cut) & (pos <= edges[i + 1] - cut)
    ok = inner(np.arange(h) + .5, ys, iy, ny)[:, None] & inner(np.arange(w) + .5, xs, ix, nx)[None]
    iy, ix = np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)
    far = (np.abs(a - cells[iy][:, ix]).max(2) > clear) & ok
    at = (iy[:, None] * nx + ix[None]).ravel()
    total = np.bincount(at, ok.ravel(), nx * ny)
    share = np.bincount(at, far.ravel(), nx * ny) / np.maximum(total, 1)
    return float((share > .2).mean())


# ---------- палитра ----------
def shades(cells):
    """Свернуть почти одинаковые цвета (шаг 4 из 255), чтобы дальше считать быстро."""
    flat = cells.reshape(-1, 3)
    for q in (4, 8):                                     # очень пёстрые картинки сворачиваем грубее, иначе минуты счёта
        _, inv, n = np.unique((flat // q).astype(int), axis=0, return_inverse=True, return_counts=True)
        if len(n) <= 6000:
            break
    inv = inv.ravel()
    u = np.stack([np.bincount(inv, flat[:, c]) / n for c in range(3)], 1)
    density = np.empty(len(u))
    for k in range(0, len(u), 512):
        d2 = ((u[k:k + 512, None] - u[None]) ** 2).sum(2)
        density[k:k + 512] = np.exp(-d2 / 25) @ n
    return u, inv, n, np.argsort(-density)


def cluster(cells, tol, prepared=None):
    """Слить похожие цвета. Начинаем с самых частых, чтобы шум прилипал к ним."""
    u, inv, n, order = prepared or shades(cells)
    free = np.ones(len(u), bool)
    centers = []
    for i in order:
        if free[i]:
            centers.append(i)
            free &= ((u - u[i]) ** 2).sum(1) >= tol ** 2
    pal = u[centers]
    for _ in range(8):
        lab = ((u[:, None] - pal[None]) ** 2).sum(2).argmin(1)
        pal = np.array([np.average(u[lab == k], axis=0, weights=n[lab == k]) if (lab == k).any() else pal[k]
                        for k in range(len(pal))])
    lab = ((u[:, None] - pal[None]) ** 2).sum(2).argmin(1)
    used, lab = np.unique(lab, return_inverse=True)
    return lab.ravel()[inv].reshape(cells.shape[:2]), pal[used].round().astype(np.uint8)


def merged_edges(cells, idx, clear=16):
    """Доля явных границ между соседними клетками, пропавших после слияния."""
    lost = total = 0
    for a, b, i, j in ((cells[1:], cells[:-1], idx[1:], idx[:-1]), (cells[:, 1:], cells[:, :-1], idx[:, 1:], idx[:, :-1])):
        edge = np.linalg.norm(a - b, axis=2) > clear
        total += edge.sum()
        lost += (edge & (i == j)).sum()
    return lost / max(total, 1)


def auto_palette(cells, limit=.001):
    """Самое сильное слияние, при котором соседние области ещё не сливаются."""
    best, prepared = None, shades(cells)
    for tol in (10, 12, 14, 16, 18, 21, 24, 27, 30):
        idx, pal = cluster(cells, tol, prepared)
        loss = merged_edges(cells, idx)
        if best is None or loss <= limit:
            best = tol, idx, pal, loss
        else:
            break
    return best


# ---------- фон ----------
def region(mask, seeds):
    """Заливка по 4 сторонам: по диагонали она протекла бы сквозь контур."""
    out = np.zeros_like(mask)
    todo = [p for p in seeds if mask[p]]
    for p in todo:
        out[p] = True
    while todo:
        y, x = todo.pop()
        for dy, dx in SIDES:
            q = y + dy, x + dx
            if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and mask[q] and not out[q]:
                out[q] = True
                todo.append(q)
    return out


def background(raw, idx, pal, noise=28):
    """Фон = главный цвет на краю. Рамка вокруг картинки фоном не считается.

    Сравниваем исходные цвета с допуском: на белом JPEG даёт много близких оттенков.
    """
    h, w = idx.shape
    border = [(y, x) for y in range(h) for x in range(w) if y in (0, h - 1) or x in (0, w - 1)]
    vals = np.array([idx[p] for p in border])
    color = np.bincount(vals).argmax()
    same = np.linalg.norm(raw - pal[color], axis=2) < noise
    bg = region(same, border)
    if np.mean([same[p] for p in border]) < .5 or bg.mean() < .1:
        return np.zeros_like(same), []
    holes, seen = [], bg.copy()
    for p in zip(*np.where(same)):
        if not seen[p]:
            r = region(same, [p])
            seen |= r
            holes.append(r)
    holes.sort(key=lambda r: -r.sum())
    return bg, holes


# ---------- всё вместе ----------
def crop(src, box):
    """Часть исходника под сеткой. Сетка может выступать за край картинки."""
    l, t, r, b = (round(v) for v in box)
    return src[np.clip(np.arange(t, b), 0, src.shape[0] - 1)][:, np.clip(np.arange(l, r), 0, src.shape[1] - 1)]


def check_image(src, box, out, holes, chosen):
    n = max(out.shape[:2])
    k = max(1, 1600 // n)
    size = out.shape[1] * k, out.shape[0] * k
    left = Image.fromarray(crop(src, box)).resize(size, Image.LANCZOS)
    res = Image.fromarray(out).resize(size, 0)
    sheet = Image.new("RGB", (size[0] * 2 + 10, size[1]), (110, 130, 90))
    sheet.paste(left, (0, 0))
    sheet.paste(res, (size[0] + 10, 0), res)
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(holes, 1):
        ys, xs = np.where(r)
        m = len(ys) // 2
        d.text((size[0] + 10 + xs[m] * k, ys[m] * k), str(i), fill=(0, 160, 0) if i in chosen else (255, 0, 200),
               stroke_width=2, stroke_fill="white", font_size=max(14, k))
    return sheet


def pixelize(path, cells=None, box=None, tolerance=None, holes="none", keep_bg=False, step=None):
    src, keyed = load(path)
    a = src.astype(float)
    h, w = a.shape[:2]
    info = {"warnings": [], "loss": None, "mixed": 0}
    if step:
        info["type"] = "гибкая сетка, размер клетки задан вручную"
    elif cells:
        box = box or (0, 0, w, h)
        info["type"] = "сетка задана вручную"
    else:
        r = detect(src)
        info["type"] = r["type"]
        if r["type"][0] == "D":
            raise ValueError(f"{r['type']}. Клеток в картинке нет. "
                             "Задать размер клетки самому: --step 4")
        if r["type"][0] == "C":
            step = cell_size(a)
            if step is None:
                step = NO_CELL
                info["warnings"].append(f"общей клетки в картинке нет, взят шаг {step} px. "
                                        "Крупнее или мельче: --step 4")
    if step == 1:                                        # картинка уже пиксель в пиксель
        if w * h > MAX_CELLS:
            raise ValueError(f"в картинке {w}x{h} пикселей, это слишком много для размера клетки 1")
        nx, ny, raw = w, h, a
        info |= {"type": "уже пиксель в пиксель", "cells": (w, h), "step": (1, 1), "box": (0, 0, w, h)}
        box = info["box"]
    elif step:
        raw, info["loss"] = sample_flex(a, *flex(a, step))
        ny, nx = raw.shape[:2]
        box = box or (0, 0, w, h)
        info |= {"cells": (nx, ny), "step": (w / nx, h / ny), "box": box}
    else:
        if not cells:
            got = []
            for ax, nm in ((1, "x"), (0, "y")):
                g = r[nm]
                got.append((g["grid_from"], g["grid_to"], g["cells"]) if r["type"][0] == "A"
                           else refine(profile(a, ax), g["step"], a.shape[ax]))
            (l, rt, nx), (t, b, ny) = got
            box, cells = (l, t, rt, b), (nx, ny)
            sx, sy = (rt - l) / nx, (b - t) / ny
            if abs(sx - sy) > .05 * max(sx, sy):
                info["warnings"].append(f"клетка не квадратная: {sx:.2f} x {sy:.2f}, проверьте сетку")
        nx, ny = cells
        info |= {"cells": (nx, ny), "step": ((box[2] - box[0]) / nx, (box[3] - box[1]) / ny), "box": box}
        xs, ys = np.linspace(box[0], box[2], nx + 1), np.linspace(box[1], box[3], ny + 1)
        raw = sample(a, xs, ys)
        info["mixed"] = mixed(a, xs, ys, raw)

    if tolerance is None:
        tol, idx, pal, loss = auto_palette(raw)
    else:
        tol, (idx, pal) = tolerance, cluster(raw, tolerance)
        loss = merged_edges(raw, idx)
    err = np.abs(pal[idx] - raw).max(2)
    info |= {"tolerance": tol, "colors": len(pal), "lost_edges": loss, "error": np.percentile(err, [50, 99, 100])}

    bg, hs = (np.zeros_like(idx, bool), []) if keep_bg else background(raw, idx, pal)
    info |= {"bg": bg, "full": pal[idx]}
    if keyed and not keep_bg:                            # в исходнике это место и было прозрачным
        chosen = set(range(1, len(hs) + 1))
    elif callable(holes):                                  # для тестов: выбор функцией
        chosen = set(holes(hs))
    elif holes == "all":
        chosen = set(range(1, len(hs) + 1))
    else:
        chosen = set() if holes == "none" else {int(v) for v in holes.split(",")}
    if chosen - set(range(1, len(hs) + 1)):
        raise ValueError(f"нет просвета с таким номером, всего их {len(hs)}")
    for i in chosen:
        bg = bg | hs[i - 1]
    out = np.dstack([pal[idx], np.where(bg, 0, 255).astype(np.uint8)])
    out[bg] = 0
    info |= {"holes": hs, "chosen": chosen, "pixels": int((~bg).sum())}
    return out, info, check_image(src, box, out, hs, chosen)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path)
    p.add_argument("-o", "--out", type=Path, default=Path("out"))
    p.add_argument("--cells", help="число клеток, например 32x32")
    p.add_argument("--box", help="края сетки: лево,верх,право,низ (вместе с --cells)")
    p.add_argument("--tolerance", type=float, help="порог слияния цветов, по умолчанию подбирается")
    p.add_argument("--step", type=float, help="размер клетки в точках исходника для неровной сетки, например 4")
    p.add_argument("--holes", default="none", help="какие просветы сделать прозрачными: all или номера")
    p.add_argument("--wplace", choices=["full", "free"], help="цвета wplace: все 63 или 31 бесплатный")
    p.add_argument("--scale", type=int, default=1, help="каждый пиксель станет квадратом NxN")
    p.add_argument("--keep-bg", action="store_true", help="не убирать фон")
    a = p.parse_args()
    if a.step is not None and (a.cells or not (a.step == 1 or 2 <= a.step <= 64)):
        p.error("--step от 2 до 64 (или 1, если картинка уже пиксель в пиксель) и без --cells")
    if not 1 <= a.scale <= 64:
        p.error("--scale от 1 до 64")
    if a.box and not a.cells:
        p.error("--box работает только вместе с --cells")
    try:
        out, info, check = pixelize(a.src, tuple(map(int, a.cells.lower().split("x"))) if a.cells else None,
                                    tuple(map(float, a.box.split(","))) if a.box else None,
                                    a.tolerance, a.holes, a.keep_bg, a.step)
    except ValueError as e:
        sys.exit(f"Не сделано: {e}")
    a.out.mkdir(parents=True, exist_ok=True)
    w, h = info["cells"]
    base = a.out / f"{a.src.stem}_{w}x{h}"
    k = max(1, round(1000 / max(w, h)))
    Image.fromarray(out).save(f"{base}.png")
    Image.fromarray(out).resize((w * k, h * k), 0).save(f"{base}_big.png")
    check.save(f"{base}_check.png")
    m, p99, mx = info["error"]
    print(f"{info['type']}\nразмер     {w}x{h}, клетка {info['step'][0]:.2f} x {info['step'][1]:.2f} px"
          f"\nцветов     {info['colors']} (порог {info['tolerance']}, потеряно границ {info['lost_edges']:.1%})"
          f"\nотличие    обычно {m:.0f}, 99% до {p99:.0f}, максимум {mx:.0f} из 255\nпикселей   {info['pixels']}")
    small = 0
    for i, r in enumerate(info["holes"], 1):
        if i > 12 and i not in info["chosen"]:
            small += 1
            continue
        ys, xs = np.where(r)
        print(f"просвет {i}: {r.sum()} кл., столбцы {xs.min()}-{xs.max()}, строки {ys.min()}-{ys.max()}"
              f"{'  -> прозрачный' if i in info['chosen'] else ''}")
    if small:
        print(f"и ещё {small} мелких, их номера на _check.png")
    if len(info["holes"]) > len(info["chosen"]):
        print("Просветы цвета фона оставлены как есть. Посмотрите _check.png и при нужде добавьте --holes")
    if m > 5 or mx > 30:
        print("ВНИМАНИЕ: отличие от исходника больше обычного, проверьте _check.png")
    if info["loss"] is not None:
        print(f"потеря     {info['loss']:.1%} точек исходника заметно отличаются (сетка неровная, это приближение)")
    if info["mixed"] > .03:
        print(f"ВНИМАНИЕ: в {info['mixed']:.0%} клеток больше одного цвета, сетка, скорее всего, найдена неверно")
    for t in info["warnings"]:
        print("ВНИМАНИЕ:", t)
    if a.wplace:
        out = convert(out, free=a.wplace == "free")
        base = f"{base}_wplace_{a.wplace}"
        Image.fromarray(out).save(f"{base}.png")
        print(f"wplace     {len(np.unique(out[out[:, :, 3] > 0], axis=0))} цветов")
    if a.scale > 1:
        base = f"{base}_x{a.scale}"
        Image.fromarray(enlarge(out, a.scale)).save(f"{base}.png")
    print(f"готово     {base}.png")


if __name__ == "__main__":
    main()
