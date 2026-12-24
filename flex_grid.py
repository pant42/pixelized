"""Гибкая сетка для картинок типа C: клетки почти одинаковые, но сетка сползает.

1. cell_size: размер клетки по расстояниям между соседними краями. Сползание на них не влияет.
2. walk: линии через всю картинку, каждая следующая примерно через клетку, по самым сильным краям.
3. bend: каждая линия слегка изгибается, если в разных частях картинки сетка сдвинута по-разному.
"""
import numpy as np


def edges(a, ax):
    """Перепад цвета перед каждым столбцом (ax=1) или строкой (ax=0). Ответ: [поперёк, вдоль]."""
    b = a if ax == 1 else a.transpose(1, 0, 2)
    d = np.sqrt(np.abs(np.diff(b, axis=1)).sum(2))
    return np.pad(d, ((0, 0), (1, 1)))


def cell_size(a):
    """Размер клетки или None, если повторяющегося расстояния нет."""
    total = np.zeros(25)
    for ax in (1, 0):
        b = a if ax == 1 else a.transpose(1, 0, 2)
        d = np.abs(np.diff(b, axis=1)).max(2)
        e = ((d > 24) & (d >= np.roll(d, 1, 1)) & (d > np.roll(d, -1, 1))).astype(float)
        m = e.mean() ** 2 + 1e-12
        total[2:] += [(e[:, k:] * e[:, :-k]).mean() / m / 2 for k in range(2, 25)]
    for k in range(4, 20):                               # первый заметный горб = одна клетка
        low = total[2:k].min()
        after = total[k + 1:k + 4].min()
        if total[k] == total[k - 1:k + 2].max() and total[k] >= 1.3 * low and total[k] >= 1.3 * after:
            near = np.maximum(total[k - 1:k + 2] - max(total[k - 2], total[k + 2]), 0)
            return float((near * [k - 1, k, k + 1]).sum() / near.sum())
    return None


def walk(d, p, stiff=1, spread=.35):
    """Линии с шагом p +- spread, под которыми сумма перепадов наибольшая."""
    n = len(d) - 1
    v = (d - np.median(d)) / (d.std() + 1e-9)
    steps = np.arange(max(1, int(p * (1 - spread))), int(np.ceil(p * (1 + spread))) + 1)
    cost = stiff * ((steps - p) / p * 4) ** 2
    best, prev = np.full(n + 1, -np.inf), np.full(n + 1, -1)
    best[:steps[-1] + 1] = v[:steps[-1] + 1]
    for i in range(steps[0], n + 1):
        ok = steps <= i
        c = best[i - steps[ok]] - cost[ok]
        k = c.argmax()
        if c[k] + v[i] > best[i]:
            best[i], prev[i] = c[k] + v[i], i - steps[ok][k]
    i = n - steps[-1] + int(best[n - steps[-1]:].argmax())
    line = [i]
    while prev[i] >= 0:
        i = prev[i]
        line.append(i)
    line = line[::-1]
    line = [0] + line if line[0] >= p / 2 else [0] + line[1:]
    line = line + [n] if n - line[-1] >= p / 2 else line[:-1] + [n]
    return np.array(line, float)


def bend(e, line, across, p, window=3, stiff=.3, pull=.05):
    """Для каждого ряда клеток сдвинуть линии по краям, видным рядом с этим рядом.

    Соседние линии сдвигаются похоже (stiff) и без причины с места не уходят (pull).
    Ответ: [ряд клеток, линия].
    """
    reach = max(1, int(round(.45 * p)))
    off = np.arange(-reach, reach + 1)
    jump = stiff * ((off[:, None] - off[None]) / p * 4) ** 2
    acc = np.vstack([np.zeros(e.shape[1]), np.cumsum(e, axis=0)])
    base = line.astype(int)
    out = np.empty((len(across) - 1, len(line)))
    for r in range(len(across) - 1):
        lo = int(across[max(0, r - window)])
        hi = int(across[min(len(across) - 1, r + 1 + window)])
        d = (acc[hi] - acc[lo]) / (hi - lo)
        v = d / (d.std() + 1e-9)
        gain = v[np.clip(base[:, None] + off, 0, len(v) - 1)] - pull * (off / p * 4) ** 2
        gain[0], gain[-1] = np.where(off == 0, 0, -1e6), np.where(off == 0, 0, -1e6)
        best, back = gain[0], []
        for j in range(1, len(line)):
            c = best[None] - jump
            k = c.argmax(1)
            back.append(k)
            best = c[np.arange(len(off)), k] + gain[j]
        k = int(best.argmax())
        path = [k]
        for b in back[::-1]:
            k = b[k]
            path.append(k)
        out[r] = base + off[path[::-1]]
    return np.maximum.accumulate(out, axis=1)


def flex(a, p):
    """Границы клеток: X[строка, линия], Y[столбец, линия]."""
    ex, ey = edges(a, 1), edges(a, 0)
    xs, ys = walk(ex.mean(0), p), walk(ey.mean(0), p)
    return bend(ex, xs, ys, p), bend(ey, ys, xs, p)


def major(box, clear=40):
    """Цвет клетки. Если в ней два цвета, берём больший: середина дала бы грязный промежуточный."""
    m = np.median(box, axis=0)
    if (np.abs(box - m).max(1) > clear).mean() <= .2:
        return m
    g = box @ [.299, .587, .114]
    i, j = box[g.argmin()], box[g.argmax()]
    for _ in range(4):
        k = ((box - i) ** 2).sum(1) <= ((box - j) ** 2).sum(1)
        if k.all() or not k.any():
            return m
        i, j = box[k].mean(0), box[~k].mean(0)
    return np.median(box[k] if k.mean() >= .5 else box[~k], axis=0)


def sample_flex(a, X, Y, clear=40):
    """Цвета клеток и потеря: доля точек исходника, заметно отличных от своей клетки."""
    ny, nx = X.shape[0], Y.shape[0]
    out, back = np.empty((ny, nx, 3)), np.empty_like(a)

    def span(lo, hi, size):                              # середина клетки, без размытых краёв
        cut = .2 * (hi - lo) if hi - lo >= 4 else 0
        i = min(max(int(np.ceil(lo + cut - .01)), 0), size - 1)
        return i, min(max(int(hi - cut + .01), i + 1), size)
    back[:] = a
    for r in range(ny):
        for c in range(nx):
            l, rt = span(X[r, c], X[r, c + 1], a.shape[1])
            t, b = span(Y[c, r], Y[c, r + 1], a.shape[0])
            out[r, c] = major(a[t:b, l:rt].reshape(-1, 3))
            back[int(Y[c, r]):int(Y[c, r + 1]), int(X[r, c]):int(X[r, c + 1])] = out[r, c]
    return out, float((np.abs(back - a).max(2) > clear).mean())
