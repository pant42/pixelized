"""Подбор цветов wplace: полная палитра (63) и бесплатная (31).

Ближайший цвет для каждого оттенка по отдельности портит рисунок: соседние тона сливаются или меняются
местами. Поэтому ищем замену сразу для всех цветов и штрафуем за две вещи:
  - цвет ушёл от исходного. Сиреневое должно остаться сиреневым: лучше ярче, чем серое или другого оттенка;
  - разница между соседними на картинке цветами изменилась.
"""
import numpy as np

FREE = """000000 3c3c3c 787878 d2d2d2 ffffff 600018 ed1c24 ff7f27 f6aa09 f9dd3b fffabc 0eb968 13e67b 87ff5e 0c816e
10aea6 13e1be 60f7f2 28509e 4093e4 6b50f6 99b1fb 780c99 aa38b9 e09ff9 cb007a ec1f80 f38da9 684634 95682a f8b277""".split()
PAID = """aaaaaa a50e1e fa8072 e45c1a 9c8431 c5ad31 e8d45f 4a6b3a 5a944a 84c573 0f799f bbfaf2 7dc7ff 4d31b8 4a4284
7a71c4 b5aef1 9b5249 d18078 fab6a4 dba463 7b6352 9c846b d6b594 d18051 ffc5a5 6d643f 948c6b cdc59e 333941 6d758d
b3b9d1""".split()
RGB = np.array([[int(c[i:i + 2], 16) for i in (0, 2, 4)] for c in FREE + PAID], np.uint8)
IS_PAID = np.arange(len(RGB)) >= len(FREE)


def oklab(rgb):
    """Цвета так, как их различает глаз: светлота и два оттенка."""
    c = np.asarray(rgb, float) / 255
    c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    m = c @ np.array([[.4122214708, .2119034982, .0883024619], [.5363325363, .6806995451, .2817188376],
                      [.0514459929, .1073969566, .6299787005]])
    return np.cbrt(m) @ np.array([[.2104542553, 1.9779984951, .0259040371], [.793617785, -2.428592205, .7827717662],
                                  [-.0040720468, .4505937099, -.808675766]])


def group(pal, count, limit=120):
    """Свести тысячи оттенков к limit группам: в палитре всего 63 цвета, а счёт растёт как квадрат."""
    lab, order = oklab(pal), np.argsort(-count)
    for tol in np.arange(.006, .2, .003):
        head, free = [], np.ones(len(pal), bool)
        for i in order:
            if free[i]:
                head.append(i)
                if len(head) > limit:
                    break
                free &= ((lab - lab[i]) ** 2).sum(1) > tol ** 2
        if len(head) <= limit:
            break
    to = ((lab[:, None] - lab[head][None]) ** 2).sum(2).argmin(1)
    n = np.bincount(to, count, len(head))
    return to, np.stack([np.bincount(to, pal[:, c] * count, len(head)) / n for c in range(3)], 1), n


def neighbours(idx, seen, n):
    """Сколько раз цвета i и j стоят рядом."""
    w = np.zeros((n, n))
    for a, b, s in ((idx[1:], idx[:-1], seen[1:] & seen[:-1]), (idx[:, 1:], idx[:, :-1], seen[:, 1:] & seen[:, :-1])):
        np.add.at(w, (a[s], b[s]), 1)
    w = w + w.T
    np.fill_diagonal(w, 0)
    return w


def hue_gap(src, dst):
    """0 = тот же оттенок, 1 = противоположный, 0.5 = цветное стало серым. Для почти серых исходных цветов 0."""
    cs, cd = np.hypot(src[..., 1], src[..., 2]), np.hypot(dst[..., 1], dst[..., 2])
    cos = (src[..., 1] * dst[..., 1] + src[..., 2] * dst[..., 2]) / np.maximum(cs * cd, 1e-9)
    sure = np.clip(cd / .03, 0, 1)                       # у серой замены оттенка нет
    turn = np.sqrt(np.clip((1 - cos) / 2, 0, 1))         # поворот на 45 градусов = 0.38
    return np.clip((cs - .035) / .03, 0, 1) * (sure * turn + (1 - sure) * .5)


def match(pal, count, w, allowed, contrast=1.0, hue=.08, brighter=1.0):
    """Номер цвета wplace для каждого цвета картинки."""
    src, dst = oklab(pal), oklab(RGB[allowed])
    cs, cd = np.hypot(*src[:, 1:].T), np.hypot(*dst[:, 1:].T)
    more = cd[None] - cs[:, None]                        # насколько замена ярче
    vivid = np.clip((cs[:, None] - .03) / .04, 0, 1)      # почти серое раскрашивать нельзя, цветное можно сделать ярче
    own = 1.5 * (src[:, None, 0] - dst[None, :, 0]) ** 2
    own += np.where(more > 0, 3 + (brighter - 3) * vivid, 1) * more ** 2
    own += 3 * (1 - vivid) * ((src[:, None, 1:] - dst[None, :, 1:]) ** 2).sum(2)
    own += hue * hue_gap(src[:, None], dst[None])
    # в разнице соседей главное светлота: по ней читается форма
    scale = np.array([1.5, .4, .4]) ** .5
    src, dst = src * scale, dst * scale
    # редкие цвета и редкие соседства тоже должны что-то значить
    n, w = count ** .75, contrast * w ** .75
    w = w * (n.sum() / max(w.sum(), 1e-9)) * contrast
    ws, ww = w.sum(1), w @ src
    dd = (dst ** 2).sum(1)

    def descend(pick):
        for _ in range(60):
            old = pick.copy()
            for i in np.argsort(-n):
                # сумма по соседям j: w_ij * |(d_k - d_j) - (s_i - s_j)|^2, постоянные слагаемые выброшены
                goal = ws[i] * src[i] - ww[i] + w[i] @ dst[pick]
                pick[i] = (n[i] * own[i] + ws[i] * dd - 2 * dst @ goal).argmin()
            if (old == pick).all():
                break
        shift = dst[pick] - src
        energy = (n * own[np.arange(len(n)), pick]).sum()
        energy += (w * ((shift[:, None] - shift[None]) ** 2).sum(2)).sum() / 2
        return energy, pick
    rng = np.random.default_rng(0)
    first = own.argmin(1)
    starts = [first] + [(own * rng.uniform(.4, 1.6, own.shape)).argmin(1) for _ in range(12)]
    return allowed[min((descend(s.copy()) for s in starts), key=lambda t: t[0])[1]]


def convert(out, free=False, rare=.01, **kw):
    """RGBA -> RGBA в цветах wplace. Платный цвет, которого меньше 1%, не стоит покупки: убираем."""
    seen = out[:, :, 3] > 0
    pal, inv, count = np.unique(out[seen][:, :3], axis=0, return_inverse=True, return_counts=True)
    idx = np.zeros(seen.shape, int)
    to, pal, count = group(pal, count)
    idx[seen] = to[inv.ravel()]
    w = neighbours(idx, seen, len(pal))
    allowed = np.flatnonzero(~IS_PAID) if free else np.arange(len(RGB))
    while True:
        pick = match(pal, count, w, allowed, **kw)
        share = np.bincount(pick, count, len(RGB)) / count.sum()
        drop = np.flatnonzero(IS_PAID & (share > 0) & (share < rare))
        if not len(drop):
            break
        allowed = np.setdiff1d(allowed, drop[share[drop].argsort()][:max(1, len(drop) // 2)])
    res = out.copy()
    res[seen, :3] = RGB[pick[idx[seen]]]
    return res


def quality(src, res):
    """Насколько пострадал рисунок. Меньше = лучше."""
    seen = (src[:, :, 3] > 0) & (res[:, :, 3] > 0)
    a, b = oklab(src[:, :, :3]), oklab(res[:, :, :3])
    lost = flip = total = bent = 0
    for s in ((slice(1, None), slice(None)), (slice(None), slice(1, None))):
        t = tuple(slice(None, -1) if x.start else x for x in s)
        ok = seen[s] & seen[t]
        da, db = (a[s] - a[t])[ok], (b[s] - b[t])[ok]
        edge = np.linalg.norm(da, axis=1) > .05
        total += edge.sum()
        lost += (edge & (np.linalg.norm(db, axis=1) < .005)).sum()
        flip += ((np.abs(da[:, 0]) > .04) & (da[:, 0] * db[:, 0] < 0) & (np.abs(db[:, 0]) > .01)).sum()
        bent += np.linalg.norm(da - db, axis=1).sum()
    return {"цвет": float(np.linalg.norm(a - b, axis=2)[seen].mean()), "светлота": float(np.abs(a - b)[:, :, 0][seen].mean()),
            "оттенок": float(hue_gap(a, b)[seen].mean()),
            "слилось": lost / max(total, 1), "наоборот": flip / max(total, 1), "контраст": bent / max(seen.sum() * 2, 1),
            "цветов": len(np.unique(res[seen][:, :3], axis=0))}
