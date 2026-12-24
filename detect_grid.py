"""Шаг 1 алгоритма: какая перед нами картинка и какая у неё сетка.

python detect_grid.py картинка.jpg [ещё.png ...]
"""
import sys
import numpy as np
from PIL import Image
def profile(a,ax):
    # sqrt: один длинный контур не должен перекрикивать остальные линии
    return np.sqrt(np.abs(np.diff(a,axis=ax)).sum(2).mean(1-ax))
def fit(d,pmax=64):
    d=np.maximum(d-np.percentile(d,20),0);n=len(d);x=np.arange(1,n+1);tot=d.sum();best=[]
    for p in np.arange(2.5,min(pmax,n/8),.02):
        w=.75 if p<5 else 1.0 if p<8 else 1.6                      # допуск вокруг линии
        ph=x%p;h,_=np.histogram(ph,bins=max(8,int(p*4)),range=(0,p),weights=d);c,_=np.histogram(ph,bins=len(h),range=(0,p))
        k=max(1,int(round(2*w/p*len(h))));H=np.convolve(np.r_[h,h[:k-1]],np.ones(k),'valid');C=np.convolve(np.r_[c,c[:k-1]],np.ones(k),'valid')
        s=(H/tot-C/n)/(1-C/n);i=s.argmax();best.append((s[i],p,((i+k/2)*p/len(h))%p))
    b=np.array(best);m=b[:,0].max();ok=b[b[:,0]>=.88*m];top=ok[:,1].max();near=b[np.abs(b[:,1]-top)<.06*top+.1]
    return near[near[:,0].argmax()]
def double(a, ax):
    """Насколько похоже на клетку 2 px: 0.5 = нет, около 0.75 = да.

    Перепады сидят через один. Берём худший из двух «чётных» остатков по модулю 4 и медиану,
    чтобы клетки 4, 6 и 8 px сюда не попали. Только яркость: цвет JPEG сам хранит по 2 px.
    """
    d = np.sqrt(np.abs(np.diff(a @ [.299, .587, .114], axis=ax)).mean(1 - ax))
    m = [np.median(d[k::4]) for k in range(4)]
    return max(min(m[k], m[k + 2]) / (min(m[k], m[k + 2]) + max(m[1 - k], m[3 - k]) + 1e-9) for k in (0, 1))


def lines(a,p,o,ax):
    """Какие линии сетки действительно нарисованы. Возвращает [(место, да/нет)].

    Признак 1: полоса темнее обеих сторон на заметной части длины.
    Признак 2: полоса тонкая и одноцветная вдоль, а клетки рядом пёстрые (тёмные линии на тёмном,
    светлые линии). Тонкая = отличается от обеих сторон, иначе за линию сойдёт пустое поле.
    """
    g=a.mean(2);g=g if ax==1 else g.T;h,n=g.shape
    mid=g[h//4:h-h//4]                                   # без полей и подписей
    even=lambda i:float((np.abs(mid[:,i]-np.median(mid[:,i]))<12).mean())
    med=np.median(mid,axis=0)
    thin=lambda i:min(abs(med[i]-med[max(i-3,0)]),abs(med[i]-med[min(i+3,n-1)]))
    rows=[]
    for c in np.arange(o,n-2,p):
        if c<3:continue
        near=range(max(1,int(c)-2),min(n-1,int(c)+3))
        dark=max(((g[:,i]+12<g[:,max(i-2,0)])&(g[:,i]+12<g[:,min(i+2,n-1)])).mean() for i in near)
        i=max(near,key=thin);u=even(i) if thin(i)>12 else 0;cell=even(min(int(c+p/2),n-1))
        rows.append((c,dark>.35 or (u>.8 and u-cell>.15),u,med[i]))
    sure=[r for r in rows if r[1]]
    if len(sure)<3 or len(sure)<.3*len(rows):
        return [(r[0],False) for r in rows]
    color=np.median([r[3] for r in sure])                # крайние линии узнаём по цвету
    return [(r[0],bool(r[1] or (r[2]>.8 and abs(r[3]-color)<25))) for r in rows]
def axis(a):
    # доля сильных краёв, идущих строго по горизонтали/вертикали
    g=a.mean(2);gx=np.zeros_like(g);gy=np.zeros_like(g)
    gx[1:-1,1:-1]=g[:-2,2:]+2*g[1:-1,2:]+g[2:,2:]-g[:-2,:-2]-2*g[1:-1,:-2]-g[2:,:-2]
    gy[1:-1,1:-1]=g[2:,:-2]+2*g[2:,1:-1]+g[2:,2:]-g[:-2,:-2]-2*g[:-2,1:-1]-g[:-2,2:]
    m=np.hypot(gx,gy);k=m>150;t=np.degrees(np.arctan2(np.abs(gy[k]),np.abs(gx[k])))
    return ((t<10)|(t>80)).mean()/(20/90)      # 1.0 = случайные направления

def detect(path):
    a = (path if isinstance(path, np.ndarray) else np.array(Image.open(path).convert("RGB"))).astype(float)
    r = {"axis": round(float(axis(a)), 2)}
    two = min(double(a, 1), double(a, 0))
    for ax, nm in ((1, "x"), (0, "y")):
        if two >= .6:
            s, p, L = two, 2.0, []
        else:
            s, p, o = fit(profile(a, ax))
            L = lines(a, p, o, ax)
        on = [c for c, yes in L if yes]
        drawn = bool(on)
        r[nm] = {"strength": round(float(s), 2), "step": round(float(p), 2), "drawn": drawn}
        if drawn:   # точный шаг и края сетки берём по самим линиям
            n = round((on[-1] - on[0]) / p)
            lo, hi, size = float(on[0]), float(on[-1]), a.shape[ax]
            # до края картинки ровно одна клетка: это клетка, а не поле с цифрами
            if abs(lo - p) <= 2:
                lo, n = 0, n + 1
            if abs(size - hi - p) <= 2:
                hi, n = size, n + 1
            r[nm] |= {"grid_from": round(lo), "grid_to": round(hi), "cells": n}
        else:
            r[nm]["cells"] = round(float(a.shape[ax] / p), 1)
    s = min(r["x"]["strength"], r["y"]["strength"])
    if s >= .2:
        r["type"] = "A: сетка с линиями" if r["x"]["drawn"] and r["y"]["drawn"] else "B: ровный пиксель-арт без линий"
    elif r["axis"] >= 1.8:
        r["type"] = "C: пиксельная, но сетка неровная"
    else:
        r["type"] = "D: не пиксельная"
    return r


if __name__ == "__main__":
    for f in sys.argv[1:]:
        r = detect(f)
        print(f"{f}\n  {r['type']}  (оси {r['axis']})\n  x {r['x']}\n  y {r['y']}")
