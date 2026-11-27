"""Nokta, yol, mesafe ve sınıflandırma ölçüleri."""
import cv2
import numpy as np
import pandas as pd

import config as C


def nz(m):
    """Boş maskeyi None yapar."""
    return m if m is not None and m.any() else None


def centroid(m):
    ys, xs = np.nonzero(m)
    return (xs.mean(), ys.mean()) if len(xs) else None


def centroid_or_none(m):
    return centroid(m) if m is not None and m.any() else None


def dist(p, q):
    return float(np.hypot(p[0] - q[0], p[1] - q[1])) if p is not None and q is not None else np.nan


def path_len(points, idx):
    """idx boyunca, iki ucunda da nokta olan adımların toplam uzunluğu. Kadrajdan çıkıp başka yerden
    girişteki sıçrama yola katılmaz."""
    s = 0.0
    for a, b in zip(idx[:-1], idx[1:]):
        if points[a] is not None and points[b] is not None:
            s += float(np.hypot(points[b][0] - points[a][0], points[b][1] - points[a][1]))
    return s


def smooth_track(points, w=C.SMOOTH_WIN):
    x = pd.Series([c[0] if c is not None else np.nan for c in points]).rolling(w, center=True, min_periods=1).median()
    y = pd.Series([c[1] if c is not None else np.nan for c in points]).rolling(w, center=True, min_periods=1).median()
    return [None if c is None else (x[k], y[k]) for k, c in enumerate(points)]


def tip_point(m, region_dist, frac=C.TIP_FRAC):
    """Alet maskesinden geometrik uç: ana eksenin iki ucundaki 'frac' dilimden, görünür bölgenin kenarına
    ortalama olarak daha uzak olanının merkezi. GT gerektirmez."""
    ys, xs = np.nonzero(m)
    if len(xs) < 30:
        return None
    if len(xs) > 20000:
        sel = np.random.default_rng(0).choice(len(xs), 20000, replace=False)
        ys, xs = ys[sel], xs[sel]
    pts = np.c_[xs, ys].astype(float)
    mu = pts.mean(0)
    ax = np.linalg.svd(pts - mu, full_matrices=False)[2][0]
    t = (pts - mu) @ ax
    lo, hi = t <= np.quantile(t, frac), t >= np.quantile(t, 1 - frac)
    d = region_dist[ys, xs]
    end = hi if d[hi].mean() >= d[lo].mean() else lo
    return tuple(pts[end].mean(0))


def mask_gap(a, b, scale=1.0):
    """İki maske arasındaki en kısa mesafe (scale ile tam çöz. px). Örtüşme: 0; maske yok: sonsuz."""
    if a is None or b is None or not a.any() or not b.any():
        return np.inf
    if np.logical_and(a, b).any():
        return 0.0
    dt = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    return float(dt[b].min()) * scale


def neighbor_median(a, w):
    """Her kare için kendisi hariç ±w komşu karenin medyanı."""
    a = np.asarray(a, float)
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        nb = np.r_[a[max(0, i - w):i], a[i + 1:i + 1 + w]]
        if len(nb):
            out[i] = np.median(nb)
    return out


def prf(ref, pred):
    tp = int((ref & pred).sum()); fp = int((~ref & pred).sum()); fn = int((ref & ~pred).sum())
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    return tp, fp, fn, p, r, f


def events(flags, gap):
    """Ardışık True kareleri olaylara ayırır; aralarında en fazla 'gap' kare boşluk olanları birleştirir."""
    ev = []
    for k in np.flatnonzero(flags):
        if ev and k - ev[-1][1] - 1 <= gap:
            ev[-1][1] = k
        else:
            ev.append([k, k])
    return ev


def seg_quality(sam_raw, gt_raw):
    """Alet başına IoU ve Dice (ikisinden en az birinin dolu olduğu karelerde), yanlış alarm ve kaçırma."""
    rows = []
    for f in sorted({f for r in gt_raw for f in r}):
        ious, dices, fp, fn = [], [], 0, 0
        for s, g in zip(sam_raw, gt_raw):
            a, b = s.get(f), g.get(f)
            if a is None and b is None:
                continue
            if a is None:
                fn += 1; ious.append(0.0); dices.append(0.0); continue
            if b is None:
                fp += 1; ious.append(0.0); dices.append(0.0); continue
            inter = np.logical_and(a, b).sum()
            ious.append(inter / np.logical_or(a, b).sum())
            dices.append(2 * inter / (a.sum() + b.sum()))
        rows.append({"alet": f.replace("_labels", ""), "IoU": round(float(np.mean(ious)), 3),
                     "Dice": round(float(np.mean(dices)), 3), "yanlış alarm kare": fp, "kaçırılan kare": fn})
    return pd.DataFrame(rows)


def identity_class(p, gs, go):
    """Tahmin maskesinin sınıfı: 'doğru' (yarısından fazlası kendi elinde), 'takas' (diğer elde),
    'yanlış alarm' (kendi eli kadrajda değil), 'yabancı' (robot dışı alet ya da doku)."""
    own = np.logical_and(p, gs).sum() / p.sum() if gs is not None else 0.0
    oth = np.logical_and(p, go).sum() / p.sum() if go is not None else 0.0
    if own >= 0.5:
        return "doğru"
    if oth >= 0.5:
        return "takas"
    return "yanlış alarm" if gs is None else "yabancı"
