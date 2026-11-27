"""Analizler. Her fonksiyon tablo döndürür; yazdırma ve kaydetme çalıştırma defterinde."""
import gc

import cv2
import numpy as np
import pandas as pd

import config as C
import sam
from data import (arm_map, frame_width, hand_folders, imread_u, read_gt_pair, read_gt_raw, sequences,
                  valid_region_dist)
from measures import (centroid, centroid_or_none, dist, events, identity_class, mask_gap, neighbor_median, nz,
                      path_len, prf, seg_quality, smooth_track, tip_point)

SIDES = (("left", "sol"), ("right", "sağ"))


def bad_frames(gt_df=None):
    """Güvenilmez GT kareleri {(sekans, el): {kare}}: GT denetiminin 'şüpheli' bulduğu kareler + BAD_FRAMES_EXTRA."""
    bad = {k: set(v) for k, v in C.BAD_FRAMES_EXTRA.items()}
    if gt_df is not None:
        for _, r in gt_df[gt_df["şüpheli"]].iterrows():
            bad.setdefault((C.GT_CHECK_SEQ, r["el"]), set()).add(r["kare"])
    return bad


# ───────────────────────────── 1. GT denetimi ─────────────────────────────

def _verdict(r):
    if pd.isna(r["kendi elinde % (temiz)"]):
        return "SAM maskesi yok"
    if r["kendi elinde % (ham)"] - r["kendi elinde % (temiz)"] >= 30:
        return "clean_mask GT'yi kırpmış"
    if r["GT/komşu"] < 0.5 and r["SAM/komşu"] > 0.7:
        return "GT birden düşmüş: etiket eksik olası"
    return "GT tutarlı" if r["kendi elinde % (temiz)"] >= 50 else "GT tutarlı: hata SAM'de"


def gt_consistency(seq_no=C.GT_CHECK_SEQ, win=C.GT_NEIGHBOR_WIN):
    """Kare ve el başına ham/temiz GT alanı, parça alanları, SAM alanı ve komşu karelere oranlar (karenin %'si).
    GT bir karede komşularının yarısının altına düşerken SAM aynı kalıyorsa kare 'şüpheli' (etiket eksik)."""
    seq, hf = sequences()[seq_no], hand_folders(seq_no)
    pred, names, shape = sam.hand_pred(seq_no)
    rows = []
    for side, lab in SIDES:
        for i, fn in enumerate(names):
            raw, cln = np.zeros(shape, np.uint8), np.zeros(shape, bool)
            for f in hf[side]:
                r, c = read_gt_pair(seq, f, fn, shape)
                if r is not None:
                    raw = np.maximum(raw, r)
                    cln |= c
            p = pred[i][side]
            p = np.zeros(shape, bool) if p is None else p.astype(bool)
            n = p.sum()
            row = {"el": lab, "i": i, "kare": fn,
                   "GT ham %": 100 * (raw > 0).mean(), "GT temiz %": 100 * cln.mean(), "SAM %": 100 * p.mean(),
                   "kendi elinde % (temiz)": 100 * np.logical_and(p, cln).sum() / n if n else np.nan,
                   "kendi elinde % (ham)": 100 * np.logical_and(p, raw > 0).sum() / n if n else np.nan}
            for v in np.unique(raw):
                if v:
                    row[f"değer {int(v)} %"] = 100 * (raw == v).mean()
            rows.append(row)
    df = pd.DataFrame(rows)
    parts = sorted(c for c in df if c.startswith("değer"))
    df[parts] = df[parts].fillna(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        for lab in df["el"].unique():
            k = df["el"] == lab
            df.loc[k, "GT/komşu"] = df.loc[k, "GT ham %"].values / neighbor_median(df.loc[k, "GT ham %"], win)
            df.loc[k, "SAM/komşu"] = df.loc[k, "SAM %"].values / neighbor_median(df.loc[k, "SAM %"], win)
    df["şüpheli"] = (df["GT/komşu"] < 0.5) & (df["SAM/komşu"] > 0.7) & (df["SAM %"] > 0)
    df["karar"] = df.apply(_verdict, axis=1)
    return df, parts


def copy_scan(seq_no):
    """Ardışık karelerde birebir aynı ham GT el maskeleri (kopya aralıkları) ve bu aralıklarda alet gerçekten
    duruyor mu: kare farkı, maske içi fark, SAM'in gördüğü yol. Merkezler tam çöz. px.
    Dönüş: (sekans × el özet satırları, aralık satırları)."""
    seq, hf = sequences()[seq_no], hand_folders(seq_no)
    pred, names, shape = sam.hand_pred(seq_no)
    gt_c = {s: [None] * len(names) for s, _ in SIDES}
    sam_c = {s: [None] * len(names) for s, _ in SIDES}
    prev = {s: None for s, _ in SIDES}
    prev_img, pair_rows = None, []
    for i, fn in enumerate(names):
        img = imread_u(seq / "left_frames" / fn, cv2.IMREAD_GRAYSCALE)
        sx, sy = (img.shape[1] / shape[1], img.shape[0] / shape[0]) if img is not None else (1, 1)
        for side, lab in SIDES:
            gt = read_gt_raw(seq, hf[side], fn)
            if gt is not None and not gt.any():
                gt = None
            gt_c[side][i] = centroid(gt > 0) if gt is not None else None
            p = pred[i][side]
            c = centroid(p) if p is not None else None
            sam_c[side][i] = (c[0] * sx, c[1] * sy) if c is not None else None
            pg = prev[side]
            if gt is not None and pg is not None and img is not None and prev_img is not None:
                mk = (gt > 0) | (pg > 0)
                d = np.abs(img.astype(np.int16) - prev_img.astype(np.int16))
                pair_rows.append({"el": lab, "i": i, "aynı": bool(np.array_equal(gt, pg)),
                                  "maske içi fark": float(d[mk].mean()), "kare farkı": float(d.mean())})
            prev[side] = gt
        prev_img = img
    pairs = pd.DataFrame(pair_rows, columns=["el", "i", "aynı", "maske içi fark", "kare farkı"])

    runs, summ = [], []
    for side, lab in SIDES:
        ps = pairs[pairs["el"] == lab]
        groups = []
        for k in sorted(ps.loc[ps["aynı"], "i"]):
            if groups and k == groups[-1][-1] + 1:
                groups[-1].append(k)
            else:
                groups.append([k])
        tot = path_len(sam_c[side], list(range(len(names))))
        in_run = 0.0
        for g in groups:
            a, b = g[0] - 1, g[-1]
            sp = path_len(sam_c[side], list(range(a, b + 1)))
            in_run += sp
            jump = np.nan
            if b + 1 < len(names) and gt_c[side][b] is not None and gt_c[side][b + 1] is not None:
                jump = dist(gt_c[side][b + 1], gt_c[side][b])
            fr = ps[ps["i"].isin(g)]
            runs.append({"sekans": seq_no, "el": lab, "başlangıç": names[a], "bitiş": names[b],
                         "a": a, "b": b, "uzunluk (kare)": b - a + 1,
                         "kare farkı": fr["kare farkı"].mean(), "maske içi fark": fr["maske içi fark"].mean(),
                         "SAM yolu (px)": sp, "GT çıkış sıçraması (px)": jump})
        same, diff = ps[ps["aynı"]], ps[~ps["aynı"]]
        summ.append({"sekans": seq_no, "el": lab, "el-karesi": sum(c is not None for c in gt_c[side]),
                     "aynı çift": len(same), "kopya aralığı": len(groups),
                     "en uzun (kare)": max((len(g) + 1 for g in groups), default=0),
                     "aralıktaki kare": sum(len(g) + 1 for g in groups),
                     "SAM yolu aralıkta %": 100 * in_run / tot if tot else np.nan,
                     "kare farkı: aynı": same["kare farkı"].mean(), "kare farkı: diğer": diff["kare farkı"].mean(),
                     "maske içi fark: aynı": same["maske içi fark"].mean(),
                     "maske içi fark: diğer": diff["maske içi fark"].mean()})
    return summ, runs


COPY_RUN_COLS = ["sekans", "el", "başlangıç", "bitiş", "a", "b", "uzunluk (kare)", "kare farkı", "maske içi fark",
                 "SAM yolu (px)", "GT çıkış sıçraması (px)"]


def copy_scan_all(seqs=C.SEQS):
    summ, runs = [], []
    for n in seqs:
        s, r = copy_scan(n)
        summ += s
        runs += r
        gc.collect()
    return pd.DataFrame(summ), pd.DataFrame(runs, columns=COPY_RUN_COLS)


# ───────────────────────────── 2. Uçtan yol uzunluğu ─────────────────────────────

def tip_tracks(seq_no, bad):
    """Kare ve el başına altı ölçünün noktası (tam çöz. px): GT bütün/uç (bilek+çene)/çene/geo-uç, SAM bütün/geo-uç;
    parça sırası kontrolü ve uç konum hataları."""
    seq, hf = sequences()[seq_no], hand_folders(seq_no)
    pred, names, _ = sam.hand_pred(seq_no)
    rdist = valid_region_dist(seq_no, names)
    H, W = rdist.shape
    rows = []
    for i, fn in enumerate(names):
        for side, lab in SIDES:
            raw = read_gt_raw(seq, hf[side], fn)
            if raw is not None and raw.shape != (H, W):
                raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_NEAREST)
            p = pred[i][side]
            pf = (cv2.resize(p.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                  if p is not None and p.any() else None)
            has = raw is not None and raw.any()
            c10 = centroid_or_none(raw == 10) if has else None
            c20 = centroid_or_none(raw == 20) if has else None
            c30 = centroid_or_none(raw == 30) if has else None
            r = {"sekans": seq_no, "el": lab, "i": i, "kare": fn,
                 "güvenilmez": fn in bad.get((seq_no, lab), ()),
                 "GT bütün": centroid_or_none(raw > 0) if has else None,
                 "GT uç": centroid_or_none((raw == 20) | (raw == 30)) if has else None,
                 "GT çene": c30,
                 "GT geo-uç": tip_point(raw > 0, rdist) if has else None,
                 "SAM bütün": centroid_or_none(pf),
                 "SAM geo-uç": tip_point(pf, rdist) if pf is not None else None,
                 "sıra doğru": (dist(c10, c30) > dist(c10, c20)) if None not in (c10, c20, c30) else None}
            r["uç hatası GT-geo (px)"] = dist(r["GT geo-uç"], r["GT uç"])
            r["uç hatası SAM-geo (px)"] = dist(r["SAM geo-uç"], r["GT uç"])
            r["merkez hatası SAM (px)"] = dist(r["SAM bütün"], r["GT bütün"])
            rows.append(r)
    return pd.DataFrame(rows)


def _track(d, col):
    """Bir ölçünün nokta listesi; güvenilmez karelerde None (o karelere değen adımlar yola katılmaz)."""
    return [None if g else c for g, c in zip(d["güvenilmez"], d[col])]


def tip_path_lengths(tr):
    """Sekans × el yol uzunluğu (ham ve 3 karelik medyanla yumuşatılmış) ve ölçüler arası farklar (%)."""
    rows = []
    for (n, lab), d in tr.groupby(["sekans", "el"]):
        d = d.sort_values("i")
        idx = list(range(len(d)))
        row = {"sekans": n, "el": lab}
        for col in C.TRACK_MEASURES:
            cs = _track(d, col)
            row[col] = path_len(cs, idx)
            row[col + " (düz.)"] = path_len(smooth_track(cs), idx)
        row["uç hatası GT-geo (px, medyan)"] = d["uç hatası GT-geo (px)"].median()
        row["uç hatası SAM-geo (px, medyan)"] = d["uç hatası SAM-geo (px)"].median()
        row["merkez hatası SAM (px, medyan)"] = d["merkez hatası SAM (px)"].median()
        rows.append(row)
    p = pd.DataFrame(rows)
    pct = lambda a, b: 100 * (p[a] - p[b]) / p[b]
    for suf in ("", " (düz.)"):
        p["PL fark % GT-geo↔GT uç" + suf] = pct("GT geo-uç" + suf, "GT uç" + suf)
        p["PL fark % SAM-geo↔GT uç" + suf] = pct("SAM geo-uç" + suf, "GT uç" + suf)
        p["PL fark % SAM bütün↔GT bütün" + suf] = pct("SAM bütün" + suf, "GT bütün" + suf)
    for suf in ("", " (düz.)"):
        p["PL fark % SAM-geo↔GT-geo" + suf] = pct("SAM geo-uç" + suf, "GT geo-uç" + suf)
    p["GT uç / GT bütün %"] = pct("GT uç", "GT bütün")
    return p


def noise_floor(tr, copy_runs, min_len=4):
    """Gürültü tabanı: GT'nin birebir aynı kaldığı (alet duruyor) kopya aralıklarında SAM'in kare başına yolu."""
    rows = []
    for _, r in copy_runs[copy_runs["uzunluk (kare)"] >= min_len].iterrows():
        d = tr[(tr["sekans"] == r["sekans"]) & (tr["el"] == r["el"])].sort_values("i")
        a, b = int(r["a"]), int(r["b"])
        if not len(d) or d["güvenilmez"].iloc[a:b + 2].any():
            continue
        row = {"sekans": r["sekans"], "el": r["el"], "aralık": f"{a}–{b}", "kare": b - a + 1}
        for col in ("SAM bütün", "SAM geo-uç"):
            cs = _track(d, col)
            for suf, ts in (("", cs), (" (düz.)", smooth_track(cs))):
                row[f"{col}{suf} px/kare"] = path_len(ts, list(range(a, b + 1))) / (b - a)
        rows.append(row)
    return pd.DataFrame(rows)


# ───────────────────────────── 3. Temas eşiği ─────────────────────────────

def contact_frames(seq_no, bad):
    """Kare başına GT ve SAM el maskeleri arasındaki en kısa mesafe (tam çöz. px)."""
    seq, hf = sequences()[seq_no], hand_folders(seq_no)
    pred, names, shape = sam.hand_pred(seq_no)
    scale = frame_width(seq_no, names) / shape[1]
    rows = []
    for i, fn in enumerate(names):
        gt = {}
        for side in ("left", "right"):
            m = np.zeros(shape, bool)
            for f in hf[side]:
                _, c = read_gt_pair(seq, f, fn, shape)
                if c is not None:
                    m |= c
            gt[side] = m
        pl, pr = pred[i]["left"], pred[i]["right"]
        rows.append({"sekans": seq_no, "i": i, "kare": fn,
                     "güvenilmez": fn in bad.get((seq_no, "sol"), ()) or fn in bad.get((seq_no, "sağ"), ()),
                     "d GT": mask_gap(gt["left"], gt["right"], scale),
                     "d SAM": mask_gap(None if pl is None else pl.astype(bool),
                                       None if pr is None else pr.astype(bool), scale)})
    return pd.DataFrame(rows)


def add_tip_distances(df, tr):
    """İki elin geometrik uçları arasındaki mesafe (GT ve SAM), tip_tracks tablosundan."""
    pt = lambda v: v if isinstance(v, tuple) else None
    key = list(zip(df["sekans"], df["i"]))
    for col, out in (("GT geo-uç", "d uç GT"), ("SAM geo-uç", "d uç SAM")):
        L = {(s, i): v for s, i, v in tr.loc[tr["el"] == "sol", ["sekans", "i", col]].itertuples(index=False)}
        R = {(s, i): v for s, i, v in tr.loc[tr["el"] == "sağ", ["sekans", "i", col]].itertuples(index=False)}
        df[out] = [dist(pt(L.get(k)), pt(R.get(k))) for k in key]
    return df


def contact_scan(df):
    """Her GT temas tanımı (τ ref) için SAM eşiği (τ SAM) taraması: kesinlik, duyarlılık, F1."""
    v = df[~df["güvenilmez"]]
    rows = []
    for tr_ in C.TAU_REF:
        ref = (v["d GT"] <= tr_).values
        for tp_ in C.TAU_PRED:
            _, _, _, p, r, f = prf(ref, (v["d SAM"] <= tp_).values)
            rows.append({"τ ref": tr_, "τ SAM": tp_, "kesinlik": p, "duyarlılık": r, "F1": f})
    return pd.DataFrame(rows)


def contact_loso(df, tau_ref):
    """τ SAM'i 7 sekansta seç, dışarıdaki sekansta test et. Dönüş: tablo ve birleşik F1."""
    v = df[~df["güvenilmez"]]
    out = []
    for n in sorted(v["sekans"].unique()):
        tr_, te = v[v["sekans"] != n], v[v["sekans"] == n]
        ref_tr = (tr_["d GT"] <= tau_ref).values
        best = max(C.TAU_PRED, key=lambda t: np.nan_to_num(prf(ref_tr, (tr_["d SAM"] <= t).values)[5], nan=-1))
        ref_te = (te["d GT"] <= tau_ref).values
        tp, fp, fn, p, r, f = prf(ref_te, (te["d SAM"] <= best).values)
        out.append({"test sekansı": n, "seçilen τ SAM": best, "GT temas kare": int(ref_te.sum()),
                    "TP": tp, "FP": fp, "FN": fn, "F1": f})
    o = pd.DataFrame(out)
    den = 2 * o["TP"].sum() + o["FP"].sum() + o["FN"].sum()
    return o, (2 * o["TP"].sum() / den if den else np.nan)


def contact_calibration(df, scan):
    """Her τ ref için saf eşik (τ SAM = τ ref), en iyi τ SAM ve sekans dışarıda bırakmalı (LOSO) F1."""
    v = df[~df["güvenilmez"]]
    rows = []
    for tr_ in C.TAU_REF:
        sc = scan[scan["τ ref"] == tr_]
        naive = sc[sc["τ SAM"] == tr_].iloc[0]
        best = sc.loc[sc["F1"].fillna(-1).idxmax()]
        lo, pooled = contact_loso(df, tr_)
        rows.append({"τ ref": tr_, "GT temas kare": int((v["d GT"] <= tr_).sum()),
                     "saf F1 (τ SAM=τ ref)": naive["F1"], "saf kesinlik": naive["kesinlik"],
                     "saf duyarlılık": naive["duyarlılık"],
                     "en iyi τ SAM": int(best["τ SAM"]), "en iyi F1": best["F1"],
                     "kesinlik": best["kesinlik"], "duyarlılık": best["duyarlılık"],
                     "LOSO F1": pooled,
                     "LOSO τ SAM aralığı": f"{lo['seçilen τ SAM'].min()}–{lo['seçilen τ SAM'].max()}"})
    return pd.DataFrame(rows)


def contact_events(df, tau_ref, tau_sam, gap):
    rows = []
    for n, d in df.groupby("sekans"):
        d = d.sort_values("i")
        ok = ~d["güvenilmez"].values
        g = (d["d GT"].values <= tau_ref) & ok
        s = (d["d SAM"].values <= tau_sam) & ok
        eg, es = events(g, gap), events(s, gap)
        hit = sum(any(a <= sb and sa <= b for sa, sb in es) for a, b in eg)
        rows.append({"sekans": n, "GT temas kare": int(g.sum()), "SAM temas kare": int(s.sum()),
                     "GT olay": len(eg), "SAM olay": len(es), "yakalanan GT olay": hit})
    return pd.DataFrame(rows)


def contact_events_table(df, summary):
    """Ana temas tanımında olaylar: saf eşik ve kalibre eşik yan yana."""
    gap = int(round(C.CONTACT_GAP_S * C.FPS))
    best = int(summary.loc[summary["τ ref"] == C.TAU_MAIN, "en iyi τ SAM"].iloc[0])
    naive = contact_events(df, C.TAU_MAIN, C.TAU_MAIN, gap)
    cal = contact_events(df, C.TAU_MAIN, best, gap)
    ev = naive.merge(cal[["sekans", "SAM temas kare", "SAM olay", "yakalanan GT olay"]], on="sekans",
                     suffixes=(" (saf)", f" (τ SAM={best})")).set_index("sekans")
    ev.loc["toplam"] = ev.sum()
    return ev


def tau_sam(summary=None):
    """Ana temas tanımı için kalibre SAM eşiği; tablo yoksa varsayılan."""
    if summary is not None and (summary["τ ref"] == C.TAU_MAIN).any():
        return int(summary.loc[summary["τ ref"] == C.TAU_MAIN, "en iyi τ SAM"].iloc[0])
    return C.TAU_SAM_DEFAULT


# ───────────────────────────── 4. Müdahale protokolleri ─────────────────────────────

def intervention_cost(seqs=C.SEQS, Ks=C.K_SCAN):
    """Yalnız GT'den: K kare toleransla kaç prompt ve çıkış işareti gerekir."""
    rows = []
    for n in seqs:
        _, _, gt_raw, names, n_cached = sam.run(n)
        folders = sorted({f for r in gt_raw for f in r})
        for K in Ks:
            p = sum(len(sam.prompt_frames([f in r for r in gt_raw], K)) for f in folders)
            e = sum(sam.exit_count([f in r for r in gt_raw], K) for f in folders)
            rows.append({"sekans": n, "K": K, "prompt": p, "çıkış": e, "müdahale": p + e,
                         "süre (dk)": len(names) / C.FPS / 60, "önbellekteki prompt": n_cached})
    return pd.DataFrame(rows)


def evaluate(seq_no, pred, gt_hands, names, label, n_prompt, n_exit, bad, tau):
    """Bir protokolün bütün ölçütleri. pred ve gt_hands: kare başına {'left','right'} ölçekli maske.
    takas: maskenin yarısından fazlası diğer elde; yabancı: kendi eli kadrajda ama maske başka yerde;
    yanlış alarm: kendi eli kadrajda değil; kaçırma: el var, maske yok."""
    shape = next(m.shape for r in gt_hands for m in r.values() if m is not None)
    scale = frame_width(seq_no, names) / shape[1]
    rdist = cv2.resize(valid_region_dist(seq_no, names), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) / scale
    c = {"takas": 0, "yabancı": 0, "yanlış alarm": 0, "kaçırma": 0}
    ious = []
    tr = {(k, s): [] for k in ("gc", "pc", "gu", "pu") for s in ("left", "right")}
    tp = fp = fn = 0
    for i, fname in enumerate(names):
        g, p = gt_hands[i], pred[i]
        bad_side = {"left": fname in bad.get((seq_no, "sol"), ()), "right": fname in bad.get((seq_no, "sağ"), ())}
        for side, other in (("left", "right"), ("right", "left")):
            ps, gs, go = nz(p.get(side)), nz(g.get(side)), nz(g.get(other))
            if ps is not None:
                own = np.logical_and(ps, gs).sum() / ps.sum() if gs is not None else 0.0
                oth = np.logical_and(ps, go).sum() / ps.sum() if go is not None else 0.0
                if oth >= 0.5:
                    c["takas"] += 1
                elif own < 0.5:
                    c["yanlış alarm" if gs is None else "yabancı"] += 1
            elif gs is not None:
                c["kaçırma"] += 1
            if ps is not None or gs is not None:
                a = ps if ps is not None else np.zeros(shape, bool)
                b = gs if gs is not None else np.zeros(shape, bool)
                ious.append(np.logical_and(a, b).sum() / np.logical_or(a, b).sum())
            ok = not bad_side[side]
            tr[("gc", side)].append(centroid(gs) if ok and gs is not None else None)
            tr[("pc", side)].append(centroid(ps) if ok and ps is not None else None)
            tr[("gu", side)].append(tip_point(gs, rdist) if ok and gs is not None else None)
            tr[("pu", side)].append(tip_point(ps, rdist) if ok and ps is not None else None)
        if not (bad_side["left"] or bad_side["right"]):
            r_ = mask_gap(nz(g.get("left")), nz(g.get("right")), scale) <= C.TAU_MAIN
            q_ = mask_gap(nz(p.get("left")), nz(p.get("right")), scale) <= tau
            tp += int(r_ and q_); fp += int(q_ and not r_); fn += int(r_ and not q_)
    idx = list(range(len(names)))

    def pct(a, b):
        ref = path_len(b, idx)
        return 100 * (path_len(a, idx) - ref) / ref if ref else np.nan

    return {"sekans": seq_no, "protokol": label, "prompt": n_prompt, "çıkış": n_exit,
            "müdahale": n_prompt + n_exit, "süre (dk)": len(names) / C.FPS / 60, **c,
            "el IoU ort.": float(np.mean(ious)) if ious else np.nan,
            "sol PL %": pct(tr[("pc", "left")], tr[("gc", "left")]),
            "sağ PL %": pct(tr[("pc", "right")], tr[("gc", "right")]),
            "sol uç PL %": pct(tr[("pu", "left")], tr[("gu", "left")]),
            "sağ uç PL %": pct(tr[("pu", "right")], tr[("gu", "right")]),
            "temas F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
            "temas TP": tp, "temas FP": fp, "temas FN": fn}


def protocol_baseline(n, bad, tau, label="K=0"):
    sam_raw, gt_hands, gt_raw, names, n_prompt = sam.run(n)
    gated, n_exit = sam.gate(sam_raw, gt_raw, 0)
    return evaluate(n, sam.hand_masks(gated, arm_map(n)), gt_hands, names, label, n_prompt, n_exit, bad, tau)


def protocol_other_sub(n, bad, tau, label="K=0 + Other çıkarma", extra="Other_labels"):
    """Robot dışı alete de prompt; GT'de o alet varken onun SAM maskesi el maskelerinden çıkarılır."""
    sam_raw, gt_hands, gt_raw, ex_raw, names, n_el, n_ex = sam.run_with_extras(n, (extra,))
    other = [sam_raw[i].get(extra) if extra in ex_raw[i] else None for i in range(len(names))]
    gated, n_exit = sam.gate(sam_raw, gt_raw, 0)
    pred = sam.hand_masks(gated, arm_map(n))
    for i, o in enumerate(other):
        if o is None:
            continue
        for side in ("left", "right"):
            if pred[i].get(side) is not None:
                pred[i][side] = np.logical_and(pred[i][side], ~o)
    n_exit += sam.exit_count([extra in r for r in ex_raw], 0)
    return evaluate(n, pred, gt_hands, names, label, n_el + n_ex, n_exit, bad, tau)


def protocol_tolerant(n, K, bad, tau):
    """Kısa kayboluş kuralı: K kareden kısa kayboluşlarda ne çıkış işareti ne yeniden giriş kutusu (SAM yeniden çalışır)."""
    sam_raw, gt_hands, gt_raw, names, n_prompt = sam.run(n, K)
    gated, n_exit = sam.gate(sam_raw, gt_raw, K)
    return evaluate(n, sam.hand_masks(gated, arm_map(n)), gt_hands, names, f"K={K}", n_prompt, n_exit, bad, tau)


def protocol_exit_tolerant(n, Ks, bad, tau):
    """Yalnız çıkışta tolerans: girişler K=0 planıyla işaretlenir, K kareden kısa kayboluşta çıkış işareti yok."""
    sam_raw, gt_hands, gt_raw, names, n_prompt = sam.run(n)
    rows = []
    for K in Ks:
        gated, n_exit = sam.gate(sam_raw, gt_raw, K)
        rows.append(evaluate(n, sam.hand_masks(gated, arm_map(n)), gt_hands, names, f"çıkış K={K}",
                             n_prompt, n_exit, bad, tau))
    return rows


def jump_filter(pred, jump_px, max_drop, ov_min=C.JUMP_MIN_OVERLAP, area_ratio=C.JUMP_AREA_RATIO):
    """GT'siz, el başına: maske bir önceki kabul edilen maskeye göre hem uzağa sıçramış hem de onunla neredeyse
    örtüşmüyor ya da alanı birden değişmişse o kare boş sayılır; arka arkaya max_drop kareden sonra yeni maske
    kabul edilir. Dönüş: (filtrelenmiş pred, atılan (kare, el) listesi)."""
    out = [dict(r) for r in pred]
    dropped = []
    for side in ("left", "right"):
        ref = ref_c = None
        drops = 0
        for i in range(len(out)):
            m = nz(out[i].get(side))
            if m is None:
                ref = ref_c = None
                drops = 0
                continue
            c = centroid(m)
            if ref is not None:
                jump = dist(c, ref_c) / C.MASK_SCALE
                ov = np.logical_and(m, ref).sum() / min(m.sum(), ref.sum())
                ar = m.sum() / ref.sum()
                broken = ov < ov_min or not (1 / area_ratio <= ar <= area_ratio)
                if jump > jump_px and broken and drops < max_drop:
                    out[i][side] = None
                    dropped.append((i, side))
                    drops += 1
                    continue
            ref, ref_c, drops = m, c, 0
    return out, dropped


def protocol_jump_filter(n, bad, tau):
    """Çıkış K=JUMP_BASE_K protokolünün üstüne sıçrama filtresi; atılan karelerin atılmadan önceki durumu."""
    sam_raw, gt_hands, gt_raw, names, n_prompt = sam.run(n)
    gated, n_exit = sam.gate(sam_raw, gt_raw, C.JUMP_BASE_K)
    base = sam.hand_masks(gated, arm_map(n))
    rows, drops = [], []
    for J in C.JUMP_PX:
        for M in C.JUMP_MAXDROP:
            lab = f"çıkış K={C.JUMP_BASE_K} + sıçrama J{J} M{M}"
            filt, dropped = jump_filter(base, J, M)
            rows.append(evaluate(n, filt, gt_hands, names, lab, n_prompt, n_exit, bad, tau))
            cnt = {"doğru": 0, "takas": 0, "yabancı": 0, "yanlış alarm": 0}
            for i, side in dropped:
                other = "right" if side == "left" else "left"
                cnt[identity_class(base[i][side], nz(gt_hands[i].get(side)), nz(gt_hands[i].get(other)))] += 1
            drops.append({"sekans": n, "protokol": lab, "atılan": len(dropped), **cnt})
    return rows, drops


def protocol_summary(df):
    out = []
    for lab, d in df.groupby("protokol", sort=False):
        tp, fp, fn = d["temas TP"].sum(), d["temas FP"].sum(), d["temas FN"].sum()
        out.append({"protokol": lab, "sekans": len(d), "müdahale": int(d["müdahale"].sum()),
                    "müdahale/dk": d["müdahale"].sum() / d["süre (dk)"].sum(),
                    "takas": int(d["takas"].sum()), "yabancı": int(d["yabancı"].sum()),
                    "yanlış alarm": int(d["yanlış alarm"].sum()), "kaçırma": int(d["kaçırma"].sum()),
                    "el IoU ort.": d["el IoU ort."].mean(),
                    "ort |PL| %": d[["sol PL %", "sağ PL %"]].abs().stack().mean(),
                    "ort |uç PL| %": d[["sol uç PL %", "sağ uç PL %"]].abs().stack().mean(),
                    "temas F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan})
    return pd.DataFrame(out)


PROTOCOL_COLS = ["sekans", "protokol", "müdahale", "takas", "yabancı", "yanlış alarm", "kaçırma", "el IoU ort.",
                 "sol PL %", "sağ PL %", "sol uç PL %", "sağ uç PL %", "temas F1", "temas FP"]


def gt_raw_vs_clean(seq_no, bad):
    """El başına GT yol uzunluğu ham ve clean_mask'li maskeyle (tam çöz.), temizliğin sildiği alan ve parça sayısı."""
    seq, hf = sequences()[seq_no], hand_folders(seq_no)
    names = sorted(p.name for p in (seq / "left_frames").glob("*.png") if " (" not in p.name)
    shape = imread_u(seq / "left_frames" / names[0], cv2.IMREAD_GRAYSCALE).shape
    idx = list(range(len(names)))
    rows = []
    for side, lab in SIDES:
        cr, cc, cut, parts = [], [], 0, []
        for fn in names:
            raw, cln = np.zeros(shape, np.uint8), np.zeros(shape, bool)
            for f in hf[side]:
                r, c = read_gt_pair(seq, f, fn, shape)
                if r is not None:
                    raw = np.maximum(raw, r)
                    cln |= c
            rb = raw > 0
            ok = fn not in bad.get((seq_no, lab), ())
            cr.append(centroid(rb) if ok and rb.any() else None)
            cc.append(centroid(cln) if ok and cln.any() else None)
            if rb.any():
                parts.append(cv2.connectedComponents(rb.astype(np.uint8))[0] - 1)
                cut += int(cln.sum() < 0.9 * rb.sum())
        pr, pc = path_len(cr, idx), path_len(cc, idx)
        parts = np.array(parts)
        rows.append({"sekans": seq_no, "el": lab, "GT PL ham": pr, "GT PL temiz": pc,
                     "temiz/ham fark %": 100 * (pc - pr) / pr if pr else np.nan,
                     "temizliğin >%10 sildiği kare": cut,
                     "çok parçalı kare": int((parts > 1).sum()),
                     "parça sayısı (medyan)": float(np.median(parts)) if len(parts) else np.nan})
    return rows


# ───────────────────────────── 5. SAM 2 model karşılaştırması ─────────────────────────────

def model_comparison(models, seqs, bad, tau, other_seqs=C.OTHER_SEQS):
    """Her model ve sekans için K=0 ve çıkış K=2 protokolleri, alet başına segmentasyon kalitesi ve (Other olan
    sekanslarda) çakışma çıkarma. Dönüş: (protokol tablosu, segmentasyon tablosu)."""
    rows, segs = [], []
    for model in models:
        label = model.split("hiera-")[-1]
        with sam.use_model(model):
            for n in seqs:
                sam_raw, gt_hands, gt_raw, names, n_prompt = sam.run(n)
                arm = arm_map(n)
                for K, prot in ((0, "K=0"), (2, "çıkış K=2")):
                    gated, n_exit = sam.gate(sam_raw, gt_raw, K)
                    rows.append(evaluate(n, sam.hand_masks(gated, arm), gt_hands, names, f"{label} {prot}",
                                         n_prompt, n_exit, bad, tau))
                    if K == 0:
                        segs += [{"sekans": n, "model": label, **r} for r in seg_quality(gated, gt_raw).to_dict("records")]
                if n in other_seqs:
                    rows.append(protocol_other_sub(n, bad, tau, label=f"{label} K=0 + Other çıkarma"))
                del sam_raw
                gc.collect()
    return pd.DataFrame(rows), pd.DataFrame(segs)


# ───────────────────────────── 6. Maskesiz tutarlılık ↔ Dice ─────────────────────────────

def _gray(seq, fn, shape):
    g = imread_u(seq / "left_frames" / fn, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(g, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def _iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else np.nan


def temporal_consistency(seq_no, bad):
    """Kare ve el başına: TC = önceki karenin SAM maskesi optik akışla bu kareye taşınıp bu karenin SAM maskesiyle
    IoU'su (GT gerektirmez); IoU_T = aynısı akışsız; Dice = bu karenin SAM maskesi ile GT arasında.
    Yalnız iki ardışık karede de SAM maskesi olan el-kareleri."""
    seq = sequences()[seq_no]
    sam_raw, gt_hands, gt_raw, names, _ = sam.run(seq_no)
    pred = sam.hand_masks(sam.gate(sam_raw, gt_raw, 0)[0], arm_map(seq_no))
    shape = next(m.shape for r in gt_raw for m in r.values())
    H, W = shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    rows, prev_g = [], _gray(seq, names[0], shape)
    for i in range(1, len(names)):
        g = _gray(seq, names[i], shape)
        if any(nz(pred[i - 1][s]) is not None and nz(pred[i][s]) is not None for s, _ in SIDES):
            flow = cv2.calcOpticalFlowFarneback(g, prev_g, None, **C.FLOW_PARAMS)    # bu kare → önceki kare
            mx, my = gx + flow[..., 0], gy + flow[..., 1]
            for side, lab in SIDES:
                p0, p1 = nz(pred[i - 1][side]), nz(pred[i][side])
                if p0 is None or p1 is None:
                    continue
                warped = cv2.remap(p0.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
                gt = gt_hands[i][side]
                inter = np.logical_and(p1, gt).sum() if gt is not None else 0
                rows.append({"sekans": seq_no, "el": lab, "i": i, "kare": names[i],
                             "güvenilmez": names[i] in bad.get((seq_no, lab), ()),
                             "TC": _iou(warped, p1), "IoU_T": _iou(p0, p1),
                             "Dice": 2 * inter / (p1.sum() + (gt.sum() if gt is not None else 0))})
        prev_g = g
    return pd.DataFrame(rows)


def consistency_summary(tc):
    """TC ve IoU_T'nin Dice ile ilişkisi: sekans başına ve hepsi birlikte (Pearson ve Spearman)."""
    v = tc[~tc["güvenilmez"]]
    rows = []
    for key, d in [(n, g) for n, g in v.groupby("sekans")] + [("hepsi", v)]:
        row = {"sekans": key, "el-kare": len(d), "Dice ort.": d["Dice"].mean()}
        for m in ("TC", "IoU_T"):
            row[f"{m} ort."] = d[m].mean()
            row[f"r({m}, Dice)"] = d[m].corr(d["Dice"]) if len(d) > 2 else np.nan
            row[f"ρ({m}, Dice)"] = d[m].corr(d["Dice"], method="spearman") if len(d) > 2 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
