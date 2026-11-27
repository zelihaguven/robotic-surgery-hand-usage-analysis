"""Tabloları kaydetme/yükleme, kurulum kontrolü ve eski çıktılarla karşılaştırma."""
import pickle
import re

import numpy as np
import pandas as pd

import config as C


def _tables():
    d = C.out_dir() / "tablolar"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(name, obj):
    """Sonraki bölümlerin ve oturumların kullanacağı tablo (sonuclar/tablolar/<ad>.pkl)."""
    with open(_tables() / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f)


def csv(df, filename, index=False):
    df.to_csv(C.out_dir() / filename, index=index, encoding="utf-8")


def load(name):
    p = _tables() / f"{name}.pkl"
    if not p.exists():
        raise FileNotFoundError(f"'{name}' yok: önce onu üreten bölümü çalıştır")
    with open(p, "rb") as f:
        return pickle.load(f)


def check_setup():
    """Çalışma klasörü, sekanslar ve kol haritası. Eski çalışma klasörü yeniden adlandırılmadıysa durur:
    SAM önbelleği orada ve yeniden hesaplamak GPU ister."""
    from data import sequences
    if not C.WORK.exists() and C.OLD_WORK.exists():
        raise RuntimeError(f"Drive'da '{C.OLD_WORK.name}' klasörünün adını '{C.WORK.name}' yap "
                           "(SAM önbelleği ve eski sonuçlar onun içinde).")
    C.out_dir().mkdir(parents=True, exist_ok=True)
    old_state = C.WORK / "oturum_durumu.pkl"
    if old_state.exists():
        old = pickle.load(open(old_state, "rb")).get("ARM_OVERRIDES")
        if old is not None and old != C.ARM_OVERRIDES:
            print("UYARI: eski kayıttaki ARM_OVERRIDES config.py'dekinden farklı:\n", old)
    cache = sorted(p.name for p in C.sam_cache_dir().glob("*.npz")) if C.sam_cache_dir().exists() else []
    print("sekanslar:", sorted(sequences()), "| SAM önbelleği:", len(cache), "dosya | çıktı:", C.out_dir())


def _col_diff(x, y):
    """En büyük mutlak fark; bir tarafta NaN öbür tarafta sayı varsa sonsuz."""
    if (np.isnan(x) != np.isnan(y)).any():
        return np.inf
    with np.errstate(invalid="ignore"):
        d = np.abs(x - y)
    return float(np.nanmax(d, initial=0))


def _norm_label(s):
    return re.sub(r" \(19\.\d+\)$", "", s) if isinstance(s, str) else s


def compare_with_old(tol=1e-6):
    """sonuclar/ altındaki her CSV'yi results/ altındaki aynı adlı eski CSV ile karşılaştırır. Eski protokol
    etiketlerindeki bölüm numaraları ('K=0 (19.8)') yok sayılır. Dönüş: dosya başına en büyük sayısal fark."""
    rows = []
    for new_p in sorted(C.out_dir().glob("*.csv")):
        old_p = C.WORK / "results" / new_p.name
        if not old_p.exists():
            rows.append({"dosya": new_p.name, "durum": "eski yok"})
            continue
        a, b = pd.read_csv(old_p), pd.read_csv(new_p)
        for d in (a, b):
            if "protokol" in d:
                d["protokol"] = d["protokol"].map(_norm_label)
        keys = [k for k in ("sekans", "el", "protokol", "i", "K", "τ ref", "τ SAM", "kare", "model", "alet")
                if k in a and k in b]
        if keys:
            a, b = a.drop_duplicates(keys).set_index(keys), b.drop_duplicates(keys).set_index(keys)
            common = a.index.intersection(b.index)
            only = len(a.index.symmetric_difference(b.index))
            a, b = a.loc[common], b.loc[common]
        else:
            only = abs(len(a) - len(b))
            n = min(len(a), len(b))
            a, b = a.iloc[:n].reset_index(drop=True), b.iloc[:n].reset_index(drop=True)
        cols = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])
                and pd.api.types.is_numeric_dtype(b[c])]
        diff = max((_col_diff(a[c].to_numpy(float), b[c].to_numpy(float)) for c in cols), default=0.0)
        rows.append({"dosya": new_p.name, "durum": "aynı" if diff <= tol and not only else "FARKLI",
                     "en büyük fark": diff, "yalnız birinde olan satır": only})
    return pd.DataFrame(rows)
