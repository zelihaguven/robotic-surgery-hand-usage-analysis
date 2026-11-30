"""skor_ocr.csv (uzun format) -> raporlar.csv (her Score Report bir satır, sayısal sütunlar).

Kullanım:  python3 rapor_tablosu.py <islenmis_klasoru>
Çıktı:     <islenmis_klasoru>/raporlar.csv
"""
import sys
from pathlib import Path

import pandas as pd

# Ekranda okunan egzersiz adı -> (SimNow Egzersiz ID, Bölüm, Egzersiz) ; ID'ler simnow-skorlari.xlsx'ten
EGZERSIZ = {
    "Pick and Place": (3, "Temel Sistem Kontrolu", "Pick and Place"),
    "Clutching: Introduction": (6, "Kavrama", "Introduction"),
    "Clutching: Repositioning": (7, "Kavrama", "Repositioning"),
    "Clutching: Two Arm Relocation": (8, "Kavrama", "Two Arm Relocation"),
    "Clutching": (9, "Kavrama", "Clutching"),
    "Camera: Introduction": (10, "Kamera Kontrolu", "Introduction"),
    "Camera: Repositioning": (11, "Kamera Kontrolu", "Repositioning"),
    "Three Arm Relocation": (12, "Kamera Kontrolu", "Three Arm Relocation"),
    "Camera Control": (13, "Kamera Kontrolu", "Camera Control"),
    "Energy Application": (14, "Enerji", "Energy Application"),
    "Activation Pedals": (15, "Enerji", "Activation Pedals"),
    "Energy": (16, "Enerji", "Energy"),
    "Four Arm Relocation": (19, "Dort Kol Kontrolu", "Four Arm Relocation"),
    "Surgeon's Knots": (23, "Igne ve Sutur", "Surgeon's Knots"),
}
ANAHTAR = ["dosya", "katilimci", "egzersiz_adi", "egzersiz_sirasi", "rapor_baslangic_sn"]
BIRIM_ADI = {"min": "sn", "sec": "sn", "m": "m", "rad": "rad", "%": "%", "mm": "mm", "ct": "adet"}


def dk_sn(x):
    """'3:43' -> 223.0"""
    if pd.isna(x) or ":" not in str(x):
        return float("nan")
    dk, sn = str(x).split(":")
    return int(dk) * 60 + int(sn)


def pay(x):
    """'72/100' -> 72.0"""
    return float(str(x).split("/")[0]) if pd.notna(x) and "/" in str(x) else float("nan")


def main(klasor):
    klasor = Path(klasor)
    s = pd.read_csv(klasor / "skor_ocr.csv", dtype={"katilimci": str, "deger": str})

    # Aynı raporda aynı metrik iki sekmede okunduysa değerler aynı olmalı
    tekrar = s.groupby(ANAHTAR + ["metrik"])["deger"].nunique()
    assert (tekrar <= 1).all(), tekrar[tekrar > 1]
    s = s.drop_duplicates(ANAHTAR + ["metrik"])

    genis = s.pivot(index=ANAHTAR, columns="metrik", values="deger")
    birim = s.dropna(subset=["birim"]).drop_duplicates("metrik").set_index("metrik")["birim"]

    out = pd.DataFrame(index=genis.index)
    out["rapor_tipi"] = genis["Rapor tipi"]
    out["sonuc"] = genis["Sonuç"]
    out["gecme_puani"] = pd.to_numeric(genis["Passing Score"], errors="coerce")  # '--' -> boş
    out["puan"] = pd.to_numeric(genis["Score breakdown"], errors="coerce")
    out["guvenlik_puani"] = genis["Your safety"].map(pay)
    out["sure_puani"] = genis["Your time score"].map(pay)
    out["sure_esigi_sn"] = genis["Time threshold"].map(dk_sn)
    toplam, your = genis["Total time"].map(dk_sn), genis["Your time"].map(dk_sn)
    ikisi = toplam.notna() & your.notna()
    assert (toplam[ikisi] == your[ikisi]).all(), "Total time ile Your time farklı"
    out["toplam_sure_sn"] = toplam.fillna(your)

    ozel = {"Rapor tipi", "Sonuç", "Passing Score", "Score breakdown", "Your safety",
            "Your time score", "Time threshold", "Total time", "Your time",
            "All instruments"}  # sütun adı okunamamış tek satır (10_p1030_1@401), tahmin edilmiyor
    for m in sorted(set(genis.columns) - ozel):
        b = birim.get(m)
        deger = pd.to_numeric(genis[m], errors="coerce")
        if b == "min":
            deger = deger * 60
        ad = m if not b else f"{m} ({BIRIM_ADI[b]})"
        if m.endswith(" %"):
            ad = m[:-2] + " (%)"
        out[ad] = deger

    out = out.reset_index()
    bilgi = out["egzersiz_adi"].map(EGZERSIZ)
    assert bilgi.notna().all(), set(out.loc[bilgi.isna(), "egzersiz_adi"])
    out.insert(3, "egzersiz_id", bilgi.str[0])
    out.insert(4, "bolum", bilgi.str[1])
    out.insert(5, "egzersiz", bilgi.str[2])
    out = out.rename(columns={"egzersiz_adi": "egzersiz_adi_ekran"})
    out = out.sort_values(["katilimci", "egzersiz_id", "dosya", "rapor_baslangic_sn"])
    out.to_csv(klasor / "raporlar.csv", index=False, encoding="utf-8-sig")

    # Tutarlılık kontrolleri
    el = out["Left hand controller movement (%)"] + out["Right hand controller movement (%)"]
    print(f"{len(out)} rapor, {out['katilimci'].nunique()} katılımcı, {out.shape[1]} sütun")
    print("sol+sağ el % aralığı:", el.min(), "-", el.max())
    p = out.dropna(subset=["puan", "guvenlik_puani", "sure_puani"])
    print("puan = güvenlik + süre puanı:", (p["puan"] == p["guvenlik_puani"] + p["sure_puani"]).sum(), "/", len(p))


if __name__ == "__main__":
    main(sys.argv[1])
