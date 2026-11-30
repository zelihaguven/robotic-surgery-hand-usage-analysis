"""raporlar.csv + simnow-skorlari.xlsx -> MATLAB grafik verileri ve OCR doğrulama tablosu.

Kullanım:  python3 grafik_verileri.py <simnow_klasoru>
Çıktılar:  <simnow_klasoru>/matlab/veri/*.csv, *.txt   (grafikler.m bunları okur)
           <simnow_klasoru>/islenmis/dogrulama.csv     (OCR ile xlsx karşılaştırması)
MATLAB dosyaları yalnızca sayı içerir (csvread/dlmread ile okunur); etiketler ayrı .txt dosyalarında.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODULLER = {1: ("Kavrama", [6, 7, 8, 9]), 2: ("Kamera Kontrolü", [10, 11, 12, 13])}
METRIKLER = [  # (raporlar.csv sütunu, grafik etiketi)
    ("toplam_sure_sn", "Toplam süre (sn)"),
    ("Hand controller clutch (adet)", "El kontrolcüsü clutch (adet)"),
    ("All instruments - Angular Path (rad)", "Tüm aletler açısal yol (rad)"),
    ("Master workspace range (mm)", "Master çalışma alanı (mm)"),
    ("Left hand controller movement (%)", "Sol el hareket payı (%)"),
]
# (xlsx sütunu, raporlar.csv sütunu, raporlar değerini xlsx birimine çeviren çarpan)
DOGRULAMA = [
    ("Total Time (saniye)", "toplam_sure_sn", 1),
    ("Score (puan)", "puan", 1),
    ("Safety Score (puan)", "guvenlik_puani", 1),
    ("Master Workspace Range (mm)", "Master workspace range (mm)", 1),
    ("Hand Controller Clutch (count)", "Hand controller clutch (adet)", 1),
    ("Endoscope Clutch (count)", "Endoscope clutch (adet)", 1),
    ("Left Hand Controller Movement (%)", "Left hand controller movement (%)", 1),
    ("Right Hand Controller Movement (%)", "Right hand controller movement (%)", 1),
    ("All Instruments Angular Path (radyan)", "All instruments - Angular Path (rad)", 1),
    ("All Instruments Path Length (metre)", "All instruments - Path length (m)", 1),
    # xlsx'in "Endoscope" sütunları ekrandaki "All instruments" satırıyla eşleşiyor (süre ekranda dakika)
    ("Endoscope Angular Path (radyan)", "All instruments - Angular Path (rad)", 1),
    ("Endoscope Path Length (metre)", "All instruments - Path length (m)", 1),
    ("Endoscope Duration (saniye)", "All instruments - Duration (sn)", 1 / 60),
    ("Drops (count)", "Drops", 1),
    ("Excessive Force (count)", "Excessive force", 1),
    ("Endoscope Collisions (count)", "Endoscope collisions", 1),
    ("Incorrect Pedal Presses (count)", "Incorrect pedal presses", 1),
    ("Out of View Tool Motion (count)", "Out of view tool motion", 1),
]


def yaz_etiket(yol, etiketler):
    yol.write_text("\n".join(etiketler) + "\n", encoding="utf-8")


def main(klasor):
    klasor = Path(klasor)
    r = pd.read_csv(klasor / "islenmis" / "raporlar.csv", dtype={"katilimci": str})
    assert not r.duplicated(["katilimci", "egzersiz_id"]).any(), "aynı katılımcı-egzersiz iki kez"
    cikti = klasor / "matlab" / "veri"
    cikti.mkdir(parents=True, exist_ok=True)

    # G1 kapsam: katılımcı x egzersiz; 0 rapor yok, 1 geçti/tamamlandı, 2 geçemedi
    egz = r.drop_duplicates("egzersiz_id").sort_values("egzersiz_id")
    kat = sorted(r["katilimci"].unique())
    durum = r["sonuc"].map({"Passed": 1, "Completed": 1, "Not Passed": 2})
    assert durum.notna().all(), set(r.loc[durum.isna(), "sonuc"])
    kapsam = (r.assign(d=durum).pivot(index="katilimci", columns="egzersiz_id", values="d")
              .reindex(index=kat, columns=egz["egzersiz_id"]).fillna(0).astype(int))
    np.savetxt(cikti / "g1_kapsam.csv", kapsam.values, fmt="%d", delimiter=",")
    yaz_etiket(cikti / "g1_satir.txt", [f"p{k}" for k in kat])
    yaz_etiket(cikti / "g1_sutun.txt", [f"{i} {b}: {e}" for i, b, e in zip(egz["egzersiz_id"], egz["bolum"], egz["egzersiz"])])

    # G2/G3 modül paneli: modul, egzersiz sırası (1-4), katılımcı no, metrikler (NaN = okunamadı)
    satirlar = []
    for mno, (_, ids) in MODULLER.items():
        m = r[r["egzersiz_id"].isin(ids)]
        for _, s in m.iterrows():
            satirlar.append([mno, ids.index(s["egzersiz_id"]) + 1, kat.index(s["katilimci"]) + 1]
                            + [s[c] for c, _ in METRIKLER])
    np.savetxt(cikti / "g23_modul.csv", np.array(satirlar, dtype=float), fmt="%.4g", delimiter=",")
    (cikti / "g23_modul.csv").write_text((cikti / "g23_modul.csv").read_text().replace("nan", "NaN"))
    yaz_etiket(cikti / "g23_metrik.txt", [e for _, e in METRIKLER])
    yaz_etiket(cikti / "g23_egzersiz.txt",
               [";".join(egz.set_index("egzersiz_id").loc[ids, "egzersiz"]) for _, ids in MODULLER.values()])
    yaz_etiket(cikti / "g23_modul.txt", [ad for ad, _ in MODULLER.values()])

    # G4 puan dağılımı: rapor tipi (1 Safety, 2 Efficiency), puan
    p = r.dropna(subset=["puan"])
    tip = p["rapor_tipi"].map({"Safety": 1, "Efficiency": 2})
    assert tip.notna().all()
    np.savetxt(cikti / "g4_puan.csv", np.column_stack([tip, p["puan"]]), fmt="%g", delimiter=",")

    # G5 korelasyon: Kavrama + Kamera raporları, metrikler egzersiz içinde z-puanlanır (egzersiz
    # zorluğunun etkisi silinir), sonra çiftler için Spearman (eksikler çift bazında atılır)
    m = r[r["egzersiz_id"].isin(sum((ids for _, ids in MODULLER.values()), []))]
    kol = [c for c, _ in METRIKLER]
    z = m.groupby("egzersiz_id")[kol].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
    rho = z.corr(method="spearman")
    n = z.notna().astype(int).T @ z.notna().astype(int)
    np.savetxt(cikti / "g5_rho.csv", rho.values, fmt="%.4f", delimiter=",")
    np.savetxt(cikti / "g5_n.csv", n.values, fmt="%d", delimiter=",")

    # OCR doğrulama tablosu (raporu xlsx'te olan videolar)
    x = pd.read_excel(klasor / "simnow-skorlari.xlsx", dtype=str)
    x["Egzersiz ID"] = x["Egzersiz ID"].astype(int)
    ortak = r.merge(x, left_on=["katilimci", "egzersiz_id"], right_on=["Kod", "Egzersiz ID"])
    dog = []
    for _, s in ortak.iterrows():
        for xs, rs, carpan in DOGRULAMA:
            xv = pd.to_numeric(s[xs], errors="coerce")
            ov = s.get(rs, np.nan) * carpan if rs in s else np.nan
            if pd.notna(xv) and pd.notna(ov):
                dog.append({"dosya": s["dosya"], "egzersiz": s["egzersiz"], "xlsx_sutunu": xs,
                            "ekran_metrigi": rs, "xlsx": xv, "ocr": round(ov, 4),
                            "esit": bool(np.isclose(xv, ov))})
    dog = pd.DataFrame(dog)
    dog.to_csv(klasor / "islenmis" / "dogrulama.csv", index=False, encoding="utf-8-sig")

    print(f"G1 {kapsam.shape}, G2/3 {len(satirlar)} satır, G4 {len(p)} puan, G5 n aralığı {n.values.min()}-{n.values.max()}")
    print(f"Doğrulama: {dog['esit'].sum()}/{len(dog)} eşit")
    print(dog.loc[~dog["esit"], ["dosya", "xlsx_sutunu", "xlsx", "ocr"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
