"""SimNow video envanteri: dosya adını ayrıştırır, ffprobe ile video özelliklerini
okur ve simnow-skorlari.xlsx ile (Kod, Egzersiz ID, Deneme) üzerinden eşleştirir.

Kullanım:  python3 envanter.py <video_klasoru>
Çıktı:     <video_klasoru>/envanter.csv
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

AD_KALIBI = re.compile(r"^(\d+)_(.+)_p(\d+)_(\d+)\.(webm|mov|mp4)$", re.IGNORECASE)


def ffprobe(yol):
    cikti = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height,r_frame_rate",
         "-show_entries", "format=duration", "-of", "json", str(yol)],
        capture_output=True, text=True, check=True).stdout
    j = json.loads(cikti)
    s = j["streams"][0]
    pay, payda = s["r_frame_rate"].split("/")
    return {
        "codec": s["codec_name"],
        "genislik": int(s["width"]),
        "yukseklik": int(s["height"]),
        "fps_bildirilen": round(int(pay) / int(payda), 2),
        "sure_sn": round(float(j["format"]["duration"]), 1),
    }


def main(klasor):
    klasor = Path(klasor)
    satirlar = []
    for yol in sorted(klasor.iterdir()):
        m = AD_KALIBI.match(yol.name)
        if not m:
            continue
        gorev_id, gorev_adi, katilimci, deneme, uzanti = m.groups()
        satirlar.append({
            "dosya": yol.name,
            "gorev_id": gorev_id,
            "gorev_adi": gorev_adi.replace("_", " "),
            "katilimci": katilimci,
            "deneme": deneme,
            "uzanti": uzanti.lower(),
            "boyut_mb": round(yol.stat().st_size / 1e6, 1),
            **ffprobe(yol),
        })
    videolar = pd.DataFrame(satirlar)

    skor = pd.read_excel(klasor / "simnow-skorlari.xlsx", dtype=str)
    skor = skor.drop(columns=["Ad Soyad"])  # kişisel veri, envantere taşınmıyor
    olcum_sutunlari = skor.columns[skor.columns.get_loc("All Instruments Angular Path (radyan)"):]
    skor[olcum_sutunlari] = skor[olcum_sutunlari].apply(pd.to_numeric, errors="coerce")

    env = videolar.merge(
        skor, how="left",
        left_on=["katilimci", "gorev_id", "deneme"],
        right_on=["Kod", "Egzersiz ID", "Deneme"],
        indicator=True, validate="one_to_one")
    env["skor_eslesti"] = env.pop("_merge").eq("both")
    env["video_eksi_toplam_sure_sn"] = (env["sure_sn"] - env["Total Time (saniye)"]).round(1)

    # Eşleşmeme nedeni
    kodlar, gorevler = set(skor["Kod"]), set(skor["Egzersiz ID"])
    def neden(r):
        if r.skor_eslesti:
            return ""
        if r.katilimci not in kodlar:
            return "katılımcı tabloda yok"
        if r.gorev_id not in gorevler:
            return "görev tabloda yok"
        return "katılımcının bu görev/deneme kaydı yok"
    env["eslesmeme_nedeni"] = env.apply(neden, axis=1)

    env = env.drop(columns=["Kod", "Egzersiz ID", "Deneme"])
    env.to_csv(klasor / "envanter.csv", index=False, encoding="utf-8-sig")

    print(f"{len(env)} video, {env['skor_eslesti'].sum()} eşleşen")
    print(env.groupby("eslesmeme_nedeni").size().to_string())


if __name__ == "__main__":
    main(sys.argv[1])
