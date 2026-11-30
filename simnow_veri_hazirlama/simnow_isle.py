"""SimNow 2 video işleme: standartlaştırma, ekran segmentasyonu, skor raporu OCR.

Kullanım:
  python simnow_isle.py <klasor> [dosya ...]          # dosya verilmezse tüm videolar
  python simnow_isle.py --skor-yeniden <klasor> [dosya ...]   # yalnızca skor okumayı yeniden yap
Çıktılar <klasor>/islenmis/ altına: video/*.mp4, video_bazli/<video>_{segmentler,skor_ocr}.csv
ve bunların birleşimi segmentler.csv, skor_ocr.csv. İşlenmiş videolar atlanır (kaldığı yerden devam).
"""
import csv
import difflib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ocrmac.ocrmac import OCR

AD_KALIBI = re.compile(r"^(\d+)_(.+)_p(\d+)_(\d+)\.(webm|mov|mp4)$", re.IGNORECASE)

# --- Oransal bölgeler (görüntü koordinatı: x sağa, y aşağı; 0-1) ---
BASLIK_BOLGESI = (0.0, 0.0, 0.26, 0.085)   # egzersiz HUD'unda sol üst başlık
OCR_HEDEF_GENISLIK = 1920                  # küçük kareler bu genişliğe büyütülüp okunur

# --- Ekran sınıflandırma işaretleri (bulanık eşleşme) ---
EGZERSIZ_ISARET = ["exit game", "to exit, tap bottom switch on left", "armrest"]
YUKLEME_ISARET = ["loading exercise"]
SKOR_ISARET = ["score report", "final score", "done a great job", "doing it again in less time"]
KISA_ARA_SN = 5   # iki skor_raporu parçası arasındaki bu kadar kısa ara ekran (bitiş animasyonu) rapora katılır
SEKMELER = ["Overview", "Penalty analysis", "Peer comparison", "Recommendations", "Efficiency data"]
ALET_SUTUNLARI = ["Duration", "Path length", "Angular Path"]

BIRIMLER = ["sec", "min", "mm", "cm", "m", "rad", "ct", "%", "s"]
BIRIM_OCR_DUZELTME = {"scc": "sec", "see": "sec", "cl": "ct", "c": "ct"}
# Metrik / alet adlarındaki OCR yazım hataları: yalnızca çıktıda gözlenmiş yazımlar, birebir eşleme
METRIK_AD_DUZELTME = {
    "Endoscope O": "Endoscope 0",
    "Left hand controller movement%": "Left hand controller movement %",
    "Left hand controller movement *": "Left hand controller movement %",
    "Left hand contraller movement %": "Left hand controller movement %",
    "Left hand contraller movement": "Left hand controller movement %",
    "Left hand controller movement": "Left hand controller movement %",
    "Energy podal": "Energy pedal",
    "Right hand controller movement%": "Right hand controller movement %",
    "Fonestrated Bipolar Forceps": "Fenestrated Bipolar Forceps",
    "Out at van ton motion": "Out of view tool motion",
    "Out af viw tonl motion": "Out of view tool motion",
    "Out af van ton motion": "Out of view tool motion",
    "Unsate ssue handling": "Unsafe tissue handling",
    "fastrument to instrument collisions": "Instrument to instrument collisions",
    "* Instrument to instrument collisions": "Instrument to instrument collisions",
    "Incorrect peds presses": "Incorrect pedal presses",
}
RAPOR_FPS = 5           # skor raporu segmentlerinde örnekleme
DURAGAN_ESIK = 1.5       # kareler arası ortalama mutlak fark (0-255); altı = kaydırma yok
GORUNUM_BASINA_KARE = 4  # her durağan görünümden en net kaç kare okunur

DEGER_KALIBI = re.compile(
    # baştaki onay işareti OCR'da "J", "V", "/" olarak okunabiliyor
    r"^[^\w<>~]*(?:[JjVv√✓]\s*)?(?P<v>\d+:\d{2}|\d+(?:[.,]\d+)?(?:/\d+)?)\s*(?P<u>[a-z%]{1,4})?\.?$",
    re.IGNORECASE)


# ----------------------------------------------------------------- yardımcılar
def calistir(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def video_bilgi(yol):
    j = json.loads(calistir(["ffprobe", "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "stream=width,height:format=duration",
                             "-of", "json", str(yol)]))
    s = j["streams"][0]
    return int(s["width"]), int(s["height"]), float(j["format"]["duration"])


def benzer(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def ayni_ad(a, b):
    """OCR yazım farkı mı? İlk kelimeler benzemeli (Left/Right hand ... birleşmesin),
    tablo metriklerinde sütun adı aynı olmalı (Path length / Angular Path birleşmesin)."""
    a_ad, _, a_sut = a.partition(" - ")
    b_ad, _, b_sut = b.partition(" - ")
    if a_sut != b_sut:
        return False
    ilk_a, ilk_b = (a_ad.split() or [""])[0], (b_ad.split() or [""])[0]
    return benzer(a_ad, b_ad) >= 0.85 and benzer(ilk_a, ilk_b) >= 0.75


def iceriyor(satirlar, isaretler, esik=0.8):
    for s in satirlar:
        s = s.lower().replace("\u2019", "'")
        for i in isaretler:
            if i in s or benzer(s, i) >= esik:
                return True
    return False


def ocr(img_bgr, buyut=True):
    """Apple Vision OCR. Dönen kutular görüntü koordinatında (x, ust, w, h)."""
    h, w = img_bgr.shape[:2]
    olcek = max(1.0, OCR_HEDEF_GENISLIK / w) if buyut else 1.0
    if olcek > 1.0:
        img_bgr = cv2.resize(img_bgr, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_CUBIC)
    from PIL import Image
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    sonuc = OCR(pil, recognition_level="accurate", language_preference=["en-US"]).recognize()
    kutular = []
    for metin, guven, (x, y, bw, bh) in sonuc:
        kutular.append({"t": metin.strip(), "c": guven, "x": x, "y": 1 - y - bh, "w": bw, "h": bh})
    return kutular


def kare_oku(yol):
    return cv2.imread(str(yol))


# ----------------------------------------------------------- Görev 1: video
def standartlastir(kaynak, hedef):
    hedef.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(kaynak), "-an",
         "-vf", "fps=30,scale=-2:'min(720,ih)':flags=lanczos,format=yuv420p",
         "-fps_mode", "cfr", "-r", "30", "-c:v", "h264_videotoolbox", "-q:v", "60",
         "-profile:v", "high", "-tag:v", "avc1", "-movflags", "+faststart", str(hedef)],
        check=True)


# ------------------------------------------------- Görev 2: segmentasyon
def kare_sinifi(kutular):
    satirlar = [k["t"] for k in kutular]
    if iceriyor(satirlar, YUKLEME_ISARET):
        return "yukleme"
    if iceriyor(satirlar, EGZERSIZ_ISARET):
        return "egzersiz"
    if iceriyor(satirlar, SKOR_ISARET):
        return "skor_raporu"
    if len(satirlar) >= 3:
        return "menu"
    return None  # boş / geçiş karesi: komşudan doldurulur


def alt_basligi(kutular, isaret):
    """İşaret metninin (ör. 'Loading exercise', 'Score Report') hemen altındaki en büyük yazı."""
    ref = [k for k in kutular if iceriyor([k["t"]], [isaret])]
    if not ref:
        return ""
    r = ref[0]
    adaylar = [k for k in kutular if 0 < k["y"] - r["y"] < 0.12 and k["h"] >= r["h"]]
    if not adaylar:
        return ""
    return max(adaylar, key=lambda k: k["h"])["t"]


def egzersiz_basligi(img):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = BASLIK_BOLGESI
    kesit = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    kutular = ocr(kesit)
    # bölgedeki en üst satır başlıktır; "Exit Game" vb. HUD yazılarını ele
    kutular = [k for k in kutular if len(k["t"]) > 3
               and not iceriyor([k["t"]], EGZERSIZ_ISARET + ["safe reps"], 0.7)]
    if not kutular:
        return ""
    return min(kutular, key=lambda k: k["y"])["t"]


def oy(degerler):
    degerler = [d for d in degerler if d]
    if not degerler:
        return ""
    # yazım farklarını birleştir: en sık yazım, benzerleri de oy toplar
    sayim = Counter(degerler)
    puan = {a: sum(n for b, n in sayim.items() if ayni_ad(a, b)) for a in sayim}
    return max(puan, key=lambda a: (puan[a], sayim[a]))


def segmentle(video, kare_dizini):
    kareler = sorted(kare_dizini.glob("*.png"))
    siniflar, adlar = [], []
    for p in kareler:
        img = kare_oku(p)
        kutular = ocr(img)
        s = kare_sinifi(kutular)
        ad = ""
        if s == "egzersiz":
            ad = egzersiz_basligi(img)
        elif s == "yukleme":
            ad = alt_basligi(kutular, "loading exercise")
        elif s == "skor_raporu":
            ad = alt_basligi(kutular, "score report")
        siniflar.append(s)
        adlar.append(ad)

    # boş kareleri öncekinden (yoksa sonrakinden) doldur
    for i in range(len(siniflar)):
        if siniflar[i] is None:
            siniflar[i] = siniflar[i - 1] if i > 0 else None
    for i in range(len(siniflar) - 1, -1, -1):
        if siniflar[i] is None:
            siniflar[i] = siniflar[i + 1] if i + 1 < len(siniflar) else "menu"
    # tek karelik sapmaları düzelt (A B A -> A A A)
    for i in range(1, len(siniflar) - 1):
        if siniflar[i - 1] == siniflar[i + 1] != siniflar[i]:
            siniflar[i] = siniflar[i - 1]

    # bitiş ekranı (Final score -> mesaj -> Score Report) arasında kısa başka sınıf varsa rapora kat
    kosular = []
    for i, s in enumerate(siniflar):
        if kosular and kosular[-1][0] == s:
            kosular[-1][2] = i + 1
        else:
            kosular.append([s, i, i + 1])
    for j in range(1, len(kosular) - 1):
        s, a, b = kosular[j]
        if (s != "skor_raporu" and b - a <= KISA_ARA_SN
                and kosular[j - 1][0] == "skor_raporu" and kosular[j + 1][0] == "skor_raporu"):
            siniflar[a:b] = ["skor_raporu"] * (b - a)

    segmentler = []
    for i, s in enumerate(siniflar):
        if segmentler and segmentler[-1]["ekran_tipi"] == s:
            segmentler[-1]["bitis"] = i + 1
            segmentler[-1]["adlar"].append(adlar[i])
        else:
            segmentler.append({"ekran_tipi": s, "baslangic": i, "bitis": i + 1, "adlar": [adlar[i]]})
    onceki_ad = ""
    for seg in segmentler:
        if seg["ekran_tipi"] == "menu":
            seg["egzersiz_adi"] = ""
            continue
        seg["egzersiz_adi"] = oy(seg["adlar"]) or (onceki_ad if seg["ekran_tipi"] == "egzersiz" else "")
        onceki_ad = seg["egzersiz_adi"] or onceki_ad
    return segmentler


# --------------------------------------------- Görev 3: skor raporu OCR
def deger_ayir(metin):
    # Ceza listesinde "✓ 0": onay işaretinin ardından gelen tek "O/o" glifi rakam 0'dır
    if re.fullmatch(r"[^\w]*[JjVv√✓/]\s*[Oo]", metin.strip()):
        return "0", ""
    m = DEGER_KALIBI.match(metin.strip())
    if not m:
        return None
    birim = (m.group("u") or "").lower()
    if ":" in m.group("v") and birim.startswith("s") and len(birim) <= 3:
        birim = "sec"   # süre değerinin birimi; OCR "soc", "scc" vb. okuyabiliyor
    if birim and birim not in BIRIMLER:
        # yalnızca gözlenen OCR karışmaları düzeltilir; tanınmayan birim = değer değil
        if birim not in BIRIM_OCR_DUZELTME:
            return None
        birim = BIRIM_OCR_DUZELTME[birim]
    return m.group("v").replace(",", "."), birim


def satirlara_bol(kutular):
    if not kutular:
        return []
    tol = 0.6 * float(np.median([k["h"] for k in kutular]))
    satirlar = []
    for k in sorted(kutular, key=lambda k: k["y"] + k["h"] / 2):
        cy = k["y"] + k["h"] / 2
        if satirlar and abs(cy - satirlar[-1]["cy"]) <= tol:
            satirlar[-1]["kutular"].append(k)
        else:
            satirlar.append({"cy": cy, "kutular": [k]})
    for s in satirlar:
        s["kutular"].sort(key=lambda k: k["x"])
    return satirlar


def sol_menu(kutular):
    """Sol menüdeki sekme düğmeleri (içerikteki aynı adlı başlıklar hariç).
    Eşik 0.85: çipteki "Efficiency" yazısı "Efficiency data" sekmesi sanılmasın (0.80 benzer)."""
    adaylar = [k for k in kutular if any(benzer(k["t"], s) >= 0.85 for s in SEKMELER)]
    if not adaylar:
        return []
    x_min = min(k["x"] for k in adaylar)
    return [k for k in adaylar if k["x"] - x_min < 0.03]


def aktif_sekme(img, kutular):
    """Sol menüde mavi zeminli sekmeyi bul (yazının hemen solundaki dolgu rengi)."""
    H, W = img.shape[:2]
    for k in sol_menu(kutular):
        ad = max(SEKMELER, key=lambda s: benzer(k["t"], s))
        y0, y1 = int((k["y"] + 0.25 * k["h"]) * H), int((k["y"] + 0.75 * k["h"]) * H)
        x0, x1 = int((k["x"] - 0.010) * W), int((k["x"] - 0.002) * W)
        bolge = img[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)].reshape(-1, 3).astype(int)
        b, r = bolge[:, 0].mean(), bolge[:, 2].mean()
        if b > 150 and b - r > 60:
            return ad
    return ""


def rapor_cozumle(img, kutular):
    """Bir rapor karesinden (sekme, metrik, deger, birim) listesi."""
    if not iceriyor([k["t"] for k in kutular], ["score report"], 0.85):
        return []
    sekme = aktif_sekme(img, kutular)
    kayitlar = []
    sr = next(k for k in kutular if iceriyor([k["t"]], ["score report"], 0.85))
    baslik_y = sr["y"]
    # durum çipi: başlığın altındaki ilk satır (Safety | Completed | Passing Score --)
    nav = sol_menu(kutular)
    nav_x = min((k["x"] for k in nav), default=sr["x"])
    nav_ust = min((k["y"] for k in nav), default=baslik_y + 0.15)
    butonlar = [k for k in kutular if re.search(r"play again|play next|close", k["t"], re.I)]
    alt_sinir = min((k["y"] for k in butonlar), default=1.0)

    cip = [k for k in kutular if baslik_y + 0.05 < k["y"] < nav_ust - 0.02 and k["x"] < 0.75]
    icerik_ust = max((k["y"] + k["h"] for k in cip), default=nav_ust - 0.02) + 0.01
    for k in cip:
        t = re.sub(r"^[^A-Za-z]+", "", k["t"])
        if re.fullmatch(r"(?i)safety|efficiency", t):
            kayitlar.append(("Başlık", "Rapor tipi", t, ""))
        elif re.search(r"(?i)not\s*pass", t):
            kayitlar.append(("Başlık", "Sonuç", "Not Passed", ""))
        elif re.search(r"(?i)^passed$", t):
            kayitlar.append(("Başlık", "Sonuç", "Passed", ""))
        elif re.search(r"(?i)^completed$", t):
            kayitlar.append(("Başlık", "Sonuç", "Completed", ""))
        elif re.search(r"(?i)passing score", t):
            m = re.search(r"(\d+|--)\s*$", t)   # ekranda puan yoksa "--" yazıyor; olduğu gibi kaydedilir
            if m:
                kayitlar.append(("Başlık", "Passing Score", m.group(1), ""))

    def icerik_kutulari(kut):
        return [k for k in kut if k["x"] > nav_x + 0.12 and icerik_ust < k["y"] < alt_sinir - 0.01]

    if sekme == "Overview":
        kayitlar += overview_cozumle(icerik_kutulari(kutular))
        return kayitlar
    kayitlar += eslestir(icerik_kutulari(kutular), sekme)
    if sekme == "Penalty analysis":
        # tek haneli ceza değerleri ölçeğe duyarlı: doğal çözünürlükte de oku, ikisi de oy verir
        kayitlar += eslestir(icerik_kutulari(ocr(img, buyut=False)), sekme)
    return kayitlar


def overview_cozumle(icerik):
    """Overview sekmesi. Sol kart: "Score breakdown" + büyük puan + "Your safety"/"Your time" satırları
    (etiket, sağında n/m puanı, altında açıklama). Sağ kart ya "Your time" (büyük mm:ss) ya da
    ceza/öneri kartıdır. Yalnızca bu kalıplara uyan değerler yazılır; uymayan boş kalmaz, hiç yazılmaz."""
    sb = next((k for k in icerik if benzer(k["t"], "Score breakdown") >= 0.85), None)
    if sb is None:
        return []
    sag_baslik = [k for k in icerik if k["x"] > sb["x"] + 0.15 and abs(k["y"] - sb["y"]) < 0.01]
    sag_x = min((k["x"] for k in sag_baslik), default=sb["x"] + 0.26) - 0.01
    sol = [k for k in icerik if sb["x"] - 0.02 <= k["x"] < sag_x]
    sag = [k for k in icerik if k["x"] >= sag_x]
    cy = lambda k: k["y"] + k["h"] / 2
    kayitlar = []

    # büyük puan: kartta etiket yüksekliğinin ~2 katı, tek tam sayı
    buyuk = [k for k in sol if re.fullmatch(r"\d{1,3}", k["t"]) and k["y"] > sb["y"] and k["h"] >= 1.8 * sb["h"]]
    if len(buyuk) == 1:
        kayitlar.append(("Overview", "Score breakdown", buyuk[0]["t"], ""))

    yazilar = [k for k in sol if abs(k["x"] - sb["x"]) < 0.02 and k is not sb]
    for p in [k for k in sol if re.fullmatch(r"\d+/\d+", k["t"])]:
        ust = [k for k in yazilar if 0 < cy(p) - cy(k) < 0.03]
        alt = [k for k in yazilar if 0 < cy(k) - cy(p) < 0.03]
        if len(ust) != 1:
            continue
        if benzer(ust[0]["t"], "Your safety") >= 0.85:
            kayitlar.append(("Overview", "Your safety", p["t"], ""))
        elif benzer(ust[0]["t"], "Your time") >= 0.85:
            kayitlar.append(("Overview", "Your time score", p["t"], ""))
            m = re.match(r"(\d+:\d{2})\s*\(\s*threshold\W*(\d+:\d{2})\s*\)", alt[0]["t"]) if len(alt) == 1 else None
            if m:
                kayitlar.append(("Overview", "Your time", m.group(1), ""))
                kayitlar.append(("Overview", "Time threshold", m.group(2), ""))

    yt = [k for k in sag if benzer(k["t"], "Your time") >= 0.85]
    if len(yt) == 1:
        sure = [k for k in sag if re.fullmatch(r"\d+:\d{2}", k["t"]) and 0 < k["y"] - yt[0]["y"] < 0.08]
        if len(sure) == 1:
            kayitlar.append(("Overview", "Your time", sure[0]["t"], ""))
    return kayitlar


def eslestir(icerik, sekme):
    """İçerik kutularından etiket-değer çiftleri: aynı satır, alt satır veya alet tablosu."""
    kayitlar = []
    satirlar = satirlara_bol(icerik)
    sutunlar, bekleyen = None, []   # bekleyen: değeri bir alt satırda olan etiketler
    for s in satirlar:
        etiket = [k for k in s["kutular"] if not deger_ayir(k["t"])]
        deger = [k for k in s["kutular"] if deger_ayir(k["t"])]
        basliklar = [k for k in etiket if any(benzer(k["t"], c) >= 0.8 for c in ALET_SUTUNLARI)]
        if len(basliklar) >= 2:
            sutunlar = [(next(c for c in ALET_SUTUNLARI if benzer(k["t"], c) >= 0.8), k["x"]) for k in basliklar]
            bekleyen = []
            continue
        if any(re.fullmatch(r"(?i)value", k["t"]) for k in etiket):
            sutunlar, bekleyen = None, []
            continue
        bekleyen = [b for b in bekleyen if s["cy"] - b["cy"] < 0.15]
        if etiket and deger:
            ad = " ".join(k["t"] for k in etiket if k["x"] < deger[0]["x"])
            if not ad:
                continue
            ust = [b for b in bekleyen if abs(b["x"] - etiket[0]["x"]) < 0.02 and s["cy"] - b["cy"] < 0.05]
            if ust and not sutunlar:
                ad = ust[0]["t"]   # etiket bir üst satırda, bu satırdaki yazı alt açıklama
            if sutunlar and len(deger) >= 2:
                for d in deger:
                    col = min(sutunlar, key=lambda c: abs(c[1] - d["x"]))[0]
                    v, u = deger_ayir(d["t"])
                    kayitlar.append((sekme, f"{ad} - {col}", v, u))
            else:
                v, u = deger_ayir(deger[0]["t"])
                kayitlar.append((sekme, ad, v, u))
            bekleyen = []
        elif etiket:
            bekleyen = [{"t": e["t"], "x": e["x"], "cy": s["cy"]} for e in etiket]
        elif deger:
            for d in deger:
                if not bekleyen:
                    break
                b = min(bekleyen, key=lambda b: abs(b["x"] - d["x"]))
                if abs(b["x"] - d["x"]) < 0.1:
                    v, u = deger_ayir(d["t"])
                    kayitlar.append((sekme, b["t"], v, u))
                    bekleyen.remove(b)
    return kayitlar


def rapor_kareleri(video, bas, bit, dizin):
    calistir(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", str(bas), "-to", str(bit),
              "-i", str(video), "-vf", f"fps={RAPOR_FPS}", str(dizin / "%05d.png")])
    return sorted(dizin.glob("*.png"))


def net_kareleri_sec(yollar):
    """Durağan görünümleri (kaydırma yok) bul, her birinden en keskin kareleri seç."""
    gri, keskinlik = [], []
    for p in yollar:
        g = cv2.cvtColor(kare_oku(p), cv2.COLOR_BGR2GRAY)
        gri.append(g)
        keskinlik.append(cv2.Laplacian(g, cv2.CV_64F).var())
    gorunumler, mevcut = [], []
    for i in range(len(yollar)):
        fark = np.abs(gri[i].astype(int) - gri[i - 1].astype(int)).mean() if i else 0
        if i and fark >= DURAGAN_ESIK:
            if mevcut:
                gorunumler.append(mevcut)
            mevcut = []
            continue  # hareketli kare
        mevcut.append(i)
    if mevcut:
        gorunumler.append(mevcut)
    secilen = []
    for g in gorunumler:
        secilen += sorted(g, key=lambda i: -keskinlik[i])[:GORUNUM_BASINA_KARE]
    return [yollar[i] for i in sorted(secilen)]


def metrik_normalize(ham):
    """Sabit sözlükle ad düzeltme (bulanık eşleşme yok). Tablo metriklerinde ("<alet> - <sütun>")
    alet adı ayrıca sözlükten geçer. Sözlükte olmayan ad olduğu gibi kalır."""
    ad, ayrac, sutun = ham.partition(" - ")
    ad = METRIK_AD_DUZELTME.get(ad, ad)
    return ad + ayrac + sutun


def kare_kayitlari(video, segment):
    """Rapor segmentindeki net karelerin her birinden ham (sekme, metrik, deger, birim) listesi."""
    with tempfile.TemporaryDirectory() as td:
        yollar = rapor_kareleri(video, segment["baslangic"], segment["bitis"], Path(td))
        secilen = net_kareleri_sec(yollar)
        kareler = []
        for p in secilen:
            img = kare_oku(p)
            kareler.append(rapor_cozumle(img, ocr(img)))
        return kareler


def oyla(kareler):
    """Kare okumalarını birleştir: ad sözlükle normalize edilir, aynı (sekme, metrik) için çoğunluk değeri.
    Dönen: (sekme, metrik, metrik_ham, deger, birim); metrik_ham o grupta en sık görülen ham yazım."""
    oylar, hamlar = defaultdict(list), defaultdict(Counter)
    for kayitlar in kareler:
        for sekme, ham, v, u in kayitlar:
            anahtar = (sekme, metrik_normalize(ham))
            oylar[anahtar].append((v, u))
            hamlar[anahtar][ham] += 1
    sonuc = []
    for (sekme, metrik), vals in oylar.items():
        (v, u), n = Counter(vals).most_common(1)[0]
        if n * 2 <= len(vals):      # okumaların yarısından fazlası aynı değilse uydurma, boş bırak
            v, u = "", ""
        sonuc.append((sekme, metrik, hamlar[(sekme, metrik)].most_common(1)[0][0], v, u))
    # "Metric | Value" tablo başlığı bazen bir alt satırdaki Total time değeriyle eşleşiyor: at
    # (Total time o raporda okunamadıysa Overview'daki "Your time" ile karşılaştırılır)
    toplam = {v for s, m, _, v, u in sonuc
              if v and ((s, m) == ("Efficiency data", "Total time") or (s, m) == ("Overview", "Your time"))}
    return [r for r in sonuc
            if not (r[0] == "Efficiency data" and r[1] == "Metric" and r[3] in toplam)]


def skor_oku(video, segment):
    kareler = kare_kayitlari(video, segment)
    return oyla(kareler), len(kareler)


def bozuk_kare_isaretle(seg_satir):
    """İki aynı adlı egzersiz segmenti arasındaki kısa (≤KISA_ARA_SN) "menu" segmenti = bozuk kare.
    (23_p1060_1'de kaynak VP9 akışındaki bozulmalar OCR'da menü sanıldı; kareye bakılarak doğrulandı.)
    seg_satir: SEG_BASLIK sırasında satırlar; yeni liste döner."""
    yeni = [list(r) for r in seg_satir]
    for i in range(1, len(yeni) - 1):
        o, s, a = yeni[i - 1], yeni[i], yeni[i + 1]
        if (s[5] == "menu" and o[5] == a[5] == "egzersiz" and o[6] == a[6]
                and float(s[4]) - float(s[3]) <= KISA_ARA_SN):
            yeni[i][5], yeni[i][6] = "bozuk_kare", o[6]
    return yeni


# -------------------------------------------------------------------- ana akış
SEG_BASLIK = ["dosya", "katilimci", "segment_no", "baslangic_sn", "bitis_sn", "ekran_tipi", "egzersiz_adi"]
SKOR_BASLIK = ["dosya", "katilimci", "egzersiz_adi", "egzersiz_sirasi", "rapor_baslangic_sn",
               "sekme", "metrik", "metrik_ham", "deger", "birim"]


def video_isle(klasor, ad, parca_dizini):
    """Tek video: mp4 + video bazlı segment/skor CSV'leri. Yarım kalan iş tamamlanmış sayılmaz
    (dosyalar önce geçici adla yazılıp sonra yeniden adlandırılır)."""
    katilimci = AD_KALIBI.match(ad).group(3)
    kaynak = klasor / ad
    stem = Path(ad).stem
    hedef = klasor / "islenmis" / "video" / (stem + ".mp4")
    if not hedef.exists():
        gecici = hedef.with_name(stem + ".part.mp4")
        standartlastir(kaynak, gecici)
        gecici.rename(hedef)
    _, _, sure = video_bilgi(kaynak)
    with tempfile.TemporaryDirectory() as td:
        calistir(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(kaynak),
                  "-vf", "fps=1:round=down", "-start_number", "0", f"{td}/%05d.png"])
        segmentler = segmentle(kaynak, Path(td))
    seg_satir, skor_satir, sira = [], [], 0
    for no, seg in enumerate(segmentler, 1):
        seg["bitis"] = min(seg["bitis"], round(sure, 1))
        seg_satir.append([ad, katilimci, no, seg["baslangic"], seg["bitis"],
                          seg["ekran_tipi"], seg["egzersiz_adi"]])
        if seg["ekran_tipi"] == "skor_raporu":
            sira += 1
            kayitlar, n = skor_oku(kaynak, seg)
            print(f"   rapor {sira} @{seg['baslangic']}s: {n} net kare, {len(kayitlar)} metrik", flush=True)
            for r in kayitlar:
                skor_satir.append([ad, katilimci, seg["egzersiz_adi"], sira, seg["baslangic"], *r])
    # skor dosyası önce, segment dosyası en son yazılır: segment dosyası varsa video bitmiştir
    yaz(parca_dizini / f"{stem}_skor_ocr.csv", SKOR_BASLIK, skor_satir)
    yaz(parca_dizini / f"{stem}_segmentler.csv", SEG_BASLIK, bozuk_kare_isaretle(seg_satir))


def skor_yeniden(klasor, dosyalar):
    """Yalnızca skor okuma: mevcut video bazlı segment CSV'lerinden rapor segmentlerini alır,
    skor CSV'sini yeniden yazar, segmentlere bozuk kare işaretini uygular. Video/segmentasyon tekrarlanmaz."""
    parca_dizini = klasor / "islenmis" / "video_bazli"
    for ad in dosyalar:
        seg_yol = parca_dizini / f"{Path(ad).stem}_segmentler.csv"
        with open(seg_yol, newline="", encoding="utf-8-sig") as f:
            seg_satir = list(csv.reader(f))[1:]
        print(f"== {ad}", flush=True)
        skor_satir, sira = [], 0
        for r in seg_satir:
            if r[5] != "skor_raporu":
                continue
            sira += 1
            kayitlar, n = skor_oku(klasor / ad, {"baslangic": int(r[3]), "bitis": float(r[4])})
            print(f"   rapor {sira} @{r[3]}s: {n} net kare, {len(kayitlar)} metrik", flush=True)
            skor_satir += [[ad, r[1], r[6], sira, r[3], *k] for k in kayitlar]
        yaz(parca_dizini / f"{Path(ad).stem}_skor_ocr.csv", SKOR_BASLIK, skor_satir)
        yaz(seg_yol, SEG_BASLIK, bozuk_kare_isaretle(seg_satir))
    birlestir(klasor, parca_dizini)


def birlestir(klasor, parca_dizini):
    cikti = klasor / "islenmis"
    for ek, baslik in [("segmentler", SEG_BASLIK), ("skor_ocr", SKOR_BASLIK)]:
        satirlar = []
        for p in sorted(parca_dizini.glob(f"*_{ek}.csv")):
            with open(p, newline="", encoding="utf-8-sig") as f:
                satirlar += list(csv.reader(f))[1:]
        yaz(cikti / f"{ek}.csv", baslik, satirlar)
        print(f"{ek}.csv: {len(satirlar)} satır")


def isle(klasor, dosyalar):
    parca_dizini = klasor / "islenmis" / "video_bazli"
    parca_dizini.mkdir(parents=True, exist_ok=True)
    for ad in dosyalar:
        if (parca_dizini / f"{Path(ad).stem}_segmentler.csv").exists():
            print(f"-- {ad}: daha önce işlenmiş, atlandı", flush=True)
            continue
        print(f"== {ad}", flush=True)
        video_isle(klasor, ad, parca_dizini)
    birlestir(klasor, parca_dizini)


def yaz(yol, baslik, satirlar):
    gecici = yol.with_name(yol.name + ".part")
    with open(gecici, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(baslik)
        w.writerows(satirlar)
    gecici.rename(yol)


if __name__ == "__main__":
    argumanlar = sys.argv[1:]
    yalniz_skor = "--skor-yeniden" in argumanlar
    argumanlar = [a for a in argumanlar if a != "--skor-yeniden"]
    klasor = Path(argumanlar[0])
    dosyalar = argumanlar[1:] or sorted(p.name for p in klasor.iterdir() if AD_KALIBI.match(p.name))
    (skor_yeniden if yalniz_skor else isle)(klasor, dosyalar)
