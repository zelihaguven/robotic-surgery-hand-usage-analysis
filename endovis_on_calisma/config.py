"""Yollar, sabitler ve analiz parametreleri. Değiştirilecek her şey burada."""
from pathlib import Path

# --- yollar ---
DRIVE_CEK = Path("/content/drive/MyDrive/CEK")       # EndoVis 2017 sekansları bunun altında
WORK = DRIVE_CEK / "endovis_on_calisma"              # SAM önbelleği ve çıktılar
OLD_WORK = DRIVE_CEK / "plan_b_calisma"              # eski çalışma klasörünün adı (önbellek oradaysa taşınmalı)
FRAMES_TMP = Path("/content/sam2_frames")            # SAM 2 için kırpılmış JPEG kareler (yerel disk)


def sam_cache_dir():
    return WORK / "results" / "sam2"


def out_dir():
    return WORK / "sonuclar"


# --- EndoVis 2017 ---
FPS = 2.0                                  # 30 Hz videodan 2 Hz örnekleme
MASK_SCALE = 0.5                           # maskeler yarı çözünürlükte işlenir
CROP = (320, 28, 1600, 1052)               # asıl görüntü bu 1280x1024 bölgede, yanlar siyah dolgu
MASK_MIN_VALUE = 8                         # geçerli parça değerleri 10/20/30/40; altı kenar gürültüsü
MASK_MIN_AREA_FRAC = 0.0005                # görüntünün %0,05'inden küçük kopuk parçalar atılır

# Klasör adında taraf bilgisi olmayan ya da yanıltıcı olan aletler. None = üçüncü kol / analiz dışı.
ARM_OVERRIDES = {
    "instrument_dataset_1": {"Maryland_Bipolar_Forceps_labels": "left"},
    "instrument_dataset_4": {"Prograsp_Forceps_labels": None},
    "instrument_dataset_5": {"Bipolar_Forceps_labels": "left", "Vessel_Sealer_labels": "right",
                             "Grasping_Retractor_labels": None},
    "instrument_dataset_6": {"Monopolar_Curved_Scissors_labels": "right", "Prograsp_Forceps": None},
    "instrument_dataset_8": {"Bipolar_Forceps_labels": "left", "Monopolar_Curved_Scissors_labels": "right",
                             "Left_Grasping_Retractor_labels": None, "Right_Grasping_Retractor_labels": None},
}

# --- SAM 2 ---
SAM2_MODEL = "facebook/sam2.1-hiera-small"
SAM2_LARGE = "facebook/sam2.1-hiera-large"

SEQS = list(range(1, 9))

# --- GT denetimi ---
GT_CHECK_SEQ = 8
GT_CHECK_FRAMES = ["frame145.png", "frame185.png"]       # şaft etiketi eksik olduğundan şüphelenilen kareler
GT_NEIGHBOR_WIN = 5                                       # komşu penceresi (±kare)
COPY_SHOW_MIN = 3                                         # listelenecek en kısa kopya aralığı (kare)
# görsel denetimle güvenilmez bulunan kareler (kopya maske + ardından şaftsız kare)
BAD_FRAMES_EXTRA = {(8, "sol"): [f"frame{k:03d}.png" for k in range(180, 185)]}

# --- uçtan yol uzunluğu ---
TIP_FRAC = 0.15                    # geometrik uç: ana eksenin uç tarafındaki piksellerin bu oranı
SMOOTH_WIN = 3                     # hareketli medyan penceresi (kare)
TRACK_MEASURES = ["GT bütün", "GT uç", "GT çene", "GT geo-uç", "SAM bütün", "SAM geo-uç"]

# --- temas eşiği ---
CONTACT_GAP_S = 1.0                # bu kadar saniyeden kısa boşluklu temaslar tek olay
TAU_REF = [2, 5, 10, 20]           # GT temas tanımı adayları (tam çöz. px)
TAU_PRED = list(range(0, 81))
TAU_MAIN = 5                       # ana temas tanımı
TAU_SAM_DEFAULT = 9                # kalibrasyon tablosu yoksa kullanılan SAM eşiği
NEAR_PX = 100                      # mesafe yanlılığı bu GT mesafesinin altında ölçülür

# --- müdahale protokolleri ---
K_SCAN = [0, 1, 2, 3, 4, 6]        # kısa kayboluş toleransı (kare)
OTHER_SEQS = [1, 2]                # robot dışı alete de prompt verilen sekanslar
K_SAM = [2]                        # SAM'in K toleranslı prompt planıyla yeniden çalıştığı değerler
EXIT_K = [1, 2, 4]                 # yalnız çıkışta tolerans
JUMP_BASE_K = 2                    # sıçrama filtresinin üstüne kurulduğu protokol: çıkış K=2
JUMP_PX = [150, 300]               # merkez sıçraması eşiği (tam çöz. px)
JUMP_MAXDROP = [2, 4]              # arka arkaya en fazla atılacak kare
JUMP_MIN_OVERLAP = 0.1
JUMP_AREA_RATIO = 3.0

# --- maskesiz tutarlılık (Varghese vd., 2020; SASVi, 2025) ---
FLOW_PARAMS = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)  # Farnebäck, OpenCV varsayılanları

# --- model karşılaştırması ---
MODEL_SEQS = [1, 2, 5, 8]
