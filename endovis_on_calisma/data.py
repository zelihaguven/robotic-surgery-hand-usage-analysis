"""EndoVis 2017 okuma: sekans klasörleri, kol haritası, GT maskeleri."""
import re
from pathlib import Path

import cv2
import numpy as np

import config as C

_SEQUENCES = None


def imread_u(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread Türkçe karakterli yollarda başarısız olduğu için dosya bayt olarak okunur."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (FileNotFoundError, OSError):
        return None
    return cv2.imdecode(data, flags) if data.size else None


def sequences():
    """{sekans no: klasör}. DRIVE_CEK altında üç düzeye kadar aranır."""
    global _SEQUENCES
    if _SEQUENCES is None:
        _SEQUENCES = {}
        for pattern in ("*/ground_truth", "*/*/ground_truth", "*/*/*/ground_truth"):
            for gt in sorted(C.DRIVE_CEK.glob(pattern)):
                m = re.fullmatch(r"instrument_dataset_(\d+)", gt.parent.name)
                if m and gt.is_dir():
                    _SEQUENCES.setdefault(int(m.group(1)), gt.parent)
    return _SEQUENCES


def arm_map(seq_no):
    """Alet klasörü -> 'left' / 'right' / None. Önek ve sonek tanınır; ARM_OVERRIDES üstüne yazar."""
    out = {}
    for p in sorted((sequences()[seq_no] / "ground_truth").iterdir()):
        if p.is_dir():
            n = p.name.lower().replace("_labels", "")
            if n.startswith("left_") or n.endswith("_left"):
                out[p.name] = "left"
            elif n.startswith("right_") or n.endswith("_right"):
                out[p.name] = "right"
            else:
                out[p.name] = None
    out.update(C.ARM_OVERRIDES.get(f"instrument_dataset_{seq_no}", {}))
    return out


def hand_folders(seq_no):
    """{'left': [klasörler], 'right': [klasörler]}"""
    arm = arm_map(seq_no)
    out = {s: [f for f, v in arm.items() if v == s] for s in ("left", "right")}
    if not out["left"] and not out["right"]:
        raise ValueError(f"kol haritası beklenen biçimde değil: {arm}")
    return out


def clean_mask(m, min_value=C.MASK_MIN_VALUE, min_area_frac=C.MASK_MIN_AREA_FRAC):
    """Düşük değerli pikselleri ve küçük kopuk parçaları atar."""
    b = (m >= min_value).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_frac * m.size
    return keep[lab]


def resize_nn(m, shape):
    return cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def load_gt_hands(seq_no, scale=C.MASK_SCALE):
    """Kare başına el maskeleri ve alet maskeleri (temiz, ölçekli). Drive kopyaları ('frame224 (1).png') atlanır.
    Dönüş: (hands [{'left','right'}], raw [{klasör: maske}], kare adları)."""
    seq, arm = sequences()[seq_no], arm_map(seq_no)
    folders = [f for f, a in arm.items() if a in ("left", "right")]
    if {arm[f] for f in folders} != {"left", "right"}:
        raise ValueError(f"en az bir sol ve bir sağ klasör gerekli: { {f: arm[f] for f in folders} }")
    names = sorted(p.name for p in (seq / "ground_truth" / folders[0]).glob("*.png") if " (" not in p.name)
    hands, raw, overlap = [], [], {"left": 0, "right": 0}
    for fn in names:
        h, r = {"left": None, "right": None}, {}
        for f in folders:
            m = imread_u(seq / "ground_truth" / f / fn, cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            m = clean_mask(m)
            if not m.any():
                continue
            if scale != 1.0:
                m = cv2.resize(m.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) > 0
            side = arm[f]
            r[f] = m
            if h[side] is None:
                h[side] = m
            else:
                h[side] = h[side] | m
                overlap[side] += 1
        hands.append(h)
        raw.append(r)
    for side, n in overlap.items():
        if n:
            print(f"UYARI: sekans {seq_no}, {n} karede {side} ele atanmış iki klasör aynı anda dolu")
    return hands, raw, names


def read_gt_pair(seq, folder, fn, shape):
    """Bir alet maskesi iki biçimde, shape boyutunda: ham (parça değerleri korunur) ve temiz."""
    m = imread_u(Path(seq) / "ground_truth" / folder / fn, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None, None
    raw = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return raw, resize_nn(clean_mask(m), shape) > 0


def read_gt_raw(seq, folders, fn):
    """Klasörlerin ham GT maskelerinin birleşimi (tam çöz., parça değerleri); hiçbiri yoksa None."""
    out = None
    for f in folders:
        m = imread_u(Path(seq) / "ground_truth" / f / fn, cv2.IMREAD_GRAYSCALE)
        if m is not None:
            out = m if out is None else np.maximum(out, m)
    return out


def load_extra_masks(seq_no, names, folders, shape):
    """Analiz dışı aletlerin (ör. Other) temiz, ölçekli GT maskeleri — yalnız prompt için."""
    seq = sequences()[seq_no]
    out = [{} for _ in names]
    for f in folders:
        for i, fn in enumerate(names):
            m = imread_u(seq / "ground_truth" / f / fn, cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            m = clean_mask(m)
            if m.any():
                out[i][f] = resize_nn(m, shape) > 0
    return out


def frame_width(seq_no, names):
    return imread_u(sequences()[seq_no] / "left_frames" / names[0]).shape[1]


def valid_region_dist(seq_no, names, k=5):
    """Endoskop görüntüsünün siyah olmayan bölgesi; her pikselin o bölgenin kenarına uzaklığı (tam çöz.)."""
    seq = sequences()[seq_no]
    acc = None
    for i in np.linspace(0, len(names) - 1, k).astype(int):
        g = imread_u(seq / "left_frames" / names[i], cv2.IMREAD_GRAYSCALE)
        if g is not None:
            acc = g if acc is None else np.maximum(acc, g)
    v = (acc > 20).astype(np.uint8)
    v = cv2.morphologyEx(v, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    nlab, lab, st, _ = cv2.connectedComponentsWithStats(v)
    if nlab > 1:
        v = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return cv2.distanceTransform(v, cv2.DIST_L2, 5)
