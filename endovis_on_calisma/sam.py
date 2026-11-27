"""SAM 2 ile video takibi. İnsan müdahalesi GT'den benzetilir: alet kadraja girince kutu verilir (prompt),
çıkınca maskesi silinir (çıkış işareti). Sonuçlar model ve prompt planına göre önbelleklenir; önbellekte
varsa model yüklenmez, GPU gerekmez."""
import contextlib
from pathlib import Path

import cv2
import numpy as np

import config as C
from data import arm_map, imread_u, load_extra_masks, load_gt_hands, sequences

_model_name = C.SAM2_MODEL
_predictor = None


def model_name():
    return _model_name


@contextlib.contextmanager
def use_model(name):
    """Bir blok boyunca başka bir SAM 2 modeli. Önbellek dosyaları model adını taşır."""
    global _model_name, _predictor
    old = _model_name, _predictor
    _model_name, _predictor = name, None
    try:
        yield
    finally:
        _model_name, _predictor = old
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def _get_predictor():
    global _predictor
    if _predictor is None:
        from sam2.sam2_video_predictor import SAM2VideoPredictor
        _predictor = SAM2VideoPredictor.from_pretrained(_model_name)
    return _predictor


def _inference_ctx():
    """T4 bfloat16 desteklemediği için orada float16."""
    import torch
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    stack = contextlib.ExitStack()
    stack.enter_context(torch.inference_mode())
    stack.enter_context(torch.autocast("cuda", dtype=dtype))
    return stack


def _jpeg_frames(seq_no, names):
    """SAM 2 kareleri 00000.jpg ... adlı bir klasörden okur; kareler kırpılıp yerel diske yazılır."""
    seq = sequences()[seq_no]
    out = C.FRAMES_TMP / seq.name
    if out.exists() and len(list(out.glob("*.jpg"))) == len(names):
        return out
    out.mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = C.CROP
    for i, fn in enumerate(names):
        img = imread_u(seq / "left_frames" / fn)
        cv2.imwrite(str(out / f"{i:05d}.jpg"), img[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out


def _box(m):
    """Ölçekli maskeden kırpılmış kare koordinatlarında kutu (x1, y1, x2, y2)."""
    ys, xs = np.nonzero(m)
    x1, y1 = xs.min() / C.MASK_SCALE - C.CROP[0], ys.min() / C.MASK_SCALE - C.CROP[1]
    x2, y2 = xs.max() / C.MASK_SCALE - C.CROP[0], ys.max() / C.MASK_SCALE - C.CROP[1]
    w, h = C.CROP[2] - C.CROP[0], C.CROP[3] - C.CROP[1]
    return np.array([max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)], dtype=np.float32)


def _to_scaled(m_crop, full_hw=(1080, 1920)):
    """Kırpılmış kare maskesini tam kareye yerleştirip GT ile aynı ölçeğe indirir."""
    canvas = np.zeros(full_hw, np.uint8)
    x1, y1, x2, y2 = C.CROP
    canvas[y1:y2, x1:x2] = m_crop.astype(np.uint8)
    return cv2.resize(canvas, None, fx=C.MASK_SCALE, fy=C.MASK_SCALE, interpolation=cv2.INTER_NEAREST) > 0


def prompt_frames(present, K):
    """Kutu verilecek kareler: ilk giriş ve K kareden uzun kayboluştan sonraki yeniden girişler."""
    out, last = [], None
    for i, h in enumerate(present):
        if h:
            if last is None or i - last - 1 > K:
                out.append(i)
            last = i
    return out


def exit_count(present, K):
    """Çıkış işareti sayısı: alet görüldükten sonraki, K kareden uzun ya da sekans sonuna kadar süren kayboluşlar."""
    n, c, i, seen = len(present), 0, 0, False
    while i < n:
        if present[i]:
            seen, i = True, i + 1
            continue
        j = i
        while j < n and not present[j]:
            j += 1
        if seen and not (j - i <= K and j < n):
            c += 1
        i = j
    return c


def _cache_path(seq_no, suffix):
    return C.sam_cache_dir() / f"s{seq_no}_{_model_name.split('/')[-1]}{suffix}.npz"


def _read_cache(path, folders, n, shape):
    z = np.load(path, allow_pickle=True)
    sam_raw = [{} for _ in range(n)]
    for f in folders:
        for i in range(n):
            if z[f"{f}__var"][i]:
                sam_raw[i][f] = np.unpackbits(z[f][i])[: shape[0] * shape[1]].reshape(shape).astype(bool)
    return sam_raw, z


def _write_cache(path, sam_raw, folders, mask_shape, **scalars):
    path.parent.mkdir(parents=True, exist_ok=True)
    pack = dict(scalars)
    for f in folders:
        pack[f] = np.array([np.packbits(r.get(f, np.zeros(mask_shape, bool)).ravel()) for r in sam_raw])
        pack[f"{f}__var"] = np.array([f in r for r in sam_raw])
    np.savez_compressed(path, **pack)


def _propagate(seq_no, names, prompt_raw, plan, folders):
    """plan: {klasör: prompt kareleri}. Her klasör ayrı bir SAM nesnesi; kimlik promptla gelir."""
    frames_dir = _jpeg_frames(seq_no, names)
    pred = _get_predictor()
    sam_raw = [{} for _ in names]
    with _inference_ctx():
        state = pred.init_state(video_path=str(frames_dir), offload_video_to_cpu=True)
        for k, f in enumerate(folders, start=1):
            for i in plan[f]:
                pred.add_new_points_or_box(state, frame_idx=i, obj_id=k, box=_box(prompt_raw[i][f]))
        for i, obj_ids, logits in pred.propagate_in_video(state):
            for j, k in enumerate(obj_ids):
                m = (logits[j, 0] > 0).cpu().numpy()
                if m.any():
                    sam_raw[i][folders[k - 1]] = _to_scaled(m)
        pred.reset_state(state)
    return sam_raw


def run(seq_no, K=0):
    """El aletlerine K toleranslı prompt planıyla SAM 2. K=0: her giriş ve yeniden girişte kutu.
    Dönüş: (sam_raw, gt_hands, gt_raw, names, n_prompt); sam_raw kare başına {klasör: ölçekli maske}."""
    gt_hands, gt_raw, names = load_gt_hands(seq_no)
    folders = sorted({f for r in gt_raw for f in r})
    shape = next(m.shape for r in gt_raw for m in r.values())
    plan = {f: prompt_frames([f in r for r in gt_raw], K) for f in folders}
    n_prompt = sum(len(v) for v in plan.values())
    if K and plan == {f: prompt_frames([f in r for r in gt_raw], 0) for f in folders}:
        print(f"sekans {seq_no}, K={K}: kısa kayboluş yok, K=0 maskeleri kullanıldı")
        return run(seq_no, 0)[:4] + (n_prompt,)

    cache = _cache_path(seq_no, f"_tol{K}" if K else "")
    if cache.exists():
        sam_raw, z = _read_cache(cache, folders, len(names), shape)
        print(f"sekans {seq_no}{f', K={K}' if K else ''}: önbellekten ({cache.name})")
        return sam_raw, gt_hands, gt_raw, names, int(z["n_prompt"])

    sam_raw = _propagate(seq_no, names, gt_raw, plan, folders)
    _write_cache(cache, sam_raw, folders, shape, shape=np.array(shape), n_prompt=n_prompt)
    print(f"sekans {seq_no}{f', K={K}' if K else ''}: {n_prompt} prompt, SAM 2 tamamlandı → {cache.name}")
    return sam_raw, gt_hands, gt_raw, names, n_prompt


def run_with_extras(seq_no, extras=("Other_labels",)):
    """run(K=0) ile aynı, ek olarak analiz dışı aletlere (ör. Other) de ayrı nesne olarak prompt verilir;
    SAM onları kendi nesnesi olarak tanıyınca el nesneleri onlarla birleşmez.
    Dönüş: (sam_raw, gt_hands, gt_raw, extra_raw, names, n_prompt_el, n_prompt_extra)."""
    seq = sequences()[seq_no]
    gt_hands, gt_raw, names = load_gt_hands(seq_no)
    shape = next(m.shape for r in gt_raw for m in r.values())
    extras = [e for e in extras if (seq / "ground_truth" / e).is_dir()]
    ex_raw = load_extra_masks(seq_no, names, extras, shape)
    prompt_raw = [{**g, **e} for g, e in zip(gt_raw, ex_raw)]
    folders = sorted({f for r in prompt_raw for f in r})

    cache = _cache_path(seq_no, "_ekstra")
    if cache.exists():
        sam_raw, z = _read_cache(cache, folders, len(names), shape)
        print(f"sekans {seq_no} (ek prompt): önbellekten ({cache.name})")
        return sam_raw, gt_hands, gt_raw, ex_raw, names, int(z["n_el"]), int(z["n_ekstra"])

    plan = {f: prompt_frames([f in r for r in prompt_raw], 0) for f in folders}
    n_ex = sum(len(plan[f]) for f in folders if f in extras)
    n_el = sum(len(plan[f]) for f in folders) - n_ex
    sam_raw = _propagate(seq_no, names, prompt_raw, plan, folders)
    _write_cache(cache, sam_raw, folders, shape, n_el=n_el, n_ekstra=n_ex)
    print(f"sekans {seq_no} (ek prompt): {n_el} el + {n_ex} ek prompt, SAM 2 tamamlandı → {cache.name}")
    return sam_raw, gt_hands, gt_raw, ex_raw, names, n_el, n_ex


def gate(sam_raw, gt_raw, K):
    """Çıkış işaretleme, K kare toleranslı: GT'de alet yokken SAM maskesi silinir; K kare ya da daha kısa,
    iki ucu kadrajda olan kayboluşlarda silinmez. GT'de hiç olmayan nesneler (ör. Other) tamamen düşer.
    Dönüş: (maskeler, çıkış işareti sayısı)."""
    n = len(gt_raw)
    out = [dict(r) for r in sam_raw]
    folders = sorted({f for r in gt_raw for f in r} | {f for r in sam_raw for f in r})
    n_exit = 0
    for f in folders:
        present = [f in gt_raw[i] for i in range(n)]
        i, seen = 0, False
        while i < n:
            if present[i]:
                seen, i = True, i + 1
                continue
            j = i
            while j < n and not present[j]:
                j += 1
            if not (seen and j - i <= K and j < n):
                for t in range(i, j):
                    out[t].pop(f, None)
                n_exit += seen
            i = j
    return out, n_exit


def hand_masks(sam_raw, arm):
    """SAM nesnelerinden el maskeleri: alet -> kol."""
    out = []
    for r in sam_raw:
        h = {"left": None, "right": None}
        for f, m in r.items():
            side = arm.get(f)
            if side in h:
                h[side] = m if h[side] is None else (h[side] | m)
        out.append(h)
    return out


def hand_pred(seq_no):
    """Temel protokol (K=0, giriş ve çıkış işaretli) el maskeleri. Dönüş: (pred, names, shape)."""
    sam_raw, _, gt_raw, names, _ = run(seq_no)
    gated, _ = gate(sam_raw, gt_raw, 0)
    shape = next(m.shape for r in gt_raw for m in r.values())
    return hand_masks(gated, arm_map(seq_no)), names, shape
