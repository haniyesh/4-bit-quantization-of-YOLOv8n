#!/usr/bin/env python3
"""fit_kd_reliability.py — v20 reliability map fitting (eval-only, no training).

Pre-registered idea (user, 2026-11-05): local teacher reliability measured on a
held-out train slice at IoU 0.5/0.75, low-param monotone map, NO learnable
weighting net. This tool produces the FROZEN knot table (xs, ys) that the engine
consumes via --kd-reliability-map.

Modes
-----
synthetic : instantly write test maps (no GPU, no GDINO) for the smoke suite:
              kd_map_synthetic_const.npz    (constant 0.5 — engine must treat as INERT)
              kd_map_synthetic_varying.npz  (monotone ramp 0.15 -> 0.95)
fit       : the real map. Steps:
            1. resolve the yaml's train split (same function as gdino_precache.py);
            2. sample a held-out slice (--slice-size, --seed);
            3. run Grounding DINO on the slice (same 800x800 protocol as the cache);
            4. match teacher boxes to GT label boxes at IoU 0.5 AND 0.75
               (per image, per class, greedy by score) -> reliability target
               y_i = sum(matched scores) / sum(all scores), ybar = (y05 + y075)/2;
            5. feature m_i = max softmax(cache logits row) — the SAME feature the
               engine computes live from the teacher cache;
            6. weighted isotonic regression (PAVA) of ybar on m -> monotone knots;
            7. save npz {xs, ys, meta...}.

Usage (synthetic): python fit_kd_reliability.py --mode synthetic
Usage (real map) : python fit_kd_reliability.py --mode fit --data ../coco_train20k.yaml \
                       --cache gdino_cache_train.npz --out kd_reliability_map.npz
"""
import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import yaml


# ----------------------------------------------------------------------------
# Dataset resolution — copied verbatim from gdino_precache.py (proven in prod)
# ----------------------------------------------------------------------------
def yaml_train_images(data_yaml):
    """Absolute image paths of the yaml's train split (mirrors ultralytics resolution)."""
    with open(data_yaml) as handle:
        cfg = yaml.safe_load(handle)
    root = Path(cfg.get("path") or "").expanduser()
    train = cfg.get("train")
    entries = list(train) if isinstance(train, (list, tuple)) else [train]
    files = []
    for entry in entries:
        candidate = Path(str(entry)).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.is_dir():
            files.extend(sorted(str(p) for p in candidate.iterdir()
                                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}))
        elif candidate.suffix.lower() == ".txt":
            with open(candidate) as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    item = Path(line).expanduser()
                    files.append(str(item if item.is_absolute() else root / item))
        else:
            raise FileNotFoundError(f"train entry not found: {candidate}")
    return [os.path.normpath(f) for f in files], cfg


def label_path_for(image_path):
    """Ultralytics convention: /images/ -> /labels/, suffix .txt."""
    p = image_path.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
    return os.path.splitext(p)[0] + ".txt"


def read_yolo_labels(label_path, n_classes):
    """-> list of (cls, [x1, y1, x2, y2]) in NORMALIZED coords, or None if missing."""
    if not os.path.isfile(label_path):
        return None
    boxes = []
    with open(label_path) as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
            if not 0 <= cls < n_classes:
                continue
            boxes.append((cls, [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
    return boxes


def iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    return inter / max(area_a + area_b - inter, 1e-12)


def match_reliability(dets, gts, iou_thr):
    """Score-weighted precision-like reliability of the teacher's detections.

    dets: [(cls, score, [x1,y1,x2,y2])]  gts: [(cls, [x1,y1,x2,y2])]
    Greedy matching by score, same class only. -> y in [0, 1] or None (no dets).
    """
    if not dets:
        return None
    used = [False] * len(gts)
    matched = 0.0
    total = 0.0
    for cls, score, box in sorted(dets, key=lambda d: -d[1]):
        total += score
        best_iou, best_j = 0.0, -1
        for j, (gcls, gbox) in enumerate(gts):
            if used[j] or gcls != cls:
                continue
            v = iou_xyxy(box, gbox)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= iou_thr:
            used[best_j] = True
            matched += score
    return matched / max(total, 1e-12)


def pava_knots(m, y, w):
    """Weighted isotonic regression (non-decreasing), returns knot xs (block
    centres) and ys (block values). Low-param and monotone by construction."""
    order = np.argsort(m, kind="stable")
    ms, ys, ws = m[order], y[order], w[order]
    vals, wts, cnts, sums = [], [], [], []
    for i in range(len(ys)):
        v, ww, c, sm = float(ys[i]), float(ws[i]), 1, float(ms[i])
        while vals and vals[-1] > v:
            v0, w0, c0, sm0 = vals.pop(), wts.pop(), cnts.pop(), sums.pop()
            v = (v0 * w0 + v * ww) / (w0 + ww)
            ww = w0 + ww
            c = c0 + c
            sm = sm0 + sm
        vals.append(v); wts.append(ww); cnts.append(c); sums.append(sm)
    xs = np.array([sm / c for sm, c in zip(sums, cnts)], dtype=np.float64)
    ys_out = np.array(vals, dtype=np.float64)
    if xs.size >= 2:  # guard strictly increasing
        for i in range(1, xs.size):
            if xs[i] <= xs[i - 1]:
                xs[i] = xs[i - 1] + 1e-6
    return xs, ys_out, len(vals)


# ----------------------------------------------------------------------------
def mode_synthetic():
    const = dict(xs=np.array([0.0, 1.0]), ys=np.array([0.5, 0.5]))
    np.savez("kd_map_synthetic_const.npz", xs=const["xs"], ys=const["ys"])
    ramp = dict(xs=np.linspace(0.0, 1.0, 9),
                ys=np.linspace(0.15, 0.95, 9))
    np.savez("kd_map_synthetic_varying.npz", xs=ramp["xs"], ys=ramp["ys"])
    print("[fit] synthetic maps written: kd_map_synthetic_const.npz (constant 0.5) "
          "kd_map_synthetic_varying.npz (ramp 0.15->0.95)", flush=True)


def mode_fit(args):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    files, cfg = yaml_train_images(args.data)
    names = cfg.get("names")
    class_names = list(names.values()) if isinstance(names, dict) else list(names)
    n_classes = len(class_names)
    lower_names = [str(n).lower() for n in class_names]
    print(f"[fit] {len(files)} train images, {n_classes} classes", flush=True)

    # cache alignment by basename (the engine's proven lookup method)
    cache = np.load(args.cache)
    logits = cache["logits"]
    row_of = {}
    for i, p in enumerate(cache["paths"]):
        row_of.setdefault(os.path.basename(str(p)), i)
    if logits.shape[0] != len(files):
        print(f"[fit] WARNING cache rows {logits.shape[0]} != files {len(files)}",
              flush=True)

    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(files))
    rng.shuffle(idx)
    slice_idx = idx[:args.slice_size] if args.slice_size else idx
    print(f"[fit] slice = {len(slice_idx)} images (seed {args.seed}); "
          f"held out from the FIT only — the training set stays the 20k protocol set",
          flush=True)

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model)
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    chunks = [class_names[i:i + args.prompt_chunk] for i in range(0, n_classes, args.prompt_chunk)]
    prompts = [". ".join(chunk) + "." for chunk in chunks]
    chunk_of_class = [ci for ci, chunk in enumerate(chunks) for _ in chunk]

    feats, y05s, y075s, wts = [], [], [], []
    n_no_label = n_no_det = 0
    started = time.time()
    todo = list(slice_idx)
    for start in range(0, len(todo), args.batch):
        batch_idx = todo[start:start + args.batch]
        images, dets_per_image = [], []
        for j in batch_idx:
            with Image.open(files[j]) as pil_image:
                images.append(pil_image.convert("RGB").resize((800, 800)))
            dets_per_image.append([])
        with torch.no_grad():
            for chunk_index, prompt in enumerate(prompts):
                inputs = processor(images=images, text=[prompt] * len(images),
                                   do_resize=False, return_tensors="pt").to(device)
                if device != "cpu":
                    with torch.autocast("cuda", dtype=torch.float16):
                        outputs = model(**inputs)
                else:
                    outputs = model(**inputs)
                results = processor.post_process_grounded_object_detection(
                    outputs, inputs["input_ids"],
                    threshold=args.threshold, text_threshold=args.text_threshold,
                    target_sizes=[img.size[::-1] for img in images])
                for image_index, result in enumerate(results):
                    labels = result.get("text_labels", result.get("labels"))
                    boxes = result["boxes"].tolist()
                    for label, score, box in zip(labels, result["scores"].tolist(), boxes):
                        key = " ".join(str(label).strip().lower().split())
                        cls = lower_names.index(key) if key in lower_names else None
                        if cls is None:
                            for candidate_index, name in enumerate(lower_names):
                                if name in key or key in name:
                                    cls = candidate_index
                                    break
                        if cls is None or chunk_of_class[cls] != chunk_index:
                            continue
                        dets_per_image[image_index].append(
                            (cls, float(score),
                             [box[0] / 800.0, box[1] / 800.0, box[2] / 800.0, box[3] / 800.0]))
        for image_index, j in enumerate(batch_idx):
            gts = read_yolo_labels(label_path_for(files[j]), n_classes)
            if gts is None:
                n_no_label += 1
                continue
            dets = dets_per_image[image_index]
            y05 = match_reliability(dets, gts, 0.5)
            y075 = match_reliability(dets, gts, 0.75)
            if y05 is None or y075 is None:
                n_no_det += 1
                continue
            base = os.path.basename(files[j])
            row = row_of.get(base)
            if row is None:
                raise KeyError(f"image not in cache paths: {base}")
            m = float(np.exp(logits[row] - logits[row].max()).max()
                      / np.exp(logits[row] - logits[row].max()).sum())  # max softmax
            total_score = sum(d[1] for d in dets)
            feats.append(m); y05s.append(y05); y075s.append(y075)
            wts.append(total_score + 1e-6)
        done = start + len(batch_idx)
        if device != "cpu" and done % 1000 == 0:
            torch.cuda.empty_cache()
        if (start // args.batch) % 25 == 0:
            rate = done / max(time.time() - started, 1e-6)
            print(f"[fit] {done}/{len(todo)} ({rate:.1f} img/s)", flush=True)

    if len(feats) < 50:
        raise SystemExit(f"too few usable slice images ({len(feats)}) — check labels/cache")
    m_arr = np.array(feats)
    ybar = (np.array(y05s) + np.array(y075s)) / 2.0
    w_arr = np.array(wts)
    xs, ys, n_blocks = pava_knots(m_arr, ybar, w_arr)
    np.savez(args.out, xs=xs, ys=ys,
             ybar_mean=np.array([float(ybar.mean())]),
             y05_mean=np.array([float(np.mean(y05s))]),
             y075_mean=np.array([float(np.mean(y075s))]),
             n_images=np.array([len(feats)]),
             n_blocks=np.array([n_blocks]),
             slice_seed=np.array([args.seed]),
             slice_size=np.array([len(slice_idx)]))
    print(f"[fit] MAP SAVED {args.out}: {n_blocks} knots over m in "
          f"[{xs.min():.3f}, {xs.max():.3f}], y in [{ys.min():.3f}, {ys.max():.3f}]",
          flush=True)
    print(f"[fit] slice stats: n={len(feats)} ybar_mean={ybar.mean():.3f} "
          f"y05={np.mean(y05s):.3f} y075={np.mean(y075s):.3f} "
          f"no_label={n_no_label} no_det={n_no_det}", flush=True)
    print(f"[fit] knots: xs={np.round(xs, 4).tolist()}", flush=True)
    print(f"[fit] knots: ys={np.round(ys, 4).tolist()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="v20 KD reliability map fitting")
    parser.add_argument("--mode", choices=["synthetic", "fit"], required=True)
    parser.add_argument("--data", default="../coco_train20k.yaml")
    parser.add_argument("--cache", default="gdino_cache_train.npz")
    parser.add_argument("--out", default="kd_reliability_map.npz")
    parser.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--device", default="0")
    parser.add_argument("--slice-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--prompt-chunk", type=int, default=40)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--text-threshold", type=float, default=0.2)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    if args.mode == "synthetic":
        mode_synthetic()
    else:
        mode_fit(args)


if __name__ == "__main__":
    main()
