#!/usr/bin/env python3
"""
v21_rounding_fixes.py — W4A32 rounding fixes (frozen spec: v21_design.md, 2026-11-08).

Arms (see design doc):
  b : 8-bit safety set (USER-APPROVED) — layers with drop>=0.010 in
      layer_damage_one.csv get W8 (scale=max|w|/127, clamp [-128,127], nearest),
      the remaining targets stay W4 nearest. Deterministic, 1 row.
  a : AdaRound-lite — all 44 targets W4, learned soft rounding h=sigmoid(alpha),
      per-layer optimization of ||W*X - Q_h(W)*X||^2 on calibration activations
      captured from the FP32 model (center-jitter crops), Adam lr=0.01,
      300 steps/layer (600 for drop>=0.010 layers), batch 64 images (micro-batches
      of 16 for memory), regularizer lambda*mean(1-|2h-1|), lambda 0->0.01 linear.
      Final: h binarized by round, frozen. Runs calib seeds 0,1,2 (3 rows).
  c : combined — safety layers W8 nearest, other layers AdaRound-lite (300 steps).
      calib seeds 0,1,2.
  all: b, then a (3 seeds), then c (3 seeds).

Grid (unchanged from house engine): per-out-channel scale = max|w|/7, levels [-8,7],
mu = 0. Judge: full val2017 via the training yaml (house protocol).

Calibration: seed-S sample of 256 images from the training yaml's train split.
Outputs: v21_results.csv + printed ruler verdict (bands frozen in the design doc).

Run (in .thesisvenv, ~/master_thesis/phase2):
  python v21_rounding_fixes.py --arm b
"""
import argparse
import copy
import csv
import glob
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-9
DEVICE_FALLBACK = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def fake_quant_w(w, bits):
    """Nearest-round fake quant, per-out-channel scale = max|w|/qmax (house grid)."""
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    scale = (w.abs().amax(dim=(1, 2, 3), keepdim=True) / float(qmax)).clamp_min(EPS)
    q = torch.round((w / scale).clamp(qmin, qmax))
    return q * scale


def target_convs(detection_model):
    """Phase-1 selection: Conv blocks except model.0 (stem) and the Detect head."""
    head_prefix = f"model.{len(detection_model.model) - 1}."
    out = []
    for name, module in detection_model.named_modules():
        if type(module).__name__ != "Conv":
            continue
        if name == "model.0" or name.startswith(head_prefix):
            continue
        conv = getattr(module, "conv", None)
        if isinstance(conv, nn.Conv2d):
            out.append((name, conv))
    return out


def load_damage(path):
    drops = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            drops[row["layer"]] = float(row["drop_vs_fp32"])
    return drops


def calib_paths(args, seed):
    """Seed-s sample of --calib-n images from the training yaml's train split."""
    import yaml as pyyaml
    with open(args.data) as f:
        y = pyyaml.safe_load(f)
    p = y.get("train")
    if p is None:
        raise SystemExit("data yaml has no train: key")
    base = os.path.dirname(os.path.abspath(args.data))
    files = []
    if str(p).endswith(".txt"):
        for cand in (p, os.path.join(base, p)):
            if os.path.isfile(cand):
                with open(cand) as fh:
                    files = [ln.strip() for ln in fh if ln.strip()]
                break
    else:
        for cand in (p, os.path.join(base, p), os.path.join(os.getcwd(), p)):
            if os.path.isdir(cand):
                files = sorted(glob.glob(os.path.join(cand, "**", "*.jpg"), recursive=True))
                if not files:
                    files = sorted(glob.glob(os.path.join(cand, "**", "*.jpeg"), recursive=True))
                if not files:
                    files = sorted(glob.glob(os.path.join(cand, "**", "*.png"), recursive=True))
                break
    if not files:
        raise SystemExit(f"no training images found from train: {p} — pass --calib-dir")
    rng = random.Random(seed)
    rng.shuffle(files)
    take = files[: args.calib_n]
    print(f"[v21] calibration: {len(take)} images (seed {seed}) from {len(files)} found", flush=True)
    return take


def load_image(path, imgsz):
    import cv2
    im = cv2.imread(path)
    if im is None:
        return None
    im = cv2.resize(im, (imgsz, imgsz))
    im = im[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return torch.from_numpy(im)


def capture_layer_inputs(capture_model, conv, name, paths, crop, seed, device, micro=8):
    """FP32-model inputs to `conv`, stored as center-jitter crops (fp16, CPU)."""
    store = []
    handle = conv.register_forward_hook(
        lambda mod, inp, out: store.append(_crop(inp[0], crop, len(store), seed, name))
    )
    with torch.no_grad():
        for i in range(0, len(paths), micro):
            batch = []
            for p in paths[i:i + micro]:
                t = load_image(p, 640)
                if t is not None:
                    batch.append(t)
            if batch:
                capture_model(torch.stack(batch).to(device))
    handle.remove()
    return torch.cat(store, dim=0) if store else None


def _crop(x, crop, idx, seed, name):
    """Deterministic jittered crop of each image's activation map -> (B,C,c,c) fp16 CPU."""
    B, C, H, W = x.shape
    c = min(crop, H, W)
    out = torch.empty((B, C, c, c), dtype=torch.float16)
    for i in range(B):
        g = random.Random((seed * 1000003) ^ (idx * 7919) ^ (hash(name) & 0xFFFF) ^ i)
        top = g.randint(0, max(0, H - c))
        left = g.randint(0, max(0, W - c))
        out[i] = x[i, :, top:top + c, left:left + c].detach().to("cpu", torch.float16)
    return out


def adaround_layer(conv, X, steps, device, micro=16, lr=0.01, lam_max=0.01, batch=64):
    """Frozen AdaRound-lite spec. X: (N,C,h,w) fp16 CPU captured from the FP32 model."""
    w = conv.weight.detach().to(device)
    s = (w.abs().amax(dim=(1, 2, 3), keepdim=True) / 7.0).clamp_min(EPS)
    k = torch.floor(w / s)
    alpha = nn.Parameter(torch.zeros_like(w))
    opt = torch.optim.Adam([alpha], lr=lr)
    N = X.shape[0]
    conv_args = dict(stride=conv.stride, padding=conv.padding, dilation=conv.dilation, groups=conv.groups)
    for t in range(steps):
        idx = torch.randperm(N)[:batch]
        opt.zero_grad()
        for j in range(0, len(idx), micro):
            ch = idx[j:j + micro]
            h = torch.sigmoid(alpha)
            q = (k + h).clamp(-8, 7) * s
            Xc = X[ch].to(device=device, dtype=torch.float32)
            y0 = F.conv2d(Xc, w, **conv_args)
            y1 = F.conv2d(Xc, q, **conv_args)
            loss = ((y0 - y1) ** 2).mean() * (len(ch) / float(batch))
            loss.backward()
        lam = lam_max * (t + 1) / steps
        reg = lam * (1.0 - (2 * torch.sigmoid(alpha) - 1).abs()).mean()
        reg.backward()
        opt.step()
    with torch.no_grad():
        h = (torch.sigmoid(alpha) >= 0.5).to(w.dtype)
        q = (k + h).clamp(-8, 7) * s
        conv.weight.data.copy_(q.to(conv.weight.device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["a", "b", "c", "all"], required=True)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--data", default="../coco_train20k.yaml")
    ap.add_argument("--damage-csv", default="layer_damage_one.csv")
    ap.add_argument("--calib-n", type=int, default=256)
    ap.add_argument("--calib-dir", default="")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    drops = load_damage(args.damage_csv)
    safety = sorted([n for n, d in drops.items() if d >= 0.010])
    print(f"[v21] safety set (drop >= 0.010): {len(safety)} layers: {safety}", flush=True)

    from ultralytics import YOLO
    print(f"[v21] loading {args.model}", flush=True)
    y = YOLO(args.model)
    names = target_convs(y.model)
    assert len(names) == 44, f"expected 44 targets, got {len(names)}"
    convmap = dict(names)
    pristine = {n: c.weight.detach().clone() for n, c in names}
    y.model.to(device).eval()

    def restore():
        with torch.no_grad():
            for n, c in names:
                c.weight.data.copy_(pristine[n].to(c.weight.device))

    def evaluate():
        r = y.val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                  device=args.device, verbose=False, plots=False)
        return float(r.box.map), float(r.box.map50)

    def size_report():
        b4 = sum(pristine[n].numel() for n, _ in names if n not in safety)
        b8 = sum(pristine[n].numel() for n, _ in names if n in safety)
        return (b4 * 0.5 + b8 * 1.0) / 1e6, (sum(pristine[n].numel() for n, _ in names) * 0.5) / 1e6

    t0 = time.time()
    restore()
    print("[v21] baseline (FP32) val ...", flush=True)
    base, base50 = evaluate()
    print(f"[v21] baseline mAP50-95 = {base:.4f} (mAP50 {base50:.4f})", flush=True)

    results = []

    def record(arm, seed, m, m50, size_mb, size_all4):
        results.append((arm, seed, m, m50, size_mb))
        print(f"[v21] RESULT arm={arm} calib_seed={seed} mAP50-95={m:.4f} mAP50={m50:.4f} "
              f"size={size_mb:.3f}MB (all-4 would be {size_all4:.3f}MB)", flush=True)

    def run_arm_b():
        size_mb, size_all4 = size_report()
        restore()
        with torch.no_grad():
            for n, c in names:
                c.weight.data.copy_(fake_quant_w(pristine[n].to(device), 8 if n in safety else 4).to(c.weight.device))
        m, m50 = evaluate()
        record("b", "-", m, m50, size_mb, size_all4)

    def run_arm_adaround(arm, seed):
        set_seed(seed)
        paths = calib_paths(args, seed)
        if args.calib_dir:
            paths = sorted(glob.glob(os.path.join(args.calib_dir, "**", "*.jpg"), recursive=True))
            random.Random(seed).shuffle(paths)
            paths = paths[: args.calib_n]
        capture_model = copy.deepcopy(y.model).eval()
        restore()
        size_mb, size_all4 = size_report()
        for i, (n, c) in enumerate(names, 1):
            if arm == "c" and n in safety:
                with torch.no_grad():
                    c.weight.data.copy_(fake_quant_w(pristine[n].to(device), 8).to(c.weight.device))
                continue
            steps = 600 if drops.get(n, 0.0) >= 0.010 else 300
            X = capture_layer_inputs(capture_model, c, n, paths, crop=128, seed=seed, device=device)
            if X is None:
                print(f"[v21]   !! no capture for {n}, leaving nearest", flush=True)
                with torch.no_grad():
                    c.weight.data.copy_(fake_quant_w(pristine[n].to(device), 4).to(c.weight.device))
                continue
            adaround_layer(c, X, steps, device)
            del X
            print(f"  [{i:02d}/44] {n}: adarounded ({steps} steps)", flush=True)
        del capture_model
        m, m50 = evaluate()
        record(arm, seed, m, m50, size_mb, size_all4)

    arms = ["b", "a", "c"] if args.arm == "all" else [args.arm]
    for arm in arms:
        if arm == "b":
            run_arm_b()
        else:
            for seed in (0, 1, 2):
                run_arm_adaround(arm, seed)

    with open("v21_results.csv", "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["arm", "calib_seed", "map50_95", "map50", "size_mb"])
        for r in results:
            w.writerow(r)

    best = max((r[2] for r in results if isinstance(r[2], float)), default=0.0)
    band = ("MAJOR (>=0.315)" if best >= 0.315 else
            "STRONG (>=0.25)" if best >= 0.25 else
            "PARTIAL (>=0.15)" if best >= 0.15 else
            "KILL (<=0.10)" if best <= 0.10 else "mid")
    print(f"[v21] best arm mAP50-95 = {best:.4f} -> band: {band}  (rulers: 0.315/0.25/0.15/0.10)", flush=True)
    print(f"[v21] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
