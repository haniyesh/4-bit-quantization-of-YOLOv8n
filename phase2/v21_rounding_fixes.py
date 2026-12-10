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
import hashlib
import random
import time
from pathlib import Path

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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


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
    data_yaml = Path(args.data).expanduser().resolve()
    with data_yaml.open() as f:
        y = pyyaml.safe_load(f)
    train_value = y.get("train")
    if train_value is None:
        raise SystemExit("data yaml has no train: key")
    dataset_root = Path(y.get("path", data_yaml.parent)).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = data_yaml.parent / dataset_root
    dataset_root = dataset_root.resolve()

    source = Path(train_value).expanduser()
    if not source.is_absolute():
        source = dataset_root / source
    source = source.resolve()
    if args.calib_dir:
        source = Path(args.calib_dir).expanduser().resolve()

    if source.is_file():
        files = []
        for line in source.read_text(encoding="utf-8").splitlines():
            entry = Path(line.strip()).expanduser()
            if not line.strip():
                continue
            files.append(str(entry if entry.is_absolute() else dataset_root / entry))
    elif source.is_dir():
        files = sorted(str(path) for path in source.rglob("*")
                       if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    else:
        files = []
    if not files:
        raise SystemExit(f"no calibration images found at {source}")
    rng = random.Random(seed)
    rng.shuffle(files)
    take = files[: args.calib_n]
    if len(take) < args.calib_n:
        raise SystemExit(
            f"requested {args.calib_n} calibration images, found only {len(take)} at {source}")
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


def capture_layer_inputs(capture_model, name, paths, crop, seed, device, micro=8):
    """FP32-model inputs to `conv`, stored as center-jitter crops (fp16, CPU)."""
    if not paths:
        raise ValueError(f"no calibration paths supplied for {name}")
    modules = dict(capture_model.named_modules())
    module_name = f"{name}.conv"
    if module_name not in modules or not isinstance(modules[module_name], nn.Conv2d):
        raise RuntimeError(f"capture model has no Conv2d at {module_name}")
    capture_conv = modules[module_name]
    store = []
    def save_input(_module, inputs, _output):
        if not inputs or inputs[0].ndim != 4:
            raise RuntimeError(f"unexpected activation input shape for {module_name}")
        store.append(_crop(inputs[0], crop, len(store), seed, name))

    handle = capture_conv.register_forward_hook(save_input)
    try:
        with torch.inference_mode():
            for i in range(0, len(paths), micro):
                batch = []
                for path in paths[i:i + micro]:
                    image = load_image(path, 640)
                    if image is None:
                        raise RuntimeError(f"failed to read calibration image: {path}")
                    batch.append(image)
                capture_model(torch.stack(batch).to(device))
    finally:
        handle.remove()
    if not store:
        raise RuntimeError(f"activation hook for {module_name} captured no inputs")
    activations = torch.cat(store, dim=0)
    if activations.shape[0] != len(paths) or activations.ndim != 4:
        raise RuntimeError(
            f"activation capture for {module_name} produced {tuple(activations.shape)} "
            f"for {len(paths)} images")
    return activations


def _crop(x, crop, idx, seed, name):
    """Deterministic jittered crop of each image's activation map -> (B,C,c,c) fp16 CPU."""
    B, C, H, W = x.shape
    c = min(crop, H, W)
    out = torch.empty((B, C, c, c), dtype=torch.float16)
    stable_name = int.from_bytes(
        hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest(), "big")
    for i in range(B):
        g = random.Random((seed * 1000003) ^ (idx * 7919) ^ stable_name ^ i)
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
        restore()
        capture_model = copy.deepcopy(y.model).float().eval()
        size_mb, size_all4 = size_report()
        for i, (n, c) in enumerate(names, 1):
            if arm == "c" and n in safety:
                with torch.no_grad():
                    c.weight.data.copy_(fake_quant_w(pristine[n].to(device), 8).to(c.weight.device))
                continue
            steps = 600 if drops.get(n, 0.0) >= 0.010 else 300
            X = capture_layer_inputs(
                capture_model, n, paths, crop=128, seed=seed, device=device)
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
