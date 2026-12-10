#!/usr/bin/env python3
"""
layer_damage_map.py — layer-wise W4A32 damage map (v21-pre analysis, 2026-11-07).

Question: which layers suffer the most from 4-bit weight quantization?

Method (sensitivity analysis, one pass per layer):
  - Baseline: full val2017 mAP50-95 of the FP32 model (measured in-run).
  - MODE one   : quantize ONLY layer i -> damage_i  = base - mAP_i
  - MODE leave : quantize ALL 44 layers EXCEPT i -> recovery_i = mAP_i - mAP_all
    (also prints the ALL-4bit sanity row, expected ~= PTQ collapse ~0.04)
  - MODE both  : run one then leave (two CSVs).

Quantizer = EXACT engine semantics (v17+ true-4-bit, Phase-1 scheme):
  - targets: ultralytics Conv blocks except stem (model.0) and the whole
    Detect head -> 44 wrapped convs on yolov8n (asserted).
  - per-output-channel scale = max|w| / 7, clamp scaled to [-8, 7], round,
    grid_shift (mu) = 0 (mu off), weights only (W4A32).
Extra diagnostics per layer: relative weight error ||w-Q(w)||/||w|| and the
clamp-saturation fraction (share of weights hitting the grid edge).

Output: layer_damage_<mode>.csv + sorted top-N printout. Judge = full val2017
via the training yaml's val split (house protocol).

Run (inside .thesisvenv, ~/master_thesis/phase2):
  python layer_damage_map.py --model yolov8n.pt --data ../coco_train20k.yaml --mode one
  python layer_damage_map.py --model yolov8n.pt --data ../coco_train20k.yaml --mode leave
"""
import argparse
import csv
import os
import time

import torch
import torch.nn as nn

EPS = 1e-9


def fake_quant_4bit(w, mu=0.0):
    """Engine-faithful forward: per-out-channel scale = max|w|/7, clamp [-8, 7], round."""
    qmin, qmax = -8, 7
    scale = (w.abs().amax(dim=(1, 2, 3), keepdim=True) / 7.0).clamp_min(EPS)
    scaled = w / scale + mu
    clamped = scaled.clamp(qmin, qmax)
    q = torch.round(clamped)
    return (q - mu) * scale, (clamped != scaled)


def target_convs(detection_model):
    """Phase-1 selection: Conv blocks except model.0 (stem) and Detect head."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--data", default="../coco_train20k.yaml")
    ap.add_argument("--mode", choices=["one", "leave", "both"], default="one")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    if not os.path.isfile(args.data):
        raise SystemExit(f"data yaml not found: {args.data}")

    from ultralytics import YOLO

    print(f"[damage] loading {args.model}", flush=True)
    y = YOLO(args.model)
    names = target_convs(y.model)
    print(f"[damage] target convs: {len(names)} (stem + Detect head excluded)", flush=True)
    assert len(names) == 44, f"expected 44 targets, got {len(names)} — model mismatch"

    convmap = dict(names)
    pristine = {n: c.weight.detach().clone() for n, c in names}

    satinfo = {}
    with torch.no_grad():
        for n, c in names:
            q, sat = fake_quant_4bit(pristine[n])
            rel = (q - pristine[n]).norm().item() / pristine[n].norm().item()
            satinfo[n] = (rel, sat.float().mean().item())

    def restore():
        with torch.no_grad():
            for n, c in names:
                c.weight.data.copy_(pristine[n])

    def quantize_layer(n):
        with torch.no_grad():
            q, _ = fake_quant_4bit(convmap[n].weight.data)
            convmap[n].weight.data.copy_(q)

    def val():
        r = y.val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                  device=args.device, verbose=False, plots=False)
        return float(r.box.map), float(r.box.map50)

    t0 = time.time()
    restore()
    print("[damage] baseline (FP32) val ...", flush=True)
    base_map, base50 = val()
    print(f"[damage] baseline mAP50-95 = {base_map:.4f} (mAP50 {base50:.4f})", flush=True)

    modes = ["one", "leave"] if args.mode == "both" else [args.mode]
    for mode in modes:
        rows = []
        if mode == "one":
            print(f"[damage] MODE one: quantize ONLY layer i ({len(names)} passes)", flush=True)
            for i, (n, _) in enumerate(names, 1):
                restore()
                quantize_layer(n)
                m, _ = val()
                rel, sat = satinfo[n]
                rows.append((n, rel, sat, m, base_map - m))
                print(f"  [{i:02d}/44] {n}: mAP50-95 {m:.4f}  drop {base_map - m:+.4f}", flush=True)
            header = ["layer", "weight_rel_err", "sat_frac", "map50_95", "drop_vs_fp32"]
        else:
            print(f"[damage] MODE leave: ALL quantized EXCEPT layer i ({len(names)} passes)", flush=True)
            for n, _ in names:
                quantize_layer(n)
            all_map, all50 = val()
            print(f"[damage] ALL-4bit sanity row: mAP50-95 = {all_map:.4f} (mAP50 {all50:.4f}) "
                  f"— expected ~= PTQ collapse", flush=True)
            for i, (n, _) in enumerate(names, 1):
                restore()
                for n2, _ in names:
                    if n2 != n:
                        quantize_layer(n2)
                m, _ = val()
                rel, sat = satinfo[n]
                rows.append((n, rel, sat, m, m - all_map))
                print(f"  [{i:02d}/44] {n}: mAP50-95 {m:.4f}  recovery {m - all_map:+.4f}", flush=True)
            header = ["layer", "weight_rel_err", "sat_frac", "map50_95", "recovery_vs_all4"]

        out = f"layer_damage_{mode}.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        rows.sort(key=lambda r: r[4], reverse=True)
        label = "DROP (worst first)" if mode == "one" else "RECOVERY (best first)"
        print(f"\n[damage] TOP-{args.top} by {label}  -> {out}", flush=True)
        for r in rows[:args.top]:
            print(f"  {r[0]:<28} rel_err={r[1]:.4f} sat={r[2]:.3f} mAP={r[3]:.4f} delta={r[4]:+.4f}", flush=True)

    restore()
    print(f"[damage] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
