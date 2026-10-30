#!/usr/bin/env python3
"""W4A32 weight-only PTQ for YOLOv8 on COCO val2017 (Phase 1, rows 5-6).

Port of the OCTMNIST pilot quantizer (master_thesis/phase1/int4_quant.py)
to a detection model. Equivalence contract, checked line-by-line against
the pilot module on 2026-10-21:
  * signed 4-bit levels -8..7                 = quantization_level_range(4)
  * per-output-channel symmetric scale,
    scale = (max|w_c| / 7).clamp_min(1e-8)    = fake_quantize_weight()
  * torch.round (banker's rounding)           = RoundWithStraightThroughGradient.forward
  * pilot's clip-before-round is a no-op by construction (the scale comes
    from the same channel's max), so round-then-clamp is mathematically
    identical here.
  * MB = decimal 1e6 bytes; one FP32 scale (4 B) stored per output channel
                                                = estimate_stored_size_megabytes()
Deliberate differences from the pilot:
  * PTQ, not QAT: weights are patched ONCE (frozen QDQ) and then evaluated.
    The straight-through / mu-leak backward only matters for training;
    Phase 2 QAT reuses the pilot's RoundWithStraightThroughGradient as-is.
  * BatchNorm is fused into the convs before quantization (the pilot kept
    BN separate and counted its buffers in the stored size).
  * Layer selection via --scheme:
      pilot : skip the first conv + the Detect-head convs
              (exact replication of apply_weight_quantization's exclusions)
      all   : quantize every Conv2d (aggressive Krishnamoorthi-style variant)

Pure PTQ: data-free and deterministic (scales come from the weights), so
this row has NO calibration seeds -- unlike INT8-TRT.

Honesty (protocol rule V4-5): fake-quant -> FP32 compute, ANALYTIC size,
no speed claim from this script.

Usage
-----
  python phase1/w4a32_quant.py --model yolov8s.pt --data coco_val.yaml
  python phase1/w4a32_quant.py --model yolov8n.pt --data coco_val.yaml
  python phase1/w4a32_quant.py --model yolov8n.pt --data coco_val.yaml --scheme all
"""
import argparse
import json
import pathlib

import torch
from ultralytics import YOLO

EPS = 1e-8          # scale_epsilon from the pilot config
SCALE_BYTES = 4     # one FP32 scale per output channel (pilot convention)
MB = 1_000_000      # decimal megabytes -- state this unit in the thesis


def mse_scale(flat, scale_max, lowest, highest, n_grid=71, low=0.3):
    """Per-channel scale that minimises the mean squared quantization error.

    Tries scale_max * f for f in [low, 1.0] (f = 1.0 is the max|w|/7 baseline, so the
    result is never worse than it on weight MSE) and keeps the best f per channel.
    Smaller f = shorter 'ruler': less rounding error for most weights, a few outliers clipped.
    """
    best_scale = scale_max.clone()
    best_err = torch.full_like(scale_max, float("inf"))
    for f in torch.linspace(low, 1.0, n_grid).tolist():
        s = (scale_max * f).clamp_min(EPS)
        q = torch.round(flat / s).clamp(lowest, highest) * s
        err = ((flat - q) ** 2).mean(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, s, best_scale)
    return best_scale


def qdq_weight(w: torch.Tensor, bits: int = 4, scale_mode: str = "max"):
    """Per-output-channel symmetric fake quantization; formula identical to the pilot."""
    lowest, highest = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1    # (-8, 7) for 4-bit
    flat = w.detach().float().flatten(1)                         # [out_channels, -1]
    amax = flat.abs().amax(dim=1, keepdim=True)
    scale = (amax / highest).clamp_min(EPS)                      # pilot's exact order
    if scale_mode == "mse":
        scale = mse_scale(flat, scale, lowest, highest)
    q = torch.round(flat / scale).clamp(lowest, highest)
    deq = (q * scale).view_as(w)
    distinct = int((q.max() - q.min() + 1).item())
    return deq.to(w.dtype), scale.numel(), distinct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. yolov8s.pt")
    ap.add_argument("--data", default="coco_val.yaml")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--scheme", choices=["pilot", "all"], default="pilot",
                    help="pilot = skip first conv + Detect head (OCTMNIST recipe); "
                         "all = quantize every Conv2d (sensitivity variant)")
    ap.add_argument("--scale", choices=["max", "mse"], default="max",
                    help="max = max|w|/7 per channel (pilot); mse = per-channel MSE-optimal scale")
    ap.add_argument("--out", default=None, help="where to save the patched .pt")
    args = ap.parse_args()

    y = YOLO(args.model)
    y.model.fuse(verbose=False)   # Conv+BN -> plain Conv2d (BN absorbed)
    y.model.eval()

    excluded_ids = set()
    if args.scheme == "pilot":
        for block in (y.model.model[0], y.model.model[-1]):   # first conv, Detect head
            for m in block.modules():
                if isinstance(m, torch.nn.Conv2d):
                    excluded_ids.add(id(m.weight))

    n_quant = n_skip = q_numel = scale_count = max_levels = 0
    quantized_ids, skipped_names = set(), []
    for name, module in y.model.named_modules():
        if not isinstance(module, torch.nn.Conv2d):
            continue
        if id(module.weight) in excluded_ids:
            n_skip += 1
            skipped_names.append(name)
            continue
        deq, n_scales, distinct = qdq_weight(module.weight, bits=args.bits, scale_mode=args.scale)
        # QDQ sanity: a b-bit layer holds at most 2**b distinct values
        assert distinct <= 2 ** args.bits, f"{name} produced {distinct} levels"
        module.weight.data = deq
        quantized_ids.add(id(module.weight))
        n_quant += 1
        q_numel += deq.numel()
        scale_count += n_scales
        max_levels = max(max_levels, distinct)
    if n_quant == 0:
        raise ValueError("no Conv2d was quantized; refusing to evaluate an "
                         "unquantized model under a quantized label")

    # Analytic stored size -- pilot's estimate_stored_size_megabytes semantics:
    # quantized weights at bits/8, one FP32 scale per output channel,
    # every other parameter and buffer at its real dtype size.
    q_bytes = q_numel * args.bits / 8 + scale_count * SCALE_BYTES
    other_bytes = sum(p.numel() * p.element_size()
                      for p in y.model.parameters() if id(p) not in quantized_ids)
    buf_bytes = sum(b.numel() * b.element_size() for b in y.model.buffers())
    size_q = (q_bytes + other_bytes + buf_bytes) / MB
    fp32_bytes = sum(p.numel() * p.element_size()
                     for p in y.model.parameters()) + buf_bytes
    size_fp32 = fp32_bytes / MB

    print(f"[w4a32] scheme={args.scheme}: quantized {n_quant} conv layers "
          f"(max {max_levels} distinct levels in one layer <= {2 ** args.bits}); "
          f"skipped {n_skip}: {', '.join(skipped_names[:6])}"
          f"{' ...' if n_skip > 6 else ''}")
    print(f"[w4a32] ANALYTIC size: FP32 {size_fp32:.2f} MB -> W{args.bits} "
          f"{size_q:.2f} MB ({size_fp32 / size_q:.2f}x); MB = 1e6 bytes")

    # Standard Ultralytics val; save_json=True writes predictions.json
    # (raw material for the detection-ECE harness) and triggers the full
    # 12-line COCOeval incl. AP @[ area=small/medium/large ].
    results = y.val(data=args.data, save_json=True, plots=False)
    box = results.box
    # Tell the operator exactly which run folder holds predictions.json, so the
    # ECE harness can be pointed at it with an explicit, collision-free label
    # (args.yaml here would say model=yolov8x.pt, same as the FP32 row).
    print(f"[w4a32] predictions.json for the ECE harness -> "
          f"{pathlib.Path(results.save_dir) / 'predictions.json'}")

    summary = {
        "model": args.model,
        "bits": args.bits,
        "scheme": args.scheme,
        "scale": args.scale,
        "mAP50-95": round(float(box.map), 4),
        "mAP50": round(float(box.map50), 4),
        "P": round(float(box.mp), 4),
        "R": round(float(box.mr), 4),
        "size_fp32_mb": round(size_fp32, 2),
        "size_quant_mb": round(size_q, 2),
        "n_quant_layers": n_quant,
        "n_skipped_layers": n_skip,
        "note": "fake-quant W4A32: FP32 compute, analytic size, no speed claim",
    }
    print("[w4a32] LEDGER-ROW " + json.dumps(summary))

    out = args.out or str(
        pathlib.Path(args.model).with_suffix(f".w{args.bits}a32_{args.scheme}_{args.scale}.pt"))
    try:
        y.model.save(out)
        print(f"[w4a32] patched weights saved -> {out}")
    except Exception as e:  # saving is a nice-to-have, not part of the row
        print(f"[w4a32] WARNING: could not save patched .pt ({e}); the row above "
              f"is fully reproducible from this script alone (deterministic PTQ)")


if __name__ == "__main__":
    main()
