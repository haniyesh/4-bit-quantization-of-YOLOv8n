#!/usr/bin/env python3
"""One-command evaluation: mAP, AP by object size, and detection ECE -> results_ece.csv."""
import argparse
import csv
import glob
import json
import os
import pathlib
import sys

import __main__
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase2"))
sys.path.insert(0, str(ROOT / "phase1"))
import qat_engine_v17 as engine  # noqa: E402

for _name in dir(engine):
    if not _name.startswith("__") and not hasattr(__main__, _name):
        setattr(__main__, _name, getattr(engine, _name))

from ultralytics import YOLO  # noqa: E402
from remap_pred_ids import remap  # noqa: E402
import detection_ece  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--data", default="coco_val.yaml")
ap.add_argument("--gt", required=True)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--iou", type=float, default=0.5)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--out", default="results_ece.csv")
args = ap.parse_args()

results = YOLO(args.ckpt).val(data=args.data, save_json=True, plots=False,
                              batch=args.batch, name=f"eval_{args.label}", verbose=False)
pred = remap(str(pathlib.Path(results.save_dir) / "predictions.json"), args.gt, args.data)

from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402
gt = COCO(args.gt)
ev = COCOeval(gt, gt.loadRes(pred), "bbox")
ev.evaluate(); ev.accumulate(); ev.summarize()

scores, tps, n_gt = detection_ece.collect_scores_labels(args.gt, pred, args.iou, 100000)
ece_all, _, n_all = detection_ece.ece_bins(scores, tps)
mask = scores >= args.conf
ece_c, _, n_c = detection_ece.ece_bins(scores[mask], tps[mask])

row = {
    "label": args.label, "ckpt": args.ckpt,
    "mAP50-95_ultra": round(float(results.box.map), 4),
    "AP_coco": round(float(ev.stats[0]), 4), "AP50": round(float(ev.stats[1]), 4),
    "AP_small": round(float(ev.stats[3]), 4), "AP_medium": round(float(ev.stats[4]), 4),
    "AP_large": round(float(ev.stats[5]), 4),
    "ECE_at_conf": round(float(ece_c), 4), "n_at_conf": int(n_c),
    "precision_at_conf": round(float(tps[mask].mean()), 4) if n_c else None,
    "mean_conf_at_conf": round(float(scores[mask].mean()), 4) if n_c else None,
    "signed_gap": round(float(tps[mask].mean() - scores[mask].mean()), 4) if n_c else None,
    "ECE_all": round(float(ece_all), 4), "n_all": int(n_all),
}
print("\n[full_eval] LEDGER-ROW " + json.dumps(row), flush=True)
if abs(row["AP_coco"] - row["mAP50-95_ultra"]) > 0.02:
    print("[full_eval] WARNING: COCO AP and Ultralytics mAP disagree by > 0.02 -- check before using")

new = not pathlib.Path(args.out).exists()
with open(args.out, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(row.keys()))
    if new:
        w.writeheader()
    w.writerow(row)
print(f"[full_eval] appended to {args.out}")
