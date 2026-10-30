#!/usr/bin/env python3
"""Validate one checkpoint on COCO val2017 with save_json, for the ECE harness."""
import argparse
import json
import pathlib
import sys

import __main__

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import qat_engine_v17 as engine  # noqa: E402

for _name in dir(engine):
    if not _name.startswith("__") and not hasattr(__main__, _name):
        setattr(__main__, _name, getattr(engine, _name))

from ultralytics import YOLO  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--data", default="coco_val.yaml")
ap.add_argument("--gt", default=None)
ap.add_argument("--batch", type=int, default=16)
args = ap.parse_args()

model = YOLO(args.ckpt)
results = model.val(data=args.data, save_json=True, plots=False, batch=args.batch,
                    name=f"ece_{args.label}", verbose=False)
pred = pathlib.Path(results.save_dir) / "predictions.json"
row = {"label": args.label, "ckpt": args.ckpt,
       "mAP50-95": round(float(results.box.map), 4),
       "mAP50": round(float(results.box.map50), 4),
       "pred": str(pred)}

if args.gt:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(args.gt)
    ev = COCOeval(gt, gt.loadRes(str(pred)), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    row["coco_AP"] = round(float(ev.stats[0]), 4)
    row["AP_small"] = round(float(ev.stats[3]), 4)
    row["AP_medium"] = round(float(ev.stats[4]), 4)
    row["AP_large"] = round(float(ev.stats[5]), 4)

print("[eval] LEDGER-ROW " + json.dumps(row), flush=True)
