#!/usr/bin/env python3
"""Fix category ids in an Ultralytics predictions.json so official COCO tools can score it.
Ultralytics wrote class_index + 1 (1..80); official COCO ids are 1..90 with gaps.
Maps ids BY CLASS NAME (data yaml -> GT file) and writes <name>_coco.json."""
import argparse
import json
import pathlib

import yaml


def build_map(data_yaml, gt_json):
    names = yaml.safe_load(open(data_yaml))["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    gt_ids = {c["name"]: c["id"] for c in json.load(open(gt_json))["categories"]}
    missing = [n for n in names.values() if n not in gt_ids]
    if missing:
        raise SystemExit(f"class names not found in GT categories: {missing}")
    return {int(i) + 1: gt_ids[n] for i, n in names.items()}


def remap(pred_path, gt_json, data_yaml, out_path=None):
    id_map = build_map(data_yaml, gt_json)
    preds = json.load(open(pred_path))
    ids = {p["category_id"] for p in preds}
    if ids and max(ids) > 80:
        print(f"[remap] {pred_path}: ids already exceed 80 -> already COCO ids, copying unchanged")
    else:
        for p in preds:
            p["category_id"] = id_map[p["category_id"]]
    out = pathlib.Path(out_path) if out_path else pathlib.Path(pred_path).with_name(
        pathlib.Path(pred_path).stem + "_coco.json")
    json.dump(preds, open(out, "w"))
    changed = sum(1 for k, v in id_map.items() if k != v)
    print(f"[remap] {len(preds)} detections, {changed} of {len(id_map)} class ids changed -> {out}")
    return str(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--data", default="coco_val.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    remap(a.pred, a.gt, a.data, a.out)
