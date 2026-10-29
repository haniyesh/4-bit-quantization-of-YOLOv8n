#!/usr/bin/env python3
"""Ladder evaluation: AP_small (+medium/large) and predictions.json for the six
ablation-ladder checkpoints, all on the FULL COCO val2017.

One prediction pass per house:
  1. Load best.pt. The checkpoints pickle custom classes from the QAT engine
     (fake-quant conv wrappers, head-stasher hook, KD loss wrapper, frozen CLIP
     teacher). Pickle recorded them under the module name "__main__" because
     the engine runs as a script, so this eval script first imports the engine
     as a normal module and aliases every attribute onto its OWN __main__.
     After that, YOLO(best.pt) unpickles cleanly.
  2. model.val(save_json=True) -> standard `all` metrics + predictions.json
     (ultralytics maps class indices to official COCO category ids for the
     JSON, so it is directly comparable with instances_val2017.json).
  3. Official COCOeval (pycocotools or faster-coco-eval, same version armor as
     detection_ece.py) -> overall mAP sanity + AP_small / AP_medium / AP_large
     from eval["precision"] area-range index 1 / 2 / 3 (area < 32^2 = small,
     the standard COCO definition — same as the Phase-1 AP_s column).
  4. Prints one machine-readable line per house:  LEDGER-ROW-LADDER-EVAL {...}

ECE is NOT computed here: run the proven phase1/detection_ece.py on each
predictions.json afterwards (the launch block chains that automatically).
"""
import argparse
import importlib
import importlib.util
import json
import pathlib
import sys
import traceback

import numpy as np

# ---------------------------------------------------------------------------
# Ordered ladder: house label -> checkpoint (relative to ~/master_thesis)
HOUSES = {
    "A_CE_only":             "runs/qat/pilot_n_kd0_mu0_s0/weights/best.pt",
    "B_CE_mu":               "runs/qat/ladder_n_ce_mu1_s0/weights/best.pt",
    "C_CE_DKL":              "runs/qat/ladder_n_ce_dkl_mu0_s0/weights/best.pt",
    "D_CE_DKL_mu":           "runs/qat/ladder_n_ce_dkl_mu1_s0/weights/best.pt",
    "E_CE_DKL_SDKL_gated":   "runs/qat/ladder_n_ce_dkl_sdkl_mu0_s0/weights/best.pt",
    "F_full_method":         "runs/qat/pilot_n_kd1_mu1_s0/weights/best.pt",
}


def alias_engine_onto_main(engine_path):
    """Import the QAT engine as a module and copy its attributes onto __main__.

    Pickle resolves custom classes by (module, qualname); checkpoints saved by
    `python phase2/qat_w4a32_quant.py ...` recorded module "__main__". Aliasing
    makes THIS script's __main__ able to answer those lookups.
    """
    spec = importlib.util.spec_from_file_location("qat_engine", engine_path)
    engine = importlib.util.module_from_spec(spec)
    sys.modules["qat_engine"] = engine
    spec.loader.exec_module(engine)          # main() is __name__-guarded: safe
    import __main__
    count = 0
    for name in dir(engine):
        if name.startswith("__"):
            continue
        setattr(__main__, name, getattr(engine, name))
        count += 1
    print(f"[eval] aliased {count} engine attributes onto __main__ "
          f"(so pickled fake-quant/teacher/hook classes resolve)")


# ---------------------------------------------------------------------------
# COCO / COCOeval discovery — same version armor as phase1/detection_ece.py
def find_coco_class():
    for module_name in ("pycocotools.coco", "faster_coco_eval",
                        "faster_coco_eval.core", "faster_coco_eval.core.coco"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        coco_cls = getattr(module, "COCO", None)
        if coco_cls is not None:
            print(f"[eval] COCO class from {module_name}")
            return coco_cls
    raise ImportError("no COCO class found (pycocotools / faster_coco_eval)")


def cocoeval_candidates():
    out = []
    for module_name in ("pycocotools.cocoeval", "faster_coco_eval",
                        "faster_coco_eval.core", "faster_coco_eval.core.cocoeval",
                        "faster_coco_eval.core.cocoeval_faster"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name in ("COCOeval", "COCOeval_faster", "COCOEval_faster", "COCOEval"):
            cls = getattr(module, name, None)
            if cls is not None and cls not in [c for _, c in out]:
                out.append((module_name + "." + name, cls))
    return out


def area_aps(pred_json, gt_json):
    """Official COCOeval: overall mAP + AP_small/medium/large (area idx 1/2/3)."""
    coco_cls = find_coco_class()
    gt = coco_cls(str(gt_json))
    dt = gt.loadRes(str(pred_json))
    evaluated, last_error = None, None
    for name, cls in cocoeval_candidates():
        try:
            candidate = cls(gt, dt, "bbox")
            candidate.evaluate()
            candidate.accumulate()
            if candidate.eval and "precision" in candidate.eval:
                evaluated = candidate
                print(f"[eval] COCOeval class used: {name}")
                break
        except Exception as err:                     # try the next candidate
            last_error = err
            print(f"[eval] candidate {name} failed: {err!r}")
            traceback.print_exc()
    if evaluated is None:
        raise RuntimeError(f"no working COCOeval; last error: {last_error!r}")
    precision = evaluated.eval["precision"]          # (T, R, K, area, maxDets)

    def mean_ap(area_index):
        slab = precision[:, :, :, area_index, :]
        valid = slab[slab > -1]
        return round(float(valid.mean()), 4) if valid.size else None

    return mean_ap(0), mean_ap(1), mean_ap(2), mean_ap(3), len(dt.getAnnIds())


# ---------------------------------------------------------------------------
def evaluate_house(house, weights, args):
    from ultralytics import YOLO
    import torch

    print(f"\n[eval] ===== house {house} =====\n[eval] weights: {weights}")
    model = YOLO(str(weights))                       # unpickle via __main__ aliases
    results = model.val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                        device=args.device, save_json=True, plots=False,
                        project=args.project, name=house, exist_ok=True,
                        verbose=False)
    save_dir = pathlib.Path(results.save_dir)
    pred_json = save_dir / "predictions.json"
    if not pred_json.exists():
        raise FileNotFoundError(f"predictions.json missing in {save_dir}")

    map_all, ap_small, ap_medium, ap_large, n_dets = area_aps(pred_json, args.gt)
    row = {
        "house": house,
        "weights": str(weights),
        "map50_95_val": round(float(results.box.map), 4),
        "map50_val": round(float(results.box.map50), 4),
        "cocoeval_map": map_all,
        "ap_small": ap_small,
        "ap_medium": ap_medium,
        "ap_large": ap_large,
        "n_detections": n_dets,
        "pred_json": str(pred_json),
    }
    print(f"[eval] {house}: val mAP={row['map50_95_val']} (log echo) · "
          f"COCOeval mAP={map_all} · AP_small={ap_small} · AP_medium={ap_medium} "
          f"· AP_large={ap_large}")
    print("LEDGER-ROW-LADDER-EVAL " + json.dumps(row))

    del model, results
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(
        description="AP_small + predictions.json for the six ladder checkpoints")
    parser.add_argument("--engine", default="phase2/qat_w4a32_quant.py",
                        help="QAT engine file (source of the pickled custom classes)")
    parser.add_argument("--data", default="coco_train20k.yaml",
                        help="data yaml whose val split is the FULL val2017")
    parser.add_argument("--gt", default="data/raw_data/annotations/instances_val2017.json")
    parser.add_argument("--project", default="runs/eval_ladder")
    parser.add_argument("--houses", default="all",
                        help="comma-separated house labels, or 'all'")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    selected = HOUSES if args.houses == "all" else \
        {h: HOUSES[h] for h in args.houses.split(",") if h in HOUSES}

    alias_engine_onto_main(args.engine)

    for house, weights in selected.items():
        if not pathlib.Path(weights).exists():
            print(f"[eval] SKIP {house}: {weights} not found")
            continue
        evaluate_house(house, weights, args)

    print("\n[eval] DONE all requested houses")


if __name__ == "__main__":
    main()
