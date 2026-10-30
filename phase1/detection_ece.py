#!/usr/bin/env python3
"""Detection ECE for COCO val2017 using OFFICIAL COCOeval matching (Phase 1, ECE column).

Why official matching: a hand-rolled greedy matcher diverged from COCOeval
(recall 0.43 vs 0.81 at IoU 0.5 on the same run). TP/FP labels here come from
faster-coco-eval's own per-detection dtMatches at IoU = --iou, so the ECE
column shares exactly the same notion of "correct" as the mAP column.

Binning convention (ported from the pilot's metrics.py):
ECE = sum over equal-width bins of (n_bin / N) * |acc_bin - mean_conf_bin|,
float64, bins on linspace(0, 1, bins+1), interval (lo, hi], empty bins
skipped, default bins = 15.

Two numbers are reported:
  ece_all      : every detection emitted (conf >= 0.001)
  ece_at_conf  : detections at/above an operating threshold (--conf, default
                 0.25) -- the deployment-honest number, the ledger number,
                 and the one drawn in the reliability diagram.
"""
import argparse
import importlib
import traceback
import json
import pathlib

import numpy as np

# Version armor: prefer the ORIGINAL pycocotools (stable API, installed in the
# venv); fall back across every faster-coco-eval module/name combination, and
# at call time try candidates until one evaluates and yields per-image
# results, printing every failure. No manual patching can be needed again.
def _eval_class_candidates():
    out = []
    for mod_name in ("pycocotools.cocoeval",
                     "faster_coco_eval",
                     "faster_coco_eval.core",
                     "faster_coco_eval.core.cocoeval",
                     "faster_coco_eval.core.cocoeval_faster"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for nm in ("COCOeval", "COCOeval_faster", "COCOEval_faster", "COCOEval"):
            cls = getattr(mod, nm, None)
            if cls is not None and cls not in [c for _, c in out]:
                out.append((mod_name + "." + nm, cls))
    return out


COCO = None
_COCO_MOD = None
for _mn in ("pycocotools.coco", "faster_coco_eval", "faster_coco_eval.core", "faster_coco_eval.core.coco"):
    try:
        _m = importlib.import_module(_mn)
    except ImportError:
        continue
    if getattr(_m, "COCO", None) is not None:
        COCO = getattr(_m, "COCO")
        _COCO_MOD = _mn
        break
if _COCO_MOD is None:
    raise ImportError("faster_coco_eval.COCO not found in any known module path")


def collect_scores_labels(gt_path, pred_path, iou_thr, max_dets):
    """Official per-detection (score, TP-flag) pairs at one IoU threshold."""
    gt = COCO(gt_path)
    dt = gt.loadRes(pred_path)
    ev, last_err, used = None, None, None
    for name, cls in _eval_class_candidates():
        for pmode in ("custom", "default"):
            try:
                cand = cls(gt, dt, "bbox")
                cand.params.iouThrs = np.array([iou_thr], dtype=np.float64)
                # Only the 'all' area range. COCOeval otherwise also evaluates small/medium/large,
                # and every detection then appears twice in evalImgs (double counting).
                cand.params.areaRng = [cand.params.areaRng[0]]
                cand.params.areaRngLbl = [cand.params.areaRngLbl[0]]
                if pmode == "custom":
                    cand.params.maxDets = [max_dets]
                cand.evaluate()
            except Exception as err:
                last_err = err
                print(f"[ece] candidate {name} ({pmode} params) failed: {err!r}")
                traceback.print_exc()
                continue
            if getattr(cand, "evalImgs", None):
                ev, used = cand, f"{name} ({pmode} params)"
                break
        if ev is not None:
            break
    if ev is None:
        raise RuntimeError(f"no working COCOeval class found; last error: {last_err!r}")
    print(f"[ece] eval class used: {used}")
    scores, tps = [], []
    for e in ev.evalImgs:
        if e is None or not e.get("dtScores"):
            continue
        s = np.asarray(e["dtScores"], dtype=np.float64)
        m = np.asarray(e["dtMatches"])
        ign = np.asarray(e.get("dtIgnore", np.zeros_like(m)))
        if m.ndim == 2:                     # pycocotools orientation (nIoU, nDt)
            m_row = m[0] if m.shape[1] == s.size else m[:, 0]
            i_row = ign[0] if ign.shape[1] == s.size else ign[:, 0]
        else:
            m_row, i_row = m, ign
        keep = ~i_row.astype(bool)          # drop crowd/area-ignored detections
        scores.extend(s[keep].tolist())
        tps.extend((m_row[keep] > 0).astype(int).tolist())
    n_gt = sum(1 for a in gt.dataset["annotations"] if a.get("iscrowd", 0) == 0)
    n_pred = len(dt.getAnnIds())
    print(f"[ece] counted {len(scores)} of {n_pred} detections in the file (must not exceed)")
    if len(scores) > n_pred:
        raise RuntimeError("detections counted more than once; ECE would be wrong")
    return np.asarray(scores), np.asarray(tps), n_gt


def ece_bins(conf, correct, bin_count=15):
    """Pilot-identical ECE: float64, equal-width (lo, hi] bins, empty bins skipped."""
    n_total = len(conf)
    edges = np.linspace(0.0, 1.0, bin_count + 1, dtype=np.float64)
    rows, ece = [], 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        in_bin = (conf > lo) & (conf <= hi)
        n = int(in_bin.sum())
        if n == 0:
            rows.append((i + 1, lo, hi, 0, float("nan"), float("nan"), 0.0))
            continue
        acc = float(correct[in_bin].mean())
        mean_conf = float(conf[in_bin].mean())
        gap = abs(acc - mean_conf)
        ece += (n / n_total) * gap
        rows.append((i + 1, lo, hi, n, mean_conf, acc, gap))
    return ece, rows, n_total


def write_svg(path, label, rows, ece, iou_thr, n_scored, conf):
    W, H = 760, 540
    L, R, T, B = 70, 24, 64, 74
    pw, ph = W - L - R, H - T - B
    X = lambda c: L + c * pw          # noqa: E731
    Y = lambda a: T + (1.0 - a) * ph  # noqa: E731
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'font-family="DejaVu Sans, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{W/2}" y="28" text-anchor="middle" font-size="17" '
         f'font-weight="bold">Reliability diagram — {label} (COCO val2017)</text>',
         f'<text x="{W/2}" y="48" text-anchor="middle" font-size="12" fill="#444">'
         f'detection ECE = {ece:.4f} at conf ≥ {conf} · TP = official COCOeval match '
         f'at IoU ≥ {iou_thr} · {n_scored} detections</text>']
    for t in range(11):
        v = t / 10
        p.append(f'<line x1="{X(0)}" y1="{Y(v):.1f}" x2="{X(1)}" y2="{Y(v):.1f}" stroke="#eeeeee"/>')
        p.append(f'<text x="{X(0)-8}" y="{Y(v)+4:.1f}" text-anchor="end" font-size="11" '
                 f'fill="#333333">{v:.1f}</text>')
        p.append(f'<text x="{X(v):.1f}" y="{Y(0)+18}" text-anchor="middle" font-size="11" '
                 f'fill="#333333">{v:.1f}</text>')
    for (_, lo, hi, n, mean_conf, acc, _) in rows:
        if n == 0:
            continue
        x0, x1 = X(lo), X(hi)
        p.append(f'<rect x="{x0+1.5:.1f}" y="{Y(acc):.1f}" width="{x1-x0-3:.1f}" '
                 f'height="{max(Y(0)-Y(acc),0):.1f}" fill="#4878a8" opacity="0.85"/>')
        p.append(f'<text x="{(x0+x1)/2:.1f}" y="{Y(acc)-5:.1f}" text-anchor="middle" '
                 f'font-size="9" fill="#333333">n={n}</text>')
    p.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}" stroke="#555555" '
             f'stroke-dasharray="6 4"/>')
    p.append(f'<text x="{W/2}" y="{H-14}" text-anchor="middle" font-size="13">'
             f'Predicted confidence (equal-width bins)</text>')
    p.append(f'<text x="18" y="{H/2}" text-anchor="middle" font-size="13" '
             f'transform="rotate(-90 18 {H/2})">Observed accuracy (TP rate)</text>')
    lx, ly = X(0.03), Y(0.97)
    p.append(f'<rect x="{lx}" y="{ly-9}" width="14" height="10" fill="#4878a8" opacity="0.85"/>')
    p.append(f'<text x="{lx+20}" y="{ly}" font-size="11" fill="#333333">per-bin accuracy</text>')
    p.append(f'<line x1="{lx}" y1="{ly+10}" x2="{lx+14}" y2="{ly+10}" stroke="#555555" '
             f'stroke-dasharray="4 3"/>')
    p.append(f'<text x="{lx+20}" y="{ly+14}" font-size="11" fill="#333333">perfect calibration</text>')
    p.append("</svg>")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(p), encoding="utf-8")
    print(f"[ece] SVG written -> {path}")


def main():
    ap = argparse.ArgumentParser(description="Detection ECE on COCO val2017 (official matching)")
    ap.add_argument("--pred", required=True, help="predictions.json from yolo val save_json=True")
    ap.add_argument("--gt", required=True, help="instances_val2017.json")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU threshold for a TP")
    ap.add_argument("--conf", type=float, default=0.25, help="operating threshold for the ledger ECE")
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--max-dets", type=int, default=100000)
    ap.add_argument("--label", default=None)
    ap.add_argument("--svg", default=None)
    args = ap.parse_args()

    label = args.label or pathlib.Path(args.pred).parent.name
    scores, tps, n_gt = collect_scores_labels(args.gt, args.pred, args.iou, args.max_dets)
    recall_all = float(tps.sum()) / n_gt if n_gt else float("nan")
    print(f"[ece] {label}: {len(scores)} detections, {int(tps.sum())} TP at IoU>={args.iou} "
          f"(recall {recall_all:.3f} of {n_gt} GT) — sanity: expect >= COCOeval AR@0.5")

    ece_all, _, n_all = ece_bins(scores, tps, args.bins)
    mask = scores >= args.conf
    ece_c, rows_c, n_c = ece_bins(scores[mask], tps[mask], args.bins)

    print(f"\n[ece] reliability table ({label}, conf>={args.conf}, {args.bins} bins)")
    print(f"{'bin':>4} {'range':>16} {'n':>8} {'avg_conf':>9} {'acc':>7} {'gap':>7}")
    for (i, lo, hi, n, mean_conf, acc, gap) in rows_c:
        if n == 0:
            print(f"{i:>4} ({lo:.3f},{hi:.3f}] {n:>8}")
        else:
            print(f"{i:>4} ({lo:.3f},{hi:.3f}] {n:>8} {mean_conf:>9.4f} {acc:>7.4f} {gap:>7.4f}")

    summary = {
        "label": label,
        "pred_file": str(args.pred),
        "iou_threshold": args.iou,
        "conf_threshold": args.conf,
        "bins": args.bins,
        "n_detections_all": n_all,
        "n_detections_at_conf": n_c,
        "n_tp_all": int(tps.sum()),
        "n_tp_at_conf": int(tps[mask].sum()),
        "recall_at_iou_all": round(recall_all, 4),
        "precision_at_conf": round(float(tps[mask].mean()), 4) if n_c else None,
        "detection_ece_all": round(float(ece_all), 6),
        "detection_ece_at_conf": round(float(ece_c), 6),
    }
    print("\nLEDGER-ROW-ECE " + json.dumps(summary))

    if args.svg:
        write_svg(args.svg, label, rows_c, ece_c, args.iou, n_c, args.conf)


if __name__ == "__main__":
    main()
