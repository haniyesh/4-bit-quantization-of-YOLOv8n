#!/usr/bin/env python3
"""Collect all Phase-2 results from the logs into one table + a CSV.

Usage (from ~/master_thesis):
    python collect_results.py            # runs whose name starts with e10lr4_
    python collect_results.py e10_       # any other prefix
"""
import csv, glob, os, re, statistics, sys

prefix = sys.argv[1] if len(sys.argv) > 1 else "e10lr4_"
ALL = re.compile(r"^\s+all\s+\d+\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")
LW = re.compile(r"'a': \('raw=[^']*', 'weight=([\d.]+)'\), 'b': \('raw=[^']*', 'weight=([\d.]+)'\)")

rows = []
for path in sorted(glob.glob(f"logs/{prefix}*.txt")):
    name = os.path.basename(path)[:-4]
    if any(tag in name for tag in ("ABORTED", "FAILED", "DIAG", "CRASHED", "OLDCKPT")):
        continue
    text = open(path, errors="ignore").read()
    lines = [ALL.match(l) for l in text.splitlines()]
    metrics = [tuple(float(x) for x in m.groups()) for m in lines if m]
    done = "epochs completed in" in text
    crashed = (not done) and bool(re.search(r"Traceback|Killed|out of memory", text))
    epoch_rows = metrics[:-1] if done and len(metrics) > 1 else metrics
    recheck = metrics[-1][3] if done and len(metrics) > 1 else None
    last = epoch_rows[-1] if epoch_rows else (None,) * 4
    m = re.match(rf"{re.escape(prefix)}(.+?)_s(\d+)$", name)
    house, seed = (m.group(1), int(m.group(2))) if m else (name, -1)
    lw = LW.search(text)
    rows.append(dict(run=name, house=house, seed=seed,
                     status="DONE" if done else ("CRASHED" if crashed else "running"),
                     epochs=len(epoch_rows),
                     P=last[0], R=last[1], mAP50=last[2], mAP50_95=last[3],
                     best_recheck=recheck,
                     alpha=float(lw.group(1)) if lw else None,
                     beta=float(lw.group(2)) if lw else None))

def f(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"

print(f"\n{'run':22s} {'status':8s} {'ep':>3s} {'mAP50-95':>9s} {'mAP50':>6s} {'P':>6s} {'R':>6s} {'recheck':>8s} {'alpha':>6s} {'beta':>6s}")
print("-" * 92)
for r in rows:
    print(f"{r['run']:22s} {r['status']:8s} {r['epochs']:3d} {f(r['mAP50_95']):>9s} {f(r['mAP50']):>6s} "
          f"{f(r['P']):>6s} {f(r['R']):>6s} {f(r['best_recheck']):>8s} {f(r['alpha'],2):>6s} {f(r['beta'],2):>6s}")

print(f"\n{'house':8s} {'n':>2s} {'mAP50-95 mean':>14s} {'std':>6s} {'P mean':>7s} {'R mean':>7s}   seeds")
print("-" * 60)
for house in sorted({r['house'] for r in rows}):
    done = [r for r in rows if r['house'] == house and r['status'] == "DONE"]
    if not done:
        continue
    v = [r['mAP50_95'] for r in done]
    sd = statistics.stdev(v) if len(v) > 1 else 0.0
    print(f"{house:8s} {len(v):2d} {statistics.mean(v):14.3f} {sd:6.3f} "
          f"{statistics.mean(r['P'] for r in done):7.3f} {statistics.mean(r['R'] for r in done):7.3f}   "
          f"{sorted(r['seed'] for r in done)}")

out = f"results_{prefix.rstrip('_')}.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["run"])
    w.writeheader()
    w.writerows(rows)
print(f"\nsaved -> {out}  (mAP50-95 = last epoch, the official number; recheck = best.pt re-validation)\n")
