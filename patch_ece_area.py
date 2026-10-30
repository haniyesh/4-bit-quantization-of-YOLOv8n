import re, sys
p = sys.argv[1] if len(sys.argv) > 1 else "phase1/detection_ece.py"
s = open(p).read()
if "areaRngLbl = [" in s:
    print("already patched"); sys.exit(0)
m = re.search(r"^([ \t]*)cand\.params\.iouThrs = np\.array\(\[iou_thr\], dtype=np\.float64\)\n", s, re.M)
assert m, "anchor 1 not found"
i = m.group(1)
s = s[:m.end()] + (
    f"{i}# Only the 'all' area range. COCOeval otherwise also evaluates small/medium/large,\n"
    f"{i}# and every detection then appears twice in evalImgs (double counting).\n"
    f"{i}cand.params.areaRng = [cand.params.areaRng[0]]\n"
    f"{i}cand.params.areaRngLbl = [cand.params.areaRngLbl[0]]\n") + s[m.end():]
m = re.search(r"^([ \t]*)n_gt = sum\(1 for a in gt\.dataset\[\"annotations\"\] if a\.get\(\"iscrowd\", 0\) == 0\)\n", s, re.M)
assert m, "anchor 2 not found"
i = m.group(1)
s = s[:m.end()] + (
    f"{i}n_pred = len(dt.getAnnIds())\n"
    f"{i}print(f\"[ece] counted {{len(scores)}} of {{n_pred}} detections in the file (must not exceed)\")\n"
    f"{i}if len(scores) > n_pred:\n"
    f"{i}    raise RuntimeError(\"detections counted more than once; ECE would be wrong\")\n") + s[m.end():]
open(p, "w").write(s)
print("patched OK")
