#!/usr/bin/env bash
# run_gd_rel.sh — House GD+RELIABILITY launcher (2026-11-07), seed-aware = ARM 3.
# EXACT run_gd2.sh recipe with ONE change: --kd-reliability on (+ frozen map).
# The map comes from fit_kd_reliability.py --mode fit (teacher-vs-GT IoU 0.5/0.75
# agreement on a held-out slice; low-param monotone knots; no learnable net).
# Gate semantics (user proposal): follow the teacher ONLY where P(right) >= 0.5.
# ARM BOOKKEEPING: family GDrel_sX = thr 0.7 (s0 ran at 0.7; this launcher completes that arm). The 0.5 arm lives in run_gd_rel05.sh (family GDrel05_sX). Never mix.
# Usage: bash run_gd_rel.sh [seed]   (0, 1, 2 -> e10lr4_GDrel_sSEED)
set -u
cd "$(dirname "$0")" || exit 1

SEED="${1:-}"
[ -n "$SEED" ] || { echo "usage: bash run_gd_rel.sh [seed]  (0, 1 or 2)"; exit 1; }
NAME="e10lr4_GDrel_s${SEED}"
LOG="../logs/${NAME}.txt"

ENGINE="phase2_gat_w4a32_v20.py"
ENGINE_MD5="7c2874abc97ddc0a4cd2d7c41014381c"
CACHE="gdino_cache_train.npz"
MAP="kd_reliability_map.npz"

echo "== preflight: ${NAME} =="
[ -f "$ENGINE" ] || { echo "MISSING ENGINE: $ENGINE"; exit 1; }
[ -f "$CACHE" ] || { echo "MISSING CACHE: $CACHE"; exit 1; }
[ -f "$MAP" ] || { echo "MISSING RELIABILITY MAP: $MAP — run fit_kd_reliability.py --mode fit first"; exit 1; }
[ -f "$LOG" ] && { echo "LOG EXISTS: $LOG — refusing to start (provenance rule)"; exit 1; }
ACTUAL=$(md5sum "$ENGINE" | cut -d' ' -f1)
[ "$ACTUAL" = "$ENGINE_MD5" ] || { echo "ENGINE MD5 MISMATCH: got $ACTUAL want $ENGINE_MD5"; exit 1; }
echo "engine md5 OK (v20.0 candidate); cache + reliability map present"
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    echo "GPU BUSY — aborting:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
    exit 1
fi
pkill -f "$ENGINE" || true
sleep 2
# shellcheck disable=SC1091
source ../.thesisvenv/bin/activate || exit 1

nohup python "$ENGINE" \
    --data ../coco_train20k.yaml \
    --epochs 10 --imgsz 640 --batch 8 --seed "${SEED}" --patience 50 --device 0 \
    --ste correct --mu-learnable off \
    --vlm gdino --gdino-cache "$CACHE" \
    --head-kd binary --head-kd-anchor-reduce mean \
    --gate normalized --learnable-weights off --lw-clamp 3.0 \
    --head-kd-weight 1.0 --vlm-kd-weight 1.0 \
    --optimizer SGD --lr0 0.0001 \
    --kd-reliability on --kd-reliability-map "$MAP" --kd-reliability-thr 0.7 \
    --name "${NAME}" \
    > "$LOG" 2>&1 &
echo "LAUNCHED PID=$! (${NAME})"

sleep 12
if pgrep -f "$ENGINE" > /dev/null; then
    echo "ALIVE-CONFIRMED"
else
    echo "DEAD-ON-ARRIVAL — last log lines:"; tail -n 20 "$LOG"; exit 1
fi
echo "== monitor:  tail -n 3 ~/master_thesis/logs/${NAME}.txt"
echo "== finish:   tail -n 8 ~/master_thesis/logs/${NAME}.txt"
echo "== rel witness: grep -m2 'KD reliability map\\|rel_raw' ~/master_thesis/logs/${NAME}.txt"
