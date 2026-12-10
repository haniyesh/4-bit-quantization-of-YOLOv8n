#!/usr/bin/env bash
# run_gd2.sh — House GD CONTROL-seed launcher (2026-11-07), seed-aware.
# EXACT e10lr4_GD_s0 recipe (SGD lr0=1e-4, head_kd binary/mean w=1.0, vlm_kd w=1.0,
# gate normalized, learnable_weights off, ste correct, mu off, 10 ep, 640, batch 8)
# on the v20 engine with --kd-reliability OFF (default) — engine-paired with
# run_gd_rel.sh so the ONLY difference between arms is the reliability flag.
# Usage: bash run_gd2.sh [seed]   (seed 0 refused: e10lr4_GD_s0 is the historical v18 run)
set -u
cd "$(dirname "$0")" || exit 1

SEED="${1:-}"
[ -n "$SEED" ] || { echo "usage: bash run_gd2.sh [seed]  (1 or 2)"; exit 1; }
[ "$SEED" = "0" ] && { echo "seed 0 = historical e10lr4_GD_s0 (v18 engine) — use seeds 1/2"; exit 1; }
NAME="e10lr4_GD_s${SEED}"
LOG="../logs/${NAME}.txt"

ENGINE="phase2_gat_w4a32_v20.py"
ENGINE_MD5="7c2874abc97ddc0a4cd2d7c41014381c"
CACHE="gdino_cache_train.npz"

echo "== preflight: ${NAME} =="
[ -f "$ENGINE" ] || { echo "MISSING ENGINE: $ENGINE"; exit 1; }
[ -f "$CACHE" ] || { echo "MISSING CACHE: $CACHE"; exit 1; }
[ -f "$LOG" ] && { echo "LOG EXISTS: $LOG — refusing to start (provenance rule)"; exit 1; }
ACTUAL=$(md5sum "$ENGINE" | cut -d' ' -f1)
[ "$ACTUAL" = "$ENGINE_MD5" ] || { echo "ENGINE MD5 MISMATCH: got $ACTUAL want $ENGINE_MD5"; exit 1; }
echo "engine md5 OK (v20.0 candidate); cache present"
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
