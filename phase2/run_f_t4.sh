#!/usr/bin/env bash
# run_f_t4.sh — House F_T4 launcher v2, seed-aware (2026-11-05).
# Usage: bash run_f_t4.sh [seed]     (default 0)
# EXACT e10lr4_F_s0 configuration with ONE change: --kd-temperature 4
# (the F ruler ran the hard-coded kd_T=2). Everything else byte-parity with F:
# SGD lr0=1e-4, head_kd binary/mean w=1.0, vlm_kd w=1.0, gate normalized,
# learnable_weights off, ste correct, mu off, 10 ep, imgsz 640, batch 8,
# patience 50, teacher-2 = online CLIP ViT-B/16.
# Engine: v19.8 (validated 2026-11-05).
set -u
cd "$(dirname "$0")" || exit 1

SEED="${1:-0}"
ENGINE_MD5="bd8b6af42d5ccfa0706a43c94da80090"
NAME="e10lr4_F_T4_s${SEED}"
LOG="../logs/${NAME}.txt"

echo "== preflight: ${NAME} =="
ACTUAL=$(md5sum phase2_gat_w4a32_v19.py | cut -d' ' -f1)
[ "$ACTUAL" = "$ENGINE_MD5" ] || { echo "ENGINE MD5 MISMATCH: got $ACTUAL want $ENGINE_MD5"; exit 1; }
echo "engine md5 OK (v19.8 validated)"
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    echo "GPU BUSY — aborting:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
    exit 1
fi
pkill -f phase2_gat_w4a32_v19.py || true
sleep 2
# shellcheck disable=SC1091
source ../.thesisvenv/bin/activate || exit 1

nohup python phase2_gat_w4a32_v19.py \
    --data ../coco_train20k.yaml \
    --epochs 10 --imgsz 640 --batch 8 --seed "${SEED}" --patience 50 --device 0 \
    --ste correct --mu-learnable off \
    --vlm clip \
    --head-kd binary --head-kd-anchor-reduce mean \
    --gate normalized --learnable-weights off --lw-clamp 3.0 \
    --head-kd-weight 1.0 --vlm-kd-weight 1.0 \
    --optimizer SGD --lr0 0.0001 \
    --kd-temperature 4 \
    --name "${NAME}" \
    > "$LOG" 2>&1 &
echo "LAUNCHED PID=$! (${NAME})"

sleep 12
if pgrep -f phase2_gat_w4a32_v19.py > /dev/null; then
    echo "ALIVE-CONFIRMED"
else
    echo "DEAD-ON-ARRIVAL — last log lines:"; tail -n 20 "$LOG"; exit 1
fi
echo "== monitor:  tail -n 5 ~/master_thesis/logs/${NAME}.txt"
echo "== finish:   grep -aE '\\[qat\\] (DONE|OPTIM)' ~/master_thesis/logs/${NAME}.txt"
