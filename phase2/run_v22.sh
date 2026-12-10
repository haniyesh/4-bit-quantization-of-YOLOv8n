#!/usr/bin/env bash
# run_v22.sh — v22 surgical self-KD launcher (2026-11-08), arm-aware.
# v22_design.md (frozen): QAT + normalized feature matching vs the frozen FP32 twin,
# ONLY at the 10 damage layers (drop>=0.010). lambda_self=0.1, warmup 1 epoch.
# Teacher = FIXED artifact e10lr4_G_s1 best.pt (teacher is data; all seeds share it).
# Arms (name family MUST encode the arm — arm-mixing trap lesson):
#   A = e10lr4_v22A_s<seed> : all weights W4 + surgical self-KD   (primary, clean claim)
#   B = e10lr4_v22B_s<seed> : 10 damage layers W8 + same self-KD  (comparison, user-approved)
#   B0 = e10lr4_v22B0_s<seed>: 10 damage layers W8, NO self-KD     (attribution control, user-approved 2026-11-08)
#        prediction 0.338-0.343; kill if >= 0.341 (self-KD adds <= +0.002 in-system)
# Usage: bash run_v22.sh <seed> <A|B|B0>
set -u
cd "$(dirname "$0")" || exit 1

SEED="${1:-}"
ARM="${2:-}"
[ -n "$SEED" ] && [ -n "$ARM" ] || { echo "usage: bash run_v22.sh <seed> <A|B|B0>"; exit 1; }
case "$ARM" in
    A) NAME="e10lr4_v22A_s${SEED}"; EXTRA="" ;;
    B) NAME="e10lr4_v22B_s${SEED}"; EXTRA="--safety-layers damage --safety-bits 8" ;;
    B0) NAME="e10lr4_v22B0_s${SEED}"; EXTRA="--safety-layers damage --safety-bits 8"; SKD="" ;;
    *) echo "arm must be A, B or B0"; exit 1 ;;
esac
LOG="../logs/${NAME}.txt"

ENGINE="phase2_gat_w4a32_v22.py"
ENGINE_MD5="7925fa1d5b893a78c6dda59218e1dc9a"
TEACHER="/home/haniye/master_thesis/runs/detect/runs/qat/e10lr4_G_s1/weights/best.pt"
SKD="--self-kd on --self-kd-teacher $TEACHER --self-kd-weight 0.1 --self-kd-layers damage --kd-warmup-epochs 1.0"

echo "== preflight: ${NAME} =="
[ -f "$ENGINE" ] || { echo "MISSING ENGINE: $ENGINE"; exit 1; }
[ -f "$TEACHER" ] || { echo "MISSING TEACHER (FP32 twin): $TEACHER"; exit 1; }
[ -f "$LOG" ] && { echo "LOG EXISTS: $LOG — refusing to start (provenance rule)"; exit 1; }
ACTUAL=$(md5sum "$ENGINE" | cut -d' ' -f1)
[ "$ACTUAL" = "$ENGINE_MD5" ] || { echo "ENGINE MD5 MISMATCH: got $ACTUAL want $ENGINE_MD5"; exit 1; }
echo "engine md5 OK (v22.0 surgical self-KD); teacher present (G_s1 FP32 twin)"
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
    --vlm none --head-kd-weight 0 --vlm-kd-weight 0 \
    --optimizer SGD --lr0 0.0001 --workers 2 \
    ${SKD} \
    ${EXTRA} \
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
