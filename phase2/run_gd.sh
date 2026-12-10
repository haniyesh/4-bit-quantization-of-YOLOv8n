#!/usr/bin/env bash
# run_gd.sh — House GD launcher (2026-11-02).
# EXACT e10lr4_F_s0 configuration (SGD lr0=1e-4, head_kd binary/mean w=1.0,
# vlm_kd w=1.0, gate normalized, learnable_weights off, ste correct, mu off,
# seed 0, 10 ep, imgsz 640, batch 8, patience 50) with ONE swap:
# teacher-2 CLIP -> cached Grounding DINO (--vlm gdino + cache npz).
# Preflight: engine md5, cache presence, GPU free. Launches exactly one run.
set -u
cd "$(dirname "$0")" || exit 1

ENGINE_MD5="cd74abb2334f57cc93a53a7dce3a3aaa"
CACHE="gdino_cache_train.npz"
LOG="../logs/e10lr4_GD_s0.txt"

echo "== preflight =="
[ -f "$CACHE" ] || { echo "MISSING CACHE: $CACHE — run precache first"; exit 1; }
ACTUAL=$(md5sum phase2_qat_w4a32.py | cut -d' ' -f1)
[ "$ACTUAL" = "$ENGINE_MD5" ] || { echo "ENGINE MD5 MISMATCH: got $ACTUAL want $ENGINE_MD5"; exit 1; }
echo "engine md5 OK; cache present"
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    echo "GPU BUSY — aborting:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
    exit 1
fi
pkill -f phase2_qat_w4a32.py || true
sleep 2
# shellcheck disable=SC1091
source ../.thesisvenv/bin/activate || exit 1

nohup python phase2_qat_w4a32.py \
    --data ../coco_train20k.yaml \
    --epochs 10 --imgsz 640 --batch 8 --seed 0 --patience 50 --device 0 \
    --ste correct --mu-learnable off \
    --vlm gdino --gdino-cache "$CACHE" \
    --head-kd binary --head-kd-anchor-reduce mean \
    --gate normalized --learnable-weights off --lw-clamp 3.0 \
    --head-kd-weight 1.0 --vlm-kd-weight 1.0 \
    --optimizer SGD --lr0 0.0001 \
    --name e10lr4_GD_s0 \
    > "$LOG" 2>&1 &
echo "LAUNCHED PID=$!"

sleep 12
if pgrep -f phase2_qat_w4a32.py > /dev/null; then
    echo "ALIVE-CONFIRMED"
else
    echo "DEAD-ON-ARRIVAL — last log lines:"; tail -n 20 "$LOG"; exit 1
fi
echo "== monitor:  tail -n 5 ~/master_thesis/logs/e10lr4_GD_s0.txt"
echo "== witnesses: grep -m3 -E 'CONFIG|GDINO cache teacher ready|im_file lookup OK' ~/master_thesis/logs/e10lr4_GD_s0.txt"
