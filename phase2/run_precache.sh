#!/usr/bin/env bash
# run_precache.sh — GDINO precache launcher (v2), paste-chaos-proof.
# Kills ANY stale gdino_precache process, truncates the log, launches EXACTLY
# ONE run in the background, then proves liveness. Place in ~/master_thesis/phase2.
set -u
cd "$(dirname "$0")" || exit 1

echo "== killing stale precache processes =="
pkill -f gdino_precache.py || true
sleep 3
if pgrep -f gdino_precache.py > /dev/null; then
    echo "STILL-ALIVE after pkill; aborting (kill by hand: kill -9 <pid>)"
    pgrep -af gdino_precache.py
    exit 1
fi
echo "GPU-side precache: none"

: > ../logs/precachetrain_v2.txt
# shellcheck disable=SC1091
source ../.thesisvenv/bin/activate || exit 1

nohup python gdino_precache.py \
    --data ../coco_train20k.yaml \
    --out gdino_cache_train.npz \
    --batch 2 \
    > ../logs/precachetrain_v2.txt 2>&1 &
LAUNCH_PID=$!
echo "LAUNCHED PID=$LAUNCH_PID"

sleep 6
if pgrep -f gdino_precache.py > /dev/null; then
    echo "ALIVE-CONFIRMED:"
    pgrep -af gdino_precache.py
else
    echo "DEAD-ON-ARRIVAL — last log lines:"
    tail -n 15 ../logs/precachetrain_v2.txt
    exit 1
fi
echo "== launcher done; monitor with: tail -n 4 ../logs/precachetrain_v2.txt =="
