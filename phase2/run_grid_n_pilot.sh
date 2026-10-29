#!/usr/bin/env bash
# Phase-2 PILOT grid — v8n block, 10 epochs/run (trend preview, NOT paper data).
# Names carry the pilot_ prefix so pilot rows can never mix into the ledger.
# Start (from ~/master_thesis):
#   nohup bash phase2/run_grid_n_pilot.sh > logs/grid_n_pilot_master.txt 2>&1 &
# Protocol: frozen 20k subset, eval=FULL val2017, epochs=10, imgsz=640,
# batch=8, patience=50, seeds 0/1/2.
set -u
cd /home/haniye/master_thesis
source /home/haniye/master_thesis/.thesisvenv/bin/activate

PROJ=/home/haniye/master_thesis/runs/qat
COMMON="--data coco_train20k.yaml --epochs 10 --imgsz 640 --batch 8 --patience 50"

run_qat () { # $1=name, rest=extra engine flags
  local name="$1"; shift
  echo "[pilot] START ${name} $(date -Is)"
  python phase2/qat_w4a32_quant.py --model yolov8n.pt ${COMMON} \
      --project "${PROJ}" --name "${name}" "$@" > "logs/grid_${name}.txt" 2>&1
  local rc=$?
  echo "[pilot] END ${name} $(date -Is) exit=${rc}"
  grep -HE "^\s+all\s+" "logs/grid_${name}.txt" | tail -1
}

run_fp32 () { # $1=name $2=seed
  local name="$1" seed="$2"
  echo "[pilot] START ${name} $(date -Is)"
  yolo detect train model=yolov8n.pt data=coco_train20k.yaml epochs=10 imgsz=640 \
      batch=8 seed="${seed}" patience=50 plots=False \
      project="${PROJ}" name="${name}" > "logs/grid_${name}.txt" 2>&1
  local rc=$?
  echo "[pilot] END ${name} $(date -Is) exit=${rc}"
  grep -HE "^\s+all\s+" "logs/grid_${name}.txt" | tail -1
}

# 1) Flagship: two-teacher gated KD + learnable mu
for seed in 0 1 2; do
  run_qat "pilot_n_kd1_mu1_s${seed}" --seed "${seed}" --vlm clip --mu-learnable on
done
# 2) KD on, frozen grid
for seed in 0 1 2; do
  run_qat "pilot_n_kd1_mu0_s${seed}" --seed "${seed}" --vlm clip --mu-learnable off
done
# 3) KD off, learnable grid
for seed in 0 1 2; do
  run_qat "pilot_n_kd0_mu1_s${seed}" --seed "${seed}" --head-kd-weight 0 --mu-learnable on
done
# 4) KD off, frozen grid (plain QAT floor)
for seed in 0 1 2; do
  run_qat "pilot_n_kd0_mu0_s${seed}" --seed "${seed}" --head-kd-weight 0 --mu-learnable off
done
# 5) FP32 subset upper bound
for seed in 0 1 2; do
  run_fp32 "pilot_n_fp32_s${seed}" "${seed}"
done
echo "[pilot] V8N PILOT BLOCK COMPLETE $(date -Is)"
