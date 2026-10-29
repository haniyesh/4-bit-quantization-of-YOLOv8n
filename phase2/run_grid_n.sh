#!/usr/bin/env bash
# Phase-2 experiment grid — v8n block: 15 sequential runs on ONE GPU.
# Start (from ~/master_thesis, venv active or not — script activates it):
#   nohup bash phase2/run_grid_n.sh > logs/grid_n_master.txt 2>&1 &
# Per-run logs: logs/grid_<name>.txt · artifacts: runs/qat/<name>/
# Order: flagship row (kd1_mu1, full two-teacher gated method) all 3 seeds
# first, then ablation columns, then FP32 subset upper bound.
# Protocol (FROZEN): data=frozen 20k subset (manifest IMAGES_SAMPLED.txt),
# eval=FULL val2017, epochs=50, imgsz=640, batch=8, patience=50 (early stop
# effectively off), seeds 0/1/2. kd1 = --vlm clip (gated two-teacher KD);
# kd0 = --head-kd-weight 0 (plain QAT, no teacher). mu1/mu0 = learnable /
# frozen quantization grid.
set -u
cd /home/haniye/master_thesis
source /home/haniye/master_thesis/.thesisvenv/bin/activate

PROJ=/home/haniye/master_thesis/runs/qat
COMMON="--data coco_train20k.yaml --epochs 50 --imgsz 640 --batch 8 --patience 50"

run_qat () { # $1=name, rest=extra engine flags
  local name="$1"; shift
  echo "[grid] START ${name} $(date -Is)"
  python phase2/qat_w4a32_quant.py --model yolov8n.pt ${COMMON} \
      --project "${PROJ}" --name "${name}" "$@" > "logs/grid_${name}.txt" 2>&1
  local rc=$?
  echo "[grid] END ${name} $(date -Is) exit=${rc}"
  grep -HE "^\s+all\s+" "logs/grid_${name}.txt" | tail -1
}

run_fp32 () { # $1=name $2=seed
  local name="$1" seed="$2"
  echo "[grid] START ${name} $(date -Is)"
  yolo detect train model=yolov8n.pt data=coco_train20k.yaml epochs=50 imgsz=640 \
      batch=8 seed="${seed}" patience=50 plots=False \
      project="${PROJ}" name="${name}" > "logs/grid_${name}.txt" 2>&1
  local rc=$?
  echo "[grid] END ${name} $(date -Is) exit=${rc}"
  grep -HE "^\s+all\s+" "logs/grid_${name}.txt" | tail -1
}

# 1) Flagship: two-teacher gated KD + learnable mu (the thesis method)
for seed in 0 1 2; do
  run_qat "qat_n_kd1_mu1_s${seed}" --seed "${seed}" --vlm clip --mu-learnable on
done
# 2) Ablation: frozen grid (mu off), KD on
for seed in 0 1 2; do
  run_qat "qat_n_kd1_mu0_s${seed}" --seed "${seed}" --vlm clip --mu-learnable off
done
# 3) Ablation: no KD, learnable grid
for seed in 0 1 2; do
  run_qat "qat_n_kd0_mu1_s${seed}" --seed "${seed}" --head-kd-weight 0 --mu-learnable on
done
# 4) Ablation: no KD, frozen grid (plain QAT floor)
for seed in 0 1 2; do
  run_qat "qat_n_kd0_mu0_s${seed}" --seed "${seed}" --head-kd-weight 0 --mu-learnable off
done
# 5) FP32 subset upper bound (plain ultralytics training, no quantization)
for seed in 0 1 2; do
  run_fp32 "fp32_n_s${seed}" "${seed}"
done
echo "[grid] V8N BLOCK COMPLETE $(date -Is)"
