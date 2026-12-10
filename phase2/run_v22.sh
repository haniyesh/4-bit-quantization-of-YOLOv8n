#!/usr/bin/env bash
# Launch one v22 arm. Use --dry-run to inspect the exact command without training.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
cd "$SCRIPT_DIR"

SEED=""
ARM=""
DRY_RUN=0
while (($#)); do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        -h|--help)
            echo "usage: bash run_v22.sh <seed> <A|B|B0> [--dry-run]"
            exit 0
            ;;
        *)
            if [[ -z "$SEED" ]]; then
                SEED="$1"
            elif [[ -z "$ARM" ]]; then
                ARM="$1"
            else
                echo "unexpected argument: $1" >&2
                exit 2
            fi
            ;;
    esac
    shift
done

if [[ ! "$SEED" =~ ^[0-9]+$ || -z "$ARM" ]]; then
    echo "usage: bash run_v22.sh <seed> <A|B|B0> [--dry-run]" >&2
    exit 2
fi

ENGINE="phase2_gat_w4a32_v22.py"
ENGINE_MD5="99ae5ce4353daa44c6fb5f9699ae4682"
TEACHER="/home/haniye/master_thesis/runs/detect/runs/qat/e10lr4_G_s1/weights/best.pt"
NAME="e10lr4_v22${ARM}_s${SEED}"
LOG="$ROOT/logs/${NAME}.txt"
EXTRA_ARGS=()
SELF_KD_ARGS=()

case "$ARM" in
    A)
        SELF_KD_ARGS=(--self-kd on --self-kd-teacher "$TEACHER"
            --self-kd-weight 0.1 --self-kd-layers damage --kd-warmup-epochs 1.0)
        ;;
    B)
        EXTRA_ARGS=(--safety-layers damage --safety-bits 8)
        SELF_KD_ARGS=(--self-kd on --self-kd-teacher "$TEACHER"
            --self-kd-weight 0.1 --self-kd-layers damage --kd-warmup-epochs 1.0)
        ;;
    B0)
        EXTRA_ARGS=(--safety-layers damage --safety-bits 8)
        SELF_KD_ARGS=(--self-kd off)
        ;;
    *)
        echo "arm must be A, B, or B0" >&2
        exit 2
        ;;
esac

if [[ "$ARM" == "B0" ]]; then
    if [[ " ${SELF_KD_ARGS[*]} " == *" --self-kd on "* ]]; then
        echo "internal configuration error: B0 must disable self-KD" >&2
        exit 2
    fi
elif [[ " ${SELF_KD_ARGS[*]} " != *" --self-kd on "* ]]; then
    echo "internal configuration error: A and B require self-KD" >&2
    exit 2
fi

[[ -f "$ENGINE" ]] || { echo "MISSING ENGINE: $ENGINE" >&2; exit 1; }
ACTUAL_MD5="$(md5sum "$ENGINE" | cut -d' ' -f1)"
[[ "$ACTUAL_MD5" == "$ENGINE_MD5" ]] || {
    echo "ENGINE MD5 MISMATCH: got $ACTUAL_MD5 want $ENGINE_MD5" >&2
    exit 1
}
if [[ "$ARM" != "B0" && ! -f "$TEACHER" ]]; then
    echo "MISSING SELF-KD TEACHER: $TEACHER" >&2
    exit 1
fi

COMMAND=(python "$ENGINE"
    --data ../coco_train20k.yaml
    --epochs 10 --imgsz 640 --batch 8 --seed "$SEED" --patience 50 --device 0
    --ste correct --mu-learnable off
    --vlm none --head-kd-weight 0 --vlm-kd-weight 0
    --optimizer SGD --lr0 0.0001 --workers 2
    "${SELF_KD_ARGS[@]}" "${EXTRA_ARGS[@]}"
    --name "$NAME")

if ((DRY_RUN)); then
    if [[ -e "$LOG" ]]; then
        echo "NOTE: existing log found; a live run will refuse to overwrite it: $LOG"
    fi
    printf 'CONFIG arm=%s seed=%s self_kd=%s precision=%s\n' \
        "$ARM" "$SEED" "$([[ "$ARM" == "B0" ]] && echo off || echo on)" \
        "$([[ "$ARM" == "A" ]] && echo W4 || echo W4/W8)"
    printf 'COMMAND: cd %q && nohup ' "$SCRIPT_DIR"
    printf '%q ' "${COMMAND[@]}"
    printf '> %q 2>&1 &\n' "$LOG"
    exit 0
fi

[[ ! -e "$LOG" ]] || { echo "LOG EXISTS; refusing to overwrite: $LOG" >&2; exit 1; }
[[ -f "$ROOT/.thesisvenv/bin/activate" ]] || {
    echo "MISSING ENVIRONMENT: $ROOT/.thesisvenv/bin/activate" >&2
    exit 1
}
if pgrep -f "[p]hase2_gat_w4a32_v22.py" >/dev/null; then
    echo "v22 engine is already running; refusing to start a second run" >&2
    exit 1
fi
GPU_PIDS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')"
if [[ -n "$GPU_PIDS" ]]; then
    echo "GPU has active compute processes; refusing to start:" >&2
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$ROOT/.thesisvenv/bin/activate"
mkdir -p "$ROOT/logs"
nohup "${COMMAND[@]}" > "$LOG" 2>&1 &
PID=$!
echo "LAUNCHED PID=$PID ($NAME)"
sleep 12
if kill -0 "$PID" 2>/dev/null; then
    echo "ALIVE-CONFIRMED"
else
    echo "DEAD-ON-ARRIVAL — last log lines:" >&2
    tail -n 20 "$LOG" >&2
    exit 1
fi
echo "monitor: tail -n 5 $LOG"
