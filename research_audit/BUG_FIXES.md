# Audit fixes

## Implemented

- **Correct STE in the pilot/grid engine:** clamped signed-range rounding is now used in the forward pass, with identity gradients within range. This affects new runs only; old result files are unchanged.
- **B0 launcher configuration:** B0 now explicitly passes `--self-kd off`, skips loading the teacher, and retains selective W8 settings. A/B pass explicit self-KD options. Added safe `--dry-run`, engine hash preflight, and refuses duplicate/live GPU runs without killing existing processes.
- **v21 calibration resolver:** paths honor the YAML dataset root and explicit calibration directory; missing/short image sets fail instead of silently continuing.
- **v21 capture hooks:** hooks now attach to the same copied FP32 model that is executed; they are removed in `finally`, and missing captures or unreadable images fail explicitly.
- **v21 deterministic crop sampling:** replaced process-randomized `hash()` seeds with stable BLAKE2b-derived seeds. Seed setup also covers CUDA and deterministic cuDNN behavior.
- **Frozen detector teachers:** registered detector/self-KD teachers remain in eval mode, with frozen parameters and BatchNorm statistics, when the student enters train mode.
- **Checkpoint inference:** newly saved v22 EMA checkpoints record that their weights have already been materialized as fake-quant values. Eval/inference uses those stored values directly; training remains dynamically fake-quantized. The live EMA weights and marker are restored after save.
- **Focused regression suite:** `tests/test_research_sanity.py` covers quantizer forward/gradient behavior, W4/W8 levels, wrapper assignment, frozen teacher mode, checkpoint inference/serialization, calibration resolution/capture, launcher dry-runs, deterministic cropping, and ECE matching/counting.

## Compatibility and limits

- Historical logs, result ledgers, checkpoints, and the OCTMNIST record were not rewritten.
- Historical checkpoints do not carry the new checkpoint-inference marker. Their prediction results must be rechecked under an explicitly recorded inference path.
- The v22 launcher engine hash must be updated whenever its engine source changes; the current digest is kept in `phase2/run_v22.sh`.
- No full training, AdaRound run, checkpoint overwrite, or deployment export was performed.
