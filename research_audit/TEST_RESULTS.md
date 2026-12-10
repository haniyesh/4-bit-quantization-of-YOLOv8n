# Audit test results

Environment: project `.thesisvenv` (Python 3.12.11, PyTorch 2.14.1+cu130, Ultralytics 8.4.183).

## Automated tests

Command:

```bash
.thesisvenv/bin/python -m unittest discover -s tests -p 'test_research_sanity.py' -v
```

Result: **17 tests passed**. Coverage includes:

- W4/W8 code ranges and signed code counts;
- correct STE clipping and gradients, legacy-STE diagnosis, and the corrected pilot-engine forward path;
- finite zero-channel quantization, convolution output parity, and selective W8 assignment;
- frozen teacher mode/BatchNorm behavior and self-KD student gradients;
- checkpoint materialization, inference bypass, and Python serialization round-trip;
- YAML dataset-root resolution, stable crop selection, copied-model activation capture, and hook cleanup;
- v22 A/B/B0 launcher dry-run arguments;
- ECE bin arithmetic, empty input, and one-to-one COCO matching.

These are focused synthetic/unit tests; they are not full COCO training or full-checkpoint AP tests.

## Other checks

- `py_compile` passed for the modified engines and test module.
- `bash -n phase2/run_v22.sh` passed.
- `git diff --check` passed.
- Dry-runs for A, B, and B0 passed the current engine hash check. B0 printed `--self-kd off` and no teacher argument; A/B printed `--self-kd on`.
- Read-only checkpoint probe: historical v22 B seed 0 loaded with 44 fake-quant wrappers. See [CODE_AUDIT.md](CODE_AUDIT.md) for measured weight/output deltas and their limits.
- No complete model training or validation run was started.

## Remaining verification

- Re-evaluate old best/last checkpoints on a fixed input set and COCO val with explicit engine identity; compare to recorded training metrics.
- After user review, run small smoke training for corrected STE, frozen teacher, and checkpoint saving before any multi-seed study.
- Run AdaRound arms only after independent verification of calibration sampling and memory/runtime behavior.
