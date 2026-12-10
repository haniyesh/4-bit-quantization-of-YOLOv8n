# Environment and data provenance

## Recorded software and hardware

The project environment used for audit/tests is `.thesisvenv`:

- Python 3.12.11
- PyTorch 2.14.1+cu130
- Ultralytics 8.4.183
- CUDA runtime 13.0
- NVIDIA GeForce RTX 4050 Laptop GPU, approximately 6 GiB VRAM
- Audit host driver reported as 595.112.07 in the environment record

Historical logs include runs under more than one Python/Torch/Ultralytics combination. Do not aggregate such runs as if they were one controlled replicate without recording those differences.

## Dataset

- COCO 2017, 80 classes.
- QAT training subset: 20,000 images listed in `data/subset20k/IMAGES_SAMPLED.txt`.
- Manifest SHA256: `767d618eb1276ede9887da8e1dbe3270d1f94033621e8312cd72cdcda738ef70`.
- Historical validation: COCO val2017, 5,000 images and 36,335 ground-truth instances in the logs.

The audit did not alter dataset files, checkpoints, result ledgers, or historical logs. The full CUDA training workflow was not rerun.

## Source provenance

- Base revision: `9d8e27b18c4985c3282f2db79bb567705f7d4eb0`.
- Working branch: `research/code-audit-and-fixes`.
- Current v22 launcher verifies the MD5 of `phase2/phase2_gat_w4a32_v22.py` before dry-run or launch; update that recorded digest after every engine edit.
