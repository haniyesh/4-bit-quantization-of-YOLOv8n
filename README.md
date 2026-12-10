# COCO detection and quantization (Phase 2)

This repository also contains the later COCO YOLOv8 detection/quantization work.
Its results and current audit are documented in [PROJECT_REPORT.md](PROJECT_REPORT.md)
and [research_audit/UPDATED_RESULTS_REPORT.md](research_audit/UPDATED_RESULTS_REPORT.md).
The audit corrects the former 0.352 W4-QAT claim: the pilot/ladder STE did not
quantize the forward pass. It also records the v22 B0 control and checkpoint
round-trip issues. See [research_audit/](research_audit/) for code findings,
focused tests, experiment classifications, environment, and a proposed rerun plan.

The OCTMNIST section below remains the frozen Phase-1 record; it is separate from
the COCO Phase-2 evidence.

# ResNet-18 on OCTMNIST

Run the Phase 1 commands from the project root:

```bash
cd /home/haniye/master_thesis
.venv/bin/python -m phase1.check_data
.venv/bin/python -m phase1.compute_stats
.venv/bin/python -m phase1.data_loader
```

The configuration is in `configs/phase1.yaml`. Compute statistics before running
the data loader; it reads `artifacts/dataset_statistics.json`.

The local `octmnist_224.npz` contains 224 × 224 grayscale OCT images:
97,477 training, 10,832 validation, and 1,000 test examples. Class IDs are
0: choroidal neovascularization, 1: diabetic macular edema, 2: drusen, 3: normal.
The older scripts in `data/` target DermaMNIST; use the root training script for OCTMNIST.

Use the existing virtual environment (PyTorch, torchvision, NumPy, Pillow):

```bash
.venv/bin/python train_resnet18.py --smoke-test --batch-size 8 --output runs/resnet18_smoke
.venv/bin/python train_resnet18.py --epochs 10 --batch-size 32
```

The script automatically uses CUDA when available. To require a GPU:

```bash
.venv/bin/python train_resnet18.py --device cuda --epochs 10 --batch-size 32 --workers 4
```

Training fine-tunes all ImageNet-initialized ResNet-18 layers with a four-class
head, AdamW (learning rate 0.0001, weight decay 0.0001), cross-entropy, and a
cosine learning-rate schedule. Grayscale images become three-channel RGB;
inputs use ImageNet normalization and training uses random horizontal flips.
The official dataset splits are preserved. The test split is evaluated once
after training, using the checkpoint with the highest validation accuracy.
The random seed defaults to 42; exact reproducibility across devices is not guaranteed.
Use `--from-scratch` to disable pretrained weights.

The first run extracts the archive into `octmnist_224_cache/` (about 5.5 GB).
Subsequent runs reuse memory-mapped arrays to avoid loading all images into RAM.
Pretrained weights must be cached or downloadable by torchvision.

Outputs are saved under `runs/resnet18_octmnist/`: `best.pt`, `last.pt`,
`config.json`, `history.json`, and `test_metrics.json`. Metrics include loss,
accuracy, balanced accuracy, and a confusion matrix (rows: true labels;
columns: predictions). Use a separate `--output` directory for each experiment.
Smoke tests use only 16 examples per split and do not estimate model quality.

References: [MedMNIST dataset metadata](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)
and [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).

## Training, cancellation, and resume

The Phase 1 trainer uses `configs/phase1.yaml`. It saves an atomic `*_last.pt`
checkpoint after every completed epoch. Pressing Ctrl+C or sending SIGTERM asks
the trainer to finish its current epoch, validate, save the checkpoint, and exit.
Resume with:

```bash
.venv/bin/python -m phase1.train --architecture resnet18 --seed 0 \
  --resume artifacts/checkpoints/resnet18_fp32_seed0_last.pt
```

The default loader uses batch size 64, two worker processes with one prefetched
batch each, and no pinned-memory copy. When `octmnist_224_cache/*.npy` exists beside the project data, the loader
opens it as read-only memory maps so it does not eagerly load the full dataset
into RAM. A hard kill or operating-system out-of-memory kill cannot run a signal
handler; in that case, resume from the last completed epoch checkpoint.

---
**STATUS (2026-10): FROZEN.** This is the completed OCTMNIST Phase-1 record
(checkpoints, logs, results, configs kept as evidence; raw npz data removed,
re-downloadable via data/download_data.py). The COCO detection, quantization,
and ECE follow-on is documented separately above and in `PROJECT_REPORT.md`.
