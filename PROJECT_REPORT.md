# Project Results Report

**Evidence snapshot:** 10 December 2026  
**Project scope used here:** COCO 2017 object detection, YOLOv8, weight quantization and calibration  
**Primary model:** YOLOv8n; YOLOv8s appears in deployment and PTQ comparisons

## Executive summary

This project examined whether low-bit weight quantization could reduce YOLOv8 model size while retaining COCO object-detection quality, and whether training-time adaptation and teacher guidance could recover accuracy lost to quantization. It also measured detection confidence calibration and compared TensorRT FP16/INT8 deployment with the FP32 baseline.

The central result is that **naive post-training W4 quantization is not viable for YOLOv8n in this setup**: its recorded mAP50–95 is 0.041, compared with 0.368 for the FP32 checkpoint. Quantization-aware training (QAT) substantially recovers accuracy: the strongest recorded all-W4 QAT run reached **0.352 mAP50–95** on COCO val2017, about 0.016 below the FP32 baseline. A later selective-precision experiment reached **0.342 mean mAP50–95 across three seeds**, with ten sensitive layers at W8 and the other targeted layers at W4. These are mixed-precision, weight-only experiments—not end-to-end all-layer INT4 deployments.

Detection ECE at the confidence threshold of 0.25 fell from **0.1213** for the pretrained FP32 YOLOv8n baseline to **0.0685–0.0792** in the three recorded A-family QAT runs. The best observed calibration value, 0.0619, belongs to the G-family fine-tuned FP32 model, not a W4 model. The calibration improvement therefore should not be attributed to the strongest W4 run, for which a paired ECE row is not present.

The results support QAT as a promising way to preserve accuracy under low-bit weight simulation. They do **not** yet establish a deployable W4 model, a statistically robust best configuration, or an independent test-set result. The v22 no-self-distillation control is invalid: its launcher overwrote the setting intended to disable self-distillation, and the logs confirm it was enabled.

## 1. Project question and scope

The work progressed through:

1. Establishing YOLOv8n/YOLOv8s FP32 and TensorRT FP16/INT8 reference performance.
2. Measuring the damage from W4 post-training quantization (PTQ).
3. Training W4 weight-quantized YOLOv8n variants, including teacher-guided and reliability-gated distillation.
4. Identifying quantization-sensitive layers and testing selective W8 protection and feature self-distillation.
5. Computing confidence calibration using official COCO detection matching.

The root [README.md](README.md) instead describes a frozen OCTMNIST/ResNet-18 Phase 1 and calls COCO the successor project. The scripts, data, logs, and ledgers examined for this report document the later COCO detection project. This report follows that experimental evidence; the README is not a complete guide to these results.

## 2. Data and evaluation protocol

- **Dataset:** COCO 2017, 80 object classes.
- **Training data for Phase 2:** a frozen 20,000-image subset of COCO train2017, recorded in [data/subset20k/IMAGES_SAMPLED.txt](data/subset20k/IMAGES_SAMPLED.txt).
- **Evaluation data:** the full 5,000-image COCO val2017 split, containing 36,335 ground-truth instances in the recorded evaluation logs.
- **Input size and training recipe in the later QAT experiments:** 640-pixel images, batch size 8, SGD with learning rate 0.0001, and 10 epochs for the `e10lr4_*` runs.
- **Main accuracy metric:** Ultralytics mAP50–95. Precision, recall, and mAP50 are also present in training logs.
- **Calibration metric:** 15-bin equal-width ECE, at IoU 0.5, with a deployment-threshold result for detections having confidence ≥ 0.25. The code obtains TP/FP labels from COCOeval matching. The current [detection_ece.py](phase1/detection_ece.py) restricts evaluation to the COCO “all” area range to prevent duplicate counting and checks that counted detections do not exceed the prediction file’s detections.

The validation set was used repeatedly to select and compare experiments. No independent COCO test-set result is recorded, so the numbers below are validation results and may include selection optimism.

## 3. Methods evaluated

### 3.1 Reference and deployment models

YOLOv8n and YOLOv8s were evaluated as FP32 checkpoints and exported to TensorRT FP16 and INT8 engines. These provide deployment baselines rather than QAT results.

### 3.2 W4 PTQ and QAT

The W4 methods use per-output-channel symmetric weight quantization. The QAT engine fake-quantizes **44 convolution blocks**, while leaving the first stem block and the full Detect head in FP32. Activations are not quantized by this method. Accordingly, “W4” in this report means targeted weight-only W4 simulation with FP32 exceptions, not a fully integer model.

The training engine evolved to include a corrected straight-through estimator, frozen teacher batch-normalization behavior, binary head distillation, and optional CLIP or cached Grounding DINO guidance. Some runs also investigated loss schedules and reliability-gated teacher guidance. The v22 path adds normalized feature self-distillation at ten layers that were particularly sensitive to quantization.

### 3.3 Layer-sensitive PTQ experiment

[phase2/v21_rounding_fixes.py](phase2/v21_rounding_fixes.py) defines three PTQ arms: (b) selective W8 on sensitive layers, (a) AdaRound-lite for all target layers, and (c) their combination. In the checked-in [v21_results.csv](phase2/v21_results.csv), only arm **b** has a result. Its size figure is a weight-only estimate for the targeted convolution weights; it is not the size of a complete deployable checkpoint.

## 4. Results

### 4.1 FP32 and TensorRT reference results

| Model / backend | mAP50–95 | mAP50 | Inference time per image* |
|---|---:|---:|---:|
| YOLOv8n FP32 | 0.368 | 0.519 | 2.6 ms |
| YOLOv8n TensorRT FP16 | 0.368 | 0.519 | 1.3 ms |
| YOLOv8n TensorRT INT8 | 0.353 | 0.500 | 1.1 ms |
| YOLOv8s FP32 | 0.444 | 0.611 | 6.0 ms |
| YOLOv8s TensorRT FP16 | 0.444 | 0.610 | 1.7 ms |
| YOLOv8s TensorRT INT8 | 0.429 | 0.594 | 1.4 ms |

These are rounded from the validation logs. FP16 preserved the reported mAP for both model sizes and had lower inference time in these measurements. INT8 reduced mAP50–95 by about 0.015 for each model while also reducing inference time. Timings are hardware- and runtime-specific, from an NVIDIA GeForce RTX 4050 Laptop GPU; they are not latency guarantees for other devices.

The COCO AP field in [results_ece.csv](results_ece.csv) differs slightly from the Ultralytics mAP50–95 field for the same FP32 checkpoint (0.3739 vs. 0.3682). Comparisons in the tables below use the Ultralytics mAP50–95 column consistently unless explicitly noted.

### 4.2 Quantization accuracy

| Method / checkpoint | Recorded mAP50–95 | Seeds / status | Interpretation |
|---|---:|---|---|
| YOLOv8n FP32 pretrained | 0.368 | Reference | Baseline checkpoint |
| W4 PTQ, max scale | 0.041 | One run | Severe accuracy collapse |
| W4 PTQ, MSE scale | 0.051 | One run | Small recovery; still unusable relative to baseline |
| W4 QAT pilot / ladder | **0.352** | Best observed single runs | Strongest recorded all-W4 QAT result |
| W4 PTQ + W8 sensitive-layer set (v21 arm b) | 0.2595 | One run | Reported weight-only estimate: 1.221 MB for targeted layers |
| v22 all-W4 self-KD (A) | 0.333 | One seed | Preliminary; not a multi-seed estimate |
| v22 W4/W8 sensitive layers (B) | 0.341–0.343; mean **0.342** | Three seeds | Ten damage layers at W8; remaining targeted layers at W4 |
| v22 nominal B0 control | 0.341–0.343; mean **0.342** | Three logged runs | Not a valid no-self-KD control; logs show self-KD enabled |

The best recorded all-W4 QAT mAP50–95 of 0.352 is 0.016 below the FP32 reference, a roughly 4.4% relative decrease. The v21 PTQ result is a different method from QAT: selective W8 protection raised mAP substantially over W4 PTQ, but 0.2595 remains well below QAT and FP32.

The 10-epoch run-family aggregates show configuration sensitivity:

| Run family | Mean mAP50–95 | n | Notes |
|---|---:|---:|---|
| A | 0.3330 | 3 | W4 QAT; recorded seeds 0–2 |
| CS | 0.3330 | 3 | W4 QAT; recorded seeds 0–2 |
| C | 0.3315 | 2 | Only two complete seeds found |
| F_T4 | 0.3293 | 3 | CLIP-guided QAT, temperature 4 |
| GD | 0.3313 | 3 | Grounding DINO guidance |
| GDrel | 0.3320 | 3 | Reliability-gated Grounding DINO guidance, threshold 0.7 |
| GDrel05 | 0.3310 | 2 | Reliability threshold 0.5; two complete seeds |
| v22 B | 0.3420 | 3 | Selective W8 + self-KD |
| v22 B0 | 0.3420 | 3 | Logged configuration also has self-KD enabled |

The G family is intentionally not listed as W4 QAT: its logs show standard Ultralytics fine-tuning without the QAT engine. Its two recorded runs averaged 0.3570 mAP50–95 and served as the fixed FP32 teacher for v22. It should not be used as evidence that W4 quantization reached 0.357.

### 4.3 Calibration results

ECE is measured at confidence ≥ 0.25, with 15 bins and COCOeval matching at IoU 0.5.

| Model/run | mAP50–95 | ECE at confidence ≥ 0.25 | Precision at threshold |
|---|---:|---:|---:|
| YOLOv8n FP32 pretrained | 0.3682 | 0.1213 | 0.7107 |
| A_s0 QAT | 0.3337 | 0.0792 | 0.6542 |
| A_s1 QAT | 0.3300 | 0.0752 | 0.6475 |
| A_s2 QAT | 0.3320 | **0.0685** | 0.6421 |
| G_s2 FP32 fine-tuned teacher | 0.3577 | 0.0619 | 0.6486 |

The three A-family results show lower thresholded ECE than the pretrained FP32 reference, with a 0.042–0.053 absolute reduction (about 35–44%). This comes alongside a lower mAP50–95 and lower precision at the selected confidence threshold. G_s2 has still lower ECE, but it is a fine-tuned FP32 teacher, not a W4 checkpoint. ECE over all detections is also in the ledger, but it is a separate operating regime and should not be substituted for thresholded ECE.

Reliability diagrams and supporting ledger:

- [YOLOv8n FP32 reliability diagram](figs/reliability_yolov8n_fp32.svg)
- [YOLOv8n W4 pilot reliability diagram](figs/reliability_yolov8n_w4a32_pilot.svg)
- [YOLOv8n TensorRT FP16 reliability diagram](figs/reliability_yolov8n_fp16trt.svg)
- [YOLOv8n TensorRT INT8 reliability diagram](figs/reliability_yolov8n_int8trt.svg)
- [results_ece.csv](results_ece.csv)

The calibration ledger does not contain a paired ECE row for the strongest 0.352 all-W4 QAT checkpoint or the v22 mixed W4/W8 runs. Their calibration performance remains unestablished in the current record.

## 5. Interpretation

1. **Quantization-aware adaptation is essential at W4 in this setup.** Direct W4 PTQ produces a very large accuracy loss. QAT moves the result from approximately 0.04–0.05 mAP50–95 to a best observed value of 0.352.
2. **The best W4 result is promising but not yet robustly established.** The 0.352 value is from single-run pilot/ladder entries; the later A-family three-seed mean is 0.333. The records do not establish that one configuration consistently achieves the pilot’s peak.
3. **Selective W8 protection helps, but the v21 PTQ result remains short of the target.** The 10-layer safety set improves on naive W4 PTQ, but the sole recorded result is 0.2595. The AdaRound arms described in code have no result rows in the current CSV.
4. **Calibration improves in some evaluated runs, with an accuracy/precision tradeoff.** The thresholded ECE decrease is real in the ledger under the documented matching procedure, but it does not by itself imply improved detection quality or deployment utility.
5. **Current evidence does not isolate the effect of v22 self-distillation.** The launcher assigns the self-KD options after its arm selection, overwriting the empty setting for B0. Both B and B0 logs say `self_kd=on`. Their metric similarity therefore cannot be interpreted as “self-KD provides no gain.”
6. **The current low-bit evidence is not a full deployment result.** The QAT experiments retain FP32 stem and Detect-head layers and do not provide a TensorRT W4 engine, end-to-end model size, or W4 inference latency.

## 6. Limitations and reproducibility notes

- All reported detection metrics are on COCO val2017, which was evaluated repeatedly during experimentation. There is no independent held-out test result in the available artifacts.
- The strongest pure-W4 QAT result is not supported by a multi-seed summary. Some families have only one or two complete seeds.
- The G-family seed logs use different recorded software versions (Ultralytics 8.4.183 / Torch 2.14.1 and Ultralytics 8.4.163 / Torch 2.14.0), which weakens direct seed-to-seed reproducibility.
- `results_e10lr4.csv` is an earlier ledger and does not include every later run. Later logs and `results_ece.csv` should be considered alongside it; results must be tied to the exact run family and checkpoint.
- The v22 B0 launcher bug invalidates the intended no-self-KD comparison.
- The v21 result file contains only the selective-W8 arm b result; it does not establish AdaRound-lite or combined-arm performance.
- Reported v21 size values cover only quantized target-layer weights and omit the FP32 portions, scales, model structure, and runtime packaging.
- W4 QAT is a fake-quantized training/evaluation workflow in the current logs, not evidence of a hardware-accelerated W4 runtime.
- The root README describes OCTMNIST rather than the COCO Phase-2 evidence summarized here.

## 7. Recommended next experiments

1. Correct the v22 launcher so B0 truly disables self-KD, verify its logged configuration before launch, and rerun B and B0 with the same three seeds and software environment.
2. Repeat the best all-W4 QAT configuration for at least three seeds with a frozen engine/config hash and report mean, standard deviation, and per-seed metrics.
3. Complete v21 arms a and c, with calibration seed and image manifest recorded, and include model-level storage—not only targeted-weight estimates.
4. Evaluate ECE and AP-by-object-size for the best W4 and mixed W4/W8 checkpoints using the same fixed prediction/evaluation pipeline.
5. Export the final quantized checkpoint to a supported deployment backend and measure full model size, latency, throughput, and memory on the target hardware.
6. Reserve a genuinely independent test set or another untouched evaluation corpus for a final, single-use performance estimate.
7. Update the project README to explain the COCO results and distinguish them from the earlier OCTMNIST phase.

## 8. Evidence index

- Dataset and run definitions: [coco_train20k.yaml](coco_train20k.yaml), [phase2/run_grid_n.sh](phase2/run_grid_n.sh), [phase2/run_v22.sh](phase2/run_v22.sh)
- QAT engine and quantizer: [phase2/qat_w4a32_quant.py](phase2/qat_w4a32_quant.py), [phase2/phase2_gat_w4a32_v22.py](phase2/phase2_gat_w4a32_v22.py)
- Layer-sensitivity and PTQ arms: [phase2/layer_damage_one.csv](phase2/layer_damage_one.csv), [phase2/v21_rounding_fixes.py](phase2/v21_rounding_fixes.py), [phase2/v21_results.csv](phase2/v21_results.csv)
- Detection calibration method: [phase1/detection_ece.py](phase1/detection_ece.py)
- Primary metric ledgers: [results_e10lr4.csv](results_e10lr4.csv), [results_ece.csv](results_ece.csv)
- Run evidence: `logs/fp32_yolov8n_json.txt`, `logs/int8trt_yolov8n.txt`, `logs/fp16trt_yolov8n.txt`, `logs/grid_ladder_n_ce_dkl_mu1_s0.txt`, `logs/e10lr4_v22B_s*.txt`, and `logs/e10lr4_v22B0_s*.txt`.
