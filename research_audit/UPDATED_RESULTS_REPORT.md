# Updated COCO Quantization Results Report

## Executive summary

The project studies YOLOv8 COCO object detection under weight-only low-bit quantization. The central result remains that naive W4 post-training quantization causes severe accuracy loss, while QAT runs using a corrected straight-through estimator recover substantially more accuracy. However, the project's previously cited **0.351–0.352 pilot/ladder result is not valid W4-QAT evidence**: the engine used by those launchers had an STE expression whose forward value algebraically equals the unquantized weight. It must not be reported as a W4 result.

Corrected-STE A-family runs logged approximately **0.332–0.334 mAP50–95**. Some stored checkpoint rechecks do not reproduce the training logs, so these are provisional until checkpoint inference is revalidated. v22 selective W8/self-KD runs logged approximately 0.341–0.343, but the B0 control accidentally enabled self-KD and the historical self-KD teacher was not kept in eval mode. Those numbers are exploratory, not a validated attribution study.

No full training was launched during this audit. No independent COCO test-set result, verified W4 hardware deployment, complete-model low-bit size, or end-to-end W4 latency is available.

## Experimental setting

- Dataset: COCO 2017; training uses a recorded 20,000-image subset; validation uses COCO val2017 (5,000 images).
- Primary model: YOLOv8n.
- Main metric: Ultralytics mAP50–95.
- QAT scheme: per-output-channel symmetric weight fake quantization on 44 convolution blocks; the stem and full Detect head remain FP32. Activations are not quantized.
- The stated W4/W8 experiments are therefore mixed-precision weight-only simulations, not fully integer models.
- ECE uses COCOeval true-positive matching at IoU 0.5 and 15 equal-width confidence bins; thresholded figures use confidence ≥0.25.

## Results and evidence quality

| Experiment | Recorded result | Audit interpretation |
|---|---:|---|
| YOLOv8n pretrained FP32 | mAP50–95 0.3682 | Historical validation baseline |
| W4 PTQ, max scale | 0.041 | Severe PTQ accuracy loss |
| W4 PTQ, MSE scale | 0.051 | Small recovery; still far below baseline |
| Legacy pilot/ladder | around 0.351–0.352 | Invalid as W4-QAT evidence; forward path was effectively unquantized |
| Corrected-STE A-family W4 QAT | 0.33179–0.33361 in recorded seed results | Real fake-quant QAT evidence, but checkpoint rechecks and save/load behavior need validation |
| v21 selective W8/W4 nearest PTQ (arm b) | 0.259463 | One recorded PTQ result; target-weight estimate only |
| v22 A, all-W4 plus self-KD | 0.33319, one seed | Exploratory; teacher BN and checkpoint inference limitations |
| v22 B, selective W8 plus self-KD | 0.34142, 0.34338, 0.34234 | Exploratory; not a clean causal result |
| v22 B0, intended no-self-KD control | same per-seed values as B | Invalid control: logs say `self_kd=on` |
| FP32 fine-tuned G teacher, G_s2 | mAP50–95 0.3577; thresholded ECE 0.0619 | FP32 fine-tuning, not QAT |

The A-family values are the recorded final validation rows. The ledger contains checkpoint rechecks that differ for some runs (for example A_s2's logged 0.332 versus recheck 0.316). Do not use the training aggregate alone as a final checkpoint result.

The v21 mixed target-weight estimate is 1.220608 MB, compared with 1.12512 MB for all-targeted-W4. These figures exclude FP32 model portions, scales, metadata, and runtime packaging; they are not complete model sizes.

## Calibration

Historical `results_ece.csv` values include:

| Model/run | mAP50–95 | ECE at confidence ≥0.25 |
|---|---:|---:|
| Pretrained FP32 YOLOv8n | 0.3682 | 0.1213 |
| A_s0 | 0.3337 | 0.0792 |
| A_s1 | 0.3300 | 0.0752 |
| A_s2 | 0.3320 | 0.0685 |
| G_s2 FP32 fine-tuned | 0.3577 | 0.0619 |

These are historical checkpoint-evaluation results, not paired ECE for the invalid 0.352 pilot result. Lower ECE coexists with lower mAP and precision at the selected threshold; it does not alone establish better detector utility. Corrected-STE final checkpoints should be re-evaluated with hashes for prediction files and model checkpoints.

## Additional analysis

- The layer sensitivity table has 44 rows, with 10 layers having drop ≥0.010. Recomputed correlations: Pearson −0.320258 (p≈0.03406), Spearman −0.259338 (p≈0.08914); interpret as exploratory.
- v21 calibration images are directly resized to square 640×640 and captured activations are cropped. This differs from YOLO letterboxing and may affect calibration representativeness.
- A read-only load of one historical v22 checkpoint found that FP16 serialization followed by a second dynamic fake quantization changes outputs relative to direct use of stored weights. The measured synthetic-input output difference is not an AP estimate. New checkpoint saves now bypass that second quantization during eval; historical artifacts need explicit rechecks.

## Conclusion

The supportable claim is that corrected-STE weight-QAT has promising validation performance near 0.33 mAP50–95 in this setup, above the recorded W4 PTQ baselines but below the FP32 baseline. The former 0.352 headline must be withdrawn as a W4-QAT result. The v22 sensitivity/self-KD benefit is not yet isolated. Fresh, controlled training and checkpoint/ECE revalidation are required before making stronger claims.

For detailed bug evidence, tests, experiment classifications, environment, and proposed reruns, see [CODE_AUDIT.md](CODE_AUDIT.md), [TEST_RESULTS.md](TEST_RESULTS.md), [EXPERIMENT_REGISTRY.csv](EXPERIMENT_REGISTRY.csv), [ENVIRONMENT.md](ENVIRONMENT.md), and [RERUN_PLAN.md](RERUN_PLAN.md).
