# Code and experiment audit

## Scope and evidence

Audit branch: `research/code-audit-and-fixes`, based on `9d8e27b18c4985c3282f2db79bb567705f7d4eb0`.

The audit inspected the v22 trainer and launcher, v21 calibration/AdaRound implementation, historical launchers and logs, the COCO ECE evaluator, selected result ledgers/checkpoints, and Ultralytics 8.4.183 checkpoint behavior. No full training was started. Historical files and checkpoints were not edited.

## Findings

### Confirmed defects

1. **The pilot/grid STE did not quantize the forward pass.** In `phase2/qat_w4a32_quant.py`, `round(x) + (x - round(x)).detach()` evaluates to `x`; because `round` has zero derivative, the weight gradient through this expression is also zero. The pilot and ladder launchers use that engine. Their approximately 0.351–0.352 mAP50–95 results are not W4-QAT evidence. The active engine's default now uses a clamped, rounded forward with a straight-through gradient.
2. **The v22 B0 launcher enabled self-KD.** Its shared argument string overrode the arm's intended off setting. All three historical B0 logs say `self_kd=on`; those runs cannot measure the no-self-KD control.
3. **v21 activation captures were attached to the wrong model instance.** The code copied the model, attached the hook to the original Conv2d, and ran the copy. Missing captures could silently fall back to nearest rounding. The fixed path hooks the copied model and fails loudly on incomplete captures.
4. **v21 training-split paths were resolved incorrectly.** The previous resolver could interpret `train: images/train` relative to the YAML file instead of the YAML `path` dataset root. It now resolves YAML paths, lists, and explicit `--calib-dir` input consistently and rejects insufficient/missing images.
5. **The v22 registered self-KD teacher was not guaranteed to stay in eval mode.** `student.train()` recursively changed the teacher's BatchNorm layers to train mode. The frozen-teacher wrapper now keeps teacher parameters and BatchNorm statistics fixed.
6. **Historical v22 checkpoints can be fake-quantized twice at inference.** A read-only probe of `e10lr4_v22B_s0/weights/best.pt` found 44 custom quantizer wrappers. Re-applying fake quantization after FP16 checkpoint serialization changed 1,333,525 of 2,250,240 stored target-weight values by a nonzero floating-point amount (maximum absolute weight difference 0.000301808). On one synthetic 320×320 input, wrapper inference and direct inference using stored weights differed by up to 0.41284 in an output tensor. This is a numerical diagnostic, not an AP estimate. New checkpoints mark materialized weights and bypass a second quantization for eval/inference; training still quantizes dynamically. Historical checkpoints do not carry that marker and require re-evaluation.

### Validity and methodology qualifications

- The pilot/ladder scores near 0.352 remain observed validation scores for their recorded runs, but their weights were not W4-quantized in the forward pass. They must not be presented as W4 results.
- Corrected-STE A-family runs are actual fake-quantized QAT; their logged validation mAP50–95 values are about 0.332–0.334. Some checkpoint rechecks differ from the logged values, so the final checkpoint results are not settled.
- v22 A/B are exploratory corrected-STE QAT runs. The self-KD teacher's BatchNorm behavior was not frozen in those historical runs, and the checkpoint inference path was not consistent with the training-time fake-quant path.
- v22 B and B0 have identical per-seed reported metrics in the stored results, but this is not an attribution result: all B0 logs enabled self-KD, and the teacher had the mode issue above.
- v21 arm b (nearest-round PTQ with selective W8) is the only result in `phase2/v21_results.csv`. AdaRound arms a/c were not recorded as completed results; the hook/path fixes do not retroactively validate their missing results.
- The sensitivity calculation has 44 layer rows, 10 with observed drop at least 0.010. Recalculation gives Pearson correlation −0.320258 (p≈0.03406) and Spearman correlation −0.259338 (p≈0.08914) between the measured sensitivity fields. These are exploratory associations, not proof that the safety-layer intervention causes the measured accuracy change.
- The v21 target-weight storage estimates (1.220608 MB for its mixed W4/W8 target weights, 1.12512 MB for all-targeted-W4) exclude FP32 parts, scales, metadata, runtime packaging, and the full model. They are not deployed model sizes.
- v21 uses direct square resize rather than YOLO letterboxing and randomly crops activation maps for calibration. These choices affect representativeness and should be documented/controlled in a future experiment, not silently changed when reproducing the historical arms.
- The synthetic ECE test confirms a prediction matched once rather than being duplicated by multiple COCO area ranges. This tests matching/counting behavior, not the validity of every historical ECE CSV row.

## Checkpoint and deployment semantics

Ultralytics' `BaseTrainer.save_model` deep-copies and converts the EMA model to FP16. Its `qat_state`/`strip_qat` path applies to ModelOpt QAT models; these project Conv wrappers are custom classes and do not receive that ModelOpt conversion. The v22 override materializes fake-quant weights in EMA before the base save. Before this audit, the saved wrapper then re-quantized those serialized weights on inference. The new checkpoint marker prevents that second quantization while leaving the live EMA restored after saving.

This fixes future saves made with the audited engine. It does not repair historical checkpoints or establish a hardware W4 deployment: the model retains FP32 stem/Detect-head portions, and no W4 runtime export/latency test is in evidence.

## Current conclusion

The repository contains useful exploratory evidence that QAT can recover much of W4 PTQ's accuracy loss, but its highest previously advertised W4 result is invalid as W4 evidence. Corrected-STE results and mixed-precision v22 results need fresh checkpoint verification; the v22 self-KD ablation needs a real B0 rerun. Do not start full training until the proposed reruns and report classifications are reviewed.
