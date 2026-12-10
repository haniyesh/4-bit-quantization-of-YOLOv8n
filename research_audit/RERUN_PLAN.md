# Proposed rerun plan

No full runs have been launched. Review and approve this plan before training.

## 0. Freeze provenance

- Keep the 20,000-image manifest unchanged; record its SHA256 (`767d618eb1276ede9887da8e1dbe3270d1f94033621e8312cd72cdcda738ef70`).
- Record the exact dataset YAML, base model checkpoint hash, source commit, engine MD5, PyTorch/Ultralytics versions, CUDA/driver/GPU, and all CLI arguments.
- Use fresh experiment names/output directories; do not overwrite historical logs or checkpoints.

## 1. Small smoke checks

- Run one short corrected-STE QAT smoke with self-KD disabled; verify quantized forward values, nonzero weight gradients, saved-checkpoint behavior, and resume/training behavior.
- Run one self-KD smoke with the frozen teacher; verify teacher remains in eval and BN buffers do not change.
- Save, reload, and compare fixed-input outputs before consuming a full COCO run.
- Dry-run A, B, and B0 launch configurations; confirm B0 has no teacher path and logs `self_kd=off`.

## 2. Controlled v22 study

If the intended question remains the incremental effect of self-KD, compare B and B0 with the same base weights, data order policy, optimizer, seeds, and software. Include A only if all-W4 versus selective W8 remains a separate question. Use at least three predeclared seeds, fresh run names, and the same frozen FP32 teacher for A/B.

For each run, archive the exact config and engine hash; verify the first CONFIG line before training. Do not infer the result from run names. Report each seed, mean, standard deviation, and paired B−B0 differences.

## 3. Re-evaluation and calibration

- Evaluate the exact best and last checkpoint files with the same COCO val manifest and explicit inference engine.
- Confirm checkpoint load/save output parity on fixed inputs before reporting AP.
- Recompute thresholded and all-detection ECE, with the same COCOeval IoU matching, max detections, and confidence threshold. Record the full prediction JSON hashes.
- Keep training validation, checkpoint recheck, and ECE prediction results as separate rows.

## 4. Optional PTQ and deployment work

- Run v21 AdaRound arms only if they remain central to the thesis; fix image preprocessing/crop protocol prospectively and record calibration manifests.
- Only claim deployment after exporting a supported low-bit backend and measuring complete artifact size, accuracy, latency, throughput, and memory on specified hardware. Target weights alone are not model size.

## Stop conditions

- Stop before multi-seed training if the checkpoint marker does not survive save/load or training resume.
- Stop and investigate if frozen teacher BN buffers change, if B0's configuration/log says self-KD is on, or if W4 forward outputs equal the unquantized weights.
- Do not treat validation selection as a test-set estimate. Reserve a genuinely untouched test set if one is available.
