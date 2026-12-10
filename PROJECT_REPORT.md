,- Layer-sensitivity and PTQ arms: [phase2/layer_damage_one.csv](phase2/layer_damage_one.csv), [phase2/v21_rounding_fixes.py](phase2/v21_rounding_fixes.py), [phase2/v21_results.csv](phase2/v21_results.csv)
- Detection calibration method: [phase1/detection_ece.py](phase1/detection_ece.py)
- Primary metric ledgers: [results_e10lr4.csv](results_e10lr4.csv), [results_ece.csv](results_ece.csv)
- Run evidence: `logs/fp32_yolov8n_json.txt`, `logs/int8trt_yolov8n.txt`, `logs/fp16trt_yolov8n.txt`, `logs/grid_ladder_n_ce_dkl_mu1_s0.txt`, `logs/e10lr4_v22B_s*.txt`, and `logs/e10lr4_v22B0_s*.txt`.
- Full corrected audit, bug fixes, experiment registry, tests, environment, and rerun plan: [research_audit/](research_audit/).
