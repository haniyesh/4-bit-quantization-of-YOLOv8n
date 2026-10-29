source ~/master_thesis/.thesisvenv/bin/activate
cd ~/master_thesis
set -o pipefail
ANN=$(find ~/master_thesis/data -name instances_val2017.json | head -1); echo "ANN=$ANN"

yolo detect val model=yolov8n.pt data=coco_val.yaml save_json=True plots=False 2>&1 | tee logs/fp32_yolov8n_json.txt && \
python phase1/detection_ece.py --pred $(ls -dt runs/detect/val*/predictions.json | head -1) --gt "$ANN" --label yolov8n-fp32 --svg figs/reliability_yolov8n_fp32.svg
yolo detect val model=yolov8s.pt data=coco_val.yaml save_json=True plots=False 2>&1 | tee logs/fp32_yolov8s_json.txt && \
python phase1/detection_ece.py --pred $(ls -dt runs/detect/val*/predictions.json | head -1) --gt "$ANN" --label yolov8s-fp32 --svg figs/reliability_yolov8s_fp32.svg
python phase1/w4a32_quant.py --model yolov8s.pt --data coco_val.yaml 2>&1 | tee logs/w4a32pilot_yolov8s.txt && \
python phase1/detection_ece.py --pred $(ls -dt runs/detect/val*/predictions.json | head -1) --gt "$ANN" --label yolov8s-w4a32-pilot --svg figs/reliability_yolov8s_w4a32_pilot.svg
python phase1/w4a32_quant.py --model yolov8n.pt --data coco_val.yaml 2>&1 | tee logs/w4a32pilot_yolov8n.txt && \
python phase1/detection_ece.py --pred $(ls -dt runs/detect/val*/predictions.json | head -1) --gt "$ANN" --label yolov8n-w4a32-pilot --svg figs/reliability_yolov8n_w4a32_pilot.svg

yolo export model=yolov8n.pt format=engine int8=True device=0 data=coco_val.yaml && mv yolov8n.engine yolov8n_int8.engine
yolo export model=yolov8s.pt format=engine int8=True device=0 data=coco_val.yaml && mv yolov8s.engine yolov8s_int8.engine
yolo export model=yolov8n.pt format=engine half=True device=0 data=coco_val.yaml && mv yolov8n.engine yolov8n_fp16.engine
yolo export model=yolov8s.pt format=engine half=True device=0 data=coco_val.yaml && mv yolov8s.engine yolov8s_fp16.engine
ls -la *.engine
yolo detect val model=yolov8n_fp16.engine data=coco_val.yaml save_json=True plots=False 2>&1 | tee logs/fp16trt_yolov8n.txt && \
python phase1/detection_ece.py --pred $(ls -dt runs/detect/val*/predictions.json | head -1) --gt "$ANN" --label yolov8n-fp16trt --svg figs/reliability_yolov8n_fp16trt.svg
yolo detect val model=yolov8s_fp16.engine data=coco_val.yaml save_json=True plots=False 2>&1 | tee logs/fp16trt_yolov8s.txt && \
python phase1/detection_ece.py --pred $(ls -dt runs/detect/val*/predictions.json | head -1) --gt "$ANN" --label yolov8s-fp16trt --svg figs/reliability_yolov8s_fp16trt.svg
yolo detect val model=yolov8n_int8.engine data=coco_val.yaml save_json=True plots=False 2>&1 | tee logs/int8trt_yolov8n.txt && \
python phase1/detection_ece.py --pred $(ls -dt runs/detect/val*/predictions.json | head -1) --gt "$ANN" --label yolov8n-int8trt --svg figs/reliability_yolov8n_int8trt.svg
yolo detect val model=yolov8s_int8.engine data=coco_val.yaml save_json=True plots=False 2>&1 | tee logs/int8trt_yolov8s.txt && \
python phase1/detection_ece.py --pred $(ls -dt runs/detect/val*/predictions.json | head -1) --gt "$ANN" --label yolov8s-int8trt --svg figs/reliability_yolov8s_int8trt.svg

grep -H "LEDGER-ROW" logs/*.txt
grep -H "^all" logs/*.txt
grep -H "Speed:" logs/*.txt
grep -H "area= *small" logs/*.txt
ls *.engine figs/*.svg