#!/bin/bash
cd ~/master_thesis
echo "=== در حال اجرا ==="
ps aux | grep -v grep | grep -o "\-\-name [^ ]*\|name=[^ ]*" | sort -u || true
[ -z "$(ps aux | grep -v grep | grep 'qat_engine_v17\|yolo detect')" ] && echo "هیچ آموزشی در حال اجرا نیست"
echo
echo "=== GPU ==="
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader
echo
echo "=== آخرین اجرا ==="
L=$(ls -t logs/e10lr4_*.txt 2>/dev/null | head -1)
echo "فایل: $L"
echo "تعداد epoch تمام‌شده: $(grep -cE '^\s+all\s+' $L)"
grep -q "\[qat\] DONE\|epochs completed" $L && echo "وضعیت: تمام شده ✅" || echo "وضعیت: تمام نشده"
grep -iq "Traceback\|Killed\|out of memory" $L && { echo "⚠️ خطا پیدا شد:"; grep -i -m3 "Error\|Killed\|out of memory" $L; }
echo "آخرین نتیجه:"; grep -E '^\s+all\s+' $L | tail -1
