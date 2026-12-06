#!/usr/bin/env bash
# Chạy 1 mạch từ đầu tới bảng kết quả:
#   1. cài môi trường (+ tách SigLIP2)
#   2. tải 100K ảnh LLaVA (chạy nền, song song với bước 3)
#   3. chạy thử: smoke test + 20 bước train thật, đo VRAM
#   4. mọi run (A1 A2 R1..R6 Q0) rồi gom bảng kết quả
# Bị ngắt ở đâu thì chạy lại `bash go.sh`: bước nào xong rồi sẽ được bỏ qua.
# Biến môi trường của run_all.sh (RUNS, TRAIN_ARGS, EVAL_ARGS, KEEP_LLAVA, ...) dùng được ở đây.
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh
mkdir -p "$WORK_DIR/logs"
LOG="$WORK_DIR/logs/go_$(date +%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "######## $* ($(date '+%m-%d %H:%M'))"; }
echo "log: $LOG"

step "1/4 môi trường"
if [ -f "$VENV/.setup_ok" ] && [ -f "$ROOT/models/siglip2-so400m-vision/config.json" ]; then
  echo "đã cài, bỏ qua"
else
  bash setup_env.sh || { echo "!! cài môi trường lỗi, dừng"; exit 1; }
  touch "$VENV/.setup_ok"
fi
source "$VENV/bin/activate"

ALIGN_DONE=0
[ -f "$WORK_DIR/runs/A1/DONE" ] && [ -f "$WORK_DIR/runs/A2/DONE" ] && ALIGN_DONE=1

step "2/4 data LLaVA (chạy nền, log: $WORK_DIR/logs/prep_llava.log)"
PREP=""
if [ $ALIGN_DONE = 1 ]; then
  echo "A1, A2 đã xong, không cần data LLaVA"
else
  python scripts/prep_llava.py > "$WORK_DIR/logs/prep_llava.log" 2>&1 &
  PREP=$!
fi

step "3/4 chạy thử"
if [ -f "$WORK_DIR/runs/A1/DONE" ] || [ -f "$WORK_DIR/runs/A1/last.pt" ]; then
  echo "đã chạy thật rồi, bỏ qua chạy thử"
else
  bash run_all.sh check || { echo "!! chạy thử lỗi, dừng"; [ -n "$PREP" ] && kill "$PREP"; exit 1; }
fi

if [ -n "$PREP" ]; then
  echo "chờ tải xong data LLaVA ..."
  wait "$PREP" || { echo "!! prep_llava lỗi:"; tail -20 "$WORK_DIR/logs/prep_llava.log"; exit 1; }
  tail -1 "$WORK_DIR/logs/prep_llava.log"
fi

step "4/4 mọi run"
bash run_all.sh || { echo "!! run_all dừng vì lỗi, sửa xong chạy lại bash go.sh"; exit 1; }
step "xong. Bảng kết quả: $WORK_DIR/results_test.md"
cat "$WORK_DIR/results_test.md" 2>/dev/null || true
