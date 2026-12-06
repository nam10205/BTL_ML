#!/usr/bin/env bash
# Chạy lần lượt các run (train rồi eval). Chạy lại thì bỏ qua phần đã xong, run dở thì tự --resume.
#   bash run_all.sh                       # A1 A2 R1 R2 R3 R4 R5 R6 Q0
#   RUNS="R7" bash run_all.sh             # chỉ chạy R7
#   TRAIN_ARGS="--bs 4 --accum 4" bash run_all.sh   # thêm tham số cho train.py (EVAL_ARGS cho eval.py)
#   bash run_all.sh check                 # chạy thử: test logic + 20 bước train thật để đo VRAM/tốc độ
# Tự dọn để đỡ tốn đĩa: xong A1 và A2 thì xoá ảnh LLaVA (KEEP_LLAVA=1 để giữ),
# xong Q0 thì xoá Qwen3-VL-2B khỏi cache (KEEP_Q0_MODEL=1 để giữ).
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh
source "$VENV/bin/activate"
mkdir -p "$WORK_DIR/logs"
LOG="$WORK_DIR/logs/run_all_$(date +%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1
echo "== $(date)  log: $LOG"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

if [ "${1:-}" = "check" ]; then
  python tests/smoke_test.py || exit 1
  if [ -e "$WORK_DIR/runs/A2" ] && [ ! -f "$WORK_DIR/runs/A2/final.pt" ]; then
    echo "!! A2 đang chạy dở: không tạo ckpt giả để khỏi đè lên. Bỏ qua bước đo VRAM SFT."; exit 0
  fi
  [ -f "$WORK_DIR/runs/A2/final.pt" ] || { mkdir -p "$WORK_DIR/runs/A2"; python - <<'EOF'
# ckpt alignment giả (chỉ để chạy thử SFT trước khi có A2 thật); bị xoá ngay sau đó
import os, torch
from common import *
from data import build_tokenizer
from model import DiffVLM
tok, ids = build_tokenizer(LLM_NAME)
m = DiffVLM(VISION_NAME, LLM_NAME, ids, pe="mrope-i-reset")
torch.save(m.trainable_state(), os.path.join(os.environ["WORK_DIR"], "runs/A2/final.pt"))
open(os.path.join(os.environ["WORK_DIR"], "runs/A2/FAKE"), "w").close()
EOF
  }
  python train.py --run R4 --name check_R4 --limit 400 --max_steps 20 --log_every 5 || exit 1
  if [ -f "$WORK_DIR/runs/A2/FAKE" ]; then rm -rf "$WORK_DIR/runs/A2"; fi
  python - <<'EOF'
import json, os
h = [json.loads(l) for l in open(os.path.join(os.environ["WORK_DIR"], "runs/check_R4/history.jsonl")) if '"mem_gb"' in l]
print(f"VRAM đỉnh (torch): {max(x['mem_gb'] for x in h):.1f} GB / trần {os.environ['MAX_VRAM_GB']} GB")
EOF
  rm -rf "$WORK_DIR/runs/check_R4"
  echo "== check xong"
  exit 0
fi

RUNS="${RUNS:-A1 A2 R1 R2 R3 R4 R5 R6 Q0}"
for r in $RUNS; do
  d="$WORK_DIR/runs/$r"
  echo "================ $r  $(date)"
  if [ "$r" = "Q0" ]; then
    [ -f "$d/pred_test_metrics.json" ] || python scripts/eval_qwen3vl.py ${EVAL_ARGS:-} || echo "!! Q0 lỗi"
    if [ -f "$d/pred_test_metrics.json" ] && [ -z "${KEEP_Q0_MODEL:-}" ]; then
      rm -rf "$HF_HOME/hub/models--Qwen--Qwen3-VL-2B-Instruct" && echo "đã xoá Qwen3-VL-2B khỏi cache"
    fi
    continue
  fi
  if [ ! -f "$d/DONE" ]; then
    python train.py --run "$r" --resume ${TRAIN_ARGS:-} || { echo "!! train $r lỗi, dừng"; exit 1; }
  fi
  if [ -f "$WORK_DIR/runs/A1/DONE" ] && [ -f "$WORK_DIR/runs/A2/DONE" ] && [ -d "$LLAVA_DIR/images" ] && [ -z "${KEEP_LLAVA:-}" ]; then
    rm -rf "$LLAVA_DIR/images" "$LLAVA_DIR/align.jsonl" && echo "A1, A2 xong: đã xoá ảnh LLaVA"
  fi
  if [[ "$r" == R* ]] && [ ! -f "$d/pred_test_metrics.json" ]; then
    python eval.py --run "$r" ${EVAL_ARGS:-} || echo "!! eval $r lỗi (train vẫn giữ nguyên)"
  fi
done
python scripts/summarize.py
echo "== xong tất cả $(date)"
