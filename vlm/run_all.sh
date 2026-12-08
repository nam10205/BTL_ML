#!/usr/bin/env bash
# Chạy lần lượt các run (train rồi eval). Chạy lại thì bỏ qua phần đã xong, run dở thì tự --resume.
#   bash run_all.sh                       # A1 A2 R1 R2 R3 R4 R5 R6 Q0
#   RUNS="R7" bash run_all.sh             # chỉ chạy R7
#   TRAIN_ARGS="--bs 4 --accum 4" bash run_all.sh   # thêm tham số cho train.py (EVAL_ARGS cho eval.py)
#   bash run_all.sh check                 # chạy thử: test logic + 20 bước train thật để đo VRAM/tốc độ
#   bash run_all.sh probe                 # đo VRAM và tốc độ của vài cách chạy (batch lớn, tắt checkpointing)
#   bash run_all.sh round2                # vòng 2: R8, R9, R10 và lặp seed (danh sách ROUND2 trong common.py),
#                                         # xong thì đo gate_norm và chạy bootstrap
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

if [ "${1:-}" = "probe" ]; then
  # Thử vài cách chạy nhanh hơn, mỗi cách 30 bước train thật trên R8, đo VRAM đỉnh và tốc độ.
  # Batch hiệu dụng giữ bằng 16 (bs x accum) như vòng 1, nên kết quả vẫn so được.
  [ -f "$WORK_DIR/runs/A1/final.pt" ] || { echo "!! thiếu A1/final.pt"; exit 1; }
  echo "trần VRAM: $MAX_VRAM_GB GB (đổi bằng MAX_VRAM_GB=22 bash run_all.sh probe)"
  for cfg in "--bs 8 --accum 2" "--bs 4 --accum 4 --no_gc" "--bs 8 --accum 2 --no_gc" "--bs 16 --accum 1 --no_gc"; do
    n="probe_$(echo $cfg | tr -d ' -')"
    rm -rf "$WORK_DIR/runs/$n"
    echo "---- $cfg"
    if python train.py --run R8 --name "$n" --limit 800 --max_steps 30 --log_every 10 $cfg > "$WORK_DIR/logs/$n.log" 2>&1; then
      python scripts/probe_report.py "$WORK_DIR/runs/$n"
    else
      if grep -q "OutOfMemory\|out of memory" "$WORK_DIR/logs/$n.log"; then
        echo "   hết VRAM (vượt trần $MAX_VRAM_GB GB)"
      else
        echo "   lỗi khác, xem $WORK_DIR/logs/$n.log"; tail -n 3 "$WORK_DIR/logs/$n.log" | sed 's/^/   /'
      fi
    fi
    rm -rf "$WORK_DIR/runs/$n"
  done
  lim=$(python -c "print(float('$MAX_VRAM_GB') - 1.5)")
  echo "Chọn cách nhanh nhất có VRAM đỉnh <= $lim GB, rồi chạy: MAX_VRAM_GB=$MAX_VRAM_GB TRAIN_ARGS=\"<cách đó>\" bash run_all.sh round2"
  exit 0
fi

ROUND=1
if [ "${1:-}" = "round2" ]; then
  ROUND=2
  RUNS="${RUNS:-$(python -c 'from common import ROUND2; print(" ".join(ROUND2))')}"
  for a in A1 A2; do
    [ -f "$WORK_DIR/runs/$a/final.pt" ] || { echo "!! thiếu $WORK_DIR/runs/$a/final.pt (vòng 2 khởi tạo từ A1/A2)"; exit 1; }
  done
fi
RUNS="${RUNS:-A1 A2 R1 R2 R3 R4 R5 R6 Q0}"
echo "runs: $RUNS"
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
if [ $ROUND = 2 ]; then
  R="$WORK_DIR/runs"
  echo "================ gate_norm  $(date)"
  python scripts/gate_norm.py R3 R4 R5 R6 R8 R9 R10 || echo "!! gate_norm lỗi"
  echo "================ bootstrap  $(date)"
  {
    echo "## Quy trình cũ (3 epoch, seed 42), chỉ cặp có thay đổi"; python scripts/bootstrap_cider.py "$R" R1 R2 R5 R8 --changed
    echo; echo "## Quy trình mới (2 epoch, seed 1), chỉ cặp có thay đổi"; python scripts/bootstrap_cider.py "$R" R1s1 R8s1 R10 R9 R5s1 --changed
  } > "$WORK_DIR/bootstrap_round2.txt" 2>&1
  cat "$WORK_DIR/bootstrap_round2.txt"
fi
echo "== xong tất cả $(date)"
