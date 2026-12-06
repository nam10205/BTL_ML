# Cấu hình đường dẫn. Mọi script đều `source` file này.
# Chỉ cần sửa ROOT (thư mục riêng chứa môi trường, cache model, data và kết quả).
# Có thể ghi đè từ ngoài: ROOT=/duong/dan bash run_all.sh

export ROOT="${ROOT:-/home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test}"

export VENV="$ROOT/venv"                 # môi trường Python
export HF_HOME="$ROOT/hf_cache"           # model tải từ Hugging Face (~10 GB)
export WORK_DIR="$ROOT/work"              # checkpoint, log, kết quả
export DATA_DIR="${DATA_DIR:-$ROOT/processed}"   # thư mục processed/ (train/val/test.jsonl + images/)
export IMG_ROOT="$ROOT/data384"           # ảnh đã resize 384x384 (scripts/resize_images.py)
export LLAVA_DIR="$ROOT/llava"            # data alignment (scripts/prep_llava.py)

export MAX_VRAM_GB="${MAX_VRAM_GB:-16}"   # trần VRAM cho mỗi tiến trình (GPU dùng chung, 4090 có 24 GB)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
# huggingface_hub mới lưu file vào kho chung hub/blobs rồi trỏ symlink 2 tầng; xoá model khỏi cache
# không giải phóng được chỗ và dễ gãy link. Tắt đi cho cache đơn giản như cũ.
export HF_HUB_DISABLE_SHARED_BLOBS=1
export PYTHONUNBUFFERED=1

if [ "$ROOT" = "/CHANGE/ME" ]; then
  echo "!! Chưa đặt ROOT trong vlm/config.sh" >&2
  return 1 2>/dev/null || exit 1
fi
