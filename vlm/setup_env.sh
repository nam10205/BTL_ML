#!/usr/bin/env bash
# Tạo môi trường Python trong $ROOT/venv và cài thư viện.
#   bash setup_env.sh
# Chọn bản CUDA của torch tự động theo driver; muốn ép thì: TORCH_CUDA=cu126 bash setup_env.sh
# Driver CUDA 12.4-12.5 -> torch 2.6.0+cu124 (bản mới nhất cho cu124, đã test chạy đủ code).
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

mkdir -p "$ROOT" "$HF_HOME" "$WORK_DIR" "$IMG_ROOT" "$LLAVA_DIR"

# ---- chọn bản CUDA cho torch theo driver
if [ -z "${TORCH_CUDA:-}" ]; then
  drv=$(nvidia-smi 2>/dev/null | grep -oE "CUDA Version: [0-9]+\.[0-9]+" | grep -oE "[0-9]+\.[0-9]+" || true)
  if [ -z "$drv" ]; then echo "!! Không đọc được nvidia-smi" >&2; exit 1; fi
  maj=${drv%.*}; min=${drv#*.}; v=$((maj * 10 + min))
  if   [ $v -ge 130 ]; then TORCH_CUDA=cu130
  elif [ $v -ge 128 ]; then TORCH_CUDA=cu128
  elif [ $v -ge 126 ]; then TORCH_CUDA=cu126
  elif [ $v -ge 124 ]; then TORCH_CUDA=cu124
  else echo "!! Driver hỗ trợ CUDA $drv, quá cũ (cần >= 12.4)" >&2; exit 1; fi
  echo "Driver CUDA $drv -> torch bản $TORCH_CUDA"
fi

# ---- tạo venv (ưu tiên uv vì nhanh và tự tải được Python 3.11)
# cache tải gói để trong ROOT rồi xoá sau khi cài (không để lại vài GB trong ~/.cache)
export UV_CACHE_DIR="$ROOT/.uv_cache" PIP_NO_CACHE_DIR=1
if command -v uv >/dev/null 2>&1; then
  [ -x "$VENV/bin/python" ] || uv venv -p 3.11 "$VENV"
  PIP=(uv pip install -p "$VENV/bin/python")
else
  py=$(command -v python3.11 || command -v python3.12 || command -v python3)
  "$py" -c 'import sys; assert sys.version_info >= (3, 10), "cần Python >= 3.10"'
  [ -x "$VENV/bin/python" ] || "$py" -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  PIP=("$VENV/bin/pip" install)
fi

if [ "$TORCH_CUDA" = cu124 ]; then TORCH_PKGS=(torch==2.6.0 torchvision==0.21.0); else TORCH_PKGS=(torch torchvision); fi
"${PIP[@]}" "${TORCH_PKGS[@]}" --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
# khoá đúng bản torch vừa cài, để các gói sau không kéo torch khác (bản CPU hoặc CUDA mới hơn driver) về
"$VENV/bin/python" -c "import torch, torchvision; print('torch==' + torch.__version__.split('+')[0]); print('torchvision==' + torchvision.__version__.split('+')[0])" > "$ROOT/.torch_pin.txt"
"${PIP[@]}" -r requirements.txt -c "$ROOT/.torch_pin.txt"
rm -rf "$UV_CACHE_DIR"

# ---- kiểm tra
"$VENV/bin/python" - <<'EOF'
import torch, transformers, peft, multimodal_ropes
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU:", torch.cuda.is_available() and torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "| peft", peft.__version__)
assert torch.cuda.is_available(), "torch không thấy GPU"
from multimodal_ropes.entry import get_multimodal_rope
get_multimodal_rope("mrope-interleave", dim=128, spatial_reset=True)
print("multimodal_ropes OK")
EOF
if ! java -version >/dev/null 2>&1; then
  echo "(Không có Java: bỏ qua METEOR, các metric khác vẫn chạy. Muốn có METEOR: cài openjdk hoặc 'conda install openjdk'.)"
fi
# ---- SigLIP2: chỉ giữ phần ảnh (bf16, ~0,9 GB) thay vì checkpoint đầy đủ 4,5 GB
"$VENV/bin/python" scripts/slim_vision.py
du -sh "$VENV" "$HF_HOME" "$ROOT/models" 2>/dev/null || true
echo "Xong. Kích hoạt: source $VENV/bin/activate"
