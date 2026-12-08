"""Tải trước các model, tách riêng phần encoder ảnh của SigLIP2 (bf16) rồi xoá bản gốc trong cache.

  python scripts/slim_vision.py

Checkpoint gốc 4,5 GB gồm cả phần text (fp32), ta chỉ dùng phần ảnh. Sau khi chạy:
$ROOT/models/siglip2-so400m-vision (~0,9 GB). common.py tự dùng bản này nếu có.
"""
import os
import shutil
import sys

# giống config.sh: không dùng kho blobs chung, để xoá thư mục model là xoá luôn trọng số (máy cá nhân không source config.sh)
os.environ.setdefault("HF_HUB_DISABLE_SHARED_BLOBS", "1")

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import LLM_NAME, VISION_HF, VISION_SLIM, hf_fetch  # noqa: E402


def main():
    from transformers import SiglipVisionModel
    if os.path.isfile(os.path.join(VISION_SLIM, "config.json")):
        print("đã có", VISION_SLIM)
    else:
        src = hf_fetch(VISION_HF, ("config.json", "model.safetensors"))
        m = SiglipVisionModel.from_pretrained(src, dtype=torch.bfloat16)
        tmp = VISION_SLIM + ".tmp"
        m.save_pretrained(tmp)
        # kiểm tra: nạp lại phải ra đúng trọng số
        m2 = SiglipVisionModel.from_pretrained(tmp, dtype=torch.bfloat16)
        sd1, sd2 = m.state_dict(), m2.state_dict()
        assert sd1.keys() == sd2.keys() and all(torch.equal(sd1[k], sd2[k]) for k in sd1), "bản tách bị lệch"
        shutil.rmtree(VISION_SLIM, ignore_errors=True)  # bản dở từ lần trước (nếu có)
        os.replace(tmp, VISION_SLIM)
        print("đã lưu", VISION_SLIM, f"({sum(p.numel() for p in m.parameters()) / 1e6:.0f}M tham số)")
    from huggingface_hub import constants
    cache = os.path.join(constants.HF_HUB_CACHE, "models--" + VISION_HF.replace("/", "--"))
    if os.path.isdir(cache):
        shutil.rmtree(cache)
        print("đã xoá bản gốc", cache)
    print("tải trước", LLM_NAME, "...", flush=True)
    print("ok", hf_fetch(LLM_NAME))


if __name__ == "__main__":
    main()
