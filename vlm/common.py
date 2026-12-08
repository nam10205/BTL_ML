"""Hằng số, cấu hình các run, xử lý ảnh và hàm tiện ích dùng chung."""
import json
import logging
import os
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

# ---------------------------------------------------------------- model
VISION_HF = "google/siglip2-so400m-patch16-384"
# scripts/slim_vision.py lưu riêng phần ảnh (bf16, ~0,9 GB thay vì 4,5 GB) vào đây; có thì dùng bản này
# ROOT do config.sh đặt trên server; trên máy cá nhân không có thì lấy thư mục repo (cha của vlm/)
_ROOT = os.environ.get("ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VISION_SLIM = os.path.join(_ROOT, "models", "siglip2-so400m-vision")
VISION_NAME = os.environ.get("VLM_VISION") or (
    VISION_SLIM if os.path.isfile(os.path.join(VISION_SLIM, "config.json")) else VISION_HF)
LLM_NAME = os.environ.get("VLM_LLM", "Qwen/Qwen3-1.7B")
IMG_SIZE = 384          # ảnh vào SigLIP2
PATCH = 16              # -> lưới 24 x 24 = 576 patch
GRID = IMG_SIZE // PATCH
MERGE = 2               # gộp 2x2 -> lưới 12 x 12 = 144 token cho LLM
N_IMG_TOK = (GRID // MERGE) ** 2

# token đặc biệt có sẵn trong tokenizer Qwen3 (kiểm tra lại lúc chạy trong build_tokenizer)
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = (
    "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")

# ---------------------------------------------------------------- PE
# tên PE -> tham số truyền vào multimodal_ropes.entry.get_multimodal_rope
PE_CONFIGS = {
    "1d":           dict(rope_name="vanilla-rope"),
    "mrope":        dict(rope_name="mrope", mrope_section=[16, 24, 24], temporal_stride=1.0),
    "mrope-i":      dict(rope_name="mrope-interleave", mrope_section=[24, 20, 20], spatial_reset=False),
    "mrope-i-reset": dict(rope_name="mrope-interleave", mrope_section=[24, 20, 20], spatial_reset=True),
}

# ---------------------------------------------------------------- runs
# align: bước 1 (chỉ train projector). sft: bước 2 (fusion + projector + LoRA).
ALIGN_RUNS = {
    "A1": dict(pe="1d"),
    "A2": dict(pe="mrope-i-reset"),
}
SFT_RUNS = {
    "R1": dict(pe="1d",            fusion="none",  init="A1"),
    "R2": dict(pe="mrope-i-reset", fusion="none",  init="A2"),
    "R3": dict(pe="1d",            fusion="xattn", init="A1"),
    "R4": dict(pe="mrope-i-reset", fusion="xattn", init="A2"),
    "R5": dict(pe="mrope-i-reset", fusion="sub",   init="A2"),
    "R6": dict(pe="mrope-i",       fusion="xattn", init="A2"),
    "R7": dict(pe="mrope",         fusion="xattn", init="A2"),
    # ---- vòng 2 (xem HUONG_DAN.md mục "Vòng 2")
    # R8: 1D + phép trừ, cùng quy trình với R1-R6 (3 epoch, seed 42) để so thẳng với R1 và R5
    "R8":  dict(pe="1d",           fusion="sub",    init="A1"),
    # R9, R10 theo quy trình mới (2 epoch, seed 1), so với R1s1 và R8s1
    "R9":  dict(pe="1d",           fusion="xattn",  init="A1", gate_init=0.1, seed=1, epochs=2),
    "R10": dict(pe="1d",           fusion="subcat", init="A1", seed=1, epochs=2),
}
# lặp lại seed: R1s1, R1s2, R2s1, ... (2 epoch)
for _b in ("R1", "R2", "R5", "R8"):
    for _s in (1, 2):
        SFT_RUNS[f"{_b}s{_s}"] = dict(SFT_RUNS[_b], seed=_s, epochs=2, base=_b)

# thứ tự chạy vòng 2: quan trọng trước, để dừng giữa chừng vẫn có kết quả dùng được
ROUND2 = ["R8", "R1s1", "R5s1", "R2s1", "R8s1", "R10", "R9", "R1s2", "R5s2", "R2s2", "R8s2"]


# ---------------------------------------------------------------- ảnh
def load_image(path) -> torch.Tensor:
    """Đọc ảnh (đường dẫn hoặc PIL.Image) -> tensor (3, 384, 384), chuẩn hoá giống SiglipImageProcessor
    (bilinear, mean=std=0.5)."""
    im = (path if isinstance(path, Image.Image) else Image.open(path)).convert("RGB")
    if im.size != (IMG_SIZE, IMG_SIZE):
        im = im.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
    return (x - 0.5) / 0.5


# ---------------------------------------------------------------- PE helper
def rope_owner(tok_ids: dict):
    """`self` giả cho hàm get_*_index của Multimodal-RoPEs (nó chỉ đọc self.config.*)."""
    return SimpleNamespace(config=SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=MERGE),
        image_token_id=tok_ids["image"], video_token_id=tok_ids["video"],
        vision_start_token_id=tok_ids["vstart"]))


def pos_fn_for(pe: str):
    """Hàm tính position_ids của PE (dựng lại trong từng DataLoader worker vì closure không pickle được)."""
    from multimodal_ropes.entry import get_multimodal_rope
    cfg = dict(PE_CONFIGS[pe])
    return get_multimodal_rope(cfg.pop("rope_name"), dim=128, **cfg)[0]


def build_rope(pe: str, llm_config):
    """Trả về (hàm tính position_ids 3D, module rotary embedding) lấy từ Multimodal-RoPEs."""
    from multimodal_ropes.entry import get_multimodal_rope
    cfg = dict(PE_CONFIGS[pe])
    name = cfg.pop("rope_name")
    head_dim = getattr(llm_config, "head_dim", None) or llm_config.hidden_size // llm_config.num_attention_heads
    if "mrope_section" in cfg:
        assert sum(cfg["mrope_section"]) == head_dim // 2, (cfg["mrope_section"], head_dim)
    # base chỉ để ghi vào config của repo; tần số thật lấy từ rope_theta của Qwen3 (1e6)
    # (forward của repo dùng extra_config.mrope_section, nên mrope_section ở đây mới là cái có hiệu lực)
    pos_fn, emb_cls = get_multimodal_rope(name, dim=head_dim, base=10000, **cfg)
    return pos_fn, emb_cls(llm_config)


# ---------------------------------------------------------------- misc
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def cap_vram(max_gb: float):
    """Giới hạn VRAM của tiến trình này (GPU dùng chung). Vượt trần -> OOM thay vì lấn sang người khác."""
    if not torch.cuda.is_available() or max_gb <= 0:
        return
    total = torch.cuda.get_device_properties(0).total_memory
    frac = min(1.0, max_gb * 1024 ** 3 / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    logging.info("VRAM cap: %.1f GB (%.0f%% of %.1f GB)", max_gb, frac * 100, total / 1024 ** 3)


def setup_logging(out_dir: str | None = None, name: str = "log.txt"):
    handlers = [logging.StreamHandler(sys.stdout)]
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(out_dir, name), encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%m-%d %H:%M:%S")


HF_PATTERNS = ("*.json", "*.safetensors", "*.txt", "*.jinja", "*.model")


def _weights_missing(d: str) -> list:
    """Các file cần có mà chưa có (hoặc rỗng, hoặc symlink gãy) trong thư mục snapshot."""
    ok = lambda f: os.path.isfile(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) > 0  # noqa: E731
    need = ["config.json"]
    idx = os.path.join(d, "model.safetensors.index.json")
    if ok("model.safetensors.index.json"):
        need += sorted(set(json.load(open(idx))["weight_map"].values()))
    else:
        need.append("model.safetensors")
    return [f for f in need if not ok(f)]


_DIRECT_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "vocab.json", "merges.txt", "chat_template.jinja",
                 "preprocessor_config.json", "model.safetensors.index.json")


def _http_detail(e) -> str:
    """Lỗi HTTP kèm URL và nội dung server trả về (mặc định huggingface_hub không in)."""
    r = getattr(e, "response", None)
    s = f"{type(e).__name__}: {str(e).strip()}"
    if r is not None:
        try:
            s += f"\n   url={r.request.method} {r.request.url}\n   status={r.status_code} body={r.text[:300]!r}"
        except Exception:  # noqa: BLE001
            pass
    if e.__cause__ is not None and e.__cause__ is not e:
        s += f"\n   do: {_http_detail(e.__cause__)}"
    return s


def _fetch_direct(repo: str) -> str:
    """Tải từng file qua /resolve/ (hf_hub_download), không gọi API liệt kê file."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    d = None
    for f in _DIRECT_FILES:
        try:
            d = os.path.dirname(hf_hub_download(repo, f))
        except EntryNotFoundError:
            pass
    if d is None:
        raise IOError(f"{repo}: không tải được file nào")
    idx = os.path.join(d, "model.safetensors.index.json")
    shards = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.isfile(idx) else ["model.safetensors"]
    for f in shards:
        hf_hub_download(repo, f)
    return d


def hf_fetch(repo: str, patterns=HF_PATTERNS) -> str:
    """Tải trước model từ HF vào cache (tải dở thì tải tiếp) và kiểm tra đủ file trọng số.
    Lỗi thì in lỗi thật và thử lại; lỗi 2 lần thì tắt hf_xet, chuyển sang tải HTTP thường.
    Trả về thư mục snapshot."""
    import time

    from huggingface_hub import constants, hf_hub_download, snapshot_download
    last = None
    for k in range(6):
        try:
            try:
                d = snapshot_download(repo, allow_patterns=list(patterns))
            except Exception as e:  # noqa: BLE001
                # snapshot_download gọi API /api/models/... trước; có mạng chặn riêng API này (lỗi 400)
                # -> bỏ qua API, tải thẳng từng file qua /resolve/ như from_pretrained
                print(f"!! snapshot_download {repo} lỗi: {_http_detail(e)}", flush=True)
                print("   -> thử tải thẳng từng file, không qua API", flush=True)
                d = _fetch_direct(repo)
            miss = _weights_missing(d)
            for f in miss:  # snapshot thiếu file (cache hỏng từ lần trước): tải lại riêng từng file
                print(f"   {repo}: thiếu {f}, tải lại file này", flush=True)
                hf_hub_download(repo, f, force_download=True)
            miss = _weights_missing(d)
            if miss:
                raise IOError(f"vẫn thiếu {miss} trong {d}: có {sorted(os.listdir(d))}")
            return d
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"!! tải {repo} lỗi (lần {k + 1}/6): {_http_detail(e)}", flush=True)
            if k == 1 and not constants.HF_HUB_DISABLE_XET:
                print("   -> tắt hf_xet, thử tải HTTP thường", flush=True)
                constants.HF_HUB_DISABLE_XET = True
            time.sleep(min(60, 5 * 2 ** k))
    raise SystemExit(f"Không tải được {repo}: {last}. Kiểm tra mạng / `df -h` / thử `export HF_ENDPOINT=https://hf-mirror.com`.")


def env_path(key: str, default: str | None = None) -> str:
    v = os.environ.get(key, default)
    if v is None:
        raise SystemExit(f"Thiếu biến môi trường {key}. Hãy `source config.sh` trước.")
    return v
