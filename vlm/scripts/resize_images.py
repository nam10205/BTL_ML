"""Resize toàn bộ ảnh trong $DATA_DIR/images về 384x384 (bilinear, giống SiglipImageProcessor) -> $IMG_ROOT/images.

  python scripts/resize_images.py
Giữ nguyên cấu trúc thư mục, nên các đường dẫn "images/..." trong train/val/test.jsonl dùng được luôn với IMG_ROOT.
Không bắt buộc (data.py tự resize nếu ảnh chưa đúng cỡ), nhưng làm trước thì DataLoader nhẹ hơn.
"""
import os
import sys
from multiprocessing import Pool

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import IMG_SIZE, env_path  # noqa: E402


def work(args):
    src, dst = args
    if os.path.exists(dst):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im = Image.open(src).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    im.save(dst + ".tmp.jpg", "JPEG", quality=95)
    os.replace(dst + ".tmp.jpg", dst)
    return 1


def main():
    src_root, dst_root = env_path("DATA_DIR"), env_path("IMG_ROOT")
    assert os.path.abspath(src_root) != os.path.abspath(dst_root), "IMG_ROOT phải khác DATA_DIR"
    jobs = []
    for d, _, fs in os.walk(os.path.join(src_root, "images")):
        for f in fs:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                s = os.path.join(d, f)
                jobs.append((s, os.path.join(dst_root, os.path.relpath(s, src_root))))
    print(f"{len(jobs)} ảnh: {src_root} -> {dst_root}")
    with Pool(min(16, os.cpu_count() or 4)) as p:
        n = sum(p.imap_unordered(work, jobs, chunksize=64))
    print(f"xong, resize mới {n} ảnh")
    # kiểm tra: mọi ảnh trong jsonl đều có
    import json
    miss = 0
    for s in ("train", "val", "test"):
        for l in open(os.path.join(src_root, f"{s}.jsonl"), encoding="utf-8"):
            miss += sum(not os.path.exists(os.path.join(dst_root, p)) for p in json.loads(l)["images"])
    assert miss == 0, f"thiếu {miss} ảnh trong IMG_ROOT"
    print("đủ ảnh cho train/val/test")


if __name__ == "__main__":
    main()
