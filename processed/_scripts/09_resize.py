r"""
Bước 3b: RESIZE ảnh + chuyển sang JPEG, ghi vào data/processed/images/<source>/.
Vào : data/interim/filtered.jsonl
Ra  : data/interim/resized.jsonl (đường dẫn ảnh đã trỏ sang ảnh mới)

Luật:
 - Cạnh dài nhất <= MAX_SIDE (giữ nguyên tỉ lệ khung hình, không méo ảnh).
 - KHÔNG phóng to ảnh nhỏ (224 -> 448 không thêm chi tiết nào, chỉ tốn thêm token).
 - Lưu JPEG chất lượng 95: nhẹ hơn PNG nhiều, mắt thường không thấy khác.
Ước lượng token theo Qwen2.5-VL: mỗi ô 28x28 pixel = 1 token.
"""
import json, os, math
import numpy as np
from PIL import Image

DATA = r"D:\VLM\data"
IN = os.path.join(DATA, "interim", "filtered.jsonl")
OUT = os.path.join(DATA, "interim", "resized.jsonl")
DST = os.path.join(DATA, "processed", "images")
MAX_SIDE = 448
# Ảnh MagicBrush do DALL-E 2 sửa có watermark 5 ô màu (80x16 px trên ảnh 1024) ở GÓC DƯỚI PHẢI; ảnh gốc COCO thì không.
# Giữ lại -> model học mẹo "có watermark = có thay đổi". Cắt 2% đáy của MỌI ảnh nguồn này (cả 2 ảnh) để vẫn khớp khung.
CROP_BOTTOM = {"magicbrush": 0.02}

done = {}
def process(rel, source):
    if rel in done: return done[rel]
    stem = os.path.splitext(os.path.basename(rel))[0]
    new_rel = f"processed/images/{source}/{stem}.jpg"
    dst = os.path.join(DATA, new_rel)
    if not os.path.exists(dst):
        im = Image.open(os.path.join(DATA, rel)).convert("RGB")
        if source in CROP_BOTTOM:
            im = im.crop((0, 0, im.width, im.height - round(im.height * CROP_BOTTOM[source])))
        s = MAX_SIDE / max(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)  # LANCZOS: thu nhỏ giữ nét tốt
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im.save(dst, "JPEG", quality=95)
    w, h = Image.open(dst).size
    done[rel] = (new_rel, w, h); return done[rel]

tok = {}; recs = []
for line in open(IN, encoding="utf-8"):
    r = json.loads(line)
    out = [process(p, r["source"]) for p in r["images"]]
    r["images"] = [o[0] for o in out]
    tok.setdefault(r["source"], []).append(sum(math.ceil(w / 28) * math.ceil(h / 28) for _, w, h in out))
    recs.append(r)

with open(OUT, "w", encoding="utf-8") as f:
    for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")

def du(p): return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs) / 1e6
print(f"Images written: {len(done)} -> {DST} ({du(DST):.0f} MB)")
for s, t in tok.items():
    t = np.array(t); print(f"[{s}] image tokens per sample (2 images): median {int(np.median(t))}, max {t.max()}")
