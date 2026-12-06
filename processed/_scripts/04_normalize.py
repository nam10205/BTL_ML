r"""
Bước 2b: đưa Spot-the-Diff + Birds-to-Words về MỘT schema chung, làm sạch văn bản.

Schema đầu ra (JSONL, mỗi dòng 1 mẫu) — định dạng "sharegpt/messages" mà LLaMA-Factory / ms-swift đọc trực tiếp:
{
  "id": "spot-the-diff/MIMICIT-SD_INS_00001",
  "source": "spot-the-diff",
  "images": ["raw/Mantis-Instruct/spot-the-diff/images/SD_IMG_00235_1.png", "..._2.png"],   # đường dẫn tương đối so với D:\VLM\data
  "messages": [
     {"role": "user", "content": "Image 1: <image>\nImage 2: <image>\nWhat are the differences between the two images?"},
     {"role": "assistant", "content": "The person in the blue shirt ... in the second image ..."}
  ]
}
"""
import json, os, re, random
import pandas as pd

DATA = r"D:\VLM\data"
RAW = os.path.join(DATA, "raw", "Mantis-Instruct")
OUT = os.path.join(DATA, "interim")
os.makedirs(OUT, exist_ok=True)
random.seed(0)

# ---------- 1. Chuẩn hóa cách gọi ảnh: mọi kiểu -> "first image" / "second image" ----------
# Chỉ thay khi theo sau là image/picture/photo, để KHÔNG đụng tới vị trí trong ảnh ("the car on the left").
IMG = r"(image|picture|photo|photograph|frame|scene)"
REF_RULES = [
    (rf"\b(left|before|earlier|former|1st)\s+{IMG}", r"first \2"),
    (rf"\b(right|after|later|latter|2nd)\s+{IMG}", r"second \2"),
    (rf"\b{IMG}\s+on\s+the\s+left\b", r"first \1"),
    (rf"\b{IMG}\s+on\s+the\s+right\b", r"second \1"),
    (r"\bthe (left|before|former) one\b", "the first one"),
    (r"\bthe (right|after|latter) one\b", "the second one"),
    (r"\b(pictures|photos|frames)\b", "images"),
    (rf"\b(first|second)\s+(picture|photo|photograph|frame)\b", r"\1 image"),
]
BIRD_RULES = [
    (r"\banimal\s*1s\b", "the first bird's"), (r"\banimal\s*2s\b", "the second bird's"),
    (r"\banimal\s*1\b", "the first bird"), (r"\banimal\s*2\b", "the second bird"),
    (r"(\w) - (\w)", r"\1-\2"),   # "green - grey" -> "green-grey" (lỗi tách từ của bộ chim)
]


def fix_spacing(t: str) -> str:
    t = re.sub(r"\s*'\s+(s|t|re|ve|ll|d)\b", r"'\1", t)   # "bird ' s" -> "bird's", "it ' s" -> "it's"
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)          # "beak ." -> "beak."
    t = re.sub(r"\s*/\s*", " / ", t)                 # "wings/head" giữ nguyên nghĩa, đều khoảng trắng
    t = re.sub(r"\(\s+", "(", t); t = re.sub(r"\s+\)", ")", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def capitalize_sentences(t: str) -> str:
    return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)


def drop_dangling_tail(t: str) -> str:
    """Bỏ mảnh câu cụt ở cuối (vd '... mostly light grey. a'): nếu đoạn sau dấu chấm cuối cùng < 4 từ."""
    parts = re.split(r"(?<=[.!?])\s+", t)
    if len(parts) > 1 and len(parts[-1].split()) < 4 and not parts[-1].endswith((".", "!", "?")):
        parts = parts[:-1]
    return " ".join(parts)


def clean(t: str, bird: bool = False) -> str:
    t = t.replace("\n", " ")
    if bird:
        for p, r in BIRD_RULES:
            t = re.sub(p, r, t, flags=re.I)
    for p, r in REF_RULES:
        t = re.sub(p, r, t, flags=re.I)
    t = fix_spacing(t)
    t = drop_dangling_tail(t)
    t = capitalize_sentences(t)
    t = re.sub(r"\bthe the\b", "the", t, flags=re.I)
    if t and t[-1] not in ".!?":
        t += "."
    return t


def make(source, sid, img_dir, images, q, a):
    return {
        "id": f"{source}/{sid}",
        "source": source,
        "images": [os.path.relpath(os.path.join(img_dir, im["path"]), DATA).replace("\\", "/") for im in images],
        "messages": [
            {"role": "user", "content": f"Image 1: <image>\nImage 2: <image>\n{q}"},
            {"role": "assistant", "content": a},
        ],
    }


log = {}
records = []

# ---------- 2. Spot-the-Diff: chỉ giữ lượt hỏi-đáp ĐẦU TIÊN ----------
df = pd.read_parquet(os.path.join(RAW, "spot-the-diff", "train-00000-of-00001.parquet"))
img_dir = os.path.join(RAW, "spot-the-diff", "images")
n0 = len(df); kept = 0
for r in df.itertuples():
    q, a = r.conversation[0]["content"], r.conversation[1]["content"]
    records.append(make("spot-the-diff", r.id, img_dir, r.images, clean(q), clean(a))); kept += 1
log["spot-the-diff"] = {"raw_conversations": n0, "kept": kept, "turns_dropped": int(sum(len(c) - 2 for c in df.conversation) // 2)}

# ---------- 3. Birds-to-Words ----------
for split in ["train", "val"]:
    df = pd.read_parquet(os.path.join(RAW, "birds-to-words", f"{split}-00000-of-00001.parquet"))
    img_dir = os.path.join(RAW, "birds-to-words", "images")
    dropped_sim = 0
    for r in df.itertuples():
        q, a = r.conversation[0]["content"], r.conversation[1]["content"]
        if re.search(r"similar|in common|alike", q, re.I):   # câu hỏi về điểm GIỐNG -> sai nhiệm vụ
            dropped_sim += 1; continue
        records.append(make("birds-to-words", f"{split}/{r.id}", img_dir, r.images, clean(q, True), clean(a, True)))
    log[f"birds-to-words/{split}"] = {"raw": len(df), "dropped_similarity_questions": dropped_sim}

# ---------- 4. CLEVR-Change (bản M4-Instruct, 3.985 cặp ảnh 3D tổng hợp) ----------
# "response" gốc = 6-9 câu DIỄN ĐẠT LẠI CÙNG MỘT thay đổi, nối bằng ". ".
# Giữ nguyên sẽ dạy model lặp 1 ý 8 lần -> chỉ chọn 1 câu: câu DÀI NHẤT (chi tiết nhất:
# đủ kích thước + màu + chất liệu + hình dạng + vị trí, vd "the small purple matte cylinder in front of the blue cube").
# Câu hỏi: chọn ngẫu nhiên trong 10 câu hỏi mẫu của bộ dữ liệu -> model quen nhiều cách hỏi.
CLEVR = os.path.join(DATA, "raw", "M4-Instruct", "clevr-change", "CLEVR-Change", "full")
meta = json.load(open(os.path.join(CLEVR, "full.json"), encoding="utf-8"))
qs = [q.strip() for q in meta["metadata"]["task_instruction"]]
rng = random.Random(0)
n_variants = []
for x in meta["data"]:
    variants = [s.strip() for s in x["response"].split(". ") if s.strip()]
    n_variants.append(len(variants))
    best = max(variants, key=lambda s: len(s.split()))
    imgs = [{"path": p} for p in x["task_instance"]["images_path"]]
    records.append(make("clevr-change", str(x["sample_id"]), os.path.join(CLEVR, "images"), imgs, clean(rng.choice(qs)), clean(best)))
log["clevr-change"] = {"raw": len(meta["data"]), "avg_paraphrases_per_answer": round(sum(n_variants) / len(n_variants), 1)}

# ---------- 5. MagicBrush (ảnh đời thường COCO, đã sửa bằng công cụ chỉnh ảnh) ----------
# Câu lệnh sửa ảnh đã được chuyển thành câu mô tả ở 15_rewrite_magicbrush.py (chạy TRƯỚC script này).
# "group" = img_id: các lượt sửa nối tiếp trên CÙNG một ảnh gốc phải nằm chung một tập khi chia train/val/test.
MB = os.path.join(DATA, "raw", "MagicBrush")
mb_file = os.path.join(DATA, "interim", "magicbrush_rewritten.jsonl")
n_mb = 0
for line in open(mb_file, encoding="utf-8"):
    x = json.loads(line)
    rec = make("magicbrush", f"{x['split']}/{x['img_id']}_t{x['turn']}", os.path.join(MB, "images"),
               [{"path": x["source"]}, {"path": x["target"]}], rng.choice(qs), x["description"])
    rec["group"] = f"magicbrush/{x['img_id']}"
    records.append(rec); n_mb += 1
log["magicbrush"] = {"rewritten_instructions_used": n_mb}

with open(os.path.join(OUT, "normalized.jsonl"), "w", encoding="utf-8") as f:
    for rec in records:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(json.dumps(log, indent=2))
print("TOTAL records:", len(records), "->", os.path.join(OUT, "normalized.jsonl"))
