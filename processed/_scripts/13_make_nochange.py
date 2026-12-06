r"""
Bước 6: TỰ TẠO mẫu "không có khác biệt" (negative samples) để chống bịa (hallucination).
Chạy SAU 10_split.py. Đọc/ghi lại data/processed/{train,val,test}.jsonl.

Cách làm cho mỗi mẫu mới:
 1. Lấy 1 ảnh CÓ SẴN trong CÙNG tập (train lấy từ train, test lấy từ test -> không rò rỉ giữa các tập).
 2. Tạo bản sao "chụp lại lần 2" bằng biến đổi NHẸ, không đổi nội dung:
      - cắt viền <= 2% rồi phóng lại kích thước cũ  (camera xê dịch nhẹ)
      - độ sáng / tương phản ±8%                       (ánh sáng thay đổi)
      - nén JPEG lại với chất lượng 70-90             (nhiễu nén)
    KHÔNG lật ảnh, KHÔNG xoay: những thứ đó làm đổi vị trí vật thể = khác biệt thật.
 3. Ngẫu nhiên đặt ảnh gốc là Image 1 hay Image 2 (để model không học mẹo "ảnh 2 luôn là ảnh bị chỉnh").
 4. Câu trả lời: chọn trong vài cách diễn đạt "không khác biệt".
Tỉ lệ: RATIO = 6% số mẫu của mỗi tập. Chạy lại nhiều lần cho cùng kết quả (seed cố định, tự xoá mẫu cũ).
"""
import json, os, random
from PIL import Image, ImageEnhance

P = r"D:\VLM\data\processed"
RATIO, SEED = 0.06, 42
QUESTIONS = [
    "What is the difference between the two images?",
    "What are the differences between the two images?",
    "What has changed from the first image to the second?",
    "Identify the alterations between these two images.",
    "Point out the variations between the two images.",
    "Could you summarize the differences between the two images?",
    "What changes have occurred between the two images?",
    "What distinguishes these two images?",
]
ANSWERS = [
    "There is no visible difference between the two images.",
    "The two images show the same scene; nothing has changed between them.",
    "I do not see any meaningful difference between the two images. Only minor variations in lighting or framing are present.",
    "Both images show the same content. No objects have been added, removed, moved, or changed.",
    "There are no differences between the two images apart from slight changes in camera framing and brightness.",
]


def perturb(im: Image.Image, rng: random.Random) -> Image.Image:
    w, h = im.size
    l, t, r, b = (rng.uniform(0, 0.02) for _ in range(4))
    im = im.crop((round(w * l), round(h * t), w - round(w * r), h - round(h * b))).resize((w, h), Image.LANCZOS)
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.92, 1.08))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.92, 1.08))
    return im


for split in ["train", "val", "test"]:
    path = os.path.join(P, f"{split}.jsonl")
    R = [json.loads(l) for l in open(path, encoding="utf-8")]
    R = sorted((r for r in R if r["source"] != "no-change"), key=lambda r: r["id"])  # xoá mẫu cũ + thứ tự cố định -> chạy lại ra y hệt
    rng = random.Random(f"{SEED}-{split}")
    n = round(len(R) * RATIO)
    bases = rng.sample(R, n)                                    # lấy mẫu ngẫu nhiên -> tỉ lệ nguồn tự nhiên giống tập gốc
    new = []
    for i, base in enumerate(bases):
        src_img = rng.choice(base["images"])
        rel = f"images/no-change/{split}_{i:05d}.jpg"
        os.makedirs(os.path.join(P, "images", "no-change"), exist_ok=True)
        im = Image.open(os.path.join(P, src_img)).convert("RGB")
        perturb(im, rng).save(os.path.join(P, rel), "JPEG", quality=rng.randint(70, 90))
        pair = [src_img, rel] if rng.random() < 0.5 else [rel, src_img]
        new.append({
            "id": f"no-change/{split}/{i:05d}", "source": "no-change", "base_source": base["source"],
            "images": pair,
            "messages": [
                {"role": "user", "content": f"Image 1: <image>\nImage 2: <image>\n{rng.choice(QUESTIONS)}"},
                {"role": "assistant", "content": rng.choice(ANSWERS)},
            ],
        })
    R += new
    rng.shuffle(R)
    with open(path, "w", encoding="utf-8") as f:
        for r in R: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"{split:5s}: +{len(new)} no-change (from {dict(Counter(x['base_source'] for x in new))}) -> total {len(R)}")
