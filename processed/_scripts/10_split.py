r"""
Bước 4: chia train / val / test.
Vào : data/interim/resized.jsonl
Ra  : data/processed/{train,val,test}.jsonl + data/processed/dataset_info.json (cho LLaMA-Factory)

Ý tưởng:
 1. GOM NHÓM trước khi chia: nếu 2 mẫu dùng CHUNG một ảnh (bộ chim có ảnh dùng tới 12 lần),
    chúng phải nằm cùng một tập. Nếu không, model "đã thấy" ảnh đó lúc train -> điểm test cao giả tạo.
    Cách gom: coi mỗi ảnh là 1 nút, mỗi mẫu nối 2 ảnh của nó -> các "cụm liên thông" (union-find).
 2. Chia THEO TỪNG NGUỒN (stratify) để tỉ lệ chim/bãi xe ở val/test giống train.
 3. Seed cố định -> chạy lại ra đúng kết quả cũ (tái lập được).
 4. Đường dẫn ảnh viết TƯƠNG ĐỐI so với data/processed -> cả thư mục processed tự chạy được, chỉ cần copy nó đi.
"""
import json, os, random, collections

DATA = r"D:\VLM\data"
IN = os.path.join(DATA, "interim", "resized.jsonl")
OUT = os.path.join(DATA, "processed")
RATIOS = {"train": 0.90, "val": 0.05, "test": 0.05}
SEED = 42

parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)

R = [json.loads(l) for l in open(IN, encoding="utf-8")]
for r in R:
    r["images"] = [p.replace("processed/", "", 1) for p in r["images"]]   # -> "images/<source>/x.jpg"
    union(r["images"][0], r["images"][1])
    if r.get("group"):                       # mẫu khai báo cùng nhóm (vd MagicBrush: cùng ảnh gốc, nhiều lượt sửa)
        union(r["images"][0], "group:" + r["group"])

# gom mẫu theo cụm, rồi theo nguồn
groups = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    groups[r["source"]][find(r["images"][0])].append(r)

splits = {k: [] for k in RATIOS}
for src in sorted(groups):
    clusters = sorted(groups[src].values(), key=lambda g: g[0]["id"])  # thứ tự cố định trước khi xáo
    # seed RIÊNG cho từng nguồn: thêm nguồn mới sau này không làm xáo trộn cách chia của nguồn cũ
    random.Random(f"{SEED}-{src}").shuffle(clusters)
    total = sum(len(g) for g in clusters)
    target = {"val": round(total * RATIOS["val"]), "test": round(total * RATIOS["test"])}
    filled = {"val": 0, "test": 0}
    for g in clusters:
        # lấp test trước, rồi val, phần còn lại vào train
        for k in ("test", "val"):
            if filled[k] + len(g) <= target[k] or (filled[k] == 0 and target[k] > 0 and len(g) <= target[k] * 1.5):
                splits[k] += g; filled[k] += len(g); break
        else:
            splits["train"] += g
    print(f"[{src}] {total} samples in {len(clusters)} clusters (largest {max(len(g) for g in clusters)})")

for k, rs in splits.items():
    random.Random(f"{SEED}-{k}").shuffle(rs)   # trộn đều các nguồn trong mỗi tập
    with open(os.path.join(OUT, f"{k}.jsonl"), "w", encoding="utf-8") as f:
        for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{k:5s}: {len(rs):5d}  {dict(collections.Counter(r['source'] for r in rs))}")

# file mô tả dataset cho LLaMA-Factory (đặt dataset_dir = thư mục processed)
info = {f"imgdiff_{k}": {"file_name": f"{k}.jsonl", "formatting": "sharegpt",
                         "columns": {"messages": "messages", "images": "images"},
                         "tags": {"role_tag": "role", "content_tag": "content",
                                  "user_tag": "user", "assistant_tag": "assistant"}} for k in RATIOS}
json.dump(info, open(os.path.join(OUT, "dataset_info.json"), "w", encoding="utf-8"), indent=2)
