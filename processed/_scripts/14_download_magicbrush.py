r"""
Bước 7a: tải MagicBrush (train + dev, ~26 GB parquet có ảnh nhúng bên trong) theo TỪNG shard:
  tải 1 shard -> tách ảnh nguồn/đích ra file JPEG (bỏ ảnh mask) -> ghi nhãn -> XOÁ shard -> shard tiếp.
Lý do làm từng shard: không phải giữ 26 GB parquet trên đĩa; bị ngắt giữa chừng thì chạy lại sẽ bỏ qua shard đã xong.
Ra: data/raw/MagicBrush/images/*.jpg  +  data/raw/MagicBrush/labels.jsonl
"""
import io, json, os
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download

REPO = "osunlp/MagicBrush"
RAW = r"D:\VLM\data\raw\MagicBrush"
IMG = os.path.join(RAW, "images"); os.makedirs(IMG, exist_ok=True)
DONE = os.path.join(RAW, "done_shards.txt")
done = set(open(DONE).read().split()) if os.path.exists(DONE) else set()

shards = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                if f.startswith(("data/train-", "data/dev-")) and f.endswith(".parquet"))
print(f"{len(shards)} shards, {len(done)} already done", flush=True)

def save(img_dict, name):
    p = os.path.join(IMG, name)
    if not os.path.exists(p):
        Image.open(io.BytesIO(img_dict["bytes"])).convert("RGB").save(p, "JPEG", quality=95)
    return name

for i, sh in enumerate(shards):
    if sh in done: continue
    split = "dev" if "/dev-" in sh else "train"
    local = hf_hub_download(REPO, sh, repo_type="dataset", local_dir=RAW)
    rows = pq.read_table(local, columns=["img_id", "turn_index", "source_img", "target_img", "instruction"]).to_pylist()
    with open(os.path.join(RAW, "labels.jsonl"), "a", encoding="utf-8") as f:
        for r in rows:
            base = f"{split}_{r['img_id']}_t{r['turn_index']}"
            rec = {"split": split, "img_id": r["img_id"], "turn": r["turn_index"], "instruction": r["instruction"],
                   "source": save(r["source_img"], base + "_src.jpg"), "target": save(r["target_img"], base + "_tgt.jpg")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.remove(local)                      # xoá shard đã xử lý
    with open(DONE, "a") as f: f.write(sh + "\n")
    print(f"[{i + 1}/{len(shards)}] {sh}: {len(rows)} rows", flush=True)
print("ALL DONE", flush=True)
