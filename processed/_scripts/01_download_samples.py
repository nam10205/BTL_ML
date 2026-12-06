"""Bước 1: chỉ tải phần NHÃN (nhẹ) + 1 ít ảnh mẫu để soi dữ liệu trước khi tải toàn bộ."""
from huggingface_hub import hf_hub_download
RAW = r"D:\VLM\data\raw"
jobs = [
    ("TIGER-Lab/Mantis-Instruct", "spot-the-diff/train-00000-of-00001.parquet"),
    ("TIGER-Lab/Mantis-Instruct", "birds-to-words/train-00000-of-00001.parquet"),
    ("TIGER-Lab/Mantis-Instruct", "birds-to-words/val-00000-of-00001.parquet"),
    ("TIGER-Lab/Mantis-Instruct", "birds-to-words/val_images.zip"),   # 10 MB ảnh mẫu
    ("datajuicer/Img-Diff", "img_diff_object_removal.json"),
    ("datajuicer/Img-Diff", "img_diff_object_replacement.json"),
    ("osunlp/MagicBrush", "data/dev-00000-of-00004-f147d414270a90e1.parquet"),  # 1 shard, có ảnh nhúng
]
for repo, f in jobs:
    p = hf_hub_download(repo, f, repo_type="dataset", local_dir=f"{RAW}\{repo.split('/')[1]}")
    print("OK", p)
