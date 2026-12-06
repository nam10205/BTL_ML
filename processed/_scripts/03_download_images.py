"""Bước 2a: tải + giải nén ảnh của Spot-the-Diff và Birds-to-Words (bản Mantis-Instruct)."""
import zipfile, os
from huggingface_hub import hf_hub_download
RAW = r"D:\VLM\data\raw\Mantis-Instruct"
for f in ["birds-to-words/train_images.zip", "birds-to-words/val_images.zip", "spot-the-diff/train_images.zip"]:
    z = hf_hub_download("TIGER-Lab/Mantis-Instruct", f, repo_type="dataset", local_dir=RAW)
    out = os.path.join(RAW, os.path.dirname(f), "images")
    with zipfile.ZipFile(z) as zf:
        bad = [n for n in zf.namelist() if n.startswith(("/", "\\")) or ".." in n]   # chống zip-slip
        assert not bad, bad[:3]
        zf.extractall(out)
    print("OK", f, "->", out, len(os.listdir(out)))
