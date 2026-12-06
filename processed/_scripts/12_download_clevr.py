"""Bước 5a: tải CLEVR-Change (bản M4-Instruct) + giải nén an toàn."""
import zipfile, os
from huggingface_hub import hf_hub_download
RAW = r"D:\VLM\data\raw\M4-Instruct"
z = hf_hub_download("lmms-lab/M4-Instruct-Data", "CLEVR-Change.zip", repo_type="dataset", local_dir=RAW)
with zipfile.ZipFile(z) as zf:
    names = zf.namelist()
    assert not [n for n in names if n.startswith(("/", "\\")) or ".." in n]   # chống zip-slip
    print("files in zip:", len(names)); print("examples:", [n for n in names if not n.endswith(".png")][:10])
    zf.extractall(os.path.join(RAW, "clevr-change"))
os.remove(z)   # zip không cần nữa sau khi giải nén
print("DONE")
