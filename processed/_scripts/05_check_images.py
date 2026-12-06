r"""
Bước 2c: kiểm tra ảnh mà mỗi mẫu tham chiếu.
 - Ảnh có tồn tại không? Mở được không (không hỏng)?
 - Kích thước ảnh thế nào (để quyết định resize ở bước 3)?
 - Hai ảnh trong cặp có giống hệt nhau từng byte không (nhãn bảo "khác" mà ảnh giống hệt -> nhãn sai)?
Giữ lại mẫu hợp lệ -> data/interim/checked.jsonl, kèm thống kê kích thước.
"""
import json, os, hashlib, collections
import numpy as np
from PIL import Image

DATA = r"D:\VLM\data"
IN = os.path.join(DATA, "interim", "normalized.jsonl")
OUT = os.path.join(DATA, "interim", "checked.jsonl")

cache = {}
def info(rel):
    if rel in cache: return cache[rel]
    p = os.path.join(DATA, rel)
    try:
        with open(p, "rb") as f: b = f.read()
        im = Image.open(p); im.verify()                 # phát hiện file hỏng / cắt cụt
        im = Image.open(p); res = (im.size, im.mode, hashlib.md5(b).hexdigest())
    except FileNotFoundError: res = "missing"
    except Exception as e: res = f"broken:{type(e).__name__}"
    cache[rel] = res; return res

reasons = collections.Counter(); kept = []; sizes = collections.defaultdict(list); modes = collections.Counter()
for line in open(IN, encoding="utf-8"):
    r = json.loads(line)
    infos = [info(x) for x in r["images"]]
    bad = [i for i in infos if isinstance(i, str)]
    if bad: reasons[f"{r['source']}: {bad[0].split(':')[0]}"] += 1; continue
    if infos[0][2] == infos[1][2]: reasons[f"{r['source']}: identical_pair"] += 1; continue
    for (w, h), m, _ in infos: sizes[r["source"]].append((w, h)); modes[m] += 1
    kept.append(r)

with open(OUT, "w", encoding="utf-8") as f:
    for r in kept: f.write(json.dumps(r, ensure_ascii=False) + "\n")

print("Dropped:", dict(reasons) or "none")
print("Kept:", len(kept), "->", OUT)
print("Color modes:", dict(modes))
for src, s in sizes.items():
    a = np.array(s); top = collections.Counter(map(tuple, s)).most_common(3)
    print(f"[{src}] W: {a[:,0].min()}-{a[:,0].max()} (median {int(np.median(a[:,0]))}) | "
          f"H: {a[:,1].min()}-{a[:,1].max()} (median {int(np.median(a[:,1]))}) | most common: {top}")
