"""Bước 4b: kiểm tra độc lập rằng các tập KHÔNG rò rỉ sang nhau và file dùng được ngay."""
import json, os
P = r"D:\VLM\data\processed"
S = {k: [json.loads(l) for l in open(os.path.join(P, f"{k}.jsonl"), encoding="utf-8")] for k in ["train", "val", "test"]}
imgs = {k: {p for r in v for p in r["images"]} for k, v in S.items()}
ids = {k: {r["id"] for r in v} for k, v in S.items()}
ok = True
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    ni, nd = len(imgs[a] & imgs[b]), len(ids[a] & ids[b])
    print(f"{a}∩{b}: shared images={ni}, shared ids={nd}"); ok &= ni == 0 and nd == 0
groups = {k: {r["group"] for r in v if r.get("group")} for k, v in S.items()}
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    ng = len(groups[a] & groups[b]); print(f"{a}∩{b}: shared groups={ng}"); ok &= ng == 0
missing =[p for v in imgs.values() for p in v if not os.path.exists(os.path.join(P, p))]
print("missing image files:", len(missing)); ok &= not missing
bad = [r["id"] for v in S.values() for r in v if r["messages"][0]["content"].count("<image>") != len(r["images"])]
print("<image> tag count != number of images:", len(bad)); ok &= not bad
print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
