"""Bước 1b: soi cấu trúc + thống kê độ dài câu trả lời của từng bộ."""
import json, pandas as pd, numpy as np
RAW = r"D:\VLM\data\raw"
pd.set_option("display.max_colwidth", 300)

def stats(name, texts):
    L = np.array([len(t.split()) for t in texts])
    print(f"  [{name}] n={len(L)} | số từ: min={L.min()} median={int(np.median(L))} p95={int(np.percentile(L,95))} max={L.max()} | rỗng/<3 từ: {(L<3).sum()}")

for sub in ["spot-the-diff/train", "birds-to-words/train"]:
    df = pd.read_parquet(f"{RAW}/Mantis-Instruct/{sub}-00000-of-00001.parquet")
    print("\n=====", sub, df.shape, list(df.columns))
    r = df.iloc[0]
    print("  images:", r["images"])
    for turn in r["conversation"]: print("  ", turn["role"], "->", repr(turn["content"][:400]))
    nimg = df["images"].apply(len); print("  số ảnh/mẫu:", nimg.value_counts().to_dict())
    nturn = df["conversation"].apply(len); print("  số lượt hội thoại:", nturn.value_counts().to_dict())
    ans = [t["content"] for c in df["conversation"] for t in c if t["role"]=="assistant"]
    stats(sub, ans)
    print("  3 câu trả lời ngẫu nhiên:"); [print("   -", repr(a[:250])) for a in pd.Series(ans).sample(3, random_state=0)]

for f in ["img_diff_object_removal", "img_diff_object_replacement"]:
    d = json.load(open(f"{RAW}/Img-Diff/{f}.json", encoding="utf-8"))
    print("\n=====", f, type(d).__name__, len(d))
    print("  mẫu:", json.dumps(d[0], ensure_ascii=False)[:700])

df = pd.read_parquet(f"{RAW}/MagicBrush/data/dev-00000-of-00004-f147d414270a90e1.parquet")
print("\n===== MagicBrush dev shard", df.shape, list(df.columns))
print(df.drop(columns=[c for c in df.columns if "img" in c or "image" in c]).head(5).to_string())
stats("MagicBrush instruction", df["instruction"].tolist())
