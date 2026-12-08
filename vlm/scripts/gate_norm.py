"""Đo xem nhánh fusion đóng góp bao nhiêu vào đặc trưng ảnh: r = ‖gate·F(f1,f2)‖ / ‖f1‖ trên từng patch.
gate nhỏ chưa chắc là fusion bị tắt, vì F có thể lớn. Tỉ lệ r mới cho biết đặc trưng bị thay đổi bao nhiêu.

  python scripts/gate_norm.py R3 R4 R5 R8 --n 256
Ra: $WORK_DIR/gate_norm.md (trung bình r theo từng nguồn, trên tập val)
"""
import argparse
import os
import sys
from collections import defaultdict

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import LLM_NAME, SFT_RUNS, VISION_NAME, cap_vram, env_path  # noqa: E402
from data import Collator, PairDataset, build_tokenizer  # noqa: E402
from model import DiffVLM  # noqa: E402


@torch.no_grad()
def measure(run, tok, tok_ids, n, bs, device):
    rc = SFT_RUNS[run]
    ck = os.path.join(env_path("WORK_DIR"), "runs", run, "best.pt")
    if rc.get("fusion", "none") == "none" or not os.path.exists(ck):
        return None
    m = DiffVLM(VISION_NAME, LLM_NAME, tok_ids, pe=rc["pe"], fusion=rc["fusion"], lora_r=16,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    m.load_trainable(torch.load(ck, map_location="cpu"), ck)
    m.to(device).eval()
    dd = env_path("DATA_DIR")
    ds = PairDataset(os.path.join(dd, "val.jsonl"), env_path("IMG_ROOT", dd), tok)
    step = max(1, len(ds) // n)
    ds = Subset(ds, list(range(0, len(ds), step))[:n])  # lấy rải đều để có đủ các nguồn
    loader = DataLoader(ds, batch_size=bs, num_workers=4, collate_fn=Collator(tok.pad_token_id, tok_ids, m.pe, "right"))
    acc = defaultdict(list)
    g = m.fusion.gate.float()
    for b in loader:
        px = b["pixel_values"].to(device)
        f = m.vision(pixel_values=px.to(m.dtype)).last_hidden_state.float()
        x, y = f[0::2], f[1::2]
        xx, yy = torch.cat([x, y]), torch.cat([y, x])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            d = m.fusion.delta(xx, yy).float()
        r = ((g * d).norm(dim=-1) / xx.norm(dim=-1)).mean(-1)  # (2B,) trung bình trên 576 patch
        B = x.shape[0]
        for i, s in enumerate(b["sources"]):
            v = float((r[i] + r[B + i]) / 2)
            acc[s].append(v)
            acc["all"].append(v)
    del m
    torch.cuda.empty_cache()
    return {k: sum(v) / len(v) for k, v in acc.items()}, float(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap_vram(float(os.environ.get("MAX_VRAM_GB", 16)))
    tok, tok_ids = build_tokenizer(LLM_NAME)
    rows, srcs = {}, ["all", "spot-the-diff", "magicbrush", "clevr-change", "birds-to-words", "no-change"]
    for r in a.runs:
        out = measure(r, tok, tok_ids, a.n, a.bs, device)
        if out is None:
            print(f"{r}: không có fusion hoặc chưa có best.pt, bỏ qua")
            continue
        rows[r] = out
        print(r, f"gate={out[1]:+.4f}", {k: f"{v:.4f}" for k, v in out[0].items()})
    lines = ["r = ‖gate·F‖ / ‖f‖, trung bình trên patch và trên mẫu val", "",
             "| Run | fusion | gate | " + " | ".join(srcs) + " |", "|" + "---|" * (3 + len(srcs))]
    for r, (d, g) in rows.items():
        lines.append(f"| {r} | {SFT_RUNS[r]['fusion']} | {g:+.4f} | " + " | ".join(f"{d.get(s, float('nan')):.4f}" for s in srcs) + " |")
    txt = "\n".join(lines)
    p = os.path.join(env_path("WORK_DIR"), "gate_norm.md")
    open(p, "w").write(txt + "\n")
    print(txt, "\n->", p)


if __name__ == "__main__":
    main()
