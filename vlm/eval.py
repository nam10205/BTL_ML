"""Sinh câu trả lời trên test (hoặc val) rồi chấm điểm.

  python eval.py --run R4                 # dùng $WORK_DIR/runs/R4/best.pt, split test
  python eval.py --run R4 --split val --limit 200
Ra: $WORK_DIR/runs/<run>/pred_<split>.jsonl và pred_<split>_metrics.json
"""
import argparse
import json
import logging
import os
import time

import torch
from torch.utils.data import DataLoader

from common import LLM_NAME, SFT_RUNS, VISION_NAME, cap_vram, env_path, setup_logging
from data import Collator, PairDataset, PromptOnly, build_tokenizer
from metrics import main as score_file
from model import DiffVLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--split", default="test")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=160)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max_vram_gb", type=float, default=float(os.environ.get("MAX_VRAM_GB", 16)))
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--vision", default=VISION_NAME)
    p.add_argument("--llm", default=LLM_NAME)
    a = p.parse_args()

    rc = SFT_RUNS[a.run]
    out = os.path.join(env_path("WORK_DIR"), "runs", a.run)
    setup_logging(out, f"eval_{a.split}.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap_vram(a.max_vram_gb)

    tok, tok_ids = build_tokenizer(a.llm)
    model = DiffVLM(a.vision, a.llm, tok_ids, pe=rc["pe"], fusion=rc["fusion"], lora_r=a.lora_r,
                    dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    ck = os.path.join(out, a.ckpt)
    miss = model.load_trainable(torch.load(ck, map_location="cpu"), ck)
    assert not miss, f"ckpt thiếu tham số: {miss[:5]}"
    model.to(device).eval()
    logging.info("gate: %s", model.gates())

    dd = env_path("DATA_DIR")
    ds = PromptOnly(PairDataset(os.path.join(dd, f"{a.split}.jsonl"), env_path("IMG_ROOT", dd), tok, a.limit))
    loader = DataLoader(ds, batch_size=a.bs, num_workers=a.workers,
                        collate_fn=Collator(tok.pad_token_id, tok_ids, model.pe, "left"))

    pred_path = os.path.join(out, f"pred_{a.split}.jsonl")
    t0, n = time.time(), 0
    with open(pred_path, "w", encoding="utf-8") as f:
        for b in loader:
            bt = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                gen = model.generate(**bt, max_new_tokens=a.max_new_tokens)
            for i, g in enumerate(gen):
                f.write(json.dumps(dict(id=b["ids"][i], source=b["sources"][i], ref=b["refs"][i],
                                        pred=tok.decode(g, skip_special_tokens=True).strip()), ensure_ascii=False) + "\n")
            n += len(gen)
            logging.info("%d/%d  (%.1f mẫu/s)", n, len(ds), n / (time.time() - t0))
    score_file(pred_path)


if __name__ == "__main__":
    main()
