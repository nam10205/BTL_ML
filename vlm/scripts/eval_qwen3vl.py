"""Q0: mốc so sánh Qwen3-VL-2B-Instruct zero-shot (không train), cùng test set, cùng cách chấm.

  python scripts/eval_qwen3vl.py                 # -> $WORK_DIR/runs/Q0/pred_test.jsonl + metrics
  python scripts/eval_qwen3vl.py --no_hint       # chỉ đưa câu hỏi gốc, không thêm hướng dẫn trả lời ngắn
"""
import argparse
import json
import logging
import os
import sys
import time

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import cap_vram, env_path, hf_fetch, read_jsonl, setup_logging  # noqa: E402
from metrics import main as score_file  # noqa: E402

HINT = " Answer in one or two sentences. If the two images are the same, say that there is no difference."


def to_messages(user, images, hint):
    """'Image 1: <image>\\nImage 2: <image>\\nQ' -> nội dung xen kẽ text/ảnh theo khuôn của Qwen3-VL."""
    parts = user.split("<image>")
    assert len(parts) == len(images) + 1
    content = []
    for i, txt in enumerate(parts):
        if i == len(parts) - 1:
            txt = txt + hint
        if txt:
            content.append({"type": "text", "text": txt})
        if i < len(images):
            content.append({"type": "image", "image": images[i]})
    return [{"role": "user", "content": content}]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--split", default="test")
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=160)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no_hint", action="store_true")
    p.add_argument("--name", default="Q0")
    p.add_argument("--workers", type=int, default=0, help="(không dùng, để chung EVAL_ARGS với eval.py)")
    p.add_argument("--max_vram_gb", type=float, default=float(os.environ.get("MAX_VRAM_GB", 16)))
    a = p.parse_args()

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    out = os.path.join(env_path("WORK_DIR"), "runs", a.name)
    setup_logging(out, f"eval_{a.split}.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap_vram(a.max_vram_gb)

    if not os.path.isdir(a.model):
        a.model = hf_fetch(a.model)
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        a.model, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, attn_implementation="sdpa").to(device).eval()

    dd = env_path("DATA_DIR")
    ir = env_path("IMG_ROOT", dd)  # cùng ảnh 384x384 như model của mình
    rows = read_jsonl(os.path.join(dd, f"{a.split}.jsonl"))[: a.limit]
    hint = "" if a.no_hint else HINT
    pred_path = os.path.join(out, f"pred_{a.split}.jsonl")
    t0 = time.time()
    with open(pred_path, "w", encoding="utf-8") as f:
        for s in range(0, len(rows), a.bs):
            chunk = rows[s:s + a.bs]
            imgs = [[Image.open(os.path.join(ir, q)).convert("RGB") for q in r["images"]] for r in chunk]
            msgs = [to_messages(r["messages"][0]["content"], im, hint) for r, im in zip(chunk, imgs)]
            texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            inp = proc(text=texts, images=[x for im in imgs for x in im], padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=False)
            gen = gen[:, inp["input_ids"].shape[1]:]
            for r, g in zip(chunk, proc.batch_decode(gen, skip_special_tokens=True)):
                f.write(json.dumps(dict(id=r["id"], source=r["source"], ref=r["messages"][1]["content"],
                                        pred=g.strip()), ensure_ascii=False) + "\n")
            logging.info("%d/%d (%.1f mẫu/s)", s + len(chunk), len(rows), (s + len(chunk)) / (time.time() - t0))
    score_file(pred_path)


if __name__ == "__main__":
    main()
