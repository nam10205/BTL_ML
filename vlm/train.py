"""Train 1 run.

  python train.py --run A1            # bước 1: alignment (chỉ projector), LLaVA-Pretrain
  python train.py --run R4            # bước 2: SFT (fusion + projector + LoRA), data so sánh ảnh
  python train.py --run R4 --resume   # chạy tiếp từ last.pt nếu bị ngắt

Kết quả: $WORK_DIR/runs/<run>/{log.txt, history.jsonl, best.pt, DONE} (+ final.pt với A1/A2).
last.pt (có cả optimizer, để --resume) bị xoá khi run xong để đỡ tốn đĩa.
"""
import argparse
import json
import logging
import math
import os
import time

import torch
from torch.utils.data import DataLoader, Subset

from common import (ALIGN_RUNS, LLM_NAME, SFT_RUNS, VISION_NAME, cap_vram, env_path, set_seed,
                    setup_logging)
from data import AlignDataset, Collator, PairDataset, build_tokenizer
from model import DiffVLM


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="A1, A2 (alignment) hoặc R1..R7 (SFT)")
    p.add_argument("--epochs", type=int, default=None, help="mặc định: theo cấu hình run, không có thì align 1, sft 3")
    p.add_argument("--bs", type=int, default=None, help="micro batch. mặc định: align 16, sft 8")
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=None, help="LR projector. mặc định: align 1e-3, sft 1e-4")
    p.add_argument("--lr_lora", type=float, default=1e-4)
    p.add_argument("--lr_fusion", type=float, default=2e-4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--warmup", type=float, default=0.03)
    p.add_argument("--max_vram_gb", type=float, default=float(os.environ.get("MAX_VRAM_GB", 16)))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--save_every", type=int, default=300, help="lưu last.pt mỗi N bước optimizer")
    p.add_argument("--limit", type=int, default=None, help="debug: chỉ lấy N mẫu")
    p.add_argument("--max_steps", type=int, default=None, help="debug: dừng sau N bước optimizer")
    p.add_argument("--no_gc", action="store_true",
                   help="tắt gradient checkpointing: nhanh hơn khoảng 1/3 nhưng tốn VRAM hơn nhiều")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--name", default=None, help="tên thư mục output (mặc định = --run). Dùng khi chạy thử")
    p.add_argument("--seed", type=int, default=None, help="mặc định: theo cấu hình run, không có thì 42")
    p.add_argument("--vision", default=VISION_NAME)
    p.add_argument("--llm", default=LLM_NAME)
    return p.parse_args()


def param_groups(model, a, stage):
    groups = {"projector": [], "lora": [], "fusion": [], "gate": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("projector.") or n == "vis_marks":
            groups["projector"].append(p)
        elif "lora_" in n:
            groups["lora"].append(p)
        elif n == "fusion.gate":
            groups["gate"].append(p)
        elif n.startswith("fusion."):
            groups["fusion"].append(p)
        else:
            raise RuntimeError(f"tham số trainable không thuộc nhóm nào: {n}")
    cfg = {"projector": (a.lr, 0.0), "lora": (a.lr_lora, 0.0), "fusion": (a.lr_fusion, 0.01), "gate": (a.lr_fusion, 0.0)}
    out = []
    for k, ps in groups.items():
        if ps:
            lr, wd = cfg[k]
            out.append(dict(params=ps, lr=lr, weight_decay=wd, name=k))
            logging.info("param group %-9s %5d tensor %10d tham số  lr=%.1e wd=%.2f", k, len(ps), sum(p.numel() for p in ps), lr, wd)
    return out


@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    for b in loader:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(**b)
        k = int((b["labels"][:, 1:] != -100).sum())
        tot, n = tot + loss.item() * k, n + k
    model.train()
    return tot / max(n, 1)


def main():
    a = parse()
    stage = "align" if a.run in ALIGN_RUNS else "sft"
    rc = (ALIGN_RUNS if stage == "align" else SFT_RUNS)[a.run]
    work = env_path("WORK_DIR")
    out = os.path.join(work, "runs", a.name or a.run)
    setup_logging(out)
    a.epochs = a.epochs or rc.get("epochs") or (1 if stage == "align" else 3)
    a.seed = a.seed if a.seed is not None else rc.get("seed", 42)
    a.bs = a.bs or (16 if stage == "align" else 8)
    a.lr = a.lr or (1e-3 if stage == "align" else 1e-4)
    logging.info("run %s stage=%s cfg=%s args=%s", a.run, stage, rc, vars(a))
    set_seed(a.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap_vram(a.max_vram_gb)

    tok, tok_ids = build_tokenizer(a.llm)
    model = DiffVLM(a.vision, a.llm, tok_ids, pe=rc["pe"], fusion=rc.get("fusion", "none"),
                    lora_r=a.lora_r if stage == "sft" else 0, gate_init=rc.get("gate_init", 0.0),
                    dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    if stage == "sft":
        init = os.path.join(work, "runs", rc["init"], "final.pt")
        assert os.path.exists(init), f"chưa có {init}: chạy alignment {rc['init']} trước"
        model.load_trainable(torch.load(init, map_location="cpu"), init)
    model.to(device)
    if not a.no_gc:
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    # ---------------- data
    if stage == "align":
        ld = env_path("LLAVA_DIR")
        train_ds = AlignDataset(os.path.join(ld, "align.jsonl"), os.path.join(ld, "images"), tok, a.limit)
        val_ds = None
    else:
        dd, ir = env_path("DATA_DIR"), env_path("IMG_ROOT", env_path("DATA_DIR"))
        train_ds = PairDataset(os.path.join(dd, "train.jsonl"), ir, tok, a.limit)
        val_ds = PairDataset(os.path.join(dd, "val.jsonl"), ir, tok, a.limit)
    collate = Collator(tok.pad_token_id, tok_ids, model.pe, "right")
    val_loader = DataLoader(val_ds, batch_size=a.bs, num_workers=a.workers, collate_fn=collate) if val_ds else None

    mb_per_epoch = math.ceil(len(train_ds) / a.bs)
    steps_per_epoch = math.ceil(mb_per_epoch / a.accum)
    total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(a.warmup * total))
    logging.info("train %d mẫu, %d micro-batch/epoch, %d bước optimizer tổng (warmup %d)",
                 len(train_ds), mb_per_epoch, total, warm)

    opt = torch.optim.AdamW(param_groups(model, a, stage), betas=(0.9, 0.95), fused=device.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))

    step, epoch0, mb0, best = 0, 0, 0, float("inf")
    last_path = os.path.join(out, "last.pt")
    if a.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu")
        model.load_trainable(ck["model"], last_path)
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, epoch0, mb0, best = ck["step"], ck["epoch"], ck["mb"], ck.get("best", best)
        logging.info("resume: step %d, epoch %d, micro-batch %d", step, epoch0, mb0)

    def save_last(epoch, mb):
        save_atomic(dict(model=model.trainable_state(), opt=opt.state_dict(), sched=sched.state_dict(),
                         step=step, epoch=epoch, mb=mb, best=best), last_path)

    hist = open(os.path.join(out, "history.jsonl"), "a")
    t0, run_loss, run_n, done, step_start = time.time(), 0.0, 0, False, step
    for epoch in range(epoch0, a.epochs):
        g = torch.Generator().manual_seed(a.seed + epoch)
        order = torch.randperm(len(train_ds), generator=g).tolist()
        start = mb0 if epoch == epoch0 else 0
        loader = DataLoader(Subset(train_ds, order[start * a.bs:]), batch_size=a.bs, shuffle=False,
                            num_workers=a.workers, collate_fn=collate, pin_memory=True, drop_last=False,
                            persistent_workers=False, prefetch_factor=4 if a.workers else None)
        mb = start
        for b in loader:
            b = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(**b)
            (loss / a.accum).backward()
            run_loss, run_n, mb = run_loss + loss.item(), run_n + 1, mb + 1
            if mb % a.accum and mb != mb_per_epoch:
                continue
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == 1:
                el = time.time() - t0
                rec = dict(step=step, epoch=epoch, loss=run_loss / run_n, lr=sched.get_last_lr()[0], gnorm=float(gn), time_s=round(el, 2),
                           mem_gb=torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0,
                           **model.gates())
                logging.info("step %d/%d ep %d loss %.4f lr %.2e gn %.2f mem %.1fGB %s | %.1f phút, còn ~%.0f phút",
                             step, total, epoch, rec["loss"], rec["lr"], rec["gnorm"], rec["mem_gb"],
                             " ".join(f"{k}={v:.4f}" for k, v in model.gates().items()),
                             el / 60, el / 60 * (total - step) / max(1, step - step_start))
                hist.write(json.dumps(rec) + "\n"); hist.flush()
                run_loss, run_n = 0.0, 0
            if step % a.save_every == 0:
                save_last(epoch, mb)
            if a.max_steps and step >= a.max_steps:
                done = True
                break
        if done and mb < mb_per_epoch:  # dừng giữa epoch (--max_steps): lưu để --resume chạy tiếp đúng chỗ
            save_last(epoch, mb)
            break
        # ---- hết epoch: chỉ giữ ckpt có val_loss thấp nhất (không lưu từng epoch để đỡ tốn đĩa)
        if val_loader is not None:
            vl = evaluate_loss(model, val_loader, device)
            logging.info("epoch %d val_loss %.4f %s", epoch + 1, vl, model.gates())
            hist.write(json.dumps(dict(epoch=epoch + 1, val_loss=vl, **model.gates())) + "\n"); hist.flush()
            if vl < best:
                best = vl
                save_atomic(model.trainable_state(), os.path.join(out, "best.pt"))
                logging.info("best.pt <- epoch %d", epoch + 1)
        save_last(epoch + 1, 0)
        if done:
            break
    if stage == "align":  # SFT khởi tạo từ final.pt của A1/A2
        save_atomic(model.trainable_state(), os.path.join(out, "final.pt"))
    if stage == "sft" and not os.path.exists(os.path.join(out, "best.pt")):
        save_atomic(model.trainable_state(), os.path.join(out, "best.pt"))
    if not (done and a.max_steps):  # run đầy đủ: không cần resume nữa
        if os.path.exists(last_path):
            os.remove(last_path)
        open(os.path.join(out, "DONE"), "w").close()
    logging.info("xong %s sau %.1f phút", a.run, (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
