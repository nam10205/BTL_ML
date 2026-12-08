"""Gom log của mọi run trong server_work/runs/ thành một file Markdown dễ đọc.

  python scripts/runs_report.py --runs ../server_work/runs --out ../docs/NHAT_KY_CAC_RUN.md

Đọc log.txt (cấu hình, val loss, gate, thời gian), history.jsonl (train loss, VRAM),
eval_test.log (tốc độ sinh câu) và pred_test_metrics.json (điểm trên tập test).
"""
import argparse
import ast
import json
import os
import re

ORDER = ["A1", "A2", "R1", "R2", "R3", "R4", "R5", "R6", "R8",
         "R1s1", "R1s2", "R2s1", "R2s2", "R5s1", "R5s2", "R8s1", "R8s2", "R9", "R10", "Q0"]
SRC = ["spot-the-diff", "magicbrush", "clevr-change", "birds-to-words"]
FUSION = {"none": "không", "sub": "phép trừ", "subcat": "subcat", "xattn": "cross-attention"}
PE = {"1d": "1D RoPE", "mrope-i-reset": "MRoPE-I, reset", "mrope-i": "MRoPE-I, không reset"}


def read_log(path):
    info = dict(starts=0, val=[], minutes=None)
    if not os.path.isfile(path):
        return info
    for line in open(path, encoding="utf-8"):
        if "HTTP Request" in line:
            continue
        m = re.search(r"\d\d-\d\d \d\d:\d\d:\d\d INFO run \S+ stage=(\w+) cfg=(\{.*?\}) args=(\{.*\})", line)
        if m:
            info["starts"] += 1
            info["stage"] = m.group(1)
            info["cfg"] = ast.literal_eval(m.group(2))
            info["args"] = ast.literal_eval(m.group(3))
            info.setdefault("start", line[:14])
        m = re.search(r"train (\d+) mẫu, (\d+) micro-batch/epoch, (\d+) bước optimizer", line)
        if m:
            info["n_train"], info["steps"] = int(m.group(1)), int(m.group(3))
        m = re.search(r"param group (\w+)\s+(\d+) tensor\s+(\d+) tham số", line)
        if m:
            info.setdefault("groups", {})[m.group(1)] = int(m.group(3))
        m = re.search(r"epoch (\d+) val_loss ([\d.]+) \{'fusion_gate': ([-\d.e]+)\}", line) or \
            re.search(r"epoch (\d+) val_loss ([\d.]+)", line)
        if m:
            gate = float(m.group(3)) if m.lastindex >= 3 else None
            info["val"].append((int(m.group(1)), float(m.group(2)), gate))
        m = re.search(r"best\.pt <- epoch (\d+)", line)
        if m:
            info["best"] = int(m.group(1))
        m = re.search(r"xong \S+ sau ([\d.]+) phút", line)
        if m:
            info["minutes"] = float(m.group(1))
    return info


def read_history(path):
    if not os.path.isfile(path):
        return {}
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    rows = [r for r in rows if "loss" in r]
    if not rows:
        return {}
    tail = rows[-5:]
    return dict(first_loss=rows[0]["loss"], last_loss=sum(r["loss"] for r in tail) / len(tail),
                mem=max(r.get("mem_gb", 0) for r in rows))


def read_eval(run_dir):
    out = {}
    p = os.path.join(run_dir, "eval_test.log")
    if os.path.isfile(p):
        speeds = re.findall(r"\(([\d.]+) mẫu/s\)", open(p, encoding="utf-8").read())
        if speeds:
            out["speed"] = float(speeds[-1])
    p = os.path.join(run_dir, "pred_test_metrics.json")
    if os.path.isfile(p):
        out["m"] = json.load(open(p, encoding="utf-8"))
    return out


def fmt(v, d=1):
    return "" if v is None else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    names = [n for n in ORDER if os.path.isdir(os.path.join(a.runs, n))]
    names += sorted(n for n in os.listdir(a.runs) if os.path.isdir(os.path.join(a.runs, n)) and n not in names)
    R = {}
    for n in names:
        d = os.path.join(a.runs, n)
        R[n] = dict(log=read_log(os.path.join(d, "log.txt")), hist=read_history(os.path.join(d, "history.jsonl")),
                    ev=read_eval(d))

    L = ["# Nhật ký các run", "",
         "File này do `vlm/scripts/runs_report.py` sinh ra từ log trong `server_work/runs/`. "
         "Mọi run chạy trên một RTX 4090 dùng chung. Muốn hiểu các con số nghĩa là gì thì đọc "
         "`PHAN_TICH_KET_QUA.html`.", "",
         "Cách đọc:",
         "- **CIDEr có đổi**: CIDEr chỉ trên 1.105 cặp có thay đổi. Đây là con số nên dùng để so các run.",
         "- **NC recall**: số cặp giống nhau (trên 66) mà model nói đúng là không có khác biệt.",
         "- **Báo nhầm**: số cặp có thay đổi (trên 1.105) mà model lại nói là giống nhau.",
         "- **Val tốt nhất**: val loss thấp nhất, `best.pt` lưu ở epoch đó.", "",
         "## Bảng tóm tắt", "",
         "| Run | Bước | PE | Fusion | Seed | Epoch | Batch | Val tốt nhất | Gate | VRAM đỉnh | Thời gian | CIDEr có đổi | NC recall | Báo nhầm |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        lg, h, ev = R[n]["log"], R[n]["hist"], R[n]["ev"]
        m = ev.get("m", {})
        cfg, args = lg.get("cfg", {}), lg.get("args", {})
        if n == "Q0":
            row = ["Q0", "zero-shot", "Qwen3-VL-2B", "", "", "", "", "", "", "", ""]
        else:
            best = min(lg["val"], key=lambda v: v[1]) if lg["val"] else None
            gate = best[2] if best and cfg.get("fusion", "none") != "none" else None
            row = [n, "alignment" if lg.get("stage") == "align" else "SFT", PE.get(cfg.get("pe"), cfg.get("pe", "")),
                   FUSION.get(cfg.get("fusion"), "") if lg.get("stage") != "align" else "",
                   str(args.get("seed", "")), str(args.get("epochs", "")),
                   f"{args.get('bs')}×{args.get('accum')}" if args else "",
                   f"{best[1]:.4f} (ep {best[0]})" if best else "",
                   fmt(gate, 4), f"{h['mem']:.1f} GB" if h.get("mem") else "",
                   f"{lg['minutes']:.0f} phút" if lg.get("minutes") else ""]
        if m:
            nc = m["all"]
            row += [fmt(m["changed"]["CIDEr"]), f"{round(nc['nochange_recall'] * nc['n_nochange'] / 100)}/66",
                    f"{round(nc['nochange_false_alarm'] * nc['n_change'] / 100)}/1105"]
        else:
            row += ["", "", ""]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "A1, A2 là bước alignment nên không chấm trên test. Q0 không train, chỉ sinh câu trên test.", ""]

    L += ["## Chi tiết từng run", ""]
    for n in names:
        lg, h, ev = R[n]["log"], R[n]["hist"], R[n]["ev"]
        cfg, args, m = lg.get("cfg", {}), lg.get("args", {}), ev.get("m")
        L.append(f"### {n}")
        L.append("")
        if n == "Q0":
            L.append("Qwen3-VL-2B-Instruct chạy zero-shot trên tập test, cùng câu hỏi, không train gì. Dùng làm mốc.")
        else:
            stage = "Alignment (chỉ train projector trên 100K mẫu LLaVA-Pretrain)" if lg.get("stage") == "align" \
                else f"SFT, khởi tạo từ {cfg.get('init')}"
            L.append(f"- Bước: {stage}")
            L.append(f"- Cấu hình: PE `{cfg.get('pe')}`" + (f", fusion `{cfg.get('fusion')}`" if "fusion" in cfg else "")
                     + (f", gate khởi tạo {cfg['gate_init']}" if "gate_init" in cfg else ""))
            if args:
                L.append(f"- Tham số: {args.get('epochs')} epoch, batch {args.get('bs')} × tích luỹ {args.get('accum')}"
                         f" = {args.get('bs', 0) * args.get('accum', 0)}, lr {args.get('lr')}"
                         + (f" (LoRA {args.get('lr_lora')}, fusion {args.get('lr_fusion')})" if lg.get("stage") == "sft" else "")
                         + f", LoRA r={args.get('lora_r')}, seed {args.get('seed')}"
                         + (", tắt gradient checkpointing" if args.get("no_gc") else "")
                         + f", trần VRAM {args.get('max_vram_gb')} GB")
            if lg.get("n_train"):
                dot = lambda v: f"{v:,}".replace(",", ".")  # noqa: E731
                L.append(f"- Dữ liệu: {dot(lg['n_train'])} mẫu train, {dot(lg['steps'])} bước optimizer")
            if lg.get("groups"):
                L.append("- Tham số được train: " + ", ".join(f"{k} {v / 1e6:.1f}M" if v > 1 else f"{k} 1"
                                                       for k, v in lg["groups"].items()))
            if lg.get("start"):
                t = f"- Bắt đầu: {lg['start']}"
                if lg.get("minutes"):
                    t += f", chạy {lg['minutes']:.0f} phút"
                if lg["starts"] > 1:
                    t += f" (bị ngắt và chạy tiếp {lg['starts'] - 1} lần, thời gian chỉ tính lần cuối)"
                L.append(t)
            if h:
                L.append(f"- Train loss: {h['first_loss']:.3f} lúc đầu, {h['last_loss']:.3f} lúc cuối. VRAM đỉnh {h['mem']:.1f} GB")
            if lg["val"]:
                parts = []
                for ep, v, g in lg["val"]:
                    s = f"ep {ep}: {v:.4f}"
                    if g is not None and cfg.get("fusion", "none") != "none":
                        s += f" (gate {g:+.4f})"
                    parts.append(s)
                L.append("- Val loss: " + ", ".join(parts) + (f". `best.pt` lấy epoch {lg['best']}" if lg.get("best") else ""))
        if m:
            a_, c_ = m["all"], m["changed"]
            L.append(f"- Test: BLEU-4 {a_['BLEU4']}, METEOR {a_['METEOR']}, ROUGE-L {a_['ROUGE_L']}, "
                     f"CIDEr {a_['CIDEr']} (chỉ cặp có đổi: {c_['CIDEr']})")
            L.append("- CIDEr theo nguồn: " + ", ".join(f"{s} {m[s]['CIDEr']}" for s in SRC if s in m))
            L.append(f"- Cặp giống nhau nhận đúng {a_['nochange_recall']}% "
                     f"({round(a_['nochange_recall'] * a_['n_nochange'] / 100)}/{a_['n_nochange']}), "
                     f"báo nhầm {a_['nochange_false_alarm']}% "
                     f"({round(a_['nochange_false_alarm'] * a_['n_change'] / 100)}/{a_['n_change']})")
        if ev.get("speed"):
            L.append(f"- Sinh câu trên test: {ev['speed']:.1f} mẫu/giây")
        L.append("")

    L += ["## Dòng thời gian", "",
          "| Thời gian (2026) | Việc | Log |",
          "|---|---|---|",
          "| 04/12 13:53–14:18 | Cài môi trường trên server. 6 lần thử đầu lỗi: driver chỉ hỗ trợ CUDA 12.5, "
          "rồi tải SigLIP2 từ Hugging Face bị lỗi 400. Sửa bằng cách tải thẳng từng file và chỉ giữ phần ảnh "
          "(`scripts/slim_vision.py`). | `server_work/logs/go_1204_1418.log` |",
          "| 04/12 14:33 | Chạy thử mọi run với vài bước để kiểm tra code và VRAM. Song song tải 100K ảnh "
          "LLaVA-Pretrain cho alignment (25 phút). | `run_all_1204_1433.log`, `prep_llava.log` |",
          "| 04/12 14:59 – 05/12 06:18 | Vòng 1: A1, A2, R1–R6, Q0, khoảng 15 giờ. | `run_all_1204_1459.log` |",
          "| 07/12 18:33 – 08/12 03:15 | Vòng 2: R8, 8 run lặp seed, R9, R10, rồi bootstrap. Khoảng 9 giờ. "
          "| `run_all_1207_1833.log`, `server_work/bootstrap_round2.txt` |",
          "| 08/12 | Demo web chạy trên Mac với R1, R5, R8. | |",
          "",
          "R7 (MRoPE gốc + cross-attention) có trong code nhưng không chạy. Checkpoint của R2, R3, R4, R6, A1, A2 "
          "và các run lặp seed chỉ còn trên server; repo chỉ giữ log, câu dự đoán và điểm.", ""]

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("->", a.out)


if __name__ == "__main__":
    main()
