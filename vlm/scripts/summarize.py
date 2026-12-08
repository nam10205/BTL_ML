"""Gom kết quả các run vào bảng markdown: $WORK_DIR/results_<split>.md

  python scripts/summarize.py [--split test]

Bảng 1: từng run. Bảng 2: gộp các seed của cùng một cấu hình (trung bình ± độ lệch chuẩn).
"CIDEr có thay đổi" chỉ tính trên cặp có thay đổi, là cột nên dùng để so sánh (xem metrics.py).
File metrics cũ chưa có mục "changed" thì được chấm lại từ pred_<split>.jsonl.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from statistics import mean, stdev

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import SFT_RUNS, env_path  # noqa: E402

SOURCES = ["spot-the-diff", "magicbrush", "clevr-change", "birds-to-words", "no-change"]


def last_gate(run_dir):
    p = os.path.join(run_dir, "history.jsonl")
    if not os.path.exists(p):
        return ""
    g = [json.loads(l).get("fusion_gate") for l in open(p)]
    g = [x for x in g if x is not None]
    return f"{g[-1]:.4f}" if g else ""


def load(work, r, split):
    d = os.path.join(work, "runs", r)
    m = os.path.join(d, f"pred_{split}_metrics.json")
    if not os.path.exists(m):
        return None
    res = json.load(open(m))
    if "changed" not in res:
        from metrics import main as score_file
        res = score_file(os.path.join(d, f"pred_{split}.jsonl"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    work = env_path("WORK_DIR")
    runs = list(SFT_RUNS) + ["Q0"]
    head = ["Run", "PE", "Fusion", "seed", "epoch", "gate", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr",
            "CIDEr có thay đổi", "NC recall", "NC báo nhầm"] + [f"CIDEr {s}" for s in SOURCES]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    got = {}
    for r in runs:
        res = load(work, r, a.split)
        if res is None:
            continue
        got[r] = res
        al = res["all"]
        cfg = SFT_RUNS.get(r, {"pe": "Qwen3-VL", "fusion": "-"})
        fus = cfg["fusion"] + (f" (gate0={cfg['gate_init']})" if cfg.get("gate_init") else "")
        row = [r, cfg["pe"], fus, cfg.get("seed", 42 if r != "Q0" else "-"), cfg.get("epochs", 3 if r != "Q0" else "-"),
               last_gate(os.path.join(work, "runs", r)), al["BLEU4"], al.get("METEOR", "-"), al["ROUGE_L"], al["CIDEr"],
               res["changed"]["CIDEr"], al["nochange_recall"], al["nochange_false_alarm"]] + \
              [res.get(s, {}).get("CIDEr", "-") for s in SOURCES]
        lines.append("| " + " | ".join(str(x) for x in row) + " |")

    # gộp seed (chỉ các run 2 epoch có base)
    grp = defaultdict(list)
    for r, res in got.items():
        b = SFT_RUNS.get(r, {}).get("base")
        if b:
            grp[b].append(res)
    if grp:
        def ms(xs):
            return f"{mean(xs):.1f} ± {stdev(xs):.1f}" if len(xs) > 1 else f"{xs[0]:.1f}"
        lines += ["", "Gộp seed (2 epoch):", "",
                  "| Cấu hình | PE | Fusion | số seed | CIDEr có thay đổi | CIDEr | " +
                  " | ".join(f"CIDEr {s}" for s in SOURCES[:4]) + " | NC recall |",
                  "|" + "---|" * 10]
        for b, rs in grp.items():
            cfg = SFT_RUNS[b]
            lines.append("| " + " | ".join([b, cfg["pe"], cfg["fusion"], str(len(rs)),
                                            ms([x["changed"]["CIDEr"] for x in rs]), ms([x["all"]["CIDEr"] for x in rs])] +
                                           [ms([x[s]["CIDEr"] for x in rs]) for s in SOURCES[:4]] +
                                           [ms([x["all"]["nochange_recall"] for x in rs])]) + " |")
    txt = "\n".join(lines)
    out = os.path.join(work, f"results_{a.split}.md")
    open(out, "w").write(txt + "\n")
    print(txt)
    print("->", out)


if __name__ == "__main__":
    main()
