"""Gom kết quả các run vào 1 bảng markdown: $WORK_DIR/results.md

  python scripts/summarize.py [--split test]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import SFT_RUNS, env_path  # noqa: E402

SOURCES = ["spot-the-diff", "magicbrush", "clevr-change", "birds-to-words", "no-change"]


def last_gate(run_dir):
    p = os.path.join(run_dir, "history.jsonl")
    if not os.path.exists(p):
        return ""
    g = [json.loads(l).get("fusion_gate") for l in open(p)]
    g = [x for x in g if x is not None]
    return f"{g[-1]:.3f}" if g else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    work = env_path("WORK_DIR")
    runs = list(SFT_RUNS) + ["Q0"]
    head = ["Run", "PE", "Fusion", "gate", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "NC recall", "NC báo nhầm"] + [f"CIDEr {s}" for s in SOURCES]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        d = os.path.join(work, "runs", r)
        m = os.path.join(d, f"pred_{a.split}_metrics.json")
        if not os.path.exists(m):
            continue
        res = json.load(open(m))
        al = res["all"]
        cfg = SFT_RUNS.get(r, {"pe": "Qwen3-VL", "fusion": "-"})
        row = [r, cfg["pe"], cfg["fusion"], last_gate(d), al["BLEU4"], al.get("METEOR", "-"), al["ROUGE_L"], al["CIDEr"],
               al["nochange_recall"], al["nochange_false_alarm"]] + [res.get(s, {}).get("CIDEr", "-") for s in SOURCES]
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    txt = "\n".join(lines)
    out = os.path.join(work, f"results_{a.split}.md")
    open(out, "w").write(txt + "\n")
    print(txt)
    print("->", out)


if __name__ == "__main__":
    main()
