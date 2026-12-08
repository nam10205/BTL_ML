"""Khoảng tin cậy 95% cho CIDEr và so sánh cặp run bằng paired bootstrap.

  python scripts/bootstrap_cider.py $WORK_DIR/runs R1 R2 R5
  python scripts/bootstrap_cider.py $WORK_DIR/runs R1 R8 R5 --changed   # bỏ cặp no-change

CIDEr từng mẫu tính với IDF lấy trên tập được chấm (cố định), rồi lấy mẫu lại 5000 lần.
Các cặp run được lấy mẫu lại cùng chỉ số, nên chênh lệch là paired. Run chưa có pred_test.jsonl thì bỏ qua.
"""
import argparse
import itertools
import json
import os
import re
import sys

import numpy as np
from pycocoevalcap.cider.cider_scorer import CiderScorer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def tok(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower())) or "empty"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--changed", action="store_true", help="chỉ chấm cặp có thay đổi")
    ap.add_argument("-B", type=int, default=5000)
    a = ap.parse_args()
    runs = [r for r in a.runs if os.path.exists(os.path.join(a.runs_dir, r, "pred_test.jsonl"))]
    if len(runs) < len(a.runs):
        print("bỏ qua (chưa có kết quả):", sorted(set(a.runs) - set(runs)))
    if not runs:
        return
    P = {r: {j["id"]: j for j in map(json.loads, open(os.path.join(a.runs_dir, r, "pred_test.jsonl")))} for r in runs}
    ids = sorted(P[runs[0]])
    if a.changed:
        from data import is_nochange
        ids = [i for i in ids if not is_nochange(P[runs[0]][i]["ref"])]
    S = {}
    for r in runs:
        cs = CiderScorer(n=4, sigma=6.0)
        for i in ids:
            cs += (tok(P[r][i]["pred"]), [tok(P[r][i]["ref"])])
        S[r] = np.array(cs.compute_score()[1]) * 100
    idx = np.random.default_rng(0).integers(0, len(ids), (a.B, len(ids)))
    print(f"CIDEr{' (chỉ cặp có thay đổi)' if a.changed else ''}, {len(ids)} mẫu, 95% CI")
    for r in runs:
        lo, hi = np.percentile(S[r][idx].mean(1), [2.5, 97.5])
        print(f"  {r:5s} {S[r].mean():6.1f}  [{lo:.1f}, {hi:.1f}]")
    print("chênh lệch a-b, 95% CI, P(a-b <= 0)")
    for x, y in itertools.combinations(runs, 2):
        bm = (S[x] - S[y])[idx].mean(1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        print(f"  {x}-{y:5s} {bm.mean():+6.1f}  [{lo:+.1f}, {hi:+.1f}]  p={(bm <= 0).mean():.3f}")


if __name__ == "__main__":
    main()
