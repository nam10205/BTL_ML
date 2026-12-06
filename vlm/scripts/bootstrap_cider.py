"""Khoảng tin cậy 95% cho CIDEr và so sánh cặp run bằng paired bootstrap.

  python scripts/bootstrap_cider.py server_work/runs R1 R2 R3 R4 R5 R6

CIDEr từng mẫu tính với IDF lấy trên cả tập test (cố định), rồi lấy mẫu lại 5000 lần.
Các cặp run được lấy mẫu lại cùng chỉ số, nên chênh lệch là paired.
"""
import itertools
import json
import os
import re
import sys

import numpy as np
from pycocoevalcap.cider.cider_scorer import CiderScorer


def tok(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower())) or "empty"


def main(runs_dir, runs, B=5000, seed=0):
    P = {r: {j["id"]: j for j in map(json.loads, open(os.path.join(runs_dir, r, "pred_test.jsonl")))} for r in runs}
    ids = sorted(P[runs[0]])
    S = {}
    for r in runs:
        cs = CiderScorer(n=4, sigma=6.0)
        for i in ids:
            cs += (tok(P[r][i]["pred"]), [tok(P[r][i]["ref"])])
        S[r] = np.array(cs.compute_score()[1]) * 100
    idx = np.random.default_rng(seed).integers(0, len(ids), (B, len(ids)))
    print("CIDEr, 95% CI")
    for r in runs:
        lo, hi = np.percentile(S[r][idx].mean(1), [2.5, 97.5])
        print(f"  {r}  {S[r].mean():6.1f}  [{lo:.1f}, {hi:.1f}]")
    print("chênh lệch a-b, 95% CI, P(a-b <= 0)")
    for a, b in itertools.combinations(runs, 2):
        bm = (S[a] - S[b])[idx].mean(1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        print(f"  {a}-{b}  {bm.mean():+6.1f}  [{lo:+.1f}, {hi:+.1f}]  p={(bm <= 0).mean():.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
