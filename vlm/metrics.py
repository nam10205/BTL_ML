"""Chấm điểm file dự đoán (jsonl: id, source, ref, pred).

  python metrics.py $WORK_DIR/runs/R4/pred_test.jsonl
In BLEU-4, METEOR (nếu có Java), ROUGE-L, CIDEr theo từng nguồn + tỉ lệ "không có khác biệt".
"""
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict

from data import is_nochange


def _java_ok():
    if not shutil.which("java"):
        return False
    try:
        return subprocess.run(["java", "-version"], capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False


def _tok(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def caption_scores(refs, preds):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    gts = {i: [_tok(r) or "empty"] for i, r in enumerate(refs)}
    res = {i: [_tok(p) or "empty"] for i, p in enumerate(preds)}
    out = {"BLEU4": Bleu(4).compute_score(gts, res, verbose=0)[0][3],
           "ROUGE_L": Rouge().compute_score(gts, res)[0],
           "CIDEr": Cider().compute_score(gts, res)[0]}
    if _java_ok():  # METEOR của pycocoevalcap gọi Java; thiếu Java thì bỏ qua (nếu không nó treo ở __del__)
        from pycocoevalcap.meteor.meteor import Meteor
        out["METEOR"] = Meteor().compute_score(gts, res)[0]
    return {k: round(float(v) * 100, 2) for k, v in out.items()}


def nochange_scores(rows):
    """Nhãn lấy bằng is_nochange(ref), không theo source (spot-the-diff có vài cặp thật sự giống nhau)."""
    pos = [r for r in rows if is_nochange(r["ref"])]
    neg = [r for r in rows if not is_nochange(r["ref"])]
    rec = sum(is_nochange(r["pred"]) for r in pos) / max(1, len(pos))
    fa = sum(is_nochange(r["pred"]) for r in neg) / max(1, len(neg))
    return {"nochange_recall": round(rec * 100, 2), "nochange_false_alarm": round(fa * 100, 2),
            "n_nochange": len(pos), "n_change": len(neg)}


def score_rows(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    res = {"all": {**caption_scores([r["ref"] for r in rows], [r["pred"] for r in rows]),
                   **nochange_scores(rows), "n": len(rows)}}
    # điểm trên các cặp có thay đổi. Câu tham chiếu no-change chỉ là 5 câu mẫu gán ngẫu nhiên,
    # nên CIDEr trên tập đó là may rủi; cặp giống nhau chấm bằng nochange_recall / false_alarm.
    ch = [r for r in rows if not is_nochange(r["ref"])]
    res["changed"] = {**caption_scores([r["ref"] for r in ch], [r["pred"] for r in ch]), "n": len(ch)}
    for s, rs in sorted(by.items()):
        res[s] = {**caption_scores([r["ref"] for r in rs], [r["pred"] for r in rs]), "n": len(rs)}
    return res


def main(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    res = score_rows(rows)
    out = path.replace(".jsonl", "_metrics.json")
    json.dump(res, open(out, "w"), indent=2)
    for k, v in res.items():
        print(f"{k:16s}", v)
    print("->", out)
    return res


if __name__ == "__main__":
    main(sys.argv[1])
