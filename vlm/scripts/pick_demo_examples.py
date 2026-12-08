"""Chọn sẵn vài cặp ảnh trong tập test để demo R8 với R5 và R8 với R1.

  python scripts/pick_demo_examples.py --runs ../server_work/runs --data ../processed --img ../data384

Bước 1: từ câu dự đoán đã có trên server (pred_test.jsonl), lấy ứng viên mà hai model trả lời khác nhau
rõ nhất (F1 từ đơn so với câu đáp án, hoặc một model nói "không khác" còn model kia thì không).
Bước 2: chạy lại ứng viên bằng chính demo trên máy này và chỉ giữ mẫu vẫn đúng như lý do chọn.
Server sinh câu ở bf16, demo trên Mac/CPU chạy fp32, nên câu có thể lệch; bước này tránh chọn
phải mẫu mà lúc demo hai model lại nói giống nhau. Thêm --no_verify để bỏ bước 2.
Ảnh được chép vào vlm/demo_examples/ để demo chạy được mà không cần cả thư mục data384.
"""
import argparse
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import is_nochange  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "demo_examples")
N_CAND = 8  # số ứng viên tối đa thử cho mỗi mẫu cần lấy


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def f1(pred, ref):
    p, r = words(pred), words(ref)
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(r)
    return 2 * pr * rc / (pr + rc)


def load_preds(runs, name):
    with open(os.path.join(runs, name, "pred_test.jsonl"), encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def holds(kind, good, bad, preds, ref):
    """Mẫu có đúng với lý do chọn không, xét trên câu của good và bad."""
    if kind == "nc":
        return is_nochange(preds[good]) and not is_nochange(preds[bad])
    return f1(preds[good], ref) - f1(preds[bad], ref) >= 0.15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--no_verify", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    P = {r: load_preds(a.runs, r) for r in ("R1", "R5", "R8")}
    with open(os.path.join(a.data, "test.jsonl"), encoding="utf-8") as f:
        rows = {r["id"]: r for r in map(json.loads, f)}

    # (cặp, lý do, kiểu, nguồn, model phải tốt hơn, model kém hơn, số mẫu cần)
    specs = [
        ("R8 vs R5", "R5 tả ảnh CLEVR tốt hơn", "f1", "clevr-change", "R5", "R8", 2),
        ("R8 vs R5", "R8 nhận ra hai ảnh giống nhau, R5 thì không", "nc", "no-change", "R8", "R5", 2),
        ("R8 vs R5", "R8 tả ảnh chim tốt hơn", "f1", "birds-to-words", "R8", "R5", 1),
        ("R8 vs R1", "R8 tả đúng hơn R1", "f1", "magicbrush", "R8", "R1", 1),
        ("R8 vs R1", "R8 tả đúng hơn R1", "f1", "spot-the-diff", "R8", "R1", 1),
        ("R8 vs R1", "R8 nhận ra hai ảnh giống nhau, R1 thì không", "nc", "no-change", "R8", "R1", 1),
        ("R8 vs R1", "R1 tả tốt hơn R8", "f1", "clevr-change", "R1", "R8", 1),
    ]

    bank = None
    if not a.no_verify:
        import demo
        from PIL import Image
        bank = demo.Bank(a.runs, ["R8", "R5", "R1"], demo.pick_device(a.device))

    used, chosen = set(), []
    for pair, why, kind, source, good, bad, k in specs:
        ids = [i for i in rows if rows[i]["source"] == source and i not in used]
        ref_of = lambda i: rows[i]["messages"][1]["content"]  # noqa: E731
        server = lambda i: {m: P[m][i]["pred"] for m in P}  # noqa: E731
        ids = [i for i in ids if holds(kind, good, bad, server(i), ref_of(i))]
        if kind == "f1":
            ids.sort(key=lambda i: -(f1(P[good][i]["pred"], ref_of(i)) - f1(P[bad][i]["pred"], ref_of(i))))
        else:
            ids.sort()
        got = 0
        for i in ids[:N_CAND * k]:
            local = None
            if bank is not None:
                r = rows[i]
                ims = [Image.open(os.path.join(a.img, p)) for p in r["images"]]
                q = r["messages"][0]["content"].split("\n")[-1]
                local = {m: bank.answer(m, ims[0], ims[1], q) for m in ("R8", "R5", "R1")}
                if not holds(kind, good, bad, local, ref_of(i)):
                    print(f"   bỏ {i}: chạy lại trên máy này không còn đúng '{why}'", flush=True)
                    continue
            used.add(i)
            chosen.append((pair, why, i, local))
            got += 1
            if got == k:
                break
        if got < k:
            print(f"!! nhóm '{why}' ({source}) chỉ lấy được {got}/{k} mẫu", flush=True)

    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    out = []
    for pair, why, i, local in chosen:
        r = rows[i]
        imgs = []
        for j, p in enumerate(r["images"]):
            name = f"{len(out):02d}_{j + 1}{os.path.splitext(p)[1]}"
            shutil.copy(os.path.join(a.img, p), os.path.join(OUT, name))
            imgs.append(name)
        e = dict(pair=pair, why=why, id=i, source=r["source"], images=imgs,
                 question=r["messages"][0]["content"].split("\n")[-1], ref=r["messages"][1]["content"],
                 test_preds={m: P[m][i]["pred"] for m in P})
        if local:
            e["local_preds"] = local
        out.append(e)
    with open(os.path.join(OUT, "examples.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for e in out:
        print(f"[{e['pair']}] {e['why']} | {e['id']}")
        print("   ref:", e["ref"][:150])
        for m, v in e.get("local_preds", e["test_preds"]).items():
            print(f"   {m}:", v[:150])


if __name__ == "__main__":
    main()
