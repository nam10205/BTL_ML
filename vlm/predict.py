"""Hỏi model về một cặp ảnh từ dòng lệnh, không cần mở giao diện web.

  python vlm/predict.py anh1.jpg anh2.jpg                       # hỏi R8
  python vlm/predict.py anh1.jpg anh2.jpg --models R8,R5,R1     # hỏi cả ba
  python vlm/predict.py anh1.jpg anh2.jpg --question "What has changed from the first image to the second?"

Checkpoint đọc từ <runs>/<tên run>/best.pt, mặc định <repo>/server_work/runs.
"""
import argparse
import os
import time

from PIL import Image

from demo import DEFAULT_Q, REPO, Bank, pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("img1")
    ap.add_argument("img2")
    ap.add_argument("--models", default="R8", help="vd R8 hoặc R8,R5,R1")
    ap.add_argument("--question", default=DEFAULT_Q)
    ap.add_argument("--runs", default=os.path.join(REPO, "server_work", "runs"))
    ap.add_argument("--device", default="auto", help="auto, cuda, mps hoặc cpu")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    a = ap.parse_args()

    names = a.models.split(",")
    bank = Bank(a.runs, names, pick_device(a.device), a.bf16)
    im1, im2 = Image.open(a.img1), Image.open(a.img2)
    for n in names:
        if n not in bank.runs:
            continue
        t0 = time.time()
        text = bank.answer(n, im1, im2, a.question)
        print(f"{n} ({time.time() - t0:.1f}s): {text}", flush=True)


if __name__ == "__main__":
    main()
