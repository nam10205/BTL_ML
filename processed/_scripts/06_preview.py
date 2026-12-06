"""Xem trực quan vài mẫu: 2 ảnh cạnh nhau + câu trả lời bên dưới."""
import json, random, os, textwrap
from PIL import Image, ImageDraw, ImageFont
DATA = r"D:\VLM\data"
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "processed", "train.jsonl")
ROOT = os.path.dirname(SRC) if "processed" in SRC else DATA   # đường dẫn ảnh tương đối theo file
R = [json.loads(l) for l in open(SRC, encoding="utf-8")]
random.seed(7)
picks = [x for s in sorted({r["source"] for r in R}) for x in random.sample([r for r in R if r["source"] == s], 2)]
W, H, TXT = 360, 300, 110
canvas = Image.new("RGB", (W * 2 + 30, (H + TXT) * len(picks)), "white"); d = ImageDraw.Draw(canvas)
font = ImageFont.truetype("arial.ttf", 13)
for i, r in enumerate(picks):
    y = i * (H + TXT)
    for j, p in enumerate(r["images"]):
        im = Image.open(os.path.join(ROOT, p)); ow, oh = im.size
        im.thumbnail((W, H)); canvas.paste(im, (10 + j * (W + 10), y + 5))
        d.text((12 + j * (W + 10), y + 7), f"Image {j+1} ({ow}x{oh})", fill="red", font=font)
    txt = r["messages"][1]["content"]
    d.multiline_text((10, y + H + 8), "\n".join(textwrap.wrap(f"[{r['source']}] {txt}", 105)[:6]), fill="black", font=font)
out = r"D:\VLM\reports\preview_processed.png"; canvas.save(out); print(out)
