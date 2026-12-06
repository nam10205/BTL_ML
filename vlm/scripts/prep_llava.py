"""Chuẩn bị data alignment từ LLaVA-Pretrain (558K cặp ảnh-caption).

  python scripts/prep_llava.py              # lấy ngẫu nhiên 100K mẫu -> $LLAVA_DIR
  python scripts/prep_llava.py --n 50000    # lấy ít hơn

Không tải cả images.zip (27 GB): đọc mục lục của zip trên Hugging Face, rồi tải đúng từng ảnh cần
bằng HTTP Range, resize 384 ngay. Trên đĩa chỉ còn ~3-4 GB ảnh đã resize.

Ra: $LLAVA_DIR/align.jsonl ({image, question, caption}) và $LLAVA_DIR/images/<thư mục>/<id>.jpg (384x384)
Chạy lại được: ảnh đã có thì bỏ qua.
"""
import argparse
import io
import json
import os
import random
import struct
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import IMG_SIZE, env_path  # noqa: E402

REPO = "liuhaotian/LLaVA-Pretrain"
_local = threading.local()


def _session():
    if not hasattr(_local, "s"):
        import httpx
        _local.s = httpx.Client(follow_redirects=True, timeout=60)
    return _local.s


class Remote:
    """Link CDN đã ký cho images.zip. Lấy 1 lần rồi dùng lại (tránh gọi API của HF 100K lần),
    hết hạn hoặc quá 30 phút thì lấy link mới."""

    def __init__(self, url, headers):
        self.url, self.headers, self.lock = url, headers, threading.Lock()
        self.cdn, self.t = None, 0.0

    def link(self, force=False):
        with self.lock:
            if force or self.cdn is None or time.time() - self.t > 1800:
                import httpx
                r = httpx.get(self.url, headers={**self.headers, "Range": "bytes=0-0"}, follow_redirects=False, timeout=60)
                self.cdn = r.headers["location"] if r.is_redirect else self.url
                self.t = time.time()
            return self.cdn

    def size(self):
        """Kích thước file, lấy từ Content-Range của 1 request Range nhỏ."""
        for k in range(6):
            try:
                link = self.link(force=k > 0)
                hd = {"Range": "bytes=0-0", **(self.headers if link == self.url else {})}
                r = _session().get(link, headers=hd)
                if r.status_code == 206:
                    return int(r.headers["content-range"].rsplit("/", 1)[1])
                raise IOError(f"HTTP {r.status_code}")
            except Exception:
                if k == 5:
                    raise
                time.sleep(2 ** k)

    def get(self, start, end):
        """Tải byte [start, end] (gồm cả end), thử lại khi lỗi mạng."""
        for k in range(6):
            try:
                link = self.link(force=k > 0)
                hd = {"Range": f"bytes={start}-{end}"}
                if link == self.url:
                    hd.update(self.headers)
                r = _session().get(link, headers=hd)
                if r.status_code == 206:
                    return r.content
                raise IOError(f"HTTP {r.status_code}")
            except Exception:
                if k == 5:
                    raise
                time.sleep(2 ** k)


class RangeFile(io.RawIOBase):
    """File chỉ đọc trên link từ xa, mỗi lần đọc là 1 request Range (để zipfile đọc mục lục)."""

    def __init__(self, rem):
        self.rem, self.pos, self.n = rem, 0, rem.size()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.n + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.n:
            return 0
        end = min(self.pos + len(b), self.n) - 1
        data = self.rem.get(self.pos, end)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def _fetch(rem, info):
    """Đọc 1 file trong zip từ xa: local header (30 byte + tên + extra) rồi dữ liệu."""
    pad = 30 + len(info.filename.encode()) + 256
    blob = rem.get(info.header_offset, info.header_offset + pad + info.compress_size - 1)
    sig, *_, n, m = struct.unpack("<IHHHHHIIIHH", blob[:30])
    assert sig == 0x04034B50, "local header sai"
    beg = 30 + n + m
    if beg + info.compress_size > len(blob):  # extra dài bất thường: tải lại đúng đoạn
        blob = blob + rem.get(info.header_offset + len(blob), info.header_offset + beg + info.compress_size - 1)
    data = blob[beg:beg + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"kiểu nén {info.compress_type}")
    if zlib.crc32(data) != info.CRC:
        raise IOError("CRC sai")
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--quality", type=int, default=90, help="JPEG quality khi lưu ảnh 384")
    a = p.parse_args()

    from huggingface_hub import get_token, hf_hub_download, hf_hub_url
    root = env_path("LLAVA_DIR")
    done_flag = os.path.join(root, "align.jsonl")
    if os.path.exists(done_flag):
        print("đã có", done_flag, "-> bỏ qua (xoá file này nếu muốn làm lại)"); return
    raw = os.path.join(root, "raw")
    os.makedirs(raw, exist_ok=True)
    js = hf_hub_download(REPO, "blip_laion_cc_sbu_558k.json", repo_type="dataset", local_dir=raw)

    tok = get_token()
    rem = Remote(hf_hub_url(REPO, "images.zip", repo_type="dataset"), {"Authorization": f"Bearer {tok}"} if tok else {})
    print("đọc mục lục images.zip từ xa ...", flush=True)
    # đọc thẳng qua link tải (Range), không qua API của HF (có mạng chặn API)
    with io.BufferedReader(RangeFile(rem), 4 << 20) as f:
        infos = {i.filename: i for i in zipfile.ZipFile(f).infolist()}
    print(f"  {len(infos)} file trong zip", flush=True)

    rows = json.load(open(js))
    random.Random(a.seed).shuffle(rows)
    picked = []
    for r in rows:
        if len(picked) >= a.n:
            break
        human, gpt = r["conversations"][0]["value"], r["conversations"][1]["value"]
        if r["image"] in infos and human.count("<image>") == 1 and gpt.strip():
            picked.append(dict(image=r["image"], question=human.strip(), caption=gpt.strip()))
    print(f"chọn {len(picked)} mẫu, tải từng ảnh + resize {IMG_SIZE}x{IMG_SIZE} ({a.threads} luồng) ...", flush=True)

    def work(r):
        dst = os.path.join(root, "images", r["image"])
        if os.path.exists(dst):
            return True
        try:
            data = _fetch(rem, infos[r["image"]])
            im = Image.open(io.BytesIO(data)).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            im.save(dst + ".tmp.jpg", "JPEG", quality=a.quality)
            os.replace(dst + ".tmp.jpg", dst)
            return True
        except Exception as e:  # ảnh hỏng hoặc tải lỗi sau nhiều lần thử: bỏ mẫu
            print("bỏ", r["image"], repr(e), flush=True)
            return False

    t0, ok = time.time(), []
    with ThreadPoolExecutor(a.threads) as ex:
        for i, good in enumerate(ex.map(work, picked)):
            ok.append(good)
            if (i + 1) % 5000 == 0:
                el = time.time() - t0
                print(f"  {i + 1}/{len(picked)}  {el / 60:.1f} phút, còn ~{el / (i + 1) * (len(picked) - i - 1) / 60:.0f} phút", flush=True)
    bad = len(ok) - sum(ok)
    assert bad < 0.02 * len(ok), f"lỗi {bad} ảnh, quá nhiều: kiểm tra mạng rồi chạy lại (ảnh đã tải được giữ nguyên)"
    picked = [r for r, g in zip(picked, ok) if g]
    with open(done_flag + ".tmp", "w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(done_flag + ".tmp", done_flag)
    print(f"xong: {len(picked)} mẫu -> {done_flag}")


if __name__ == "__main__":
    main()
