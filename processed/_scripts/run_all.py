r"""
Chạy lại TOÀN BỘ tiền xử lý theo đúng thứ tự (sau khi đã tải dữ liệu thô bằng 01, 03, 12, 14).
    python run_all.py
Mỗi bước đọc file của bước trước và ghi file mới -> sửa bước nào thì chạy lại từ bước đó trở đi là đủ.
"""
import subprocess, sys, os

STEPS = [
    "15_rewrite_magicbrush.py",  # câu lệnh MagicBrush -> câu mô tả khác biệt
    "04_normalize.py",           # 4 nguồn -> 1 schema chung, làm sạch văn bản
    "05_check_images.py",        # ảnh hỏng / thiếu / cặp giống hệt
    "08_filter.py",              # lọc chất lượng câu trả lời
    "09_resize.py",              # thu nhỏ ảnh <= 448px, JPEG
    "10_split.py",               # chia train/val/test theo cụm, không rò rỉ
    "13_make_nochange.py",       # thêm 6% mẫu "không có khác biệt"
    "11_verify_splits.py",       # kiểm tra cuối
    "06_preview.py",             # ảnh xem trước -> reports/
]
env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
here = os.path.dirname(os.path.abspath(__file__))
for s in STEPS:
    print(f"\n########## {s} ##########", flush=True)
    r = subprocess.run([sys.executable, os.path.join(here, s)], env=env, cwd=here)
    if r.returncode != 0:
        sys.exit(f"FAILED at {s}")
print("\nPIPELINE OK")
