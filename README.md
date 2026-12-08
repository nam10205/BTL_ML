# Mô tả khác biệt giữa hai ảnh

Cho 2 ảnh, model trả lời bằng tiếng Anh hai ảnh khác nhau ở đâu, hoặc nói là không có khác biệt.

```
Ảnh 1 ─┐
       ├─ SigLIP2 (đóng băng) ─ Fusion ─ Projector ─ Qwen3-1.7B + LoRA ─→ "The blue truck has moved."
Ảnh 2 ─┘
```

Đề tài so sánh:
- 2 cách mã hoá vị trí cho token ảnh: 1D RoPE và MRoPE.
- 4 cách trộn đặc trưng của hai ảnh (fusion).

Tổng cộng 19 run trên RTX 4090.

## Kết quả chính

| | CIDEr trên cặp có thay đổi | Nhận đúng cặp giống nhau |
|---|---|---|
| **R8**: 1D RoPE + phép trừ (tốt nhất) | **197.1** (trung bình 3 seed) | **89%** |
| R1: 1D RoPE, không fusion | 194.7 | 88% |
| R5: MRoPE + phép trừ | 194.3 | 79% |
| Qwen3-VL-2B zero-shot (mốc) | 26.2 | 100%, nhưng nói nhầm "giống nhau" ở 53% cặp có thay đổi |

- Fine-tune trên 21K cặp ảnh hơn xa một VLM 2B chưa fine-tune.
- MRoPE không giúp gì cho bài toán hai ảnh, và làm model kém nhận ra hai ảnh giống nhau.
- Phép trừ đặc trưng giúp ảnh thẳng hàng (CLEVR) nhưng hại ảnh hai con chim khác nhau.
- Chỉ đổi seed đã làm CIDEr lệch khoảng 10 điểm, nên chênh lệch giữa các cấu hình phải đọc thận trọng.

## Đọc gì

| File | Nội dung |
|---|---|
| [`KET_QUA.html`](KET_QUA.html) | Những gì đã làm, mọi bảng số và biểu đồ (tải về rồi mở bằng trình duyệt) |
| [`PHAN_TICH_KET_QUA.html`](PHAN_TICH_KET_QUA.html) | Giải thích từng kết quả: vì sao, chắc tới đâu, còn thiếu gì |
| [`docs/SU_DUNG_MODEL.md`](docs/SU_DUNG_MODEL.md) | Cài đặt, tải checkpoint, chạy demo web, dòng lệnh, gọi từ Python |
| [`docs/NHAT_KY_CAC_RUN.md`](docs/NHAT_KY_CAC_RUN.md) | Cấu hình, val loss, VRAM, thời gian và điểm của từng run |
| [`docs/GHI_CHU_TRIEN_KHAI.md`](docs/GHI_CHU_TRIEN_KHAI.md) | Chi tiết kỹ thuật: vị trí MRoPE, fusion, optimizer, chấm no-change |
| [`vlm/HUONG_DAN.md`](vlm/HUONG_DAN.md) | Train lại từ đầu trên server (SSH + tmux) |
| [`processed/README.md`](processed/README.md) | Dữ liệu: nguồn, cách lọc, cách chia train/val/test |

## Chạy thử nhanh

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -r vlm/requirements-demo.txt
ROOT=$PWD .venv/bin/python vlm/scripts/slim_vision.py   # tải SigLIP2 + Qwen3, lần đầu
.venv/bin/hf download Lourveton/image-diff --include "R*/best.pt" --local-dir server_work/runs
.venv/bin/python vlm/demo.py                             # mở http://127.0.0.1:7860
```

## Thư mục

```
vlm/            code: model, train, eval, demo, script phụ
processed/      dữ liệu đã xử lý (train/val/test.jsonl), script tạo dữ liệu
server_work/    kết quả lấy từ server: log, câu dự đoán và điểm của mọi run
docs/           hướng dẫn dùng model, nhật ký run, ghi chú kỹ thuật
huggingface/    model card để đăng kèm checkpoint lên Hugging Face
```

Ảnh dataset (khoảng 2 GB) và checkpoint không có trong repo. Cách tạo lại ảnh nằm ở `processed/_scripts/`. Checkpoint R1, R5, R8 có trên Hugging Face: [Lourveton/image-diff](https://huggingface.co/Lourveton/image-diff).
