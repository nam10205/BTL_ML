---
language: en
license: apache-2.0
base_model:
  - Qwen/Qwen3-1.7B
  - google/siglip2-so400m-patch16-384
tags:
  - image-difference-captioning
  - change-captioning
  - vision-language
  - lora
---

# Image-diff VLM: R1, R5, R8

Model nhận 2 ảnh và trả lời bằng tiếng Anh: hai ảnh khác nhau ở đâu, hoặc nói là không có khác biệt. Đây là bài tập lớn môn học máy.

Code, cách train và phân tích đầy đủ nằm ở GitHub: https://github.com/nam10205/BTL_ML

## Kiến trúc

```
ảnh 1, ảnh 2 (384×384)
  → SigLIP2-so400m (đóng băng, 576 patch mỗi ảnh)
  → Fusion: f1' = f1 + gate·F(f1, f2)   (R5, R8: phép trừ; R1: không có)
  → Projector (gộp 2×2 + MLP, 144 token mỗi ảnh)
  → Qwen3-1.7B có LoRA r=16
```

Mỗi `best.pt` chỉ chứa phần đã train: LoRA (17.4M tham số), projector (13.6M), embedding đánh dấu ảnh, và fusion (5.3M, chỉ R5 và R8). SigLIP2 và Qwen3-1.7B được tải từ repo gốc của chúng.

| Thư mục | Mã hoá vị trí (`pe`) | Fusion | Kích thước |
|---|---|---|---|
| `R1/best.pt` | `1d` | `none` | 124 MB |
| `R5/best.pt` | `mrope-i-reset` | `sub` | 146 MB |
| `R8/best.pt` | `1d` | `sub` | 146 MB |

File checkpoint không ghi lại `pe` và `fusion`. Code lấy hai giá trị này theo tên thư mục, nên đừng đổi tên.

## Kết quả trên tập test

Tập test có 1.171 cặp ảnh:
- spot-the-diff: 386
- magicbrush: 392
- clevr-change: 199
- birds-to-words: 128
- no-change: 66

Bảng dưới là điểm của chính checkpoint trong repo này.

| Model | CIDEr (cặp có đổi) | spot-the-diff | magicbrush | clevr-change | birds-to-words | Nhận đúng cặp giống nhau |
|---|---|---|---|---|---|---|
| R8 | 200.1 | 161.2 | 239.7 | 197.7 | 51.6 | 62/66 |
| R5 | 200.7 | 164.7 | 234.1 | 207.3 | 50.7 | 56/66 |
| R1 | 199.3 | 164.0 | 236.1 | 193.9 | 56.7 | 58/66 |
| Qwen3-VL-2B zero-shot | 26.2 | 49.1 | 4.1 | 2.3 | 24.7 | 66/66 (nhưng nói nhầm "giống nhau" ở 583/1.105 cặp có đổi) |

Mỗi cấu hình được train lại với 3 seed. Trung bình 3 seed:

| Cấu hình | CIDEr | Nhận đúng cặp giống nhau |
|---|---|---|
| R8 | 197.1 | 89% |
| R1 | 194.7 | 88% |
| R5 | 194.3 | 79% |

Chỉ đổi seed đã làm CIDEr lệch tới khoảng 10 điểm, nên ba model chênh nhau không nhiều. R8 tốt nhất tính chung. R5 mạnh hơn ở ảnh thẳng hàng kiểu CLEVR, nhưng kém hơn trong việc nhận ra hai ảnh giống nhau.

## Cách dùng

```bash
git clone https://github.com/nam10205/BTL_ML.git && cd BTL_ML
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -r vlm/requirements-demo.txt
ROOT=$PWD .venv/bin/python vlm/scripts/slim_vision.py          # tải SigLIP2 + Qwen3, lần đầu
.venv/bin/hf download Lourveton/image-diff --include "R*/best.pt" --local-dir server_work/runs

.venv/bin/python vlm/demo.py                                    # giao diện web ở http://127.0.0.1:7860
.venv/bin/python vlm/predict.py anh1.jpg anh2.jpg --models R8   # dòng lệnh
```

Hướng dẫn đầy đủ (Windows, gọi từ Python, chấm lại trên tập test) nằm ở `docs/SU_DUNG_MODEL.md` trong repo GitHub.

## Train

- **Alignment.** Chỉ train projector trên 100K mẫu LLaVA-Pretrain, 1 epoch, lr 1e-3.
- **SFT.** Train projector, LoRA và fusion trên 21.097 cặp ảnh, 3 epoch, batch hiệu dụng 16.
  - lr: 1e-4 cho projector và LoRA, 2e-4 cho fusion.
  - Checkpoint lấy theo val loss thấp nhất, ở epoch 2.
  - Mất 1.5–2.3 giờ mỗi run trên RTX 4090.

## Giới hạn

- Chỉ trả lời bằng tiếng Anh, theo văn phong của các bộ dữ liệu train.
- Ảnh chụp cầm tay bị lệch góc nhiều thường bị nói là "nothing has changed". Lúc train, model học rằng lệch khung hình nhẹ không tính là khác biệt.
- Gọi sai tên vật trong ảnh đời thường, vì dữ liệu train ít loại ảnh này.
- Vẫn bịa ra thay đổi ở khoảng 10% cặp ảnh giống nhau.
