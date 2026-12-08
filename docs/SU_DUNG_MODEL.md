# Dùng 3 model đã train: R1, R5, R8

Cả ba nhận 2 ảnh và trả lời bằng tiếng Anh: hai ảnh khác nhau ở đâu, hoặc nói là không có khác biệt.

## Chọn model nào

| Model | Cấu hình | CIDEr (trung bình 3 seed) | Nhận đúng cặp giống nhau | Nên dùng khi |
|---|---|---|---|---|
| **R8** | 1D RoPE + fusion phép trừ | **197.1** | **89%** | Mặc định. Tốt nhất tính chung |
| R5 | MRoPE + fusion phép trừ | 194.3 | 79% | Ảnh thẳng hàng kiểu CLEVR (cùng góc máy, chỉ vài vật đổi). Hơn R8 khoảng 8 điểm ở clevr-change |
| R1 | 1D RoPE, không fusion | 194.7 | 88% | Mốc so sánh: model đơn giản nhất, chỉ có projector và LoRA |

CIDEr ở đây tính trên 1.105 cặp có thay đổi của tập test. Đổi seed thôi đã làm CIDEr lệch tới khoảng 10 điểm, nên ba model này chênh nhau không nhiều. Chi tiết ở `PHAN_TICH_KET_QUA.html`.

## 1. Cài đặt

Cần Python 3.11 và [uv](https://docs.astral.sh/uv/) (hoặc pip). Chạy ở thư mục gốc của repo.

**Mac (Apple Silicon) hoặc Linux:**

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -r vlm/requirements-demo.txt
ROOT=$PWD .venv/bin/python vlm/scripts/slim_vision.py
```

**Windows có GPU NVIDIA** (PowerShell). Cài torch bản CUDA trước:

```powershell
uv venv -p 3.11 .venv
uv pip install -p .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -p .venv\Scripts\python.exe -r vlm/requirements-demo.txt
$env:ROOT = (Get-Location).Path
.venv\Scripts\python.exe vlm\scripts\slim_vision.py
```

`slim_vision.py` tải SigLIP2 và Qwen3-1.7B từ Hugging Face (khoảng 8 GB, chỉ lần đầu). Sau đó nó chỉ giữ phần xử lý ảnh của SigLIP2 vào `models/siglip2-so400m-vision/` (0.9 GB thay vì 4.5 GB).

## 2. Lấy checkpoint

Mỗi model là một file `best.pt` (124–146 MB). File này chỉ chứa phần đã train: LoRA, projector, embedding đánh dấu ảnh, và fusion nếu có. SigLIP2 và Qwen3 lấy từ bước 1.

Code tìm checkpoint ở `server_work/runs/<tên model>/best.pt`:

```
server_work/runs/
├── R1/best.pt
├── R5/best.pt
└── R8/best.pt
```

**Tải từ Hugging Face:**

```bash
.venv/bin/hf download Lourveton/image-diff --include "R*/best.pt" --local-dir server_work/runs
```

**Hoặc lấy từ server** (cần mật khẩu SSH):

```bash
rsync -av iec@<ip>:<ROOT>/work/runs/R8/best.pt server_work/runs/R8/
```

Chỉ cần model nào thì tải model đó. Demo và `predict.py` tự bỏ qua model thiếu checkpoint.

Checkpoint không ghi lại cách mã hoá vị trí. Code đọc cấu hình theo tên thư mục, lấy từ `SFT_RUNS` trong `vlm/common.py`, nên đừng đổi tên thư mục:

| Thư mục | `pe` | `fusion` |
|---|---|---|
| R1 | `1d` | `none` |
| R5 | `mrope-i-reset` | `sub` |
| R8 | `1d` | `sub` |

## 3. Cách dùng

### Cách 1: giao diện web

```bash
.venv/bin/python vlm/demo.py
```

Mở http://127.0.0.1:7860. Trang có:
- 2 ô chọn ảnh
- ô câu hỏi
- nút chọn cặp model: R8 với R5, R8 với R1, hoặc cả ba
- 9 cặp ảnh mẫu lấy từ tập test, mỗi cặp kèm câu đáp án và lý do chọn

Khi có câu đáp án, mỗi câu trả lời được gắn nhãn "đúng như đáp án" hoặc "ngược với đáp án" (xét chuyện có hay không có khác biệt).

Các tuỳ chọn:

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `--models R8,R5` | Chỉ nạp các model này |
| `--device cpu` | Ép chạy CPU (mặc định tự chọn CUDA, rồi MPS, rồi CPU) |
| `--bf16` / `--no-bf16` | Ép bật hoặc tắt bf16. Mặc định bật trên CUDA, tắt trên Mac và CPU |
| `--port 8000` | Đổi cổng |
| `--share` | Gradio tạo link công khai tạm thời để người khác mở từ máy khác |
| `--runs <thư mục>` | Thư mục chứa `R1/`, `R5/`, `R8/` nếu không để ở `server_work/runs` |

### Cách 2: dòng lệnh

```bash
.venv/bin/python vlm/predict.py anh1.jpg anh2.jpg
.venv/bin/python vlm/predict.py anh1.jpg anh2.jpg --models R8,R5,R1
.venv/bin/python vlm/predict.py anh1.jpg anh2.jpg --question "What has changed from the first image to the second?"
```

Kết quả in ra dạng:

```
R8 (2.4s): There is no visible difference between the two images.
R5 (0.9s): The blue truck has moved slightly.
```

### Cách 3: gọi từ Python

```python
import sys
sys.path.insert(0, "vlm")
from PIL import Image
from demo import Bank, pick_device

bank = Bank("server_work/runs", ["R8", "R5"], pick_device("auto"))
a, b = Image.open("anh1.jpg"), Image.open("anh2.jpg")
print(bank.answer("R8", a, b, "What is the difference between the two images?"))
print(bank.answer("R5", a, b, "What is the difference between the two images?"))
```

`Bank` chỉ nạp SigLIP2 và Qwen3 một lần. Khi đổi model, nó chỉ thay phần đã train và cách mã hoá vị trí. Nhờ vậy nạp cả 3 model chỉ tốn bộ nhớ của khoảng 1 model.

### Cách 4: chấm lại trên tập test

Cách này cần GPU NVIDIA, cùng ảnh test đã resize trong `data384/` và file `processed/test.jsonl`. Ảnh không có trong repo; xem `vlm/HUONG_DAN.md` mục 1 để tạo lại.

`eval.py` ghi đè `pred_test.jsonl` trong thư mục của run, nên hãy chấm trong một thư mục riêng để giữ nguyên kết quả của server:

```bash
mkdir -p /tmp/eval/runs/R8 && cp server_work/runs/R8/best.pt /tmp/eval/runs/R8/
cd vlm
WORK_DIR=/tmp/eval DATA_DIR=../processed IMG_ROOT=../data384 python eval.py --run R8
```

Kết quả nằm ở `/tmp/eval/runs/R8/pred_test.jsonl` (câu dự đoán) và `pred_test_metrics.json` (điểm).

## 4. Tốc độ và bộ nhớ

| Máy | Chế độ | Thời gian mỗi câu | Bộ nhớ |
|---|---|---|---|
| Mac M4 Pro | MPS, fp32 | 1–2 giây | khoảng 9 GB RAM |
| RTX 4090 | CUDA, bf16 | `eval.py` chạy theo batch 16 được 10 mẫu/giây | khoảng 4.5 GB VRAM |
| GPU 4 GB (vd RTX 3050 laptop) | không đủ VRAM, dùng `--device cpu` | chậm hơn nhiều, chưa đo | khoảng 10 GB RAM |

Trên Mac, demo chạy fp32 vì bf16 trên MPS đôi khi sinh câu lỗi (kiểu "I\n\nThere is..."). Server chấm điểm ở bf16, nên khoảng 6/10 câu trên Mac giống từng chữ với `pred_test.jsonl`, số còn lại lệch vài từ.

## 5. Ảnh tự chụp: model làm được gì và không làm được gì

Dữ liệu train gồm:
- spot-the-diff: camera giám sát đứng yên
- MagicBrush: ảnh bị sửa
- CLEVR: khối 3D
- birds-to-words: hai con chim
- các cặp "không khác biệt" tự tạo

Model chạy tốt nhất với ảnh giống kiểu đó. Lưu ý:

- **Giữ máy ảnh cố định.** Cặp "không khác biệt" lúc train được tạo bằng cách cắt viền nhẹ và đổi độ sáng. Vì vậy model học rằng lệch khung hình nghĩa là không có gì khác. Hai ảnh chụp cầm tay, lệch góc nhiều, sẽ bị trả lời "nothing has changed" dù có vật bị dời chỗ.
- **Chọn thay đổi đủ lớn**, chiếm khoảng 1/10 khung hình trở lên. Ảnh bị thu về 384×384, nên vật nhỏ sẽ mất chi tiết.
- **Model gọi sai tên vật trong ảnh đời thường.** Thử bỏ một chiếc điện thoại khỏi ảnh chụp bàn làm việc, với camera đứng yên: cả ba model đều thấy có thay đổi ở đúng vùng đó, nhưng tả thành "the laptop is white".
- **Hỏi thẳng có thể giúp.** Ví dụ hỏi "Where is the phone in each image?" thì R5 trả lời gần đúng.

## 6. Lỗi hay gặp

| Lỗi | Cách sửa |
|---|---|
| `không nạp được checkpoint nào` | Chưa có `server_work/runs/<model>/best.pt`, xem mục 2 |
| Demo tải SigLIP2 bản đầy đủ 4.5 GB | Chưa chạy `slim_vision.py`, hoặc thư mục `models/` không nằm ở gốc repo |
| Trên Mac ra câu kiểu "I\n\nThere is..." | Đang chạy `--bf16` trên MPS, bỏ cờ đó đi |
| CUDA out of memory trên GPU nhỏ | Thêm `--device cpu` |
| `checkpoint thiếu ...` | Thư mục bị đổi tên nên code đọc nhầm cấu hình (mục 2) |
