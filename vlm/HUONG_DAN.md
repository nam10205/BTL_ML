# Hướng dẫn chạy trên server (SSH + tmux)

Model: SigLIP2-so400m (đóng băng) → Fusion → Projector → Qwen3-1.7B (LoRA), PE lấy từ [Multimodal-RoPEs](https://github.com/JJJYmmm/Multimodal-RoPEs).
GPU: RTX 4090 dùng chung, mỗi tiến trình bị khóa trần **16 GB** (`MAX_VRAM_GB` trong `config.sh`).

## 0. Code gồm những gì

| File | Việc |
|---|---|
| `config.sh` | Đường dẫn (chỉ cần sửa `ROOT`), trần VRAM |
| `setup_env.sh` | Tạo venv trong `$ROOT/venv`, cài torch đúng bản CUDA và thư viện |
| `common.py` | Tên model, cấu hình PE và các run (A1, A2, R1–R7), hàm đọc ảnh |
| `data.py` | Dựng chuỗi token (mỗi ảnh = `<vision_start>` + 144 `<image_pad>` + `<vision_end>`), gom batch, tính position ID 3D, regex chấm no-change |
| `model.py` | Fusion (`none`/`sub`/`xattn`), Projector, ghép model, hàm sinh câu |
| `train.py` | Train 1 run (alignment hoặc SFT), lưu checkpoint, `--resume` |
| `eval.py` | Sinh câu trên test và chấm điểm |
| `metrics.py` | BLEU-4, METEOR (nếu có Java), ROUGE-L, CIDEr theo từng nguồn, tỉ lệ no-change |
| `scripts/resize_images.py` | Resize ảnh data về 384×384 (chạy trên máy m, xem mục 1) |
| `scripts/slim_vision.py` | Chỉ giữ phần ảnh của SigLIP2 (0,8 GB thay vì 4,5 GB), `setup_env.sh` tự gọi |
| `scripts/prep_llava.py` | Lấy 100K ảnh LLaVA-Pretrain cho alignment, tải từng ảnh chứ không tải cả zip 27 GB |
| `scripts/eval_qwen3vl.py` | Q0: Qwen3-VL-2B zero-shot |
| `scripts/summarize.py` | Gom kết quả các run thành bảng `results_test.md` |
| `go.sh` | Chạy 1 mạch: cài môi trường, tải data, chạy thử, rồi mọi run |
| `run_all.sh` | Chạy lần lượt mọi run, tự bỏ qua phần đã xong, tự resume |
| `tests/smoke_test.py` | Kiểm tra logic bằng model tí hon (PE, fusion, padding, sinh câu) |

Các run:

| Run | PE | Fusion | Khởi tạo từ |
|---|---|---|---|
| A1 | 1D | – | (alignment) |
| A2 | MRoPE-I reset | – | (alignment) |
| R1 | 1D | không | A1 |
| R2 | MRoPE-I reset | không | A2 |
| R3 | 1D | xattn | A1 |
| **R4** | **MRoPE-I reset** | **xattn** | A2 |
| R5 | MRoPE-I reset | sub | A2 |
| R6 | MRoPE-I (không reset) | xattn | A2 |
| R7 (tùy chọn) | MRoPE chia khúc | xattn | A2 |
| Q0 | Qwen3-VL-2B zero-shot | – | – |

## 1. Đưa code và data lên server

Ảnh được resize về 384×384 ngay trên máy m, nên chỉ gửi ảnh đã resize và 3 file jsonl, không gửi ảnh gốc. Chạy trên máy của m:

```bash
cd /Users/namtran/orca/workspaces/btl_ml/salmon
# thư mục data384 (ảnh đã resize) t đã tạo sẵn ở đây, nó tự kiểm tra đủ ảnh cho train/val/test
# thay user@server bằng tài khoản SSH của m (vd iec@<ip>)
ssh user@server "mkdir -p /home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test/processed"
rsync -avP --exclude __pycache__ vlm data384 user@server:/home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test/      # data384 ~1,9 GB
rsync -avP processed/*.jsonl user@server:/home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test/processed/
```

Sau bước này, server có `ROOT/vlm` (code), `ROOT/data384` (ảnh) và `ROOT/processed/*.jsonl`. Mọi thứ khác cũng sẽ nằm trong `ROOT`.

## 2. Đường dẫn

`ROOT` trong `config.sh` đã đặt sẵn là `/home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test`. Mọi file do code tạo ra đều nằm trong thư mục này, không ghi ra ngoài.

Kiểm tra dung lượng trống (cần ~20 GB, xem mục 8):

```bash
df -h /home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test
```

Nếu `processed` nằm chỗ khác thì sửa `DATA_DIR` trong `config.sh`.

## 3. tmux: chạy không sợ rớt SSH

Mọi lệnh tmux đều dùng server riêng `-L cdrepro`, tách khỏi tmux của người khác trên máy. Phiên tên `vlm`.

| Việc | Lệnh |
|---|---|
| Tạo phiên mới | `tmux -L cdrepro new -s vlm` |
| Thoát ra, để job chạy tiếp | `Ctrl+b` rồi `d` |
| Vào lại | `tmux -L cdrepro attach -t vlm` |
| Xem các phiên | `tmux -L cdrepro ls` |
| Mở thêm cửa sổ trong phiên | `Ctrl+b` rồi `c`. Chuyển cửa sổ: `Ctrl+b` rồi `0`/`1`/`2` |
| Cuộn xem log cũ | `Ctrl+b` rồi `[`, cuộn bằng phím mũi tên hoặc PgUp, `q` để thoát |
| Tắt hẳn phiên (dừng luôn job) | `tmux -L cdrepro kill-session -t vlm` |

Gợi ý: cửa sổ 0 chạy job, cửa sổ 1 chạy `watch -n 5 nvidia-smi`, cửa sổ 2 chạy `tail -f` log.

## 4. Chạy

### Cách 1: chạy 1 mạch (nên dùng)

```bash
tmux -L cdrepro new -s vlm
cd /home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test/vlm
bash go.sh
# Ctrl+b rồi d để thoát ra, job vẫn chạy
```

`go.sh` làm lần lượt:

1. Cài môi trường vào `test/venv`, tải SigLIP2 rồi tách phần ảnh (~10–15 phút).
2. Tải 100K ảnh LLaVA (~3 GB, 15–30 phút). Bước này chạy nền, song song với bước 3, log ở `work/logs/prep_llava.log`.
3. Chạy thử: smoke test và 20 bước train R4 thật, in VRAM đỉnh (~10 phút). Lỗi ở đây thì dừng luôn, chưa tốn thời gian train.
4. Chạy hết A1 A2 R1..R6 Q0, rồi in bảng `work/results_test.md`.

Bị ngắt ở đâu (rớt điện, Ctrl+C, lỗi) thì vào lại tmux và chạy lại `bash go.sh`. Bước nào xong rồi sẽ được bỏ qua, run đang dở thì train tiếp từ `last.pt`. Log tổng nằm ở `work/logs/go_*.log`.

Muốn chạy hẳn ở chế độ nền ngay từ đầu, không cần vào tmux:

```bash
tmux -L cdrepro new -d -s vlm "bash /home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test/vlm/go.sh; exec bash"
tmux -L cdrepro attach -t vlm      # xem tiến độ
```

### Cách 2: từng bước tay

```bash
tmux -L cdrepro new -s vlm
cd /home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test/vlm
bash setup_env.sh
source config.sh && source $VENV/bin/activate
python scripts/prep_llava.py
bash run_all.sh check
bash run_all.sh
```

Riêng phần train thật trong `run_all.sh check` cần có A2. Nếu A2 chưa có, script tự tạo checkpoint alignment giả để đo VRAM rồi xoá đi.

Chạy riêng từng phần:

```bash
RUNS="A1 R1" bash run_all.sh          # chỉ các run này
RUNS="R7" bash run_all.sh             # thêm R7 sau
python train.py --run R4 --resume     # train 1 run
python eval.py --run R4               # eval 1 run (dùng best.pt)
python eval.py --run R4 --split val   # chấm trên val
python scripts/summarize.py           # bảng kết quả
```

## 5. Theo dõi

```bash
tail -f $WORK_DIR/logs/run_all_*.log          # log tổng
tail -f $WORK_DIR/runs/R4/log.txt             # log 1 run: loss, lr, gate, VRAM, thời gian còn lại
watch -n 5 nvidia-smi                         # VRAM thật (cộng thêm ~0,5–1 GB so với số trong log)
```

Mỗi dòng log train trông như sau:

```
step 400/3957 ep 0 loss 1.8234 lr 9.8e-05 gn 0.91 mem 9.6GB fusion_gate=0.0213 | 12.0 phút, còn ~107 phút
```

`fusion_gate` bắt đầu từ 0 và tăng dần khi fusion bắt đầu có ích. Giá trị này nên đưa vào báo cáo.

## 6. Bị ngắt giữa chừng

Cứ chạy lại `bash go.sh` (hoặc `bash run_all.sh` nếu đã cài và tải data xong):
- Run đã có file `DONE` thì bỏ qua.
- Run đang dở thì nạp `last.pt` (lưu mỗi 300 bước và cuối mỗi epoch) rồi chạy tiếp đúng chỗ. Run xong thì `last.pt` bị xoá.
- Eval đã có `pred_test_metrics.json` thì bỏ qua.

## 7. Hết VRAM (OOM) hoặc muốn nhanh hơn

- Trần 16 GB do `torch.cuda.set_per_process_memory_fraction` đặt ra. Vượt trần thì job của m báo OOM, không lấn sang người khác.
- Giảm micro batch, giữ batch hiệu dụng 16: `TRAIN_ARGS="--bs 4 --accum 4" bash run_all.sh`
- Eval OOM: `EVAL_ARGS="--bs 8" bash run_all.sh`
- Đổi trần: `MAX_VRAM_GB=12 bash go.sh` (khi người khác cần GPU) hoặc sửa `MAX_VRAM_GB` trong `config.sh`.

## 8. Ước tính thời gian và dung lượng

| Việc | Thời gian trên 4090 | Ghi chú |
|---|---|---|
| A1, A2 (100K ảnh, 1 epoch) | ~1,5–2 h mỗi run | chỉ train projector |
| R1–R6 (21K mẫu × 3 epoch) | ~1,5–2 h mỗi run | fusion + projector + LoRA |
| Eval mỗi run (1.171 mẫu) | ~5–10 phút | |
| Q0 | ~10–15 phút | |
| **Tổng `run_all.sh`** | **~16–20 h** | khoảng 2 đêm |

Các con số trên là ước tính. Lấy tốc độ thật từ `bash run_all.sh check` (dòng "còn ~... phút") rồi nhân lên.

Dung lượng trong `ROOT` cần khoảng 15–20 GB lúc cao nhất:

| Thứ | Dung lượng | Ghi chú |
|---|---|---|
| venv | ~6 GB | torch + thư viện CUDA, không bớt được. Cache cài gói bị xoá ngay sau khi cài |
| SigLIP2 (chỉ phần ảnh, bf16) | 0,8 GB | Lúc tách cần tạm 4,5 GB, xong xoá |
| Qwen3-1.7B | 4 GB | |
| Qwen3-VL-2B (Q0) | 4,3 GB | Chỉ tải lúc chạy Q0 (cuối cùng), chạy xong tự xoá |
| data384 + jsonl | 1,9 GB | |
| Ảnh LLaVA 100K | ~3 GB | A1 và A2 xong thì tự xoá |
| Checkpoint | ~1,5 GB | Mỗi run SFT giữ `best.pt` ~190 MB. `last.pt` ~600 MB chỉ có lúc đang chạy |

Muốn giữ lại ảnh LLaVA hoặc Qwen3-VL-2B thì đặt `KEEP_LLAVA=1` hoặc `KEEP_Q0_MODEL=1` trước `bash run_all.sh`.
Thiếu chỗ nữa thì bỏ Q0: `RUNS="A1 A2 R1 R2 R3 R4 R5 R6" bash run_all.sh`.

## 9. Kết quả nằm ở đâu

```
$ROOT/work/
  results_test.md            bảng tổng: BLEU-4, METEOR, ROUGE-L, CIDEr, no-change, CIDEr theo nguồn
  runs/R4/
    log.txt, history.jsonl   loss, lr, gate theo bước; val_loss theo epoch
    best.pt                  checkpoint có val_loss thấp nhất (chỉ phần trainable, ~190 MB)
    DONE                     đánh dấu run đã train xong
    pred_test.jsonl          câu sinh ra cho từng mẫu test (id, source, ref, pred)
    pred_test_metrics.json   điểm chi tiết
  logs/run_all_*.log
```

Đọc bảng kết quả như sau:
- So R1 với R2 (cùng không fusion): MRoPE-I reset giúp được bao nhiêu.
- So R1 với R3 (cùng 1D): fusion giúp được bao nhiêu.
- R4 là model chính.
- So R4 với R5: kiểu fusion nào tốt hơn.
- So R4 với R6: reset (h, w) có tác dụng không.
- NC recall: tỉ lệ model nói đúng "không có khác biệt" trên các cặp thật sự giống nhau. NC báo nhầm: tỉ lệ model nói "không khác" trên các cặp có thay đổi. Hai số này phải xem cùng nhau.

## 10. Lỗi hay gặp

| Lỗi | Cách xử lý |
|---|---|
| `Chưa đặt ROOT` | Sửa `config.sh` |
| `thiếu ... ảnh trong .../data384` | Chưa rsync `data384` lên (mục 1) |
| `chưa có .../runs/A1/final.pt` | Chạy alignment trước (`RUNS="A1 A2" bash run_all.sh`) |
| `Driver hỗ trợ CUDA ..., quá cũ` | Driver cần hỗ trợ CUDA >= 12.4. Driver 12.4–12.5 thì setup tự cài torch 2.6.0+cu124 |
| `No space left on device` | `df -h` rồi xem mục 8. Xoá `$ROOT/.uv_cache` nếu còn sót |
| `CUDA out of memory` | Xem mục 7 |
| Tải model từ HF bị chặn hoặc chậm | `export HF_ENDPOINT=https://hf-mirror.com` trước khi chạy |
| Không có METEOR trong bảng | Server thiếu Java, các metric khác vẫn đủ |
| Bảng dài `text_model.... UNEXPECTED` khi nạp SigLIP2 | Bình thường: checkpoint có cả phần text, ta chỉ lấy phần ảnh |
