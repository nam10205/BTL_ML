# Hướng dẫn chạy trên server (SSH + tmux)

Model: SigLIP2-so400m (đóng băng) → Fusion → Projector → Qwen3-1.7B (LoRA), PE lấy từ [Multimodal-RoPEs](https://github.com/JJJYmmm/Multimodal-RoPEs).
GPU: RTX 4090 dùng chung, mỗi tiến trình bị khóa trần **16 GB** (`MAX_VRAM_GB` trong `config.sh`).

## 0. Code gồm những gì

| File | Việc |
|---|---|
| `config.sh` | Đường dẫn (chỉ cần sửa `ROOT`), trần VRAM |
| `setup_env.sh` | Tạo venv trong `$ROOT/venv`, cài torch đúng bản CUDA và thư viện |
| `common.py` | Tên model, cấu hình PE và các run (A1, A2, R1–R10 và các run lặp seed), hàm đọc ảnh |
| `data.py` | Dựng chuỗi token (mỗi ảnh = `<vision_start>` + 144 `<image_pad>` + `<vision_end>`), gom batch, tính position ID 3D, regex chấm no-change |
| `model.py` | Fusion (`none`/`sub`/`subcat`/`xattn`), Projector, ghép model, hàm sinh câu |
| `train.py` | Train 1 run (alignment hoặc SFT), lưu checkpoint, `--resume` |
| `eval.py` | Sinh câu trên test và chấm điểm |
| `metrics.py` | BLEU-4, METEOR (nếu có Java), ROUGE-L, CIDEr theo từng nguồn, tỉ lệ no-change |
| `scripts/resize_images.py` | Resize ảnh data về 384×384 (chạy trên máy m, xem mục 1) |
| `scripts/slim_vision.py` | Chỉ giữ phần ảnh của SigLIP2 (0,8 GB thay vì 4,5 GB), `setup_env.sh` tự gọi |
| `scripts/prep_llava.py` | Lấy 100K ảnh LLaVA-Pretrain cho alignment, tải từng ảnh chứ không tải cả zip 27 GB |
| `scripts/eval_qwen3vl.py` | Q0: Qwen3-VL-2B zero-shot |
| `scripts/summarize.py` | Gom kết quả các run thành bảng `results_test.md` |
| `scripts/bootstrap_cider.py` | Khoảng tin cậy CIDEr và so sánh cặp run (paired bootstrap), `--changed` để bỏ cặp no-change |
| `scripts/gate_norm.py` | Đo ‖gate·F‖ / ‖f‖: fusion thực sự làm đổi đặc trưng ảnh bao nhiêu |
| `go.sh` | Chạy 1 mạch: cài môi trường, tải data, chạy thử, rồi mọi run |
| `run_all.sh` | Chạy lần lượt mọi run, tự bỏ qua phần đã xong, tự resume |
| `demo.py` | Giao diện web để gửi 2 ảnh và so câu trả lời của R8 với R5 hoặc R1 (mục 12) |
| `scripts/pick_demo_examples.py` | Chọn sẵn các cặp ảnh test cho demo, chép vào `demo_examples/` |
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

## 11. Vòng 2

Vòng 2 kiểm tra lại các kết luận của vòng 1 (xem `PHAN_TICH_KET_QUA.md`) và thử các hướng đã đề xuất. Các run khởi tạo từ `A1/final.pt` và `A2/final.pt` có sẵn, không chạy alignment lại.

| Run | PE | Fusion | Seed, epoch | Trả lời câu hỏi gì | So với |
|---|---|---|---|---|---|
| R8 | 1D | sub | 42, 3 | 1D kết hợp phép trừ có tốt hơn cả R1 lẫn R5 không | R1, R5 |
| R1s1, R1s2 | 1D | không | 1 và 2, 2 | Lặp seed. Kết luận "MRoPE không giúp" có giữ được không | R2s1, R2s2 |
| R2s1, R2s2 | MRoPE-I reset | không | 1 và 2, 2 | như trên | R1s1, R1s2 |
| R5s1, R5s2 | MRoPE-I reset | sub | 1 và 2, 2 | Lặp seed. Kết luận "phép trừ có ích" có giữ được không | R2s1, R2s2 |
| R8s1, R8s2 | 1D | sub | 1 và 2, 2 | Lặp seed cho R8 | R1s1, R1s2 |
| R10 | 1D | subcat: F = MLP(LN([f₁; f₁−f₂])) | 1, 2 | MLP thấy cả đặc trưng gốc thì có đỡ hại birds-to-words không | R8s1 |
| R9 | 1D | xattn, gate khởi tạo 0.1 | 1, 2 | xattn có được dùng không nếu gate không bắt đầu từ 0 | R1s1, R3 |

Các run mới đều train 2 epoch, vì ở vòng 1 mọi run đều có val loss thấp nhất ở epoch 2. Riêng R8 giữ 3 epoch, seed 42 để so thẳng được với R1 đến R6. Thứ tự chạy theo danh sách `ROUND2` trong `common.py`. Run quan trọng chạy trước, nên dừng giữa chừng vẫn có kết quả dùng được.

Chạy xong các run, script tự làm thêm hai việc:
- `scripts/gate_norm.py` đo r = ‖gate·F‖ / ‖f‖ trên 256 mẫu val, cho R3, R4, R5, R6, R8, R9, R10. Ra `$WORK_DIR/gate_norm.md`. Con số này cho biết fusion thực sự làm thay đổi đặc trưng ảnh bao nhiêu, điều mà giá trị gate một mình không nói được.
- `scripts/bootstrap_cider.py --changed` so các cặp run, chỉ trên cặp có thay đổi. Ra `$WORK_DIR/bootstrap_round2.txt`.

Bảng `results_test.md` có thêm cột "CIDEr có thay đổi", bỏ 66 cặp no-change ra khỏi phép chấm. Đây là cột nên dùng để so sánh. Cuối bảng có thêm bảng gộp seed, ghi trung bình ± độ lệch chuẩn.

### Cách chạy

Trên máy của m, gửi code mới lên. Chỉ gửi thư mục `vlm`, data đã có sẵn trên server:

```bash
cd /Users/namtran/orca/workspaces/btl_ml/salmon
rsync -avP --exclude __pycache__ vlm user@server:/home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test/
```

Trên server:

```bash
tmux -L cdrepro new -s vlm2
cd /home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test/vlm
source config.sh && source $VENV/bin/activate && python tests/smoke_test.py   # phải in ALL OK
MAX_VRAM_GB=22 bash run_all.sh probe      # ~5 phút: đo VRAM và tốc độ của 4 cách chạy
MAX_VRAM_GB=22 TRAIN_ARGS="--bs 8 --accum 2 --no_gc" EVAL_ARGS="--bs 48" bash run_all.sh round2   # thay bằng cách probe chọn
# Ctrl+b rồi d để thoát ra, job vẫn chạy
```

`probe` chạy 30 bước train thật trên R8 với từng cách sau, rồi in VRAM đỉnh và số giây mỗi bước:

| Cách | Ý nghĩa |
|---|---|
| `--bs 8 --accum 2` | Như vòng 1, khoảng 7 GB |
| `--bs 4 --accum 4 --no_gc` | Tắt checkpointing nhưng batch nhỏ, ít VRAM nhất trong các cách tắt |
| `--bs 8 --accum 2 --no_gc` | Tắt gradient checkpointing: không phải tính lại activation lúc backward, nhanh hơn khoảng 1/3 |
| `--bs 16 --accum 1 --no_gc` | Cả hai, tốn VRAM nhất |

Cả 4 cách đều có batch hiệu dụng 16 (bs × accum) như vòng 1, nên phép tính gần như y hệt và kết quả vẫn so được với vòng 1. Chọn cách nhanh nhất mà VRAM đỉnh thấp hơn trần khoảng 1.5 GB (probe in sẵn con số này). Con số `mem_gb` chỉ tính tensor, PyTorch còn giữ thêm một ít bộ nhớ đệm.

Lần probe đầu với trần 16 GB: bật checkpointing thì chỉ tốn 6.5 GB (bs 8) và 7.8 GB (bs 16), nhưng bs 16 lại chậm hơn (1.20 so với 1.06 giây/bước) vì GPU đã chạy đầy. Hai cách tắt checkpointing đều vượt 16 GB. Khi GPU trống thì nâng trần lên 22 GB bằng `MAX_VRAM_GB=22`. Không đặt 24 vì CUDA cần khoảng 0.5–1 GB cho chính nó. Nếu người khác vào dùng GPU giữa chừng, job có thể hết VRAM và dừng. Khi đó chạy lại đúng lệnh cũ, nó sẽ chạy tiếp từ `last.pt`. Cách nào vượt trần sẽ báo lỗi hết VRAM ngay trong probe, không lấn sang người khác. `EVAL_ARGS="--bs 48"` cho bước sinh câu chạy batch to hơn, chỉ tốn thêm vài GB.

Muốn chạy một phần thì chỉ định danh sách, ví dụ `RUNS="R8 R1s1 R5s1" TRAIN_ARGS="..." bash run_all.sh round2`. Bị ngắt thì chạy lại đúng lệnh cũ, kể cả `TRAIN_ARGS`: run đã xong được bỏ qua, run dở được chạy tiếp từ `last.pt`.

Theo dõi tiến độ: `tmux -L cdrepro attach -t vlm2`, hoặc `tail -f $ROOT/work/logs/run_all_*.log`.

### Thời gian và dung lượng

| Phần | Ước tính trên RTX 4090 |
|---|---|
| R8 (3 epoch) | khoảng 2 giờ |
| Mỗi run 2 epoch (10 run) | khoảng 1.2–1.5 giờ |
| Eval mỗi run | vài phút |
| gate_norm và bootstrap | dưới 15 phút |
| **Tổng** | **khoảng 15–17 giờ** với cách chạy như vòng 1 |

Nếu `probe` chọn được cách tắt checkpointing, thời gian train giảm khoảng 1/4 đến 1/3, tức tổng còn khoảng 10–13 giờ. Lấy số giây/bước của probe nhân với số bước để ước tính sát hơn: mỗi epoch khoảng 1.320 bước optimizer (21.097 mẫu / 16).

Mỗi run thêm khoảng 125 MB (`best.pt`). Cả vòng 2 tốn khoảng 1.5 GB đĩa.

### Tải kết quả về

```bash
cd /Users/namtran/orca/workspaces/btl_ml/salmon
rsync -avP --exclude '*.pt' user@server:/home/iec/sontung_veryIMPORTANT/Continual_Distill_Paper_Reproduce/test/work/ server_work/
```

## 12. Demo trên máy cá nhân

`demo.py` mở một trang web ở `http://127.0.0.1:7860`. Trên trang có 2 ô chọn ảnh, ô câu hỏi, nút chọn cặp model (R8 với R5, R8 với R1, hoặc cả ba) và 9 cặp ảnh mẫu lấy từ tập test. Mỗi ảnh mẫu kèm câu đáp án và lý do chọn, ví dụ "R5 tả ảnh CLEVR tốt hơn" hay "R8 nhận ra hai ảnh giống nhau, R5 thì không".

Demo chỉ nạp SigLIP2 và Qwen3 một lần. Đổi model thì nó thay phần đã train (fusion, projector, LoRA) và cách mã hoá vị trí, nên chạy cả 3 model cũng chỉ tốn bộ nhớ của khoảng 1 model (khoảng 4.5 GB ở bf16). Thiết bị được chọn tự động: CUDA, rồi MPS (Mac), rồi CPU.

Trên Mac M4 Pro, mỗi câu trả lời mất khoảng 1–2 giây. Trên Mac demo chạy fp32 chứ không chạy bf16, vì bf16 trên MPS đôi khi sinh câu lỗi (kiểu "I\n\nThere is..."). Server sinh câu ở bf16, nên khoảng 6/10 câu trên Mac giống từng chữ với `pred_test.jsonl`, phần còn lại lệch vài từ. `scripts/pick_demo_examples.py` chạy lại từng ứng viên trên máy và chỉ giữ mẫu vẫn đúng như lý do chọn khi chạy fp32.

Cần có `best.pt` của các run muốn so trong `server_work/runs/<run>/` (lấy về bằng rsync như mục 9).

### Mac (Apple Silicon)

```bash
cd /Users/namtran/orca/workspaces/btl_ml/salmon
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -r vlm/requirements-demo.txt
ROOT=$PWD .venv/bin/python vlm/scripts/slim_vision.py   # tải SigLIP2 và Qwen3 (khoảng 8 GB), chỉ chạy lần đầu
.venv/bin/python vlm/demo.py
```

### Windows có GPU NVIDIA

Cài torch bản CUDA trước rồi mới cài phần còn lại (chạy trong PowerShell, ở thư mục repo):

```powershell
uv venv -p 3.11 .venv
uv pip install -p .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -p .venv\Scripts\python.exe -r vlm/requirements-demo.txt
$env:ROOT = (Get-Location).Path
.venv\Scripts\python.exe vlm\scripts\slim_vision.py
.venv\Scripts\python.exe vlm\demo.py
```

Card 4 GB VRAM (đa số RTX 3050 bản laptop) không đủ chỗ cho model ở bf16. Khi đó chạy `python vlm\demo.py --device cpu` (cần khoảng 10 GB RAM trống, chậm hơn nhiều).

Thêm `--share` nếu muốn Gradio tạo link công khai tạm thời để người khác mở từ máy khác.

