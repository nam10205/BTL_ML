# Nhật ký các run

File này do `vlm/scripts/runs_report.py` sinh ra từ log trong `server_work/runs/`. Mọi run chạy trên một RTX 4090 dùng chung. Muốn hiểu các con số nghĩa là gì thì đọc `PHAN_TICH_KET_QUA.html`.

Cách đọc:
- **CIDEr có đổi**: CIDEr chỉ trên 1.105 cặp có thay đổi. Đây là con số nên dùng để so các run.
- **NC recall**: số cặp giống nhau (trên 66) mà model nói đúng là không có khác biệt.
- **Báo nhầm**: số cặp có thay đổi (trên 1.105) mà model lại nói là giống nhau.
- **Val tốt nhất**: val loss thấp nhất, `best.pt` lưu ở epoch đó.

## Bảng tóm tắt

| Run | Bước | PE | Fusion | Seed | Epoch | Batch | Val tốt nhất | Gate | VRAM đỉnh | Thời gian | CIDEr có đổi | NC recall | Báo nhầm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | alignment | 1D RoPE |  | 42 | 1 | 16×2 |  |  | 5.8 GB | 67 phút |  |  |  |
| A2 | alignment | MRoPE-I, reset |  | 42 | 1 | 16×2 |  |  | 5.8 GB | 54 phút |  |  |  |
| R1 | SFT | 1D RoPE | không | 42 | 3 | 8×2 | 0.9762 (ep 2) |  | 6.4 GB | 91 phút | 199.3 | 58/66 | 0/1105 |
| R2 | SFT | MRoPE-I, reset | không | 42 | 3 | 8×2 | 0.9761 (ep 2) |  | 6.4 GB | 134 phút | 191.8 | 58/66 | 4/1105 |
| R3 | SFT | 1D RoPE | cross-attention | 42 | 3 | 8×2 | 0.9786 (ep 2) | -0.0035 | 7.1 GB | 135 phút | 197.9 | 59/66 | 0/1105 |
| R4 | SFT | MRoPE-I, reset | cross-attention | 42 | 3 | 8×2 | 0.9853 (ep 2) | -0.0024 | 7.1 GB | 131 phút | 183.9 | 57/66 | 0/1105 |
| R5 | SFT | MRoPE-I, reset | phép trừ | 42 | 3 | 8×2 | 0.9723 (ep 2) | -0.0322 | 6.6 GB | 135 phút | 200.7 | 56/66 | 1/1105 |
| R6 | SFT | MRoPE-I, không reset | cross-attention | 42 | 3 | 8×2 | 0.9825 (ep 2) | -0.0027 | 7.1 GB | 133 phút | 187.9 | 58/66 | 2/1105 |
| R8 | SFT | 1D RoPE | phép trừ | 42 | 3 | 4×4 | 0.9703 (ep 2) | -0.0323 | 12.4 GB | 94 phút | 200.1 | 62/66 | 1/1105 |
| R1s1 | SFT | 1D RoPE | không | 1 | 2 | 4×4 | 0.9900 (ep 2) |  | 12.1 GB | 48 phút | 189.9 | 59/66 | 0/1105 |
| R1s2 | SFT | 1D RoPE | không | 2 | 2 | 4×4 | 0.9881 (ep 2) |  | 12.2 GB | 36 phút | 194.8 | 58/66 | 2/1105 |
| R2s1 | SFT | MRoPE-I, reset | không | 1 | 2 | 4×4 | 0.9920 (ep 2) |  | 12.1 GB | 39 phút | 188.7 | 53/66 | 4/1105 |
| R2s2 | SFT | MRoPE-I, reset | không | 2 | 2 | 4×4 | 0.9912 (ep 2) |  | 12.2 GB | 36 phút | 188.9 | 47/66 | 6/1105 |
| R5s1 | SFT | MRoPE-I, reset | phép trừ | 1 | 2 | 4×4 | 0.9850 (ep 2) | -0.0300 | 12.3 GB | 48 phút | 192.8 | 52/66 | 0/1105 |
| R5s2 | SFT | MRoPE-I, reset | phép trừ | 2 | 2 | 4×4 | 0.9846 (ep 2) | -0.0305 | 12.4 GB | 36 phút | 189.5 | 49/66 | 6/1105 |
| R8s1 | SFT | 1D RoPE | phép trừ | 1 | 2 | 4×4 | 0.9855 (ep 2) | 0.0303 | 12.3 GB | 36 phút | 196.3 | 57/66 | 1/1105 |
| R8s2 | SFT | 1D RoPE | phép trừ | 2 | 2 | 4×4 | 0.9818 (ep 2) | 0.0292 | 12.4 GB | 36 phút | 194.8 | 58/66 | 2/1105 |
| R9 | SFT | 1D RoPE | cross-attention | 1 | 2 | 4×4 | 0.9861 (ep 2) | 0.0715 | 12.6 GB | 38 phút | 196.7 | 59/66 | 0/1105 |
| R10 | SFT | 1D RoPE | subcat | 1 | 2 | 4×4 | 0.9822 (ep 2) | 0.0266 | 12.4 GB | 39 phút | 198.0 | 59/66 | 1/1105 |
| Q0 | zero-shot | Qwen3-VL-2B |  |  |  |  |  |  |  |  | 26.2 | 66/66 | 583/1105 |

A1, A2 là bước alignment nên không chấm trên test. Q0 không train, chỉ sinh câu trên test.

## Chi tiết từng run

### A1

- Bước: Alignment (chỉ train projector trên 100K mẫu LLaVA-Pretrain)
- Cấu hình: PE `1d`
- Tham số: 1 epoch, batch 16 × tích luỹ 2 = 32, lr 0.001, LoRA r=16, seed 42, trần VRAM 16.0 GB
- Dữ liệu: 100.000 mẫu train, 3.125 bước optimizer
- Tham số được train: projector 13.6M
- Bắt đầu: 12-04 14:59:32, chạy 67 phút
- Train loss: 11.352 lúc đầu, 2.754 lúc cuối. VRAM đỉnh 5.8 GB

### A2

- Bước: Alignment (chỉ train projector trên 100K mẫu LLaVA-Pretrain)
- Cấu hình: PE `mrope-i-reset`
- Tham số: 1 epoch, batch 16 × tích luỹ 2 = 32, lr 0.001, LoRA r=16, seed 42, trần VRAM 16.0 GB
- Dữ liệu: 100.000 mẫu train, 3.125 bước optimizer
- Tham số được train: projector 13.6M
- Bắt đầu: 12-04 16:06:49, chạy 54 phút
- Train loss: 11.182 lúc đầu, 2.766 lúc cuối. VRAM đỉnh 5.8 GB

### R1

- Bước: SFT, khởi tạo từ A1
- Cấu hình: PE `1d`, fusion `none`
- Tham số: 3 epoch, batch 8 × tích luỹ 2 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 42, trần VRAM 16.0 GB
- Dữ liệu: 21.097 mẫu train, 3.957 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M
- Bắt đầu: 12-04 17:03:23, chạy 91 phút
- Train loss: 3.432 lúc đầu, 0.757 lúc cuối. VRAM đỉnh 6.4 GB
- Val loss: ep 1: 1.0146, ep 2: 0.9762, ep 3: 0.9935. `best.pt` lấy epoch 2
- Test: BLEU-4 29.37, METEOR 26.97, ROUGE-L 54.81, CIDEr 201.87 (chỉ cặp có đổi: 199.34)
- CIDEr theo nguồn: spot-the-diff 163.96, magicbrush 236.13, clevr-change 193.87, birds-to-words 56.67
- Cặp giống nhau nhận đúng 87.88% (58/66), báo nhầm 0.0% (0/1105)
- Sinh câu trên test: 6.2 mẫu/giây

### R2

- Bước: SFT, khởi tạo từ A2
- Cấu hình: PE `mrope-i-reset`, fusion `none`
- Tham số: 3 epoch, batch 8 × tích luỹ 2 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 42, trần VRAM 16.0 GB
- Dữ liệu: 21.097 mẫu train, 3.957 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M
- Bắt đầu: 12-04 18:41:21, chạy 134 phút
- Train loss: 3.442 lúc đầu, 0.770 lúc cuối. VRAM đỉnh 6.4 GB
- Val loss: ep 1: 1.0228, ep 2: 0.9761, ep 3: 0.9912. `best.pt` lấy epoch 2
- Test: BLEU-4 29.5, METEOR 27.0, ROUGE-L 54.3, CIDEr 193.26 (chỉ cặp có đổi: 191.76)
- CIDEr theo nguồn: spot-the-diff 160.44, magicbrush 220.19, clevr-change 187.98, birds-to-words 57.14
- Cặp giống nhau nhận đúng 87.88% (58/66), báo nhầm 0.36% (4/1105)
- Sinh câu trên test: 5.2 mẫu/giây

### R3

- Bước: SFT, khởi tạo từ A1
- Cấu hình: PE `1d`, fusion `xattn`
- Tham số: 3 epoch, batch 8 × tích luỹ 2 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 42, trần VRAM 16.0 GB
- Dữ liệu: 21.097 mẫu train, 3.957 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 15.9M, gate 1
- Bắt đầu: 12-04 21:01:05, chạy 135 phút
- Train loss: 3.432 lúc đầu, 0.775 lúc cuối. VRAM đỉnh 7.1 GB
- Val loss: ep 1: 1.0243 (gate -0.0035), ep 2: 0.9786 (gate -0.0035), ep 3: 0.9881 (gate -0.0035). `best.pt` lấy epoch 2
- Test: BLEU-4 29.62, METEOR 26.94, ROUGE-L 54.67, CIDEr 198.16 (chỉ cặp có đổi: 197.89)
- CIDEr theo nguồn: spot-the-diff 160.96, magicbrush 234.14, clevr-change 199.42, birds-to-words 57.64
- Cặp giống nhau nhận đúng 89.39% (59/66), báo nhầm 0.0% (0/1105)
- Sinh câu trên test: 5.4 mẫu/giây

### R4

- Bước: SFT, khởi tạo từ A2
- Cấu hình: PE `mrope-i-reset`, fusion `xattn`
- Tham số: 3 epoch, batch 8 × tích luỹ 2 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 42, trần VRAM 16.0 GB
- Dữ liệu: 21.097 mẫu train, 3.957 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 15.9M, gate 1
- Bắt đầu: 12-04 23:20:42, chạy 131 phút
- Train loss: 3.442 lúc đầu, 0.793 lúc cuối. VRAM đỉnh 7.1 GB
- Val loss: ep 1: 1.0369 (gate -0.0023), ep 2: 0.9853 (gate -0.0024), ep 3: 0.9911 (gate -0.0027). `best.pt` lấy epoch 2
- Test: BLEU-4 29.04, METEOR 26.81, ROUGE-L 53.69, CIDEr 185.57 (chỉ cặp có đổi: 183.92)
- CIDEr theo nguồn: spot-the-diff 158.25, magicbrush 209.49, clevr-change 171.95, birds-to-words 54.74
- Cặp giống nhau nhận đúng 86.36% (57/66), báo nhầm 0.0% (0/1105)
- Sinh câu trên test: 6.2 mẫu/giây

### R5

- Bước: SFT, khởi tạo từ A2
- Cấu hình: PE `mrope-i-reset`, fusion `sub`
- Tham số: 3 epoch, batch 8 × tích luỹ 2 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 42, trần VRAM 16.0 GB
- Dữ liệu: 21.097 mẫu train, 3.957 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 5.3M, gate 1
- Bắt đầu: 12-05 01:35:45, chạy 135 phút
- Train loss: 3.442 lúc đầu, 0.761 lúc cuối. VRAM đỉnh 6.6 GB
- Val loss: ep 1: 1.0169 (gate -0.0276), ep 2: 0.9723 (gate -0.0322), ep 3: 0.9889 (gate -0.0334). `best.pt` lấy epoch 2
- Test: BLEU-4 30.55, METEOR 27.6, ROUGE-L 55.38, CIDEr 199.69 (chỉ cặp có đổi: 200.72)
- CIDEr theo nguồn: spot-the-diff 164.69, magicbrush 234.09, clevr-change 207.25, birds-to-words 50.74
- Cặp giống nhau nhận đúng 84.85% (56/66), báo nhầm 0.09% (1/1105)
- Sinh câu trên test: 6.7 mẫu/giây

### R6

- Bước: SFT, khởi tạo từ A2
- Cấu hình: PE `mrope-i`, fusion `xattn`
- Tham số: 3 epoch, batch 8 × tích luỹ 2 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 42, trần VRAM 16.0 GB
- Dữ liệu: 21.097 mẫu train, 3.957 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 15.9M, gate 1
- Bắt đầu: 12-05 03:54:28, chạy 133 phút
- Train loss: 3.567 lúc đầu, 0.793 lúc cuối. VRAM đỉnh 7.1 GB
- Val loss: ep 1: 1.0349 (gate -0.0030), ep 2: 0.9825 (gate -0.0027), ep 3: 0.9898 (gate -0.0027). `best.pt` lấy epoch 2
- Test: BLEU-4 29.37, METEOR 27.08, ROUGE-L 54.25, CIDEr 188.65 (chỉ cặp có đổi: 187.91)
- CIDEr theo nguồn: spot-the-diff 158.16, magicbrush 216.2, clevr-change 188.51, birds-to-words 49.38
- Cặp giống nhau nhận đúng 87.88% (58/66), báo nhầm 0.18% (2/1105)
- Sinh câu trên test: 6.0 mẫu/giây

### R8

- Bước: SFT, khởi tạo từ A1
- Cấu hình: PE `1d`, fusion `sub`
- Tham số: 3 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 42, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 3.957 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 5.3M, gate 1
- Bắt đầu: 12-07 18:33:25, chạy 94 phút
- Train loss: 3.414 lúc đầu, 0.735 lúc cuối. VRAM đỉnh 12.4 GB
- Val loss: ep 1: 1.0119 (gate -0.0292), ep 2: 0.9703 (gate -0.0323), ep 3: 0.9875 (gate -0.0336). `best.pt` lấy epoch 2
- Test: BLEU-4 29.89, METEOR 27.28, ROUGE-L 55.54, CIDEr 203.4 (chỉ cặp có đổi: 200.09)
- CIDEr theo nguồn: spot-the-diff 161.17, magicbrush 239.74, clevr-change 197.66, birds-to-words 51.56
- Cặp giống nhau nhận đúng 93.94% (62/66), báo nhầm 0.09% (1/1105)
- Sinh câu trên test: 10.2 mẫu/giây

### R1s1

- Bước: SFT, khởi tạo từ A1
- Cấu hình: PE `1d`, fusion `none`
- Tham số: 2 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 1, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 2.638 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M
- Bắt đầu: 12-07 20:14:57, chạy 48 phút
- Train loss: 3.733 lúc đầu, 0.838 lúc cuối. VRAM đỉnh 12.1 GB
- Val loss: ep 1: 1.0156, ep 2: 0.9900. `best.pt` lấy epoch 2
- Test: BLEU-4 28.62, METEOR 26.54, ROUGE-L 54.08, CIDEr 189.97 (chỉ cặp có đổi: 189.94)
- CIDEr theo nguồn: spot-the-diff 160.74, magicbrush 220.17, clevr-change 193.22, birds-to-words 44.91
- Cặp giống nhau nhận đúng 89.39% (59/66), báo nhầm 0.0% (0/1105)
- Sinh câu trên test: 10.4 mẫu/giây

### R1s2

- Bước: SFT, khởi tạo từ A1
- Cấu hình: PE `1d`, fusion `none`
- Tham số: 2 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 2, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 2.638 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M
- Bắt đầu: 12-08 00:37:16, chạy 36 phút
- Train loss: 3.605 lúc đầu, 0.850 lúc cuối. VRAM đỉnh 12.2 GB
- Val loss: ep 1: 1.0192, ep 2: 0.9881. `best.pt` lấy epoch 2
- Test: BLEU-4 29.18, METEOR 26.65, ROUGE-L 54.48, CIDEr 197.0 (chỉ cặp có đổi: 194.76)
- CIDEr theo nguồn: spot-the-diff 160.15, magicbrush 239.67, clevr-change 180.75, birds-to-words 45.29
- Cặp giống nhau nhận đúng 87.88% (58/66), báo nhầm 0.18% (2/1105)
- Sinh câu trên test: 13.1 mẫu/giây

### R2s1

- Bước: SFT, khởi tạo từ A2
- Cấu hình: PE `mrope-i-reset`, fusion `none`
- Tham số: 2 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 1, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 2.638 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M
- Bắt đầu: 12-07 21:56:20, chạy 39 phút
- Train loss: 3.684 lúc đầu, 0.847 lúc cuối. VRAM đỉnh 12.1 GB
- Val loss: ep 1: 1.0239, ep 2: 0.9920. `best.pt` lấy epoch 2
- Test: BLEU-4 28.91, METEOR 26.54, ROUGE-L 53.84, CIDEr 190.15 (chỉ cặp có đổi: 188.65)
- CIDEr theo nguồn: spot-the-diff 156.11, magicbrush 222.73, clevr-change 185.1, birds-to-words 50.66
- Cặp giống nhau nhận đúng 80.3% (53/66), báo nhầm 0.36% (4/1105)
- Sinh câu trên test: 13.5 mẫu/giây

### R2s2

- Bước: SFT, khởi tạo từ A2
- Cấu hình: PE `mrope-i-reset`, fusion `none`
- Tham số: 2 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 2, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 2.638 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M
- Bắt đầu: 12-08 01:54:33, chạy 36 phút
- Train loss: 3.507 lúc đầu, 0.859 lúc cuối. VRAM đỉnh 12.2 GB
- Val loss: ep 1: 1.0216, ep 2: 0.9912. `best.pt` lấy epoch 2
- Test: BLEU-4 28.73, METEOR 26.33, ROUGE-L 53.9, CIDEr 190.24 (chỉ cặp có đổi: 188.95)
- CIDEr theo nguồn: spot-the-diff 161.44, magicbrush 219.54, clevr-change 178.25, birds-to-words 52.71
- Cặp giống nhau nhận đúng 71.21% (47/66), báo nhầm 0.54% (6/1105)
- Sinh câu trên test: 13.3 mẫu/giây

### R5s1

- Bước: SFT, khởi tạo từ A2
- Cấu hình: PE `mrope-i-reset`, fusion `sub`
- Tham số: 2 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 1, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 2.638 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 5.3M, gate 1
- Bắt đầu: 12-07 21:06:10, chạy 48 phút
- Train loss: 3.684 lúc đầu, 0.837 lúc cuối. VRAM đỉnh 12.3 GB
- Val loss: ep 1: 1.0135 (gate -0.0275), ep 2: 0.9850 (gate -0.0300). `best.pt` lấy epoch 2
- Test: BLEU-4 29.56, METEOR 27.12, ROUGE-L 54.66, CIDEr 194.84 (chỉ cặp có đổi: 192.83)
- CIDEr theo nguồn: spot-the-diff 158.07, magicbrush 226.49, clevr-change 200.82, birds-to-words 42.24
- Cặp giống nhau nhận đúng 78.79% (52/66), báo nhầm 0.0% (0/1105)
- Sinh câu trên test: 10.4 mẫu/giây

### R5s2

- Bước: SFT, khởi tạo từ A2
- Cấu hình: PE `mrope-i-reset`, fusion `sub`
- Tham số: 2 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 2, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 2.638 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 5.3M, gate 1
- Bắt đầu: 12-08 01:15:53, chạy 36 phút
- Train loss: 3.507 lúc đầu, 0.849 lúc cuối. VRAM đỉnh 12.4 GB
- Val loss: ep 1: 1.0131 (gate -0.0284), ep 2: 0.9846 (gate -0.0305). `best.pt` lấy epoch 2
- Test: BLEU-4 29.08, METEOR 26.81, ROUGE-L 54.04, CIDEr 191.68 (chỉ cặp có đổi: 189.49)
- CIDEr theo nguồn: spot-the-diff 157.7, magicbrush 219.92, clevr-change 193.93, birds-to-words 47.51
- Cặp giống nhau nhận đúng 74.24% (49/66), báo nhầm 0.54% (6/1105)
- Sinh câu trên test: 13.1 mẫu/giây

### R8s1

- Bước: SFT, khởi tạo từ A1
- Cấu hình: PE `1d`, fusion `sub`
- Tham số: 2 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 1, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 2.638 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 5.3M, gate 1
- Bắt đầu: 12-07 22:37:08, chạy 36 phút
- Train loss: 3.733 lúc đầu, 0.830 lúc cuối. VRAM đỉnh 12.3 GB
- Val loss: ep 1: 1.0121 (gate +0.0283), ep 2: 0.9855 (gate +0.0303). `best.pt` lấy epoch 2
- Test: BLEU-4 29.13, METEOR 26.77, ROUGE-L 54.62, CIDEr 197.52 (chỉ cặp có đổi: 196.32)
- CIDEr theo nguồn: spot-the-diff 160.04, magicbrush 235.7, clevr-change 192.68, birds-to-words 48.5
- Cặp giống nhau nhận đúng 86.36% (57/66), báo nhầm 0.09% (1/1105)
- Sinh câu trên test: 13.6 mẫu/giây

### R8s2

- Bước: SFT, khởi tạo từ A1
- Cấu hình: PE `1d`, fusion `sub`
- Tham số: 2 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 2, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 2.638 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 5.3M, gate 1
- Bắt đầu: 12-08 02:32:47, chạy 36 phút
- Train loss: 3.605 lúc đầu, 0.840 lúc cuối. VRAM đỉnh 12.4 GB
- Val loss: ep 1: 1.0087 (gate +0.0273), ep 2: 0.9818 (gate +0.0292). `best.pt` lấy epoch 2
- Test: BLEU-4 29.2, METEOR 26.83, ROUGE-L 54.8, CIDEr 194.52 (chỉ cặp có đổi: 194.81)
- CIDEr theo nguồn: spot-the-diff 155.19, magicbrush 241.61, clevr-change 186.49, birds-to-words 44.62
- Cặp giống nhau nhận đúng 87.88% (58/66), báo nhầm 0.18% (2/1105)
- Sinh câu trên test: 13.1 mẫu/giây

### R9

- Bước: SFT, khởi tạo từ A1
- Cấu hình: PE `1d`, fusion `xattn`, gate khởi tạo 0.1
- Tham số: 2 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 1, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 2.638 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 15.9M, gate 1
- Bắt đầu: 12-07 23:57:25, chạy 38 phút
- Train loss: 3.732 lúc đầu, 0.834 lúc cuối. VRAM đỉnh 12.6 GB
- Val loss: ep 1: 1.0139 (gate +0.0705), ep 2: 0.9861 (gate +0.0715). `best.pt` lấy epoch 2
- Test: BLEU-4 28.79, METEOR 26.69, ROUGE-L 54.52, CIDEr 196.25 (chỉ cặp có đổi: 196.68)
- CIDEr theo nguồn: spot-the-diff 160.72, magicbrush 233.18, clevr-change 194.16, birds-to-words 53.59
- Cặp giống nhau nhận đúng 89.39% (59/66), báo nhầm 0.0% (0/1105)
- Sinh câu trên test: 14.2 mẫu/giây

### R10

- Bước: SFT, khởi tạo từ A1
- Cấu hình: PE `1d`, fusion `subcat`
- Tham số: 2 epoch, batch 4 × tích luỹ 4 = 16, lr 0.0001 (LoRA 0.0001, fusion 0.0002), LoRA r=16, seed 1, tắt gradient checkpointing, trần VRAM 22.0 GB
- Dữ liệu: 21.097 mẫu train, 2.638 bước optimizer
- Tham số được train: projector 13.6M, lora 17.4M, fusion 8.0M, gate 1
- Bắt đầu: 12-07 23:15:52, chạy 39 phút
- Train loss: 3.733 lúc đầu, 0.828 lúc cuối. VRAM đỉnh 12.4 GB
- Val loss: ep 1: 1.0074 (gate +0.0257), ep 2: 0.9822 (gate +0.0266). `best.pt` lấy epoch 2
- Test: BLEU-4 28.83, METEOR 26.65, ROUGE-L 54.61, CIDEr 199.87 (chỉ cặp có đổi: 198.04)
- CIDEr theo nguồn: spot-the-diff 156.84, magicbrush 243.64, clevr-change 190.26, birds-to-words 54.7
- Cặp giống nhau nhận đúng 89.39% (59/66), báo nhầm 0.09% (1/1105)
- Sinh câu trên test: 14.2 mẫu/giây

### Q0

Qwen3-VL-2B-Instruct chạy zero-shot trên tập test, cùng câu hỏi, không train gì. Dùng làm mốc.
- Test: BLEU-4 11.13, METEOR 16.56, ROUGE-L 25.13, CIDEr 31.18 (chỉ cặp có đổi: 26.24)
- CIDEr theo nguồn: spot-the-diff 49.05, magicbrush 4.06, clevr-change 2.31, birds-to-words 24.65
- Cặp giống nhau nhận đúng 100.0% (66/66), báo nhầm 52.76% (583/1105)
- Sinh câu trên test: 4.0 mẫu/giây

## Dòng thời gian

| Thời gian (2026) | Việc | Log |
|---|---|---|
| 04/12 13:53–14:18 | Cài môi trường trên server. 6 lần thử đầu lỗi: driver chỉ hỗ trợ CUDA 12.5, rồi tải SigLIP2 từ Hugging Face bị lỗi 400. Sửa bằng cách tải thẳng từng file và chỉ giữ phần ảnh (`scripts/slim_vision.py`). | `server_work/logs/go_1204_1418.log` |
| 04/12 14:33 | Chạy thử mọi run với vài bước để kiểm tra code và VRAM. Song song tải 100K ảnh LLaVA-Pretrain cho alignment (25 phút). | `run_all_1204_1433.log`, `prep_llava.log` |
| 04/12 14:59 – 05/12 06:18 | Vòng 1: A1, A2, R1–R6, Q0, khoảng 15 giờ. | `run_all_1204_1459.log` |
| 07/12 18:33 – 08/12 03:15 | Vòng 2: R8, 8 run lặp seed, R9, R10, rồi bootstrap. Khoảng 9 giờ. | `run_all_1207_1833.log`, `server_work/bootstrap_round2.txt` |
| 08/12 | Demo web chạy trên Mac với R1, R5, R8. | |

R7 (MRoPE gốc + cross-attention) có trong code nhưng không chạy. Checkpoint của R2, R3, R4, R6, A1, A2 và các run lặp seed chỉ còn trên server; repo chỉ giữ log, câu dự đoán và điểm.
