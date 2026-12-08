# Ghi chú triển khai (đã kiểm với code và data)

Model: SigLIP2-so400m-patch16-384 (đóng băng) → Fusion → gộp 2×2 + MLP → Qwen3-1.7B (LoRA).
Runs: R1–R4 (bảng 2×2 PE × fusion), R5–R7 (ablation), Q0 (Qwen3-VL-2B zero-shot).

## Số liệu đã xác nhận

| Thứ | Giá trị | Nguồn |
|---|---|---|
| SigLIP2 | hidden 1152, 27 layer, ảnh 384, patch 16 → lưới 24×24 = 576 token | config.json trên HF |
| Sau gộp 2×2 | lưới 12×12 = 144 token/ảnh, vector 4×1152 = 4608 | |
| Qwen3-1.7B | hidden 2048, 28 layer, 16 head, 8 KV head, head_dim 128 | config.json trên HF |
| Qwen3-1.7B rope_theta | **1.000.000** (không phải 5.000.000 như ví dụ Qwen3-VL trong README của repo) | config.json trên HF |
| mrope_section | [24, 20, 20], tổng 64 = head_dim / 2 | |
| Token ảnh trong tokenizer Qwen3 | `<\|vision_start\|>` 151652, `<\|vision_end\|>` 151653, `<\|image_pad\|>` 151655 | tokenizer_config.json |

## 1. Trục t khi MRoPE-I reset

Code `pos_design/mrope_i.py` của Multimodal-RoPEs đã làm đúng: khi `spatial_reset=True` chỉ (h, w) về 0, còn t cộng thêm `text_len + st_idx`.
Với ảnh 12×12, ta có:
- Ảnh 1: t = T1 (cố định cho cả 144 token), h, w chạy 0..11.
- `<vision_end>` nhận vị trí T1 + 12.
- Text tiếp theo bắt đầu từ T1 + 13.
- Ảnh 2: t = T1 + 13 + (số token text giữa 2 ảnh, tính cả `<vision_start>`). h, w lại chạy 0..11.

Không cần tự viết lại. Yêu cầu định dạng input: mỗi ảnh phải đúng `<vision_start>` + 144 × `<image_pad>` + `<vision_end>`, và `image_grid_thw` = (1, 24, 24) cho mỗi ảnh (lưới trước khi gộp, `spatial_merge_size = 2`).

## 2. Fusion

- Đặt trên 576 token × 1152 chiều, trước bước gộp 2×2.
  - F-xattn (1 block: attention 4 × 1152² ≈ 5,3M, MLP ×4 ≈ 10,6M) có khoảng 16M tham số.
  - F-sub (MLP 1152 → 2304 → 1152) có khoảng 5,3M.
- Dùng GELU theo thói quen. Lý do trong note cũ ("ReLU làm mất tín hiệu âm của f2 − f1") không đúng: lớp Linear chạy trước activation nên mạng ReLU vẫn biểu diễn được giá trị âm. Đổi sang ReLU cũng không hỏng gì.
- Cập nhật đối xứng, dùng chung trọng số:
  - f1' = f1 + gate · F(f1, f2)
  - f2' = f2 + gate · F(f2, f1)
- Thứ tự ảnh vẫn phân biệt được nhờ trục t và nhãn "Image 1/Image 2" trong prompt.
- Gate là 1 số vô hướng cho mỗi module, khởi tạo bằng 0.
  - Lúc đầu gradient vào các tham số của F bằng 0, nhưng gradient vào gate khác 0, nên gate mở trước rồi F mới học.
  - Không zero-init thêm lớp cuối của F, vì làm vậy thì cả gate lẫn F đều có gradient bằng 0 và không học được.
- Bước alignment chỉ có 1 ảnh, nên fusion chỉ xuất hiện từ bước SFT.

## 3. Optimizer

| Param group | LR | weight_decay |
|---|---|---|
| LoRA | 1e-4 | 0.0 |
| Projector | 1e-4 | 0.0 |
| Fusion (trừ gate) | 2e-4 | 0.01 |
| Gate | 2e-4 | **0.0** |

Mỗi epoch, log giá trị gate để vẽ biểu đồ trong báo cáo.

## 4. Split và chấm no-change

- **Split đã sạch, không phải làm thêm.**
  - `10_split.py` chia theo cụm ảnh (union-find).
  - Đã kiểm lại: không có ảnh nào xuất hiện ở 2 tập.
  - Mỗi cặp ảnh chỉ có đúng 1 caption trong cả 3 tập.
- **Nhãn no-change không lấy theo `source == "no-change"`.**
  - Spot-the-diff có 6 mẫu train là cặp thật không có khác biệt (ví dụ "There are no differences between the two images. They are identical.").
  - Nhãn đúng là `is_nochange(câu trả lời tham chiếu)`.
- **Regex chỉ xét câu đầu tiên và phải khớp từ đầu câu.**
  - Bắt từ khóa phủ định ở bất kỳ đâu trong câu sẽ sai: 257 mẫu spot-the-diff kiểu "...The remaining elements in the two images are the same." bị bắt nhầm.
  - Regex dưới đây, chạy trên câu trả lời tham chiếu, bắt đủ 1194/1194 mẫu no-change ở train và 66/66 ở val và test. Ngoài ra nó chỉ khớp 6 mẫu spot-the-diff đều thật sự không có khác biệt.

```python
FIRST = re.compile(r"^(.*?[.!?])(\s|$)")
NEG = re.compile(
    r"^(there (is|are) no (visible |meaningful |noticeable )?(difference|change)s?"
    r"|(the )?(two )?images (show|are) (the same|identical)"
    r"|both images (show|are) (the same|identical)"
    r"|i (do not|don't|can't|cannot) see any (meaningful |visible )?(difference|change)s?"
    r"|nothing (has )?changed|no (difference|change)s?)\b", re.I)

def is_nochange(ans: str) -> bool:
    ans = ans.strip(); m = FIRST.match(ans)
    return bool(NEG.match(m.group(1) if m else ans))
```

Báo cáo 2 con số, đừng chỉ báo một:
- Recall trên cặp no-change: model nói "không khác" khi đúng là không khác.
- Tỉ lệ báo nhầm trên cặp có thay đổi: model nói "không khác" trong khi thật ra có khác.

## 5. Chạy trên 4090

- Dùng bf16 + `attn_implementation="sdpa"` + gradient checkpointing, dự kiến khoảng 9–11 GB.
  - Không cần flash_attention_2: sdpa trên 4090 đã đủ nhanh, và FA2 khó dùng hơn với padding.
- Thêm `torch.cuda.set_per_process_memory_fraction(0.5)` để khóa trần 12 GB.
- Resize sẵn toàn bộ ảnh về 384×384 một lần.
  - Data chỉ có 1,9 GB.
  - Chỉ cần copy sang ổ NVMe cục bộ nếu thư mục data nằm trên ổ mạng.
  - Đặt DataLoader `num_workers` 4–8.

## Những điểm note cũ thiếu

1. **rope_theta = 1e6** khi tạo `MRopeInterleaveEmbedding` cho Qwen3-1.7B.
2. **Vị trí khi sinh câu (eval.py).**
   - Token thứ k sinh ra có vị trí (3 trục bằng nhau) = độ dài prompt + k + `mrope_position_deltas`.
   - Hàm `get_mrope_interleave_index` trả về sẵn giá trị delta này.
   - Nếu lấy vị trí bằng độ dài cache thì sai, vì position ID của ảnh nhỏ hơn số token.
3. **Qwen3Model cần position_ids 2D để dựng causal mask.**
   - Truyền vào model `position_ids[0]`, tức trục t, đã tăng dần đúng thứ tự.
   - Thay `model.model.rotary_emb` bằng một lớp bọc dùng ID 3D đã tính trước.
4. **Loss chỉ tính trên token câu trả lời**, các token prompt và ảnh đặt label = -100.
5. **`max_new_tokens = 160`**: câu trả lời dài nhất là 137 token.
6. **Embedding của `<vision_start>`/`<vision_end>` trong Qwen3 text nhiều khả năng chưa được train** (model chỉ học text; chưa kiểm). Cho 2 dòng embedding này học cùng projector, hoặc chấp nhận để nguyên vì LoRA sẽ bù.
7. **Chấm metric theo từng nguồn**: spot-the-diff, magicbrush, clevr, birds, no-change.
