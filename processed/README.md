# Image-Difference Dataset (đã tiền xử lý) — bàn giao cho bước fine-tune

**Nhiệm vụ:** đầu vào **2 ảnh** → đầu ra **1 đoạn tiếng Anh mô tả điểm khác nhau** giữa 2 ảnh
(nếu không có khác biệt thì nói rõ là không có).

## 1. Nội dung thư mục
```
processed/
├── train.jsonl        21.097 mẫu  (dùng để train)
├── val.jsonl           1.171 mẫu  (theo dõi trong lúc train, chọn checkpoint)
├── test.jsonl          1.171 mẫu  (chấm điểm MỘT lần cuối — không dùng để chỉnh gì)
├── dataset_info.json  khai báo sẵn cho LLaMA-Factory
├── images/            ảnh JPEG, cạnh dài <= 448 px
└── README.md
```
Đường dẫn ảnh trong file `.jsonl` là **tương đối so với thư mục này** (`images/...`) → copy cả thư mục là chạy được.

## 2. Định dạng một mẫu
```json
{"id": "magicbrush/train/242679_t1", "source": "magicbrush",
 "images": ["images/magicbrush/train_242679_t1_src.jpg", "images/magicbrush/train_242679_t1_tgt.jpg"],
 "messages": [
   {"role": "user", "content": "Image 1: <image>\nImage 2: <image>\nWhat has changed from the first image to the second?"},
   {"role": "assistant", "content": "In the second image, the cat has been replaced with a fox."}]}
```
- Mỗi mẫu có đúng **2 ảnh** và đúng **2 thẻ `<image>`** (theo thứ tự).
- Câu trả lời luôn gọi ảnh là **"the first image" / "the second image"**.
- Các trường phụ (`id`, `source`, `group`, `base_source`) chỉ để thống kê, framework bỏ qua.

## 3. Thành phần dữ liệu

| Nguồn | train | val | test | Loại ảnh | Điểm mạnh |
|---|---|---|---|---|---|
| spot-the-diff | 6.952 | 386 | 386 | Camera giám sát bãi xe (224×224) | Ảnh thật, khác biệt nhỏ (người, xe) |
| magicbrush | 7.064 | 392 | 392 | Ảnh đời thường COCO, sửa bằng DALL-E 2 | Đa dạng chủ đề nhất |
| clevr-change | 3.587 | 199 | 199 | Ảnh 3D tổng hợp | Đúng 1 thay đổi + góc máy lệch nhẹ (dạy bỏ qua thay đổi giả) |
| birds-to-words | 2.300 | 128 | 128 | Ảnh chim thật | So sánh chi tiết, câu dài |
| no-change (tự tạo) | 1.194 | 66 | 66 | Ảnh của các nguồn trên + biến đổi nhẹ | Dạy model nói "không có khác biệt" thay vì bịa |

Câu trả lời: trung vị **15 từ**, tối đa 100 từ.

## 4. Ngân sách token (ước tính theo Qwen2.5-VL: 1 token / ô 28×28 px)
| Nguồn | Token ảnh / mẫu (2 ảnh) |
|---|---|
| spot-the-diff | 128 |
| clevr-change | 352 |
| birds-to-words | ~384 (max 512) |
| magicbrush | 512 |

Cộng câu hỏi + trả lời → **mỗi mẫu < ~700 token**. Gợi ý: `cutoff_len: 1024` là đủ, còn dư.
Với model khác (InternVL, SmolVLM, LLaVA-OneVision…) processor sẽ tự resize lại theo cấu hình của model.

## 5. Dùng với LLaMA-Factory (ví dụ)
```yaml
model_name_or_path: Qwen/Qwen2.5-VL-3B-Instruct
stage: sft
finetuning_type: lora
dataset_dir: /đường/dẫn/tới/processed
dataset: imgdiff_train
eval_dataset: imgdiff_val
template: qwen2_vl
cutoff_len: 1024
image_max_pixels: 200704     # 448*448
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
bf16: true
```
(12 GB VRAM: model 2–3B + LoRA là vừa; model 7B cần QLoRA 4-bit.)

## 6. Đã xử lý những gì (tóm tắt)
1. Chuẩn hoá 4 nguồn về **1 schema**; chỉ giữ lượt hỏi-đáp đầu tiên (Spot-the-Diff có tới 28 lượt hỏi phụ).
2. Chuẩn hoá cách gọi ảnh (left/right, before/after, animal1/2 → first/second image).
3. Sửa lỗi văn bản (dấu câu, `bird ' s`, câu cụt, viết hoa).
4. CLEVR: mỗi nhãn gốc là 6–9 câu diễn đạt lại CÙNG một thay đổi → chỉ giữ 1 câu chi tiết nhất.
5. MagicBrush: chuyển **câu lệnh** sửa ảnh ("replace the truck with a bus") thành **câu mô tả**
   ("In the second image, the truck has been replaced with a bus.") bằng ~20 luật; câu không chắc chắn bị bỏ (14%).
6. Lọc chất lượng: bỏ câu từ chối trả lời, câu "không khác biệt" sai sự thật, câu quá ngắn/dài, câu lặp > 3 lần.
7. **Cắt watermark DALL-E 2** (5 ô màu ở góc dưới phải ảnh MagicBrush đã sửa) — nếu để, model học mẹo "có watermark = có thay đổi".
8. Resize ảnh (cạnh dài ≤ 448, không phóng to ảnh nhỏ), chuyển JPEG.
9. Chia train/val/test **theo cụm**: mẫu dùng chung ảnh (chim) hoặc cùng ảnh gốc (các lượt sửa MagicBrush) luôn nằm cùng 1 tập
   → đã kiểm tra: 0 ảnh / 0 nhóm trùng giữa các tập.
10. Thêm 6% mẫu "không có khác biệt" (ảnh gốc + bản sao xê dịch ≤2%, đổi sáng ±8%, nén JPEG lại), tạo riêng trong từng tập.

## 7. Giới hạn đã biết (nên nói khi báo cáo kết quả)
- Ảnh Spot-the-Diff chỉ 224×224 (mọi bản công khai đều vậy) → vật rất nhỏ khó thấy; model sẽ yếu với chi tiết nhỏ.
- Test có cùng camera bãi xe với train → điểm test chưa phản ánh khả năng với cảnh hoàn toàn mới.
- Câu trả lời MagicBrush sinh từ luật → văn phong khá đều ("In the second image, ...", "The second image now contains ...").
- Mẫu "không khác biệt" là tự tạo, không phải ảnh chụp lại thật.
- Ảnh MagicBrush đã sửa do AI tạo, có thể hơi khác "chất ảnh" so với ảnh gốc.

## 8. Giấy phép / nguồn — kiểm tra trước khi dùng ngoài mục đích học tập / nghiên cứu
- Spot-the-Diff (Jhamtani & Berg-Kirkpatrick, EMNLP 2018) — ảnh từ VIRAT Video Dataset, theo điều khoản sử dụng của VIRAT.
- Birds-to-Words (Forbes et al., 2019); Spot-the-Diff & Birds-to-Words lấy qua `TIGER-Lab/Mantis-Instruct`.
- CLEVR-Change (Park et al., ICCV 2019), qua `lmms-lab/M4-Instruct-Data`.
- MagicBrush (Zhang et al., NeurIPS 2023), `osunlp/MagicBrush` — ảnh gốc từ MS-COCO.

## 9. Tái tạo lại từ đầu
Toàn bộ script nằm trong `D:\VLM\scripts\` (máy người làm dữ liệu). Sau khi tải dữ liệu thô: `python run_all.py`.
Seed cố định → chạy lại cho ra **đúng** các file này.
