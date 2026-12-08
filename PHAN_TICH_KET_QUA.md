# Phân tích kết quả

Bài toán: cho 2 ảnh, model mô tả bằng tiếng Anh điểm khác nhau, hoặc nói là không có khác biệt.

Có 2 vòng chạy. Vòng 1 (mục 2 và 3) so 6 cấu hình, mỗi cấu hình 1 seed. Vòng 2 (mục 4) chạy lại 4 cấu hình chính với thêm 2 seed, và thử thêm 3 kiểu fusion. Vòng 2 sửa lại vài kết luận của vòng 1, nên đọc mục 4 trước nếu chỉ cần kết luận cuối.

## 1. Thiết lập

- **Model**: SigLIP2-so400m-patch16-384 (đóng băng) → Fusion → Projector (gộp 2×2 patch + MLP, 144 token mỗi ảnh) → Qwen3-1.7B có LoRA r=16 trên mọi lớp linear.
- **Train 2 bước**:
  - Alignment (A1, A2): chỉ train projector, 100K mẫu LLaVA-Pretrain, 1 epoch, lr 1e-3.
  - SFT (R1–R6): train projector, LoRA và fusion trên 21.097 cặp ảnh, 3 epoch. lr là 1e-4 cho projector và LoRA, 2e-4 cho fusion. Checkpoint được chọn theo val loss.
- **Dữ liệu test**: 1.171 cặp, gồm spot-the-diff 386, magicbrush 392, clevr-change 199, birds-to-words 128 và no-change 66.
- **Giải mã**: greedy, tối đa 160 token.
- **Các run**:

| Run | PE | Fusion | Khởi tạo từ |
|---|---|---|---|
| R1 | 1D RoPE | không | A1 |
| R2 | MRoPE-interleave, spatial reset | không | A2 |
| R3 | 1D RoPE | cross-attention | A1 |
| R4 | MRoPE-interleave, spatial reset | cross-attention | A2 |
| R5 | MRoPE-interleave, spatial reset | phép trừ (MLP(LN(f1−f2))) | A2 |
| R6 | MRoPE-interleave, không reset | cross-attention | A2 |
| Q0 | Qwen3-VL-2B zero-shot, làm mốc so sánh | | |

Fusion cập nhật đặc trưng của 2 ảnh theo công thức `f1' = f1 + gate·F(f1, f2)`, chạy đối xứng cho cả 2 ảnh. `gate` là một số vô hướng khởi tạo bằng 0, nên lúc bắt đầu SFT model y hệt bản không có fusion.

R7 (MRoPE gốc + cross-attention) có trong code nhưng chưa chạy.

## 2. Kết quả chính

| Run | BLEU-4 | METEOR | ROUGE-L | CIDEr | CIDEr 95% CI | NC recall | NC báo nhầm |
|---|---|---|---|---|---|---|---|
| R1 | 29.37 | 26.97 | 54.81 | **201.9** | [188.0, 216.0] | 87.9 | 0.00 |
| R2 | 29.50 | 27.00 | 54.30 | 193.3 | [180.3, 207.6] | 87.9 | 0.36 |
| R3 | 29.62 | 26.94 | 54.67 | 198.2 | [184.3, 212.0] | **89.4** | 0.00 |
| R4 | 29.04 | 26.81 | 53.69 | 185.6 | [172.6, 199.4] | 86.4 | 0.00 |
| R5 | **30.55** | **27.60** | **55.38** | 199.7 | [186.4, 213.5] | 84.8 | 0.09 |
| R6 | 29.37 | 27.08 | 54.25 | 188.7 | [176.0, 201.9] | 87.9 | 0.18 |
| Q0 | 11.13 | 16.56 | 25.13 | 31.2 | | 100.0 | 52.76 |

CIDEr theo từng nguồn:

| Run | spot-the-diff | magicbrush | clevr-change | birds-to-words | 4 nguồn có thay đổi, gộp lại |
|---|---|---|---|---|---|
| R1 | 164.0 | **236.1** | 193.9 | 56.7 | 200.1 |
| R2 | 160.4 | 220.2 | 188.0 | 57.1 | 192.6 |
| R3 | 161.0 | 234.1 | 199.4 | **57.6** | 198.7 |
| R4 | 158.3 | 209.5 | 172.0 | 54.7 | 184.8 |
| R5 | **164.7** | 234.1 | **207.3** | 50.7 | **201.5** |
| R6 | 158.2 | 216.2 | 188.5 | 49.4 | 188.7 |

Cột cuối tính CIDEr từng mẫu với IDF lấy trên cả tập test, rồi bỏ 66 mẫu no-change ra. Lý do bỏ nằm ở mục 3.6.

Khoảng tin cậy và các so sánh cặp dưới đây dùng paired bootstrap trên CIDEr từng mẫu, 5000 lần lấy mẫu lại. Script nằm ở `vlm/scripts/bootstrap_cider.py`.

| So sánh | Chênh CIDEr | 95% CI | Kết luận |
|---|---|---|---|
| R1 − R2 (1D so với MRoPE, không fusion) | +8.6 | [−2.2, +18.8] | chưa chắc chắn (p≈0.06) |
| R3 − R4 (1D so với MRoPE, có xattn) | +12.6 | [+2.7, +22.2] | 1D tốt hơn |
| R2 − R4 (bỏ xattn, MRoPE) | +7.7 | [+0.7, +15.0] | xattn làm kém đi |
| R1 − R3 (bỏ xattn, 1D) | +3.7 | [−3.2, +10.5] | không khác |
| R5 − R4 (trừ so với xattn, MRoPE) | +14.1 | [+6.0, +22.1] | phép trừ tốt hơn |
| R5 − R2 (trừ so với không fusion, MRoPE) | +6.4 | [−1.1, +13.9] | chưa chắc chắn (p≈0.05) |
| R6 − R4 (không reset so với có reset) | +3.1 | [−4.5, +10.7] | không khác |
| R1 − R5 | +2.2 | [−8.4, +13.1] | không khác |

## 3. Nhận xét

### 3.1. Fine-tune hơn hẳn zero-shot

Cả 6 run đều đạt CIDEr khoảng 186–202, trong khi Qwen3-VL-2B zero-shot chỉ đạt 31. Có hai lý do.

- Q0 hay trả lời "The two images are identical": nó nói vậy ở 583 trên 1.105 cặp có thay đổi (52.8%), gồm 247/386 cặp spot-the-diff, 232/392 cặp magicbrush và 103/199 cặp clevr-change. Các thay đổi trong những bộ này thường nhỏ, như một người đi bộ, một vật bị sửa, hay một khối đổi chất liệu, và model zero-shot không thấy chúng. Đổi lại, Q0 đạt recall 100% trên cặp no-change, vì nó nghiêng hẳn về câu "không khác".
- Văn phong không khớp. Q0 viết câu dài kiểu "The primary alteration between the two images is...", còn câu tham chiếu ngắn và theo khuôn. Ở birds-to-words, Q0 mô tả khá hợp lý nhưng CIDEr vẫn thấp (24.7). Vì vậy con số 31 vừa phản ánh việc Q0 không thấy thay đổi, vừa phản ánh việc nó chưa học văn phong của tập dữ liệu.

Kết luận: với khoảng 21K cặp ảnh và LoRA, một model 1.7B tự ghép có thể vượt xa một VLM 2B đa dụng chưa fine-tune trên bài toán này.

### 3.2. MRoPE chưa giúp gì, có lúc còn kém hơn 1D RoPE

Vòng 2 xác nhận kết luận này với 3 seed, và còn thấy MRoPE làm model kém nhận ra cặp ảnh giống nhau (mục 4.3).

- Không có fusion: R2 (MRoPE) thấp hơn R1 (1D) 8.6 CIDEr. Chênh lệch này chưa đủ chắc về mặt thống kê.
- Có xattn: R4 thấp hơn R3 12.6 CIDEr, và lần này khoảng tin cậy không chứa 0.
- Phần bị kéo xuống nhiều nhất là magicbrush (236 → 220 khi không có fusion, 234 → 209 khi có xattn) và clevr-change khi có xattn (199 → 172).
- Bật hay tắt spatial reset (R6 so với R4) không tạo khác biệt rõ.

Bước alignment không phải nguyên nhân: loss cuối của A1 (1D) và A2 (MRoPE) gần như bằng nhau, 2.72–2.75 so với 2.73–2.77.

Giả thuyết: Qwen3-1.7B là model chỉ có chữ, được pretrain với RoPE 1D. MRoPE-interleave chia lại các tần số quay cho 3 trục (t, h, w) và nén vị trí của token ảnh. Nhờ vậy, phần chữ phía sau ảnh nằm ở vị trí khác hẳn lúc pretrain. LLM phải thích nghi với cách mã hoá vị trí mới này chỉ bằng LoRA r=16 trong 3 epoch. Các model như Qwen2-VL dùng MRoPE ngay từ lúc pretrain đa phương thức với rất nhiều dữ liệu, nên mới hưởng được lợi ích của nó. Ở quy mô dữ liệu của bài này, cái giá phải thích nghi lớn hơn phần lợi từ thông tin vị trí 2D.

### 3.3. Fusion cross-attention gần như không được dùng

Vòng 2 cho thấy nguyên nhân là gate khởi tạo bằng 0: khởi tạo gate bằng 0.1 (R9) thì gate dừng ở 0.07 và CIDEr ngang các fusion khác (mục 4.6).

- `gate` của xattn chỉ đi từ 0 tới khoảng −0.003 sau 3 epoch, ở cả R3, R4 và R6.
- R3 và R1 có cùng khởi tạo và cùng seed. Chúng sinh ra câu giống hệt nhau ở 497/1.171 mẫu (42%), trong khi R1 và R2 chỉ trùng 289 mẫu. CIDEr của R3 và R1 cũng không khác nhau có ý nghĩa.
- Với MRoPE, thêm xattn (R4) còn làm kém đi so với R2.

Cần nói rõ: `gate` nhỏ không chứng minh được phần đóng góp của fusion là nhỏ, vì độ lớn của `F(f1, f2)` không bị chặn. Muốn khẳng định thì phải đo tỉ lệ ‖gate·F‖ / ‖f‖ trên vài batch thật. Tuy vậy, cả độ trùng câu lẫn điểm số đều cho thấy nhánh này không thêm được gì.

Lý do có thể là lúc khởi tạo, cross-attention trả về gần như trung bình của các patch ảnh kia. Thông tin đó ít liên quan tới chỗ khác nhau, nên gradient đẩy `gate` ra khỏi 0 rất yếu. Mặt khác, LLM vốn đã thấy cả 288 token của 2 ảnh và tự so sánh được qua self-attention, nên nhánh xattn bị thừa.

### 3.4. Fusion bằng phép trừ có ích với ảnh thẳng hàng

Vòng 2 sửa lại: trung bình 3 seed thì R5 chỉ ngang R1 (194.3 so với 194.7), không hơn. Phần lợi ở clevr-change và phần thiệt ở birds-to-words thì lặp lại đúng ở cả 3 seed (mục 4.4).

- `gate` của phép trừ mở ra lớn hơn khoảng 10 lần, tới −0.033. Dấu của gate không quan trọng, vì MLP phía sau có thể tự đổi dấu.
- R5 có BLEU-4, METEOR và ROUGE-L cao nhất. Nếu bỏ 66 mẫu no-change ra, R5 cũng có CIDEr cao nhất (201.5).
- Trong nhóm MRoPE, R5 hơn R4 14.1 CIDEr một cách chắc chắn, và hơn R2 6.4 CIDEr với p≈0.05.
- R5 mạnh nhất ở clevr-change (207, so với 172–199 ở các run khác) và spot-the-diff (164.7). Đây là hai bộ có ảnh gần như thẳng hàng: cùng cảnh, cùng góc máy, chỉ một vài vật thay đổi. Hiệu đặc trưng `f1 − f2` của từng patch làm nổi chỗ thay đổi một cách trực tiếp.
- Ngược lại, R5 kém ở birds-to-words (50.7, so với 57 ở R1–R3). Hai ảnh ở bộ này là hai con chim khác nhau, khác tư thế và khác vị trí. Trừ đặc trưng theo từng patch ở cùng toạ độ thì không có ý nghĩa, thậm chí gây nhiễu.

Phép trừ là cách duy nhất trong các fusion đã thử mà model thật sự dùng tới. Nó cũng gần bù được phần thiệt của MRoPE: R5 bằng R1 trong phạm vi sai số.

### 3.5. Nhận biết cặp không có thay đổi

- Báo nhầm gần như bằng 0: nhiều nhất là 4/1.105 cặp có thay đổi bị nói là "không khác" (R2).
- Recall trên cặp no-change là 85–89%, tức model bịa ra thay đổi ở 7–10 trên 66 cặp giống nhau.
- Các mẫu bị bỏ sót lặp lại ở mọi run (00005, 00010, 00018, 00022, 00033, 00052, 00057, 00060). Câu bịa ra thì theo đúng văn phong của từng nguồn, ví dụ "In the second image, the man is bald." (kiểu magicbrush) hay "The tiny cyan rubber block ... changed its location." (kiểu clevr). Đây là các cặp được tạo bằng cách biến đổi nhẹ một ảnh, như cắt khung hay đổi độ sáng, nên model dễ nhầm là có thay đổi thật. Với clevr, góc máy lệch nhẹ là chuyện bình thường, nên càng khó phân biệt.
- Tập này chỉ có 66 mẫu, nên mỗi mẫu tương đương 1.5 điểm recall. Chênh lệch recall giữa các run (84.8–89.4) chỉ là 1–3 mẫu và không có ý nghĩa. Vòng 2 thì thấy một chênh lệch lớn hơn nhiều giữa 1D và MRoPE (mục 4.3).

Model đang nghiêng về phía nói "có thay đổi". Đây là hướng an toàn cho bài toán, nhưng vẫn có khoảng 12% cặp giống nhau bị bịa.

### 3.6. Cột CIDEr no-change không dùng được để so sánh

Câu tham chiếu của 66 mẫu no-change chỉ gồm 5 câu mẫu cố định, gán ngẫu nhiên cho từng mẫu. Model nào cũng học cả 5 câu, và việc chọn trúng câu nào là may rủi: chỉ 9–13/66 mẫu trùng đúng câu tham chiếu. Ngoài ra, CIDEr tính IDF trên chính tập con 66 câu gần giống nhau này, nên rất bất ổn.

Vì vậy, khoảng cách 201.6 (R1) so với 142.0 (R5) ở cột này không nói gì về khả năng nhận biết cặp không đổi. Nó cũng kéo lệch CIDEr tổng. Bỏ tập này ra thì thứ tự là R5 > R1 > R3 > R2 > R6 > R4. Để đánh giá no-change, nên dùng NC recall và tỉ lệ báo nhầm thay cho CIDEr.

### 3.7. Độ khó của từng nguồn

- **magicbrush** dễ nhất (CIDEr 210–236). Câu tham chiếu ngắn (trung bình 10.6 từ) và chỉ có một chỗ sửa.
- **clevr-change** (172–207): model thường đúng loại thay đổi nhưng hay sai thuộc tính hoặc vật làm mốc, ví dụ "on the left side of the tiny blue shiny thing".
- **spot-the-diff** (158–165): câu tham chiếu hay liệt kê nhiều khác biệt (trung bình 22.9 từ), còn model thường chỉ nói một ý.
- **birds-to-words** khó nhất (49–58). Câu tham chiếu dài (41.7 từ) và so sánh nhiều thuộc tính chi tiết của hai con chim khác nhau. Model hay sinh câu chung chung như "The first bird has a black beak..." và lặp cấu trúc.

Độ dài câu trả lời của các run fine-tune khá ổn định: trung bình 17–18 từ, so với 19.4 từ ở câu tham chiếu.

### 3.8. Quá trình train

- Mọi run đều có val loss thấp nhất ở epoch 2 (0.972–0.985) và tăng lại ở epoch 3 (0.988–0.994), trong khi train loss vẫn giảm xuống khoảng 0.74. Model bắt đầu overfit nhẹ. Tuy vậy, cắt hẳn còn 2 epoch lại cho kết quả kém hơn (mục 4.5).
- Val loss của R5 thấp nhất (0.9723), khớp với kết quả test.
- VRAM dùng 6.4–7.1 GB, thấp hơn nhiều so với giới hạn 16 GB. Mỗi run SFT mất khoảng 1.5–2.3 giờ trên RTX 4090.
- Cột gate trong bảng tổng hợp lấy giá trị cuối epoch 3, còn `best.pt` là của epoch 2. Hai giá trị chỉ chênh ở chữ số thứ tư, ví dụ R5 là −0.0322 ở epoch 2 và −0.0334 ở epoch 3.

## 4. Vòng 2: lặp seed và fusion mới

### 4.1. Chạy gì

| Run | PE | Fusion | Seed | Epoch |
|---|---|---|---|---|
| R1s1, R1s2 | 1D | không | 1, 2 | 2 |
| R2s1, R2s2 | MRoPE-I reset | không | 1, 2 | 2 |
| R5s1, R5s2 | MRoPE-I reset | trừ | 1, 2 | 2 |
| R8 | 1D | trừ | 42 | 3 |
| R8s1, R8s2 | 1D | trừ | 1, 2 | 2 |
| R9 | 1D | xattn, gate khởi tạo 0.1 | 1 | 2 |
| R10 | 1D | subcat: `MLP(LN([f1; f1−f2]))` | 1 | 2 |

R8 seed 42 chạy đúng quy trình vòng 1 (3 epoch, lấy checkpoint epoch 2), nên so thẳng được với R1–R6. Các run seed 1 và 2 chỉ train 2 epoch. Hai quy trình này cho kết quả lệch nhau (mục 4.5), nên t chỉ so các cấu hình trong cùng một quy trình, rồi lấy trung bình 3 seed.

Vòng 2 train với `--bs 4 --accum 4 --no_gc` (batch hiệu dụng vẫn 16 như vòng 1), dùng 12.1–12.6 GB VRAM. Mỗi run 2 epoch mất 35–47 phút, R8 3 epoch mất 93 phút.

Mọi số CIDEr trong mục này là CIDEr chỉ trên 1.105 cặp có thay đổi, vì CIDEr trên cặp no-change không dùng được (mục 3.6).

### 4.2. Kết quả theo seed

| Cấu hình | Seed 42 (3 ep) | Seed 1 | Seed 2 | Trung bình 3 seed |
|---|---|---|---|---|
| R1: 1D, không fusion | 199.3 | 189.9 | 194.8 | 194.7 |
| R2: MRoPE, không fusion | 191.8 | 188.7 | 189.0 | 189.8 |
| R5: MRoPE + trừ | 200.7 | 192.8 | 189.5 | 194.3 |
| R8: 1D + trừ | 200.1 | 196.3 | 194.8 | **197.1** |
| R9: 1D + xattn, gate0 = 0.1 | | 196.7 | | |
| R10: 1D + subcat | | 198.0 | | |

Chỉ đổi seed, R1 đã dao động từ 189.9 đến 199.3, gần 10 điểm. Con số này bằng hoặc lớn hơn phần lớn chênh lệch giữa các cấu hình. Khoảng tin cậy bootstrap ở mục 2 chỉ tính độ biến động của tập test, nên nó làm các chênh lệch trông chắc hơn thực tế. Ví dụ, vòng 1 thấy R5 hơn R1 ở CIDEr bỏ no-change. Trung bình 3 seed thì hai cấu hình này ngang nhau.

Paired bootstrap trong cùng seed 1 (`server_work/bootstrap_round2.txt`):

| So sánh | Chênh | 95% CI |
|---|---|---|
| R8s1 − R1s1 | +6.5 | [+0.3, +12.7] |
| R10 − R1s1 | +8.1 | [+0.1, +16.3] |
| R9 − R1s1 | +6.8 | [+0.1, +13.7] |
| R5s1 − R1s1 | +2.9 | [−6.4, +12.3] |
| R10 − R8s1 | +1.7 | [−5.2, +8.6] |
| R9 − R8s1 | +0.4 | [−6.2, +7.2] |

Ba kiểu fusion trên nền 1D đều thắng R1s1 có ý nghĩa, nhưng không phân biệt được với nhau. Seed 1 cũng là seed tệ nhất của R1, nên phần thắng này có thể bị phóng đại.

### 4.3. MRoPE làm model kém nhận ra cặp giống nhau

Về CIDEr, 1D hơn MRoPE ở cả 3 seed khi không có fusion (+7.6, +1.3, +5.8), trung bình +4.9. Có phép trừ thì 1D hơn ở 2 seed, hoà ở seed còn lại (−0.6, +3.5, +5.3).

Khác biệt rõ hơn nằm ở NC recall (số cặp no-change được nhận ra đúng, trên 66):

| Cấu hình | Seed 42 | Seed 1 | Seed 2 | Báo nhầm (trên 1.105) |
|---|---|---|---|---|
| R1: 1D | 58 | 59 | 58 | 0, 0, 2 |
| R8: 1D + trừ | 62 | 57 | 58 | 1, 1, 2 |
| R2: MRoPE | 58 | 53 | 47 | 4, 4, 6 |
| R5: MRoPE + trừ | 56 | 52 | 49 | 1, 0, 6 |

Cả 6 run 1D nhận đúng từ 57 cặp trở lên. 5 trên 6 run MRoPE nhận đúng từ 56 trở xuống, thấp nhất là 47 (71%). MRoPE cũng hay nói nhầm cặp có thay đổi là "giống nhau" hơn. Với 66 mẫu thì từng con số còn dao động nhiều, nhưng hướng nhất quán qua cả 3 seed.

Giải thích hợp lý: MRoPE reset đánh lại vị trí từ đầu cho mỗi ảnh, nên token của ảnh 1 và ảnh 2 mang cùng một dãy vị trí 2D. Model khó biết token nào thuộc ảnh nào, và muốn khẳng định hai ảnh giống nhau thì phải so được từng phần của chúng.

### 4.4. Phép trừ: lợi ở clevr, thiệt ở birds, và phụ thuộc PE

Chênh lệch CIDEr theo nguồn, ghi lần lượt seed 42 / 1 / 2:

| So sánh | spot-the-diff | magicbrush | clevr-change | birds-to-words |
|---|---|---|---|---|
| R5 − R2 (thêm trừ, MRoPE) | +4.2 / +2.0 / −3.7 | +13.9 / +3.8 / +0.4 | **+19.3 / +15.7 / +15.7** | **−6.4 / −8.4 / −5.2** |
| R8 − R1 (thêm trừ, 1D) | −2.8 / −0.7 / −5.0 | +3.6 / +15.5 / +1.9 | +3.8 / −0.5 / +5.7 | −5.1 / +3.6 / −0.7 |
| R1 − R2 (1D thay MRoPE) | +3.5 / +4.6 / −1.3 | +15.9 / −2.6 / +20.1 | +5.9 / +8.1 / +2.5 | −0.5 / −5.8 / −7.4 |

- Trên nền MRoPE, phép trừ tăng clevr-change khoảng 16–19 điểm và giảm birds-to-words khoảng 5–8 điểm, đều ở cả 3 seed. Đây là kết quả chắc nhất trong cả đề tài, và khớp với giả thuyết ở mục 3.4.
- Trên nền 1D thì hai hiệu ứng này yếu hẳn và không nhất quán. Có lẽ khi vị trí 2D của hai ảnh trùng nhau, model khó tự so từng patch, nên tín hiệu `f1 − f2` có giá trị hơn. Với 1D, hai ảnh nằm ở hai đoạn vị trí khác nhau và LLM tự so qua self-attention được phần nào.
- R5 có clevr-change trung bình cao nhất (200.7), hơn R8 khoảng 8 điểm ở cả 3 seed. Nếu chỉ quan tâm ảnh thẳng hàng kiểu clevr thì MRoPE + trừ là tốt nhất.
- 1D hơn MRoPE chủ yếu ở magicbrush và clevr. Riêng birds-to-words, MRoPE lại nhỉnh hơn ở 2 trên 3 seed.

### 4.5. Train 2 epoch kém hơn lấy epoch 2 của lịch 3 epoch

Ở cả 4 cấu hình, seed 42 (3 epoch) cao hơn seed 1 và 2 (2 epoch) khoảng 5–8 CIDEr. Lúc đầu t nghĩ seed 42 chỉ là may, nhưng val loss cho thấy không phải:

| | Val loss tốt nhất |
|---|---|
| Lịch 3 epoch, checkpoint epoch 2 (R1–R6, R8) | 0.970–0.985 |
| Lịch 2 epoch, checkpoint epoch 2 (seed 1, 2) | 0.982–0.992 |

R8 seed 42 dùng batch và cách train của vòng 2 nhưng lịch 3 epoch, và đạt val loss 0.9703, thấp nhất trong mọi run. Vậy phần chênh đến từ lịch learning rate chứ không phải từ seed hay batch size. Với lịch 3 epoch, lr cosine giảm chậm hơn, nên tới hết epoch 2 model được train với lr cao hơn và học được nhiều hơn. Gợi ý "cắt còn 2 epoch" ở vòng 1 là sai. Cách đúng là giữ lịch 3 epoch và chọn checkpoint epoch 2, hoặc thử lịch 2 epoch với lr cao hơn.

### 4.6. Fusion mới

- **R9 (xattn, gate khởi tạo 0.1)**: gate giảm từ 0.1 xuống 0.0715 rồi dừng, không về 0. Với gate khởi tạo bằng 0 ở vòng 1, gate xattn kẹt ở −0.003. Vậy vấn đề ở vòng 1 là gradient lúc gate bằng 0 quá yếu, chứ không phải model không cần xattn. CIDEr của R9 (196.7) ngang R8s1.
- **R10 (subcat)**: ghép `[f1; f1−f2]` thay vì chỉ dùng hiệu. CIDEr 198.0, cao nhất trong seed 1, magicbrush cao nhất mọi run (243.6). birds-to-words (54.7) cao hơn R8s1 (48.5), khớp với ý định giữ lại đặc trưng gốc cho các cặp không thẳng hàng. Nhưng mới có 1 seed, và chênh với R8s1 (+1.7) nằm trong sai số.
- Gate của phép trừ dừng quanh |0.03| ở mọi seed, có seed âm có seed dương. Dấu không có ý nghĩa vì MLP phía sau tự đổi dấu được.

Phép đo ‖gate·F‖ / ‖f‖ (`scripts/gate_norm.py`) không chạy được vì lúc đó GPU bị tiến trình khác chiếm, và quyết định bỏ qua. Vì vậy chưa biết fusion thật sự làm đổi đặc trưng ảnh bao nhiêu.

## 5. Hạn chế

- Vòng 2 có 3 seed cho R1, R2, R5, R8, nhưng seed 42 dùng lịch 3 epoch còn seed 1, 2 dùng lịch 2 epoch. Nên trung bình 3 seed trộn 2 quy trình. So sánh cặp thì vẫn công bằng, vì cả 4 cấu hình đều chịu cùng cách trộn đó.
- R3, R4, R6, R9, R10 chỉ có 1 seed. Seed riêng đã làm CIDEr dao động tới khoảng 10 điểm, nên chênh lệch dưới mức đó của các run 1 seed chưa kết luận được.
- Tập no-change chỉ có 66 mẫu, nên NC recall còn thô.
- Chỉ có 1 câu tham chiếu cho mỗi mẫu, nên CIDEr phạt nặng những câu đúng ý nhưng khác chữ (xem ví dụ birds-to-words của Q0).
- Checkpoint được chọn theo val loss, không theo CIDEr trên val.
- Chưa chạy R7 (MRoPE gốc), nên chưa biết kiểu MRoPE không interleave có khác không.
- Chưa đo ‖gate·F‖ / ‖f‖.

## 6. Hướng tiếp theo

1. Chạy thêm seed cho R9 và R10 theo lịch 3 epoch. Đây là hai fusion triển vọng nhất nhưng mới có 1 seed.
2. Thử MRoPE không reset hoặc thêm một độ lệch vị trí giữa hai ảnh, để xem vấn đề NC recall có đúng do hai ảnh trùng vị trí không.
3. Thử lịch 2 epoch với lr cao hơn, xem có bằng lịch 3 epoch mà tiết kiệm 1/3 thời gian không.
4. Thử subcat trên nền MRoPE: có thể giữ được phần lợi ở clevr mà không mất birds-to-words.
5. Tăng số mẫu no-change trong tập test để NC recall đáng tin hơn.

## 7. Kết luận

- Model SigLIP2 + Qwen3-1.7B + LoRA fine-tune trên khoảng 21K cặp ảnh đạt CIDEr khoảng 190–200 trên cặp có thay đổi, hơn rất xa Qwen3-VL-2B zero-shot (26 trên cùng tập). Nó gần như không bao giờ nói nhầm "không khác".
- Cấu hình tốt nhất là 1D RoPE cộng một fusion nhẹ: R8 (1D + trừ) có CIDEr trung bình 3 seed cao nhất (197.1) và NC recall cao nhất (89%). Chọn trừ, subcat hay xattn có gate khởi tạo khác 0 thì chưa thấy khác biệt.
- MRoPE-interleave với spatial reset không có lợi cho bài toán hai ảnh. CIDEr thấp hơn hoặc bằng, và model kém nhận ra hai ảnh giống nhau rõ rệt (NC recall khoảng 79% so với 88–89%).
- Phép trừ giúp clevr-change và hại birds-to-words rất nhất quán khi dùng với MRoPE, nhưng yếu hẳn khi dùng với 1D.
- Seed làm CIDEr dao động tới khoảng 10 điểm, nên cần ít nhất 2–3 seed trước khi kết luận. Một số kết luận của vòng 1 đã bị đảo khi thêm seed.
- Giữ lịch 3 epoch và lấy checkpoint epoch 2, đừng cắt còn 2 epoch.
