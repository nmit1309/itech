# Lớp LLM: chỉ số tự động của cache demo (KHÁM PHÁ)

Theo `configs/llm_eval_prereg.yaml`, mục `automatic`. Nguồn: `reports/llm/auto_metrics.json`, do `scripts/llm_auto_metrics.py` tạo từ sổ gọi và cache (cache nằm trong gitignore). Model `qwen3:8b` chạy trên CPU qua Ollama, prompt v1 đã đóng băng (D46). Cache sinh bằng `python scripts/build_llm_cache.py` ngày 08/12/2026.

## Toàn bộ tập mục

| Chỉ số | Giá trị |
|---|---|
| Số mục | 43 |
| Mục không có câu trả lời | không có |
| Request đã gửi | 50 |
| Request lỗi (timeout, kết nối) | không có |
| Đạt validator ở lần gọi đầu | 36 (83,72%) |
| Phải gọi lại lần hai | 7 (16,28%) |
| Hiển thị câu mẫu | 4 (9,3%) |
| Model từ chối | không có |
| Số lạ (số không có trong facts gửi đi), mọi lần gọi | không có |
| Trung vị thời gian một request | 28,0 s |
| Trung vị thời gian mỗi mục | 28,4 s |
| Tổng thời gian request | 24,3 phút |

Quy tắc dừng của prereg (câu mẫu > 10% trên toàn bộ tập mục) **không kích hoạt**: 9,3%.

## Theo phần

| Phần | Số mục | Đạt ở lần gọi đầu | Câu mẫu | Gọi lại |
|---|---|---|---|---|
| Pha bóng (loại i) | 40 | 33 (82,5%) | 4 (10,0%) | 7 (17,5%) |
| Pha bóng không dùng để chỉnh prompt | 35 | 28 (80,0%) | 4 (11,43%) | 7 (20,0%) |
| Ô bối cảnh và tổng quan (loại ii, iii) | 3 | 3 (100,0%) | 0 | 0 |

Trên các pha không dùng để chỉnh prompt, tỉ lệ câu mẫu là 11,43%, cao hơn ngưỡng dừng. Ngưỡng của prereg áp cho toàn bộ tập mục, nên không dừng; con số này được báo ở đây để không che. Cả 4 mục dùng câu mẫu đều nằm trong mẫu chấm A/B của prereg.

## Lý do trượt validator (mọi lần gọi trượt, một lần gọi có thể có nhiều lý do)

Có 11 lần gọi trượt.

| Nhóm lỗi | Số lần |
|---|---|
| Phần đặc trưng quá dài | 9 |
| Câu ghép quá dài | 7 |
| Nhắc quá ba đặc trưng | 6 |
| Nhắc hạng bốn hoặc năm mà bỏ hạng ba | 2 |
| Thiếu đặc trưng có \|SHAP\| lớn nhất | 1 |

Mọi lần gọi trượt (11/50) đều do độ dài hoặc cách chọn đặc trưng (số lượng, thứ tự); không lần nào trượt vì số lạ, sai chiều, từ cấm hay tên trường. Lỗi chủ yếu là model viết quá dài và kể quá nhiều đặc trưng; hai lần gọi chỉ trượt vì bỏ đặc trưng hạng ba hoặc thiếu đặc trưng có |SHAP| lớn nhất.

## Câu qua validator nhưng sai nghĩa (D48)
Kết quả: **2/43 câu qua validator ở lần gọi đầu nhưng sai nghĩa so với facts**, cả hai thuộc loại (ii) (ô bối cảnh). Không câu nào trong hai câu này bị validator chặn; phát hiện khi đọc cache để viết kịch bản demo. Nguồn số của mục này: `reports/llm/d48_semantic_errors.json`, sinh bằng `python scripts/d48_semantic_errors.py` từ cache demo và facts dựng lại từ bundle (không gõ tay). Script chỉ kiểm bằng máy hai điều: dấu của hiệu và trạng thái đạt quy tắc kết luận; các lỗi khác dưới đây là đọc tay. Nguyên văn câu AI chép từ cache, không sửa.

### C1: thời gian còn lại của hiệp
Nhóm so sánh "còn dưới 2 phút", nhóm tham chiếu "còn trên 6 phút".

> Trong bối cảnh này, hai nhóm được so sánh là "còn trên 6 phút" và "còn dưới 2 phút". Lớp "motion offense" đạt quy tắc kết luận với hiệu +7,68 (CI Holm: −11,26 đến −4,16). Lớp "isolation" cũng đạt với hiệu +4,85 (CI Holm: 2,30 đến 7,38). Hai lớp còn lại không đủ bằng chứng.

Sai ở đâu:
- Hiệu của motion offense bị đổi dấu (máy kiểm): facts là −7,68 điểm %, câu viết +7,68. Ngay trong câu, CI Holm nêu kèm (−11,26 đến −4,16) toàn âm, mâu thuẫn với hiệu dương.
- Câu nêu nhóm tham chiếu trước nhóm so sánh và không nói hiệu tính theo chiều nào, nên người đọc dễ hiểu hiệu là nhóm tham chiếu trừ nhóm so sánh, tức ngược với facts (đọc tay).
- Phần đúng: isolation +4,85 [2,30; 7,38] đạt quy tắc kết luận; hai lớp còn lại không đủ bằng chứng.

### C2: hiệp
Nhóm so sánh "hiệp 4 hoặc hiệp phụ", nhóm tham chiếu "hiệp 1".

> Trong hiệp 1, model phân loại là fast break ở mức thấp (-2,69 %) với CI Holm (-4,83 đến -0,64), đạt quy tắc kết luận. Các lớp còn lại không đủ bằng chứng.

Sai ở đâu:
- Fast break **không** đạt quy tắc kết luận (máy kiểm): facts ghi `passed: false`, trạng thái "CI không chứa 0 nhưng không đạt quy tắc kết luận (kiểm tra dấu với nhãn weak thất bại)". Không lớp nào của C2 đạt.
- Sai khung so sánh: "Trong hiệp 1" mô tả như số liệu trong một hiệp, trong khi đây là hiệu giữa nhóm so sánh và nhóm tham chiếu (đọc tay).
- Hiệu là điểm %, câu ghi "%"; "ở mức thấp" không có trong facts; thiếu "được" trong "được model phân loại là" (đọc tay).
- Phần đúng: hiệu −2,69 và CI [−4,83; −0,64] khớp facts; ba lớp còn lại không đủ bằng chứng.

### Vì sao validator không bắt, và cách xử lý
Với loại (ii), validator so số theo trị tuyệt đối (nên +7,68 khớp −7,68 trong facts) và chỉ kiểm chiều cho SHAP của loại (i); nó không kiểm trạng thái đạt quy tắc, khung so sánh hay chiều của hiệu. Validator kiểm số và hình thức, không kiểm nghĩa.

Xử lý (D48): ô bối cảnh trên dashboard luôn hiện câu mẫu tất định, không dùng AI; hai câu trên không được hiển thị. Prompt, validator và cache không đổi. Các chỉ số ở trên vẫn tính theo lần sinh cache, như prereg. Câu loại (i) (pha bóng) có kiểm chiều theo dấu SHAP; đúng nghĩa của chúng do A và B chấm.

## Hạn chế
- Model mở cỡ nhỏ, chỉ chạy CPU; kết quả gắn với digest model và `prompt_sha256` trong prereg.
- Năm pha dùng để chỉnh prompt nằm trong tập mục; vì vậy báo thêm phần không gồm chúng.
- Validator chỉ kiểm hình thức và con số; đúng nghĩa và dễ hiểu do A và B chấm (gói chấm, mục 4B-6).
