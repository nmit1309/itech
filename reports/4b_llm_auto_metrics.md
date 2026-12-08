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
Hai ô bối cảnh qua validator ở lần gọi đầu nhưng câu AI sai so với facts: C1 viết hiệu của motion offense với dấu dương (facts: âm) và đảo thứ tự hai nhóm; C2 nói fast break đạt quy tắc kết luận trong khi không lớp nào đạt. Validator của loại (ii) chỉ so trị tuyệt đối của số, không kiểm dấu hay trạng thái đạt. Vì vậy ô bối cảnh trên dashboard luôn hiện câu mẫu tất định, không dùng AI (D48). Các chỉ số ở trên vẫn tính theo lần sinh cache, như prereg.

## Hạn chế
- Model mở cỡ nhỏ, chỉ chạy CPU; kết quả gắn với digest model và `prompt_sha256` trong prereg.
- Năm pha dùng để chỉnh prompt nằm trong tập mục; vì vậy báo thêm phần không gồm chúng.
- Validator chỉ kiểm hình thức và con số; đúng nghĩa và dễ hiểu do A và B chấm (gói chấm, mục 4B-6).
