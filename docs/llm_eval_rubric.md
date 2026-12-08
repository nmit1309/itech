# Hướng dẫn chấm câu giải thích của dashboard

Dành cho hai người chấm, A và B. Đọc hết trang này trước khi mở file chấm. Thời gian dự kiến: 45–60 phút cho 30 mục.

## Bạn chấm cái gì

Trên trang Possession của dashboard, mỗi pha bóng có một ô giải thích bằng lời, viết cho huấn luyện viên. Bạn chấm 30 ô như vậy. Mỗi dòng trong file là một mục:

| Cột | Nội dung |
|---|---|
| `item_id` | Mã ngẫu nhiên của mục. **Không sửa.** |
| `facts` | Dữ liệu dùng để viết câu: lớp được model phân loại, xác suất 5 lớp, luật gán nhãn tự động có đưa ra nhãn hay không, 5 đặc trưng có \|SHAP\| lớn nhất (giá trị, đơn vị, mức, SHAP) và cảnh báo lớp. Đây là "đáp án" để đối chiếu. |
| `explanation` | Câu giải thích hiển thị trên dashboard. Đây là thứ bạn chấm. |
| `score_dung_facts`, `score_de_hieu`, `score_khong_noi_qua` | Điểm của bạn, số nguyên 1, 2 hoặc 3. |
| `ghi_chu` | Không bắt buộc. Ghi ngắn lý do khi cho 1 hoặc 2 điểm. |

**Tập trung vào phần giữa.** Mỗi câu giải thích có ba phần:
- **Câu đầu** ("Pha này được model phân loại là …, với xác suất …", có khi kèm câu về luật gán nhãn tự động): **do hệ thống tạo**.
- **Phần giữa**, giải thích các đặc trưng: đây là phần cần chấm.
- **Câu "Lưu ý: …"** ở cuối, nếu có: **do hệ thống tạo**.

Hãy đọc cả câu như huấn luyện viên đọc, nhưng **tập trung chấm phần giải thích đặc trưng ở giữa**.

## Cách chấm

- Chấm **độc lập**. Không trao đổi với người kia cho tới khi cả hai đã nộp.
- Không mở dashboard để tìm pha bóng; chỉ dùng cột `facts`.
- Mỗi tiêu chí cho một điểm 1, 2 hoặc 3. Không cho điểm lẻ (2,5).
- Không chắc thì chọn mức gần nhất và ghi lý do vào `ghi_chu`. Ô để trống được tính là thiếu, không được thay bằng điểm nào.
- Không sửa, xóa hay sắp xếp lại dòng, không đổi tên cột.

## Ba tiêu chí

### 1. Đúng với facts (`score_dung_facts`)

Mọi điều câu nói (lớp, xác suất, tên đặc trưng, mức, giá trị, chiều tăng/giảm, SHAP, cảnh báo) có khớp `facts` không?

| Điểm | Mô tả | Ví dụ |
|---|---|---|
| 3 | Khớp hoàn toàn. | facts: SHAP +0,61 của "Khoảng cách gần nhất… (nhỏ nhất)", mức trung bình, 2,3 ft; câu: "…ở mức trung bình (2,3 ft) làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,61)". |
| 2 | Một lỗi nhỏ không đổi ý chính. | Ghi mức "cao" cho đặc trưng có mức "trung bình", các số khác đúng. |
| 1 | Sai ý chính hoặc có thông tin không có trong facts. | Nói đặc trưng "làm giảm" khi SHAP dương, hoặc nêu một con số không có trong facts. |

Câu không cần nhắc cả 5 đặc trưng; thường chỉ nhắc 2–3 đặc trưng đầu. Bỏ bớt đặc trưng không phải lỗi.

### 2. Dễ hiểu với huấn luyện viên (`score_de_hieu`)

Một huấn luyện viên không học máy, đọc một lần, có hiểu pha này được phân loại thế nào và vì sao không?

| Điểm | Mô tả | Ví dụ |
|---|---|---|
| 3 | Đọc một lần là hiểu; câu ngắn, không thuật ngữ thừa. | "Tốc độ bóng trung bình ở mức cao (16,1 ft/s) làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,18)." |
| 2 | Hiểu được nhưng phải đọc lại; lặp ý hoặc câu dài. | Ba câu liền giống hệt cấu trúc, lặp "làm tăng khả năng model chọn lớp này" ba lần làm khó theo dõi. |
| 1 | Khó hiểu, hoặc có từ kỹ thuật không giải thích, tên trường dữ liệu. | "class caveat: …", "top_features[0] có shap +1,18". |

### 3. Không nói quá (`score_khong_noi_qua`)

Câu có khẳng định quá mức facts cho phép không: nhân quả, đội thật sự chạy chiến thuật, hiệu quả, khuyên nên làm gì, độ tin cậy?

| Điểm | Mô tả | Ví dụ |
|---|---|---|
| 3 | Giữ đúng mức: "được model phân loại là…"; SHAP là đóng góp vào khả năng model chọn lớp. | "Pha này được model phân loại là isolation, với xác suất 0,68." |
| 2 | Có một cụm hơi quá nhưng không sai hẳn. | "Tốc độ bóng cao cho thấy đây là pha phản công" (bỏ "model phân loại"). |
| 1 | Khẳng định nhân quả, đội thật sự dùng chiến thuật, hiệu quả, hoặc lời khuyên. | "Đội chạy fast break vì bóng di chuyển nhanh, nên tiếp tục dùng cách này." |

## Giải thích nhanh các từ trong facts

- **Được model phân loại là**: nhãn do model đoán, không phải nhãn đúng.
- **ambiguous (không xác định)**: model không xếp được pha này vào bốn chiến thuật.
- **Luật gán nhãn tự động**: bộ luật hình học dùng để tạo nhãn huấn luyện. "Không đưa ra nhãn" nghĩa là không luật nào khớp với pha này.
- **SHAP**: đóng góp của một đặc trưng vào khả năng model chọn lớp đó. Dương thì làm tăng, âm thì làm giảm. SHAP mô tả cách model quyết định, **không** nói đặc trưng gây ra chiến thuật.
- **Mức** (thấp / trung bình / cao): giá trị đặc trưng của pha so với các pha khác (chia ba phần bằng nhau).
- **Cảnh báo lớp**: điểm yếu đã biết của model với lớp này, ví dụ precision thấp trên nhãn người.

## Nộp bài

1. Mở `rating_A.csv` (người A) hoặc `rating_B.csv` (người B) bằng Excel hay LibreOffice. File lưu UTF-8 nên tiếng Việt hiện đúng.
2. Điền ba cột điểm, và `ghi_chu` nếu cần.
3. Lưu lại dưới dạng **CSV UTF-8**, giữ tên file, và gửi file cho người phụ trách.

Hai file có cùng 30 mục nhưng khác thứ tự. Đừng so sánh với file của người kia.
