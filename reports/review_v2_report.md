# review_v2: nhập bảng trả về, độ nhạy v2, mã hóa ghi chú (v1.1-results)

> **ĐỘ NHẠY, KHÔNG PHẢI KẾT QUẢ CHÍNH.** Nguồn nhãn của bảng trả về là `source=ai_suggested`, **không phải nhãn người gán lại** (D30). v1 (E-main, 217 pha) vẫn là kết quả chính; nhãn chính không đổi. Mã hóa ghi chú ở mục 4 là **khám phá**.

Bảng thô của báo cáo này: `reports/review_v2/` (chỉ số đếm và metric tổng hợp, không có id). Sinh bằng `python scripts/eval_review_v2.py --filled <sheet> --source ai_suggested --out outputs/3.5b_v2/run1` (cây sạch `f111b9e`) rồi `python scripts/review_v2_report.py --run outputs/3.5b_v2/run1 --out reports/review_v2`.

## 1. Nhập

- File: `data/annotations/review_v2/returned/sheet_AI_goi_y (1).csv` (gitignore). Đặt thuộc tính chỉ đọc, không sửa. sha256 `5e4bc2400624e2383533e92b8df78c34f689f8b2c005addfffebe7d8c2c3d6e9`, ghi ở `configs/annotations_manifest_3.5b.yaml` mục `review_v2_returned`. Tên file khác tên trong yêu cầu (`sheet_AI_goi_y_1.csv`).
- Id ẩn danh `Rxxxx` được ghép sang possession bằng khóa `data/annotations/review_v2_key/review_v2_key.csv` (sha256 trùng manifest của gói). Khóa và id không xuất hiện trong output hay báo cáo.
- Ô `label` trống là **thiếu**, không phải `unclear`. Pha thiếu giữ nhãn v1 trong bảng v2 và được log `status=missing`. Cả hai pha thiếu là hai pha không dựng được quỹ đạo; cả hai nằm ngoài mọi tập đánh giá.
- **Nguồn nhãn: `ai_suggested`.** Tên file ghi "AI gợi ý", và ghi chú có mức độ tin ("Độ tin thấp", "Độ tin vừa"). Yêu cầu ghi `source=human`, nhưng trong repo không có bằng chứng người đã gán hoặc duyệt từng dòng. Cột `source` nằm trong log thay đổi và cột `review_v2_source` nằm trong `stage2_labels_v2.parquet`. Nếu A và B xác nhận đã duyệt từng dòng, chỉ cần dựng lại với `--source human`; số ở báo cáo này không đổi.

| | Số pha |
|---|---|
| Bảng trả về | 36 |
| Có nhãn | 34 |
| Thiếu (ô trống) | 2 |
| Nhãn v2 `unclear` | 24 |
| Nhãn v2 thuộc 4 chiến thuật | 10 |
| Khớp pipeline | 11 |
| Trong E-main v1 | 7 |
| Trong E-main v2 | 8 |

## 2. Thay đổi nhãn so với bảng 300 (v1 × v2)

Hàng là nhãn v1 (bảng 300 sau rà chéo), cột là nhãn v2; "thiếu" là ô trống. Trên 34 pha có nhãn: 14 đổi, 20 giữ nguyên.

**Cả 36 pha:**

| v1 \ v2 | pick_and_roll | isolation | motion_offense | fast_break | unclear | thiếu | Tổng |
|---|---|---|---|---|---|---|---|
| pick_and_roll | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| isolation | 0 | 7 | 0 | 0 | 7 | 1 | 15 |
| motion_offense | 0 | 0 | 0 | 0 | 2 | 0 | 2 |
| fast_break | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| unclear | 1 | 2 | 0 | 0 | 13 | 1 | 17 |

**11 pha khớp pipeline** (chỉ những pha này có thể đổi metric):

| v1 \ v2 | pick_and_roll | isolation | motion_offense | fast_break | unclear | thiếu | Tổng |
|---|---|---|---|---|---|---|---|
| isolation | 0 | 6 | 0 | 0 | 0 | 0 | 6 |
| motion_offense | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| unclear | 0 | 2 | 0 | 0 | 2 | 0 | 4 |

- Nửa B đổi theo hướng `unclear`: 7 isolation, 2 motion_offense, 1 pick_and_roll, 1 fast_break thành `unclear`. Nửa A có 2 pha `unclear` thành isolation và 1 pha `unclear` thành pick_and_roll.
- Trong 11 pha khớp pipeline: 3 đổi. E-main mất 1 pha (motion_offense → `unclear`) và thêm 2 pha (`unclear` → isolation), nên E-main v2 có 218 pha.

## 3. Metric v2 so với v1 (từ 23 file dự đoán đã khóa, không gọi model)

v1 tái lập đúng M4 E-main đã khóa (0,491; kiểm tra trong `labels_v2.py score`). Macro-F1 4 lớp, trung bình seed:

| Model | E-main v1 | E-main v2 | F1 isolation v1 | F1 isolation v2 |
|---|---|---|---|---|
| M2 xgboost T-only | 0,351 | 0,363 | 0,164 | 0,207 |
| M3 luật weak | 0,331 | 0,341 | 0,136 | 0,170 |
| M4 xgboost all21 | 0,491 | 0,490 | 0,278 | 0,271 |
| M5 xgboost noncircular7 | 0,364 | 0,376 | 0,255 | 0,296 |
| M6 lstm resample32 | 0,390 | 0,389 | 0,245 | 0,236 |

| Tập | n | M4 v1 | M4 v2 | M3 v1 | M3 v2 |
|---|---|---|---|---|---|
| E-annA | 102 → 104 | 0,490 | 0,485 | 0,370 | 0,383 |
| E-annB | 115 → 114 | 0,497 | 0,502 | 0,300 | 0,302 |

M4 − M3 (bootstrap ghép cặp theo trận, CI 95%):

| Tập | v1 | v2 |
|---|---|---|
| E-main | +0,159 [0,070; 0,239] | +0,149 [0,067; 0,220] |
| E-annA | +0,120 [0,003; 0,226] | +0,102 [−0,012; 0,215] |
| E-annB | +0,197 [0,076; 0,320] | +0,200 [0,079; 0,321] |

- Trên E-main, M4 gần như không đổi; M3 tăng nhẹ. Khoảng cách M4 − M3 thu hẹp nhưng CI vẫn trên 0.
- Ở E-annA v2, CI của M4 − M3 chứa 0. Thay đổi này đến từ 3 pha, nên chỉ là độ nhạy.
- v2 dùng nhãn `ai_suggested`. Số ở mục này không thay số v1 ở `paper/tables/table_human_eval.md`.

## 4. Mã hóa ghi chú (KHÁM PHÁ)

Luật từ khóa do Claude viết sau khi đọc 36 ghi chú (`scripts/review_v2_report.py`, có test). Luật đầu tiên khớp được áp dụng:
1. nhãn thuộc 4 chiến thuật → có chiến thuật;
2. ô trống, "lỗi", "không thấy bóng", "không dựng được" → lỗi dữ liệu;
3. "ném phạt" → ném phạt;
4. "biên", "bóng chết" → ném biên / bóng chết;
5. "bật bảng", "tranh bóng", "putback" → tranh bóng bật bảng;
6. còn lại → chưa xếp ("pha quá ngắn", "không có dứt điểm", "phòng thủ còn ở sân bên kia").

"Không phải possession có tổ chức" = ném biên/bóng chết + ném phạt + tranh bóng bật bảng + lỗi dữ liệu (cận dưới); cận trên cộng thêm nhóm chưa xếp.

| Tập | n | Có chiến thuật | Ném biên / bóng chết | Ném phạt | Bật bảng | Lỗi dữ liệu | Chưa xếp | Không có tổ chức (dưới) | Tỉ lệ dưới | Tỉ lệ trên |
|---|---|---|---|---|---|---|---|---|---|---|
| Cả 36 pha | 36 | 10 | 11 | 4 | 4 | 3 | 4 | 22 | 61,1% | 72,2% |
| 34 pha có nhãn | 34 | 10 | 11 | 4 | 4 | 1 | 4 | 20 | 58,8% | 70,6% |
| Khớp pipeline | 11 | 8 | 0 | 0 | 1 | 0 | 2 | 1 | 9,1% | 27,3% |
| Không khớp pipeline | 25 | 2 | 11 | 4 | 3 | 3 | 2 | 21 | 84,0% | 92,0% |
| E-main v1 | 7 | 6 | 0 | 0 | 1 | 0 | 0 | 1 | 14,3% | 14,3% |

**Đưa vào phân tích lỗi phân đoạn:**
- Tiêu chí chọn 36 pha (`ball_x_start > 70`, `duration_sec < 6,5`) chủ yếu bắt các đoạn bóng chết của phân đoạn Stage 1: ném biên, ném phạt, tranh bóng bật bảng. Theo ghi chú, cận dưới 61,1% số pha không phải possession có tổ chức.
- Phân đoạn pipeline JSON (đoạn bóng sống liên tục) hầu như không chứa các đoạn này: không khớp pipeline 21/25 không có tổ chức, khớp pipeline 1/11. Điều này nhất quán với 3.4d: phần possession Stage 1 không khớp pipeline phần lớn là đoạn bóng chết.
- Trong E-main v1 chỉ có 1/7 pha không có tổ chức (tranh bóng bật bảng, v1 motion_offense). Ở mẫu này, lỗi phân đoạn của Stage 1 không đi vào tập đánh giá nhiều.
- Ghi chú do cùng nguồn `ai_suggested` viết, và luật mã hóa được viết sau khi đọc. Tỉ lệ ở đây chỉ mô tả mẫu 36 pha đã chọn theo tiêu chí, không ước lượng cho bảng 300.

## 5. Hạn chế

- **Nguồn nhãn không phải người (`ai_suggested`).** Bảng trả về có tên "AI gợi ý" và ghi chú kèm mức độ tin. Vì vậy v2 chỉ là độ nhạy của một bộ nhãn do AI đề xuất. v2 không thay nhãn chính, không thay metric v1, và không phải phép "làm sạch nhãn bởi A và B" đã đăng ký (Sửa đổi 3). `HUONG_DAN.md` yêu cầu A và B ngồi cùng nhau, không xem nhãn gợi ý. Nếu nhãn do AI đề xuất, quy trình này không được tuân theo, kể cả khi người có duyệt lại.
- Chỉ 11/36 pha khớp pipeline và 3 pha đổi nhãn trong tập đánh giá. v2 không đủ để nói gì về độ ổn định của metric ngoài 3 pha này.
- Mã hóa ghi chú là khám phá: một người mã hóa (Claude), luật viết sau khi đọc, không có độ tin cậy giữa người mã hóa.
- Hai pha thiếu nhãn không có quỹ đạo; chúng không ảnh hưởng metric.
