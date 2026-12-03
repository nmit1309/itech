> **Báo cáo lịch sử, số chính thức ở numbers_registry.csv (v1.0-results).**

# Giai đoạn 4: Streamlit dashboard nhận diện chiến thuật (chỉ hiển thị, khám phá)

Ngày 03/12/2026. Bối cảnh: 3d đã dừng (`reports/3d-1_report.md`, commit `745e08c`). Dashboard không có ước lượng nào về kết quả possession; chỉ hiển thị chiến thuật model M4 nhận diện, kèm xác suất.

Chạy: `streamlit run app/streamlit_app.py`

## 0. Kiểm tra trước khi code
- Cây làm việc sạch ở `745e08c`.
- `sha256(outputs/3d/tactic_oof.parquet)` = `8ad0243f…cb355d3`, khớp `reports/3d1/output_sha256.txt`. Kiểm lại sau khi code xong: vẫn khớp. File chỉ được đọc; `crossfit_3d1.py` không chạy lại.

## 1. Nguồn dữ liệu
| Nguồn | Đọc gì | Ghi chú |
|---|---|---|
| `outputs/3d/tactic_oof.parquet` | toàn bộ 16 cột, 12089 dòng | sha256 kiểm mỗi lần nạp; schema kiểm (cột, số dòng, id duy nhất, xác suất trong [0, 1], tổng p5 và p4 bằng 1, `tactic` = argmax p4, `confidence` = max p4) |
| `data/real/possessions_index.csv` | chỉ 5 cột whitelist: `possession_id, quarter, game_clock_start, T, offense_team` | `pd.read_csv(usecols=...)`; các cột khác của file không được nạp. Nối trái theo `possession_id`, 12089/12089 khớp |
| `data/real/possessions_unlabeled.pkl` | chỉ tensor `trajectory [T, 11, 2]` | nạp khi bật ô "Vẽ quỹ đạo" |

File chỉ số possession không có cột điểm, kết quả hay PBP. Nó có `shot_release_x`, `shot_seconds_after_start`, `drop_reason` (đặc trưng hình học của pipeline); dashboard không đọc các cột này. Không đọc `runs_joined.csv`, `data/external/pbp/` hay bất kỳ file nào của 3d-0/3d-1 ngoài parquet và file sha256.

Đội tấn công là `offense_team` của pipeline (lệch PBP 2,78% theo 3d-0), đổi sang viết tắt bằng bảng tĩnh 30 mã đội NBA trong `dashboard/data.py`.

## 2. Những gì hiển thị
Đầu trang, cố định: 3 cảnh báo (M4 macro-F1 0,49 trên nhãn người, tạm thời, chưa có kappa; phân bố ép chọn là của model, isolation 11,8% so với 2,6%; OOF học trên 3/5 số trận, 60 trận 2015-16 SportVU).

(a) **Possession theo trận**: chọn trận → bảng id, hiệp, đồng hồ (lúc bắt đầu), đội tấn công, T, chiến thuật ép chọn, độ tin cậy, 4 cột `p4_*`, `p5_ambiguous`, cột "nhãn weak (nhãn luật, không phải nhãn người)", cột "đã gán tay (loại khỏi fit)".

(b) **Chi tiết possession**: hai biểu đồ cột p5 (5 lớp) và p4 (4 lớp). Tùy chọn: quỹ đạo 5 tấn công, 5 phòng thủ, bóng trên sân 94×50 ft (plotly, tensor đã chuẩn hóa hướng).

(c) **Phân bố ép chọn**: thanh trượt ngưỡng độ tin cậy; dòng "Giữ X / 12089; bị lọc bỏ: Y"; bảng tổng; cột chồng 100% theo trận (60) và theo đội tấn công (30). Kiểm trên dữ liệu thật bằng AppTest: ngưỡng 0 cho 5173 / 1581 / 3950 / 1385 (pick_and_roll / isolation / motion_offense / fast_break), khớp đếm trực tiếp trên parquet; ngưỡng 0,6 lọc bỏ 3872.

(d) **Cờ `excluded_from_fit`**: chú thích "602 possession đã gán tay bị loại khỏi fit ở mọi fold; dự đoán vẫn là ngoài fold" dưới bảng (a), và nhắc lại ở (b) khi possession có cờ.

## 3. Code và test
- Logic: `src/smartcoach/dashboard/` (`data.py` nạp, sha256, schema, whitelist; `aggregate.py` lọc, tổng hợp, bảng trận; `plots.py` hình plotly; `text.py` mọi chuỗi cố định). `app/streamlit_app.py` chỉ gọi các hàm này; `st.cache_data` cho bảng, `st.cache_resource` cho tensor.
- Dashboard không import `advisor`, `inference`, `training`, `models` (có test).
- `tests/test_dashboard.py`, 21 test, dữ liệu giả do test sinh: schema (thiếu cột, sai số dòng, tactic ≠ argmax, tổng xác suất), sha256 (sai hash, thiếu dòng, thiếu file), whitelist metadata, lọc ngưỡng, tổng hợp phân bố, định dạng đồng hồ, test "cấm" quét mã nguồn dashboard và text hiển thị qua AppTest (`points`, `PPP`, `đề xuất`, `tối ưu`, `recommend`, thêm `nên dùng`, `hiệu quả`, `điểm`, `advisor`, `explainer`), smoke AppTest (đổi trận, possession, bật quỹ đạo, kéo ngưỡng) và AppTest dừng với lỗi rõ khi sha256 sai.
- Kết quả: `pytest tests/test_dashboard.py` 21/21 (khoảng 6 s); toàn bộ `pytest` 339/339 (khoảng 51 s). Smoke AppTest trên dữ liệu thật khoảng 4 s, không lỗi.
- Lỗi tìm thấy khi chạy trên dữ liệu thật và đã sửa: đồng hồ 719,98 s hiện thành `11:60.0`; giờ làm tròn trước khi tách phút (`12:00.0`), có test.

## 4. Ảnh chụp màn hình
Không chụp: venv không có playwright hay kaleido, và chụp cần server streamlit chạy nền. Không cài thêm gói vì ngoài phạm vi.

## 5. Hạn chế
- Mọi phân bố là phân bố dự đoán sau khi ép chọn về 4 lớp; `ambiguous` chỉ thấy qua `p5_ambiguous`.
- Đồng hồ là `game_clock_start` của pipeline; đội tấn công là suy luận của pipeline, chưa có ground truth (lệch PBP 2,78%).
- Bảng mã đội là hằng số trong code, không đọc từ JSON gốc.
- Tensor quỹ đạo nạp cả file pkl (67 MB, khoảng 1 s) lần đầu bật ô quỹ đạo, giữ trong bộ nhớ.
- Kiểm sha256 chỉ bảo vệ parquet; chỉ số possession và pkl không có hash chốt.
- Dữ liệu và model giống 3d-1: M4 OOF trung bình 3 seed, nhãn người tạm thời.
