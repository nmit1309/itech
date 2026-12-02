# Báo cáo 3d-0: nối play-by-play (chưa phân tích chiến thuật)

Trạng thái: **2a xong, 2b xong (chờ bạn tải), 2c chưa làm** (cần file play-by-play). Dừng ở cổng 3d-0 sau 2c. Không ghép chiến thuật với kết quả, không tính hiệu quả theo chiến thuật, không làm dashboard.

## 2a. Lưu eventId cho từng possession

**Thay đổi** (`src/smartcoach/data/possession.py`, commit `46fb798`):
- Hàm mới `run_events(frames, run)`. Ghi vào mỗi dòng index:
  - `event_ids`: mọi eventId SportVU có cửa sổ [đầu, cuối] chồng lấn run, phân cách `;`.
  - `event_id_max_overlap`: event chồng lấn dài nhất.
  - `event_id_at_end`: event bao frame cuối của run; nếu nhiều event thì lấy event bắt đầu muộn nhất.
  - `frame_start`, `frame_end`, `timestamp_start_ms`, `timestamp_end_ms`.
- `meta` của mỗi possession thêm `event_ids`.
- Các trường này chỉ được ghi lại, sau mọi quyết định về ranh giới, đội, hướng và tensor; không bước nào sau đó đọc chúng.

**Vì sao lưu danh sách eventId:** event SportVU chồng lấn nhau (frame lặp trung bình 2,6 lần, 3.4a), nên một possession nằm trong nhiều event. Chọn event nào làm khóa nối là việc của 2c, kiểm chéo bằng hiệp, đồng hồ và đội.

**Regression test** (`scripts/regress_pipeline_events.py`):
- Chạy cùng script trên mã cũ (git worktree của `02f440a`) và mã mới, cả 60 trận. Mỗi lần khoảng 6 phút, chạy trực tiếp trong terminal.
- Kết quả `reports/3d0/regression_eventid.json`: **15040 run, 12089 possession dùng được, 100% trùng**. Các trường được so: `possession_id`, `frame_start/end`, hiệp, `game_clock_start/end`, `duration_s`, `offense_team`, hướng, lý do loại, T, `interp_ratio`, sha256 của quỹ đạo, `ball_z` và 21 đặc trưng, `player_ids`.
- Kiểm thêm với file đang dùng cho model: `data/real/possessions_index.csv` trùng 15040/15040 dòng trên mọi cột cũ; quỹ đạo trong `data/real/possessions_unlabeled.pkl` trùng 12089/12089.
- Bản dựng mới ở `data/real/events_v1/` (pkl, index có cột event, audit). File `data/real/` cũ **không bị ghi đè**.
- Possession dùng được nào cũng có ít nhất 1 eventId (trung vị 4, tối đa 14); không possession nào thiếu `event_id_at_end`.
- Unit test: `tests/test_real_pipeline.py::test_run_events_overlap_main_and_end`.

## 2b. Nguồn play-by-play

Chi tiết và lệnh: `scripts/fetch_pbp.md`.

| | Nguồn 1 (chính) | Nguồn 2 (dự phòng) |
|---|---|---|
| Nguồn | `sealneaward/nba-movement-data`, `data/events/<game_id>.csv`, commit `5c9ee6e` | stats.nba.com `playbyplayv2` qua `nba_api` |
| Cùng event number với SportVU | `EVENTNUM` (giả định, kiểm ở 2c) | `EVENTNUM` |
| Giấy phép | repo MIT; dữ liệu thuộc NBA.com (phi thương mại) | `nba_api` MIT; dữ liệu NBA.com |
| Dung lượng | khoảng 5 MB / 60 trận | tương đương; giới hạn tốc độ gọi |
| Rủi ro | chưa kiểm hết độ phủ 60 trận (lệnh ghi `_missing.txt`) | chưa xác minh v2 còn trả dữ liệu mùa 2015-16 |

Lưu ở `data/external/pbp/` (gitignore, có test). Không dùng hoopR/ESPN vì không có `EVENTNUM`.

## 2c. Chưa làm

Cần bạn chạy lệnh ở `scripts/fetch_pbp.md` và báo số file. Kế hoạch:
- Nối bằng `game_id` + eventId, kiểm chéo bằng hiệp, game clock và đội tấn công.
- Dẫn xuất các trường theo yêu cầu.
- Kiểm tổng điểm theo trận so với tỉ số cuối.
- So proxy "có cú ném" với PBP (precision/recall; không chỉnh proxy).
