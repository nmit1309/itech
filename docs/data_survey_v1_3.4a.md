Bản gốc 3.4a, KHÔNG ghi đè; data_survey.md có thể bị sinh lại.

# Phase 3.4a: Khảo sát dữ liệu thật

Sinh tự động bởi `scripts/survey_real_data.py` (commit gốc `e2cadb3`). Dữ liệu thật SportVU 2015-16, thư mục cha chỉ đọc. Không huấn luyện model. **Mọi nhãn trong báo cáo này do luật sinh ra: `label_source=weak`, chưa kiểm tay.** Số trong file đều do script đo; câu ghi "suy luận" là diễn giải.

## Kết luận chính

1. **Luật gán nhãn đã tìm ra và đã kiểm chứng:** cell 19 của `[iTECH] _ CODE.ipynb`. Chạy lại luật từ tracking khớp 100.00% nhãn và 100.00% điểm trên 3313 dòng.
2. **`event_id` không phải possession:** frame lặp trung bình 2.60 lần giữa các event; 80.9% event có shot clock nhảy lên giữa chừng; 3313 dòng chỉ còn 1831 sau khử trùng, và 27.2% frame vẫn lặp sau đó.
3. **`team_offense` không phải đội tấn công:** chỉ khớp đội giữ bóng ở 32.8% possession. Tính lại bằng đội giữ bóng làm đổi 20.6% nhãn. Đội giữ bóng là mốc suy ra, chưa đối chiếu play-by-play, và chưa rõ vì sao tỉ lệ khớp thấp hơn 50%; căn cứ chắc hơn là mã nguồn: `team_offense` lấy mode của `team_id` trên các dòng cầu thủ, mà mỗi đội có 5 dòng mỗi frame.
4. **Nhãn Stage 1 không nên dùng làm ground truth:** 27.6% nhãn do hòa điểm và thứ tự trong dict quyết định; 228/317 nhãn `fast_break` có duration từ 6 giây trở lên.
5. **9 trận là ít, nhưng trên đĩa có 636 file `.7z`** (3.53 GB). Khuyến nghị dựng lại từ JSON gốc thay vì CSV: frame đủ 11 thực thể đạt 99.79% ở JSON so với 91.90% ở CSV (cùng trận 21500001).

## 1. tracking_data_clean.csv

- Kích thước 1.55 GB; **20251659 dòng**; 11 chunk, mỗi chunk 2000000 dòng.
- Thời gian: chỉ đọc chunk **34 s**; cả lượt quét và tính toán 150 s; RAM đỉnh 935 MB.
- **9 game**; **3917 cặp (game_id, event_id)**. Event nằm liền nhau trong file (vi phạm: 0).

| Cột | dtype | NaN |
|---|---|---|
| game_id | int64 | 0 |
| event_id | int64 | 0 |
| quarter | int64 | 0 |
| timestamp | int64 | 0 |
| shot_clock | float64 | 0 |
| game_clock | float64 | 0 |
| team_id | int64 | 0 |
| player_id | int64 | 0 |
| x | float64 | 0 |
| y | float64 | 0 |
| z | float64 | 0 |

`game_id` dạng chữ là `0021500001`, nhưng pandas suy ra int64 nên mất số 0 đầu; `tactic_suggestions.csv` và pkl lưu khóa dạng float.

**Tần suất lấy mẫu** (dt giữa frame duy nhất liền kề, cùng game và cùng hiệp):

- dt trung vị 40 ms; fps tính trên nhóm 36-44 ms là **25.00**.
- Phân bố: <=35 ms: 0.010%, 36-44 ms: 99.854%, 45-80 ms: 0.006%, 81-500 ms: 0.001%, >500 ms: 0.129%.
- Các dt phổ biến nhất (ms: số lần): 40: 482030, 39: 117250, 41: 115836, 42: 747, 38: 405, 43: 26, 37: 25, 36: 13.

**Số thực thể mỗi frame** (b = bóng, p = cầu thủ; đếm ở cấp event):

- 1b+10p: 1653310, 1b+9p: 129061, 0b+9p: 53952, 0b+10p: 22967, 1b+8p: 5105, 0b+8p: 1526, 1b+7p: 142, 0b+7p: 14.
- Frame đủ 1 bóng + 5 + 5: **88.60%** cấp event, 88.60% cấp frame duy nhất; tỉ lệ frame thiếu **11.40%**.
- Nguyên nhân: cell 11 xóa từng dòng có tọa độ ngoài sân. JSON gốc trận 21500001: 82793/82969 frame đủ 11 (99.79%), 8658/912481 tọa độ ngoài sân. CSV cùng trận: 91.90%.

**Tọa độ** (p1, p50, p99 là cận trên của bin 1 ft):

| Trục | min | p1 | p50 | p99 | max |
|---|---|---|---|---|---|
| ball_x | 0.00 | 2 | 48 | 93 | 94.00 |
| ball_y | 0.00 | 2 | 25 | 48 | 50.00 |
| ball_z | 0.00 | 1 | 4 | 15 | 18.22 |
| player_x | 0.00 | 4 | 48 | 91 | 94.00 |
| player_y | 0.00 | 2 | 25 | 49 | 50.00 |

Đơn vị là feet: x trong [0, 94], y trong [0, 50], trung vị ở giữa sân. Mọi dòng nằm trong sân là **do cell 11 đã lọc**, không phải do dữ liệu gốc sạch. `z` của cầu thủ luôn bằng 0 (số dòng z khác 0: 0).

**NaN và trùng lặp:**

- NaN = 0 ở mọi cột, nhưng cột `game_clock` có 505747 dòng (2.50%) bằng 720: đó là giá trị `fillna(720)` của cell 11, không phải số đo. Cell 11 còn ffill trong event nên một phần giá trị thiếu đã bị che; JSON trận 21500001 có 2814/82969 frame shot clock null.
- Trùng trong cùng event (timestamp, player_id): 0 dòng. Trùng giữa các event: 1866079 frame cấp event chỉ còn **717424 frame duy nhất** (lặp 2.60 lần). Cùng timestamp lệch vị trí bóng: 0 frame.
- **Hai cột clock bị đảo:** `shot_clock` trong file là game clock, `game_clock` là shot clock. JSON gốc có dạng `[quarter, ts, game_clock, shot_clock, ...]`; dòng đầu file có `shot_clock=720`, `game_clock=24`. `possession_summary.csv` thì đúng tên, nên không áp dụng phép đổi tên của `cell_22.txt`/`cell_23.txt` cho nó.

**Bóng và đội:** bóng là `player_id == -1`, luôn đi cùng `team_id == -1` (lệch: 0 dòng; 1787620 dòng bóng). Cầu thủ có `team_id` thật; số event theo số đội: {'2': 3917}. File **không có cột cho biết đội nào tấn công**.

## 2. Khả năng dựng tensor [T, 11, 2]

Mẫu 20 possession (`default_rng(42)`), hạ về 5 fps theo lưới 200 ms, chỉ giữ frame đủ thực thể, đội giữ bóng xếp vào 0-4, kiểm bằng schema `Possession`:

- Dựng được **20/20**; qua schema 20/20. T ở 5 fps: min 50, trung vị 102.5, max 216.
- **17/20 possession có frame thiếu cầu thủ hoặc bóng**; 18/20 có đoạn đứt trên 500 ms sau khi bỏ frame thiếu; 3/20 có hơn 5 cầu thủ một đội trong event; đội giữ bóng trùng `team_offense` ở 7/20.

| game | event | Q | frame | đủ | T5 | gap max (ms) | cầu thủ/đội max | clock nhảy | duration | giữ bóng = team_offense | hướng bóng | hướng cú ném | đa số hiệp | schema |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 21500001 | 349 | 3 | 425 | 316 | 65 | 3201 | 5 | 2 | 8.52 | có | phải | phải | phải | ok |
| 21500001 | 365 | 4 | 500 | 421 | 86 | 2039 | 5 | 1 | 8.90 | không | trái | trái | trái | ok |
| 21500001 | 390 | 4 | 600 | 588 | 118 | 520 | 5 | 2 | 15.33 | không | phải | phải | phải | ok |
| 21500069 | 11 | 1 | 717 | 543 | 113 | 18360 | 5 | 27 | 23.94 | không | phải | phải | phải | ok |
| 21500069 | 357 | 3 | 749 | 651 | 133 | 29079 | 7 | 2 | 16.88 | không | phải | phải | phải | ok |
| 21500199 | 265 | 3 | 525 | 365 | 74 | 1239 | 5 | 1 | 7.72 | có | phải | phải | trái | ok |
| 21500199 | 289 | 3 | 746 | 499 | 106 | 18201 | 7 | 2 | 14.74 | không | phải | trái | phải | ok |
| 21500199 | 358 | 3 | 354 | 354 | 71 | 8281 | 5 | 0 | 4.15 | có | phải | phải | phải | ok |
| 21500384 | 90 | 1 | 300 | 300 | 60 | 41 | 5 | 1 | 14.77 | không | trái | trái | trái | ok |
| 21500384 | 168 | 2 | 250 | 250 | 50 | 41 | 5 | 1 | 14.56 | không | trái | trái | trái | ok |
| 21500438 | 312 | 3 | 751 | 588 | 120 | 1560 | 5 | 2 | 21.82 | không | trái | trái | trái | ok |
| 21500438 | 508 | 4 | 725 | 641 | 130 | 2561 | 5 | 2 | 21.65 | không | phải | phải | phải | ok |
| 21500439 | 72 | 1 | 1200 | 1064 | 216 | 2081 | 5 | 4 | 16.08 | có | phải | phải | phải | ok |
| 21500439 | 158 | 2 | 639 | 507 | 103 | 40571 | 5 | 3 | 23.99 | không | trái | trái | trái | ok |
| 21500439 | 275 | 3 | 348 | 251 | 51 | 8927 | 5 | 2 | 14.83 | không | phải | phải | phải | ok |
| 21500439 | 318 | 3 | 400 | 387 | 78 | 560 | 5 | 1 | 11.32 | có | trái | trái | trái | ok |
| 21500439 | 401 | 4 | 545 | 409 | 83 | 38273 | 8 | 1 | 12.08 | không | trái | trái | trái | ok |
| 21500592 | 118 | 1 | 625 | 499 | 102 | 2521 | 5 | 3 | 11.17 | không | phải | phải | phải | ok |
| 21500592 | 190 | 2 | 762 | 674 | 138 | 1519 | 5 | 2 | 14.50 | có | phải | phải | phải | ok |
| 21500622 | 318 | 3 | 644 | 589 | 120 | 2041 | 5 | 1 | 20.37 | có | trái | phải | trái | ok |

Toàn bộ 3313 possession: dựng được 3305; 81.6% có frame thiếu; 67.3% có đoạn đứt trên 500 ms; 6.7% có hơn 5 cầu thủ một đội; T5 trên 300: 7, dưới 10: 17.

| Đại lượng | n | mean | std | min | p5 | p25 | p50 | p75 | p95 | max |
|---|---|---|---|---|---|---|---|---|---|---|
| T5 mẫu 20 | 20 | 100.8 | 37.7 | 50.0 | 51.0 | 73.2 | 102.5 | 120.0 | 141.9 | 216.0 |
| T5 cấp event | 3305 | 93.4 | 77.7 | 1.0 | 29.0 | 63.0 | 88.0 | 117.0 | 163.0 | 2736.0 |
| T5 cắt theo frame | 2005 | 55.2 | 27.3 | 10.0 | 14.0 | 34.0 | 53.0 | 74.0 | 104.8 | 122.0 |

**Hướng tấn công, không dùng meta.** Mốc so sánh: đa số trong từng (game, đội, hiệp), vì một đội chỉ tấn công một rổ trong mỗi nửa trận. Đội lấy từ người gần bóng nhất (≤ 3 ft, bóng thấp hơn 9 ft).

| Cách suy ra | Trên đơn vị | Khớp đa số hiệp | Đổi hướng sau nghỉ giữa trận | Hai đội ngược hướng |
|---|---|---|---|---|
| Trung vị x của bóng ở nửa sau | event | 83.9% | 100% của 18 cặp | 100% của 18 |
| x của lần cuối bóng cao ≥ 10 ft (thay cho vị trí ném) | event, có ở 88.2% | 69.0% | không đo | không đo |
| Trung vị x của bóng ở nửa sau | possession cắt theo frame | 93.0% | 100% của 18 cặp | 100% của 18 |

Suy luận: dùng **đa số theo (game, đội, hiệp)** làm hướng, không dùng từng possession riêng lẻ, và không dùng vị trí ném cuối. Hiệp phụ cần xử lý riêng vì chưa đo. Chưa có play-by-play nên đội giữ bóng và hướng chưa được đối chiếu với ground truth.

**Possession cắt theo frame** (thiết kế trong `SmartCoach_Stage1_fixed.ipynb`; thư mục output `stage1_output` tồn tại = False, nên chưa thấy dấu hiệu notebook đó đã chạy ở đây): khử trùng frame rồi cắt khi shot clock nhảy lên, đổi hiệp hoặc đứt trên 500 ms, giữ 2-24,5 s. Được **2005 possession**; 49.0% đủ frame hoàn toàn; trung vị tỉ lệ frame đủ 0.997; độ tin cậy đội giữ bóng trung bình 0.950 (so với 0.770 ở cấp event); dưới 0,6: 37. Đây là đếm thử trên frame của CSV, chưa dựng tensor cho các possession này.

## 3. possession_summary.csv

- Cột: game_id, event_id, quarter, shot_clock_start, shot_clock_end, game_clock_start, n_moments, team_offense, duration_sec.
- **3313 dòng, 9 game.** Theo game: 21500001: 416, 21500069: 381, 21500141: 414, 21500199: 432, 21500384: 286, 21500438: 387, 21500439: 376, 21500592: 385, 21500622: 236.
- Theo hiệp: Q1: 805, Q2: 822, Q3: 787, Q4: 830, Q5: 35, Q6: 34.

| Đại lượng | n | mean | std | min | p5 | p25 | p50 | p75 | p95 | max |
|---|---|---|---|---|---|---|---|---|---|---|
| duration_sec | 3313 | 14.15 | 5.48 | 2.00 | 4.16 | 10.26 | 14.22 | 18.35 | 23.01 | 24.00 |
| shot_clock_start | 3313 | 23.39 | 2.35 | 3.00 | 18.55 | 23.99 | 24.00 | 24.00 | 24.00 | 24.00 |
| shot_clock_end | 3313 | 9.23 | 5.22 | 0.00 | 0.87 | 5.22 | 9.20 | 13.00 | 18.02 | 22.00 |
| game_clock_start | 3313 | 351.89 | 199.92 | 9.76 | 49.72 | 182.33 | 339.27 | 522.43 | 674.24 | 720.00 |
| frame / 25 / duration | 3313 | 1.60 | 0.98 | 0.10 | 0.69 | 1.14 | 1.46 | 1.80 | 2.91 | 25.18 |

- **Khớp khóa (game_id, event_id):** summary có trong tracking 100.00%; tracking có trong summary 84.58% (cell 15 lọc từ 3917 xuống 3313); tactic có trong summary 100.00%. So khớp sau khi đưa khóa về int.
- **Trùng:** khử trùng theo giá trị còn 1831; theo (game, ts đầu, ts cuối) còn 1831. `cell_23.txt` ghi trong chú thích 2660 → 1509, không khớp output notebook và số đo này.
- **Duration không đáng tin:** 74.7% possession có thời lượng theo frame lệch trên 25% so với `duration_sec` (trung vị tỉ số 1.46). Suy luận: max − min của clock không có nghĩa khi event chứa lần clock nhảy lên.

## 4. tactic_suggestions.csv (`label_source=weak`)

| Lớp | 3313 dòng | % | Sau khử trùng | % | Tỉ lệ hòa điểm |
|---|---|---|---|---|---|
| pick_and_roll | 1101 | 33.2 | 592 | 32.3 | 58.0% |
| motion_offense | 1065 | 32.1 | 595 | 32.5 | 0.0% |
| isolation | 830 | 25.1 | 451 | 24.6 | 1.4% |
| fast_break | 317 | 9.6 | 193 | 10.5 | 83.0% |

- confidence: mean 0.617, trung vị 0.60, min 0.00, max 1.00. Giá trị phổ biến: 0.5: 1024, 0.67: 666, 1.0: 490, 0.6: 376, 0.4: 266, 0.75: 261, 0.33: 179, 0.0: 31.
- needs_manual_review: 214 (6.46%); trùng hoàn toàn với `confidence < 0.4` ở 100% dòng.
- Chênh giữa điểm cao nhất và nhì: 0: 914, 1: 1633, 2: 662, 3: 104.

**Luật (cell 19 của `[iTECH] _ CODE.ipynb`, hàm `suggest_tactic`; đặc trưng ở cell 17-18):**

| Lớp | Điều kiện | Điểm |
|---|---|---|
| fast_break | duration_sec < 6 và ball_speed_early > ball_speed_mid | +2 |
| fast_break | avg_speed > q75 | +1 |
| isolation | avg_spacing > q70 | +1 |
| isolation | avg_variance < q30 | +2 |
| pick_and_roll | ball_speed_late > ball_speed_early | +1 |
| pick_and_roll | 40 < ball_x_mean < 60 | +1 |
| pick_and_roll | n_players_paint < 0,3 | +1 |
| motion_offense | avg_variance > q60 | +2 |
| motion_offense | duration_sec > q60 | +1 |

Nhãn = điểm cao nhất, hòa thì lấy theo thứ tự dict (fast_break, pick_and_roll, isolation, motion_offense); confidence = điểm cao nhất / tổng điểm. Ngưỡng q là phân vị trên toàn bộ 3313 dòng.

**Kiểm chứng:** chạy lại luật từ tracking khớp 100.00% nhãn, 100.00% cả 4 điểm, trên 3313 dòng.

**Điểm yếu của luật (đã đo):**

- 27.6% nhãn có hòa điểm ở vị trí cao nhất. `fast_break` đứng đầu thứ tự nên thắng 263/317 nhãn của nó bằng hòa điểm; 31/31 possession toàn điểm 0 cũng thành `fast_break`.
- 228/317 nhãn `fast_break` có duration ≥ 6 s, tức không đạt điều kiện chính của chính lớp đó.
- `team_offense` là mode của `team_id`: chỉ khớp đội giữ bóng 32.8%, trùng team_id nhỏ hơn của trận 64.5%. Tính lại avg_spacing, avg_variance, n_players_paint theo đội giữ bóng làm đổi **20.6%** nhãn. Lưu ý đội giữ bóng cấp event có độ tin cậy trung bình 0.770, 638 event dưới 0,6, vì một event có thể gộp nhiều lượt (suy luận).
- Suy luận từ mã nguồn: `40 < ball_x_mean < 60` là quanh giữa sân, không phải vùng ném phạt như chú thích; `n_players_paint` tính cả hai đầu sân, không phải vùng sơn; không điều kiện nào quan sát động tác chắn người. Phân vị tính trên toàn bộ dữ liệu nên đổi tập dữ liệu là đổi luật.

## 5. sequences_raw.pkl

- `dict` 3313 mục; shape: {'(50, 6)': 3313}; khóa ví dụ `(np.float64(21500001.0), np.float64(1.0))`; khóa có trong summary 100.00%.
- **(50, 6) là** 50 bước, 6 cột `[ball_x, ball_y, ball_z, centroid_x_offense, centroid_y_offense, spread_offense]` (cell 18), nội suy tuyến tính về đúng 50 bước.
- Kiểm chứng: hàng đầu khớp vị trí bóng đầu tiên trong tracking ở 100.00% của 3313 mục.
- Số frame gốc bị co giãn về 50: min 12, trung vị 467, max 14522.
- **Quyết định: bỏ.** Không có tọa độ từng cầu thủ nên không thành `[T, 11, 2]`; thang thời gian đã mất; centroid và spread theo `team_offense` sai; còn mang lỗi trùng event.

## 6. Rủi ro

### (a) Circularity

Các đầu vào của luật so với `configs/features.yaml`. rho là Spearman trên 3313 event; cả đặc trưng lẫn đầu vào đều chịu lỗi cấp event ở trên. Ngưỡng xem là trùng mạnh: |rho| ≥ 0.5.

| Đầu vào luật | Dùng cho lớp | Đặc trưng gần nhất | rho (đội Stage 1) | rho (đội giữ bóng) | Trùng mạnh? |
|---|---|---|---|---|---|
| duration_sec | fast_break, motion_offense | ball_path_length | 0.51 | 0.51 | có |
| ball_speed_early | fast_break, pick_and_roll | ball_speed_mean | 0.61 | 0.61 | có |
| ball_speed_mid | fast_break | ball_speed_mean | 0.64 | 0.64 | có |
| ball_speed_late | pick_and_roll | ball_speed_mean | 0.48 | 0.48 | không |
| avg_speed | fast_break | nearest_player_speed_mean | 0.62 | 0.62 | có |
| avg_spacing | isolation | offense_spread_mean | 0.20 | 0.43 | không |
| avg_variance | isolation, motion_offense | ball_path_length | 0.64 | 0.69 | có |
| ball_x_mean | pick_and_roll | ball_speed_max | 0.04 | 0.04 | không |
| n_players_paint | pick_and_roll | nearest_defender_distance_mean | -0.37 | -0.23 | không |

Trùng mạnh: duration_sec ~ ball_path_length; ball_speed_early ~ ball_speed_mean; ball_speed_mid ~ ball_speed_mean; avg_speed ~ nearest_player_speed_mean; avg_variance ~ ball_path_length.

Suy luận:

- Không đặc trưng nào của `features.yaml` trùng công thức với đầu vào luật, nhưng có các nhóm đo cùng đại lượng: `ball_speed_*` với tốc độ bóng; `nearest_player_speed_*` với avg_speed; `ball_path_length` với duration và avg_variance; `offense_spread_*`, `offense_hull_area_*` với avg_spacing.
- `ball_x_mean` và `n_players_paint` không có đặc trưng bảng tương đương, và đặc trưng bảng không chia early/mid/late. Vì vậy model bảng có thể không chép trọn luật, còn model chuỗi nhận trực tiếp quỹ đạo nên về nguyên tắc có thể tính lại phần lớn đầu vào.
- Trong cả hai trường hợp, điểm số cao trên nhãn weak chỉ nói model chép luật tốt đến đâu, không nói model nhận ra chiến thuật thật. Cần tập gán tay để đo.

### (b) Lệch lớp

Tỉ lệ lớp lớn nhất / nhỏ nhất: 3.47 (3313 dòng), 3.08 (sau khử trùng). Lớp nhỏ nhất là `fast_break` với 10.5%. Lệch vừa phải và do ngưỡng phân vị của luật tạo ra, nên không phản ánh tần suất chiến thuật thật (suy luận). Vấn đề lớn hơn là độ đúng của nhãn, không phải lệch lớp.

Sau khử trùng, theo game:

| game | fast_break | pick_and_roll | isolation | motion_offense |
|---|---|---|---|---|
| 21500001 | 40 | 98 | 40 | 38 |
| 21500069 | 18 | 66 | 34 | 99 |
| 21500141 | 17 | 63 | 91 | 59 |
| 21500199 | 28 | 99 | 42 | 58 |
| 21500384 | 20 | 44 | 60 | 45 |
| 21500438 | 14 | 66 | 39 | 86 |
| 21500439 | 19 | 45 | 43 | 90 |
| 21500592 | 30 | 64 | 67 | 71 |
| 21500622 | 7 | 47 | 35 | 49 |

### (c) Chia theo game

`split_by_game` thật cho 9 game ra **[6, 1, 2]** (train/val/test), không phải 70/15/15 chính xác. Với seed 42, sau khử trùng: [1271, 217, 343] possession; val = game [21500069], test = game [21500438, 21500622].

| split | fast_break | pick_and_roll | isolation | motion_offense |
|---|---|---|---|---|
| train | 154 | 413 | 343 | 361 |
| val | 18 | 66 | 34 | 99 |
| test | 21 | 113 | 74 | 135 |

Qua 20 seed, số mẫu lớp nhỏ nhất: val từ 7 đến 38, test từ 21 đến 70. Với seed 42, 2/3 đội ở val + test cũng xuất hiện ở train; các đội 1610612744 và 1610612739 có mặt ở 4 và 4 trong 9 trận. **Kết luận: chia được về kỹ thuật, nhưng chưa đủ để báo cáo khái quát hóa**: val chỉ 1 game, kết quả phụ thuộc mạnh vào seed (suy luận).

### (d) Tương quan T/duration với nhãn

| Đại lượng | eta² với nhãn | p Kruskal-Wallis | trung vị fast_break | trung vị pick_and_roll | trung vị isolation | trung vị motion_offense |
|---|---|---|---|---|---|---|
| duration_sec | 0.143 | 1.8e-100 | 9.0 | 13.8 | 12.8 | 17.2 |
| T5_event | 0.098 | 2.9e-217 | 64.0 | 95.0 | 60.0 | 115.0 |
| n_moments_frames | 0.083 | 8.6e-196 | 350.0 | 506.0 | 351.0 | 625.0 |

`duration_sec` là đầu vào trực tiếp của hai lớp nên rò rỉ theo cấu trúc. rho(duration, T5) = 0.58. Đặc trưng tương quan mạnh nhất với T5: ball_path_length 0.90, nearest_player_switches 0.74, offense_min_pair_distance_min -0.40, nearest_defender_distance_min -0.34, nearest_defender_distance_std 0.30, offense_hull_area_max 0.29. eta² lớn nhất giữa đặc trưng và nhãn: nearest_player_switches 0.102, ball_path_length 0.093, nearest_defender_distance_std 0.079, offense_min_pair_distance_min 0.073, offense_spread_std 0.055, nearest_defender_distance_mean 0.054, nearest_player_speed_mean 0.053, offense_spread_mean 0.047. Không huấn luyện model nên chưa đo được độ chính xác chỉ dựa vào T.

## 7. Đề xuất cho 3.4b (chưa thực hiện)

### Danh sách việc

1. Chốt số trận với người duyệt (xem phương án bên dưới), thêm `py7zr` vào requirements nếu giải nén bằng Python (venv hiện chưa có).
2. `sportvu_parser.py`: đọc **JSON gốc**, không dùng CSV; khử trùng frame theo (quarter, timestamp); đúng tên clock; không fill shot clock; clip tọa độ thay vì xóa dòng.
3. `possession_splitter.py`: cắt theo shot clock, đứt frame và đổi hiệp; bỏ đoạn bóng chết; hạ về 5 fps; xử lý đổi người trong possession.
4. Suy ra đội tấn công từ người giữ bóng và hướng từ đa số (game, đội, hiệp); loại possession độ tin cậy thấp; viết test. Nếu có hoopR thì đối chiếu với play-by-play.
5. `weak_labeler.py` viết lại, ghi `label_source=weak`: không dùng `team_offense` cũ, hòa điểm thì bỏ phiếu trắng thay vì theo thứ tự, ngưỡng cố định và không tính từ val/test, cân nhắc bỏ duration khỏi luật.
6. Xuất 200-300 possession phân tầng để nhóm gán tay; nhóm phải chốt định nghĩa nhãn trước.
7. Đo lại: rò rỉ T, chồng lấn đặc trưng với luật mới, phân bố lớp theo game; sửa `configs/features.yaml` nếu cần.

### Ước lượng thời gian trên CPU (suy luận từ số đo một trận; chưa chạy)

| Việc | Ước lượng | Cơ sở |
|---|---|---|
| Đọc JSON cho 9 trận | ~59 s | 6.5 s/trận (104 MB), đã đo |
| Đọc JSON cho 631 file | ~69 phút | cùng tốc độ, chưa tính giải nén và cắt possession |
| Giải nén `.7z` | chưa biết | `py7zr` chưa cài nên chưa đo |
| Lưu tensor | ~140573 possession, ~0.64 GB float32 nếu dùng hết 631 trận | 223 possession/trận, T5 trung bình 55.2 |
| Quét lại CSV 1.55 GB | 150 s | đã đo, không cần nếu chuyển sang JSON |

Cần xử lý theo từng trận và ghi ra đĩa, không giữ hết trong RAM.

### Ba phương án nếu ít game hoặc nhãn lệch

- **A (khuyến nghị): mở rộng số trận từ `.7z` có sẵn.** Có 636 file, 636 trận khác nhau sau khi bỏ tiền tố tên ở 10 file (vd. `2016.NBA.Raw.SportVU.Game.Logs12.05.2015.BOS.at.SAS.7z`); 30 đội. 5 file dưới 1 MB cần loại, nhỏ nhất: `01.14.2016.CHI.at.PHI.7z` 32 byte, `01.14.2016.CLE.at.SAS.7z` 32 byte, `01.14.2016.DET.at.MEM.7z` 32 byte, `01.23.2016.UTA.at.WAS.7z` 32 byte, `01.23.2016.CHI.at.CLE.7z` 2350 byte. Bắt đầu với 30-60 trận phủ đủ đội để giữ thời gian chạy vừa phải. Rủi ro: 631 file còn lại chưa được giải nén thử.
- **B: giữ 9 trận, dùng leave-one-game-out (9 fold).** Không cần dữ liệu mới và cho biết độ dao động giữa các trận, nhưng vẫn ít đội, thời gian huấn luyện gấp 9 lần, và mỗi fold phải tính lại ngưỡng luật nếu ngưỡng theo phân vị.
- **C: đánh giá chính trên tập gán tay, nhãn weak chỉ dùng để huấn luyện;** với lệch lớp thì dùng class weight đã có (`compute_class_weights`), macro-F1, và cho phép bỏ phiếu trắng thay vì ép thành 4 lớp. Tốn công gán tay, nhưng là cách duy nhất trả lời được "model có nhận ra chiến thuật không". Nên kết hợp với A.

## Bảng tổng hợp

| Câu hỏi | Trả lời | Bằng chứng | Độ chắc |
|---|---|---|---|
| Số dòng, game, event | 20251659 dòng, 9 game, 3917 event | đọc chunk, mục 1 | đã đo |
| Thời gian đọc theo chunk | đọc 34 s, cả quét 150 s, RAM đỉnh 935 MB | chunksize=2000000 | đã đo |
| Có 25 fps không | Có: 25.00 fps | dt 36-44 ms chiếm 99.85% | đã đo |
| Đủ 10+1 mỗi frame không | Không: thiếu 11.40% frame, chủ yếu do Stage 1 xóa dòng | JSON 99.79% so với CSV 91.90% (1 trận) | tỉ lệ đã đo; nguyên nhân suy luận |
| Đơn vị tọa độ, trong sân không | Feet; trong 94x50 sau khi Stage 1 đã lọc | x max 94.00, y max 50.00; cell 11 | đã đo |
| NaN, trùng | NaN 0 nhưng 505747 dòng clock giả 720; frame lặp 2.60 lần | 1866079 so với 717424 frame | đã đo |
| Phân biệt bóng, đội | player_id = -1 là bóng; team_id là đội; không có cột đội tấn công | lệch 0 dòng | đã đo |
| Dựng [T,11,2] được không | Được về shape: 20/20, nhưng 17/20 thiếu frame và event không phải possession | mẫu seed 42, schema Possession | đã đo |
| T ở 5 fps | Mẫu: trung vị 102.5, 50-216; cắt theo frame: trung vị 53, 10-122 | mục 2 | đã đo |
| Hướng tấn công | Đa số theo (game, đội, hiệp); từng possession khớp 93.0% | đổi hướng 100%, hai đội ngược hướng 100% | độ nhất quán đã đo; chưa có ground truth |
| possession_summary | 3313 dòng, 9 game, chỉ 1831 không trùng; duration lệch trên 25% ở 74.7% | mục 3 | đã đo |
| Khớp khóa với tracking | 100.00% summary; 84.58% tracking | so khớp (game_id, event_id) int | đã đo |
| Phân bố nhãn weak | pick_and_roll 1101, motion_offense 1065, isolation 830, fast_break 317 | value_counts | đã đo |
| Luật gán nhãn | Đã tìm ra: cell 19 | tái lập 100.00% nhãn | đã đo |
| Nhãn có đáng tin không | Không làm ground truth: hòa điểm 27.6%, đổi 20.6% nếu đổi đội | mục 4 | độ bất ổn đã đo; độ đúng với chiến thuật thật chưa biết |
| sequences_raw.pkl | Đặc trưng tổng hợp (50,6); bỏ | hàng đầu khớp bóng 100.00%; cell 18 | đã đo |
| Circularity | Trùng mạnh: duration_sec ~ ball_path_length; ball_speed_early ~ ball_speed_mean; ball_speed_mid ~ ball_speed_mean; avg_speed ~ nearest_player_speed_mean; avg_variance ~ ball_path_length | Spearman, ngưỡng 0.5 | rho đã đo; hệ quả suy luận |
| Lệch lớp | 3.08 lần, vừa phải | sau khử trùng | đã đo |
| Đủ game cho 70/15/15 không | Chạy được ([6, 1, 2]) nhưng chưa đủ để báo cáo khái quát hóa | lớp nhỏ nhất ở val thấp nhất 7 mẫu | số đã đo; kết luận suy luận |
| T/duration với nhãn | eta² duration 0.143, T5 0.098; duration là đầu vào luật | Kruskal-Wallis | đã đo |
| Độ chính xác chỉ dựa vào T | Chưa biết | không huấn luyện trong 3.4a | chưa biết |
| Dữ liệu có thêm trận không | 636 `.7z`, 3.53 GB; 5 file dưới 1 MB | glob, chưa giải nén | số file đã đo; số trận dùng được chưa biết |
