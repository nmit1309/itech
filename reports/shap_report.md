# SHAP của M4 (xgboost all21): mô hình dựa vào đặc trưng nào để bắt chước nhãn weak (v1.2-results)

> **KHÁM PHÁ.** SHAP ở đây giải thích cách M4 bắt chước nhãn weak 3.4c. Nó không giải thích chiến thuật thật và không có ý nghĩa nhân quả. Không huấn luyện lại, không đổi siêu tham số, không chọn đặc trưng dựa trên các kết quả này; việc đáng làm tiếp ghi ở `docs/followups.md`.

Kế hoạch: `configs/shap_plan.yaml`, commit `bd76b9d` trước khi có bất kỳ giá trị SHAP nào. **Sửa đổi 1** (`4d6a98e`) được commit sau khi tính xong SHAP thô và **trước** khi chạy analyze: nó thêm bản độ nhạy chỉ tính 4 đầu ra chiến thuật (bỏ `ambiguous`) cho mục 3a và 3c. Bản chính vẫn là bản cộng 5 đầu ra. Trong các bảng dưới đây, hai bản được đặt cạnh nhau.

Bảng thô: `reports/shap/` (chỉ số tổng hợp, không có nhãn người theo từng possession). Hình: `paper/figures/shap_*.png` (sha256 ở `reports/shap/figures_sha256.txt`).

## 1. Cách chạy và kiểm tra

- Tính SHAP thô: `python scripts/shap_m4.py compute --out outputs/shap/run2`, người dùng chạy trong terminal riêng (Git Bash), từ cây sạch `2cdfbe8`, ưu tiên thường (D37). Tổng thời gian 621,1 s. Lần chạy run1 bị dừng giữa chừng và không được dùng (D36).
- Tổng hợp: `python scripts/shap_m4.py analyze --run outputs/shap/run2`, từ cây sạch `4d6a98e`, chạy trong khoảng 10 s. Bước này không gọi predict và không nạp model, trừ booster dùng để lấy gain.
- Explainer: `shap.TreeExplainer`, interventional, đầu ra raw (log-odds của từng lớp), nền gồm 100 possession lấy từ train (chỉ có đặc trưng, không có nhãn). Độ nhạy: tree_path_dependent.
- Hai tập dữ liệu:
  - **(a)** test nhãn weak C5 của các run B0, n = 1763. Trong ghi chú của nhóm, tập này được gọi là "R2".
  - **(b)** E-main, n = 217.
- Kiểm tra (`checks_pass` trong `outputs/shap/run2/info.json`) đều đạt ở cả 3 seed:
  - Tính cộng (additivity): đạt.
  - Tập (a): số dự đoán theo lớp bằng tổng cột của confusion đã lưu.
  - Tập (b): softmax của tổng SHAP trùng với xác suất đã khóa của `outputs/3.5b/preds/M4_*`; argmax trùng hoàn toàn, chênh lệch lớn nhất `8.06e-06`.

## 2. Độ quan trọng toàn cục (3a)

Cột "5 đầu ra" là chỉ số chính: trung bình theo possession của tổng |SHAP| trên 5 đầu ra, lấy trung bình qua 3 seed, kèm khoảng [min; max] giữa các seed. Cột "4 đầu ra" là bản độ nhạy của Sửa đổi 1 (bỏ `ambiguous`). Gain là tỉ phần gain của booster, trung bình 3 seed. Dấu * đánh dấu đặc trưng M4 thuộc 9 cặp "không chắc" với luật gợi ý Stage 2.

| Đặc trưng | Nhóm | (a) 5 đầu ra [min; max] | Hạng | (a) 4 đầu ra | Hạng | (b) 5 đầu ra | Hạng | (b) 4 đầu ra | Hạng | Gain | Hạng gain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nearest_player_switches * | circular14 | 2,83 [2,82; 2,84] | 1 | 2,57 | 1 | 2,78 | 1 | 2,53 | 1 | 17,1% | 1 |
| ball_path_length * | circular14 | 1,51 [1,44; 1,64] | 2 | 1,15 | 4 | 1,50 | 3 | 1,16 | 5 | 6,5% | 3 |
| ball_speed_mean | circular14 | 1,38 [1,35; 1,41] | 3 | 1,28 | 2 | 1,54 | 2 | 1,42 | 2 | 11,8% | 2 |
| ball_longitudinal_displacement * | circular14 | 1,29 [1,24; 1,31] | 4 | 1,19 | 3 | 1,25 | 5 | 1,18 | 3 | 5,9% | 6 |
| nearest_player_speed_mean * | circular14 | 1,22 [1,18; 1,25] | 5 | 1,14 | 5 | 1,17 | 6 | 1,10 | 6 | 6,0% | 5 |
| offense_min_pair_distance_min * | circular14 | 1,16 [1,13; 1,19] | 6 | 1,06 | 6 | 1,27 | 4 | 1,18 | 4 | 5,1% | 7 |
| nearest_player_speed_max | noncircular7 | 0,94 [0,92; 0,96] | 7 | 0,88 | 7 | 1,00 | 7 | 0,94 | 7 | 6,2% | 4 |
| offense_spread_max | noncircular7 | 0,76 [0,74; 0,77] | 8 | 0,71 | 8 | 0,74 | 10 | 0,68 | 9 | 3,3% | 11 |
| offense_min_pair_distance_mean | circular14 | 0,74 [0,72; 0,76] | 9 | 0,69 | 9 | 0,76 | 8 | 0,71 | 8 | 3,2% | 12 |
| ball_speed_std | circular14 | 0,74 [0,70; 0,79] | 10 | 0,64 | 10 | 0,76 | 9 | 0,66 | 10 | 3,0% | 14 |
| nearest_defender_distance_mean | circular14 | 0,69 [0,65; 0,73] | 11 | 0,57 | 12 | 0,69 | 11 | 0,58 | 12 | 2,9% | 15 |
| offense_hull_area_std | noncircular7 | 0,61 [0,53; 0,69] | 12 | 0,58 | 11 | 0,62 | 12 | 0,59 | 11 | 2,8% | 16 |
| nearest_defender_distance_std | noncircular7 | 0,61 [0,57; 0,64] | 13 | 0,56 | 13 | 0,61 | 13 | 0,56 | 13 | 3,1% | 13 |
| offense_hull_area_mean | circular14 | 0,51 [0,51; 0,51] | 14 | 0,47 | 14 | 0,49 | 14 | 0,45 | 14 | 3,9% | 8 |
| nearest_player_speed_std | noncircular7 | 0,46 [0,41; 0,48] | 15 | 0,41 | 16 | 0,47 | 15 | 0,43 | 15 | 3,7% | 9 |
| offense_hull_area_max | noncircular7 | 0,46 [0,44; 0,47] | 16 | 0,41 | 17 | 0,44 | 18 | 0,38 | 18 | 2,7% | 17 |
| offense_min_pair_distance_std | circular14 | 0,45 [0,43; 0,46] | 17 | 0,42 | 15 | 0,44 | 17 | 0,41 | 16 | 2,4% | 19 |
| ball_speed_max | circular14 | 0,45 [0,43; 0,47] | 18 | 0,38 | 18 | 0,46 | 16 | 0,39 | 17 | 2,5% | 18 |
| offense_spread_mean | circular14 | 0,41 [0,37; 0,44] | 19 | 0,37 | 19 | 0,39 | 19 | 0,36 | 19 | 3,3% | 10 |
| nearest_defender_distance_min | circular14 | 0,39 [0,38; 0,39] | 20 | 0,33 | 20 | 0,37 | 20 | 0,32 | 20 | 2,4% | 20 |
| offense_spread_std | noncircular7 | 0,27 [0,25; 0,29] | 21 | 0,23 | 21 | 0,28 | 21 | 0,24 | 21 | 2,3% | 21 |

Độ ổn định của thứ hạng 21 đặc trưng (Spearman, `reports/shap/3a_spearman.csv`):

| So sánh | Giá trị |
|---|---|
| Giữa các cặp seed, tập (a), thấp nhất | 0,9844 |
| Giữa các cặp seed, tập (b), thấp nhất | 0,9766 |
| 5 đầu ra so với 4 đầu ra, tập (a), theo seed 42 / 43 / 44 | 0,9818 / 0,9857 / 0,9883 |
| 5 đầu ra so với 4 đầu ra, tập (b), theo seed 42 / 43 / 44 | 0,9857 / 0,9922 / 0,9883 |
| Interventional so với tree_path_dependent, tập (a) | 0,9896 / 0,9818 / 0,9727 |
| Tập (a) so với tập (b) | 0,9870 / 0,9922 / 0,9896 |
| SHAP so với gain | 0,8844 / 0,8390 / 0,8026 |

- Thứ hạng gần như không đổi giữa các seed, giữa hai explainer và giữa test weak với E-main.
- Bỏ đầu ra `ambiguous` không đổi kết luận. Thay đổi rõ nhất là `ball_path_length`: hạng 2 xuống hạng 4 ở tập (a), vì đây là đặc trưng đứng đầu của đầu ra `ambiguous` (mục 3).
- 6 đặc trưng đứng đầu đều thuộc circular14; 5 trong số đó là đặc trưng M4 thuộc các cặp "không chắc" với Stage 2. Đặc trưng noncircular cao nhất là `nearest_player_speed_max`, hạng 7.

## 3. Theo lớp (3b)

Top 5 theo mean |SHAP| của đầu ra từng lớp, tập (a), trung bình 3 seed. Chiều tác động là Spearman(giá trị đặc trưng, SHAP); dấu dương nghĩa là giá trị càng cao thì log-odds của lớp càng tăng.

| Lớp | Hạng | Đặc trưng | mean \|SHAP\| [min; max] | Chiều (Spearman) |
|---|---|---|---|---|
| pick_and_roll | 1 | offense_min_pair_distance_min | 0,71 [0,71; 0,71] | −0,64 |
| pick_and_roll | 2 | ball_path_length | 0,26 [0,25; 0,27] | 0,97 |
| pick_and_roll | 3 | nearest_defender_distance_mean | 0,24 [0,22; 0,26] | −0,95 |
| pick_and_roll | 4 | offense_min_pair_distance_mean | 0,21 [0,20; 0,22] | −0,96 |
| pick_and_roll | 5 | nearest_player_speed_mean | 0,16 [0,14; 0,17] | 0,54 |
| isolation | 1 | ball_speed_mean | 0,73 [0,72; 0,74] | −0,91 |
| isolation | 2 | nearest_player_switches | 0,61 [0,58; 0,63] | −0,96 |
| isolation | 3 | ball_longitudinal_displacement | 0,52 [0,51; 0,55] | −0,95 |
| isolation | 4 | nearest_player_speed_mean | 0,47 [0,45; 0,52] | −0,94 |
| isolation | 5 | offense_min_pair_distance_mean | 0,32 [0,31; 0,34] | 0,93 |
| motion_offense | 1 | nearest_player_switches | 1,87 [1,86; 1,87] | 0,91 |
| motion_offense | 2 | ball_path_length | 0,40 [0,37; 0,42] | 0,89 |
| motion_offense | 3 | nearest_player_speed_mean | 0,21 [0,20; 0,23] | −0,87 |
| motion_offense | 4 | ball_longitudinal_displacement | 0,15 [0,14; 0,17] | 0,48 |
| motion_offense | 5 | ball_speed_std | 0,15 [0,14; 0,15] | 0,96 |
| fast_break | 1 | nearest_player_speed_max | 0,62 [0,61; 0,63] | 0,92 |
| fast_break | 2 | ball_longitudinal_displacement | 0,44 [0,44; 0,45] | −0,06 |
| fast_break | 3 | ball_speed_mean | 0,35 [0,33; 0,36] | 0,61 |
| fast_break | 4 | offense_hull_area_std | 0,34 [0,28; 0,37] | −0,85 |
| fast_break | 5 | nearest_player_speed_mean | 0,30 [0,30; 0,31] | 0,95 |
| ambiguous | 1 | ball_path_length | 0,35 [0,35; 0,36] | −0,90 |
| ambiguous | 2 | nearest_player_switches | 0,25 [0,25; 0,26] | −0,86 |
| ambiguous | 3 | nearest_defender_distance_mean | 0,12 [0,11; 0,13] | 0,79 |
| ambiguous | 4 | ball_speed_mean | 0,11 [0,10; 0,12] | 0,85 |
| ambiguous | 5 | offense_min_pair_distance_min | 0,10 [0,10; 0,11] | 0,79 |

Đối chiếu với các luật trong `configs/labeling.yaml` (mục `circularity`) và với `docs/tactics_reference.md`. Phần này chỉ diễn giải bằng lời, không dùng để tinh chỉnh gì:

- **motion_offense**: model dựa gần như hoàn toàn vào `nearest_player_switches` (cao thì tăng xác suất lớp) và `ball_path_length`. Cả hai là đầu vào của luật `motion_offense.n_passes`. Như vậy model đang chép luật đếm đường chuyền.
- **pick_and_roll**: khoảng cách cặp cầu thủ tấn công gần nhất càng nhỏ thì log-odds càng tăng, và hậu vệ càng gần thì càng tăng. Các đặc trưng này là đầu vào của luật `pick_and_roll.max_screen_s`. Chiều này khớp với mô tả "người chắn đứng sát người cầm bóng", nhưng đó là vì luật weak được viết theo mô tả đó.
- **isolation**: bóng chậm, ít đổi người gần bóng, bóng ít tiến dọc sân, và cầu thủ tấn công đứng xa nhau. Các đặc trưng này khớp với `isolation.hold_share` và `isolation.far_share`.
- **fast_break**: đặc trưng dẫn đầu là `nearest_player_speed_max`, thuộc noncircular7. Đây là lớp duy nhất mà đặc trưng noncircular đứng đầu. Chiều tác động của `ball_longitudinal_displacement` gần 0 vì quan hệ không đơn điệu (xem hình beeswarm), nên Spearman không tóm tắt được chiều.
- **ambiguous**: đường đi bóng ngắn và ít đổi người gần bóng làm tăng `ambiguous`, tức đúng những pha mà không luật nào kích hoạt.

## 4. Mức dựa vào đầu vào của luật (3c)

Tỉ phần là tổng |SHAP| của nhóm chia cho tổng |SHAP| của cả 21 đặc trưng, tính trên mọi possession; trung bình 3 seed, kèm [min; max]. "Chia đều" là tỉ lệ số đặc trưng của nhóm trên 21.

| Tập | Nhóm (số đặc trưng) | 5 đầu ra [min; max] | 4 đầu ra [min; max] | Chia đều |
|---|---|---|---|---|
| (a) | circular14 (14) | 77,04% [76,61%; 77,72%] | 76,52% [76,06%; 77,31%] | 66,67% |
| (a) | noncircular7 (7) | 22,96% [22,28%; 23,39%] | 23,48% [22,69%; 23,94%] | 33,33% |
| (a) | Stage 2, khớp chính xác (0) | 0% | 0% | 0% |
| (a) | Stage 2, cặp không chắc (5) | 44,83% [44,15%; 45,40%] | 44,39% [43,71%; 45,04%] | 23,81% |
| (b) | circular14 (14) | 76,95% [76,49%; 77,72%] | 76,53% [76,02%; 77,40%] | 66,67% |
| (b) | noncircular7 (7) | 23,05% [22,28%; 23,51%] | 23,47% [22,60%; 23,98%] | 33,33% |
| (b) | Stage 2, khớp chính xác (0) | 0% | 0% | 0% |
| (b) | Stage 2, cặp không chắc (5) | 44,24% [43,55%; 44,87%] | 43,94% [43,25%; 44,66%] | 23,81% |

Theo từng đầu ra, tập (a), circular14: pick_and_roll 79,11%, isolation 82,64%, motion_offense 89,56%, fast_break 55,63% (thấp hơn mức chia đều), ambiguous 81,69%. Số đầy đủ ở `reports/shap/3c_shares.csv`.

- **Cách ghép tên với Stage 2 đã chốt từ 3.5c, trước khi có SHAP.** Luật gợi ý Stage 2 dùng 11 đặc trưng, nhưng không tên nào trùng chính xác với 21 đặc trưng của M4, nên tỉ phần khớp chính xác bằng 0. Đây là hệ quả của cách đặt tên, không có nghĩa là M4 không dùng thông tin mà luật Stage 2 dùng. Nhóm "cặp không chắc" gồm 5 đặc trưng M4 thuộc 9 cặp tên gần nghĩa trong `UNCERTAIN_PAIRS` của `scripts/analysis_35c.py`. 5 đặc trưng này mang 44,83% tổng |SHAP|, gần gấp đôi mức chia đều 23,81%.
- Đọc trung tính: circular14 mang khoảng 77% |SHAP|, so với mức chia đều 66,67%; kết quả giống nhau ở test weak và E-main, ở 5 và 4 đầu ra. Đây là bằng chứng thứ ba cho circularity, bên cạnh hai khoảng cách M4 − M5: 0,1929 trên test weak (0,4963 so với 0,3035) và 0,126 trên E-main nhãn người. Bằng chứng này không đo được mức độ M4 "hiểu" chiến thuật.

## 5. Lỗi trên E-main (3d)

Chỉ dùng dự đoán đã khóa (`outputs/3.5b/preds/M4_xgboost_all21_s*.parquet`, sha256 khớp manifest) và nhãn người của join đã khóa. Không gọi predict; đã ghi một dòng vào `reports/test_reads_log.md`. Mỗi seed dùng dự đoán của chính seed đó; chênh lệch được lấy trung bình qua seed. Không có kiểm định thống kê; n nhỏ.

| Phép so | Seed | Nhóm 1 | n1 | Nhóm 2 | n2 |
|---|---|---|---|---|---|
| isolation | 42 | đoán đúng isolation | 7 | đoán sai | 33 |
| isolation | 43 | đoán đúng isolation | 6 | đoán sai | 34 |
| isolation | 44 | đoán đúng isolation | 8 | đoán sai | 32 |
| motion so với pick_and_roll | 42 | motion bị đoán thành pick_and_roll | 19 | motion đoán đúng | 46 |
| motion so với pick_and_roll | 43 | motion bị đoán thành pick_and_roll | 20 | motion đoán đúng | 43 |
| motion so với pick_and_roll | 44 | motion bị đoán thành pick_and_roll | 22 | motion đoán đúng | 43 |

Isolation bị đoán sai chủ yếu thành `ambiguous`: 23 / 24 / 21 pha theo seed 42 / 43 / 44; thành pick_and_roll 8 / 9 / 9 pha.

Top 5 đặc trưng theo |chênh lệch| (nhóm 1 trừ nhóm 2), [min; max] qua 3 seed:

| Phép so | Hạng | Đặc trưng | Chênh lệch [min; max] |
|---|---|---|---|
| isolation: SHAP của đầu ra isolation | 1 | nearest_player_speed_mean | 0,65 [0,63; 0,67] |
| | 2 | ball_longitudinal_displacement | 0,60 [0,52; 0,73] |
| | 3 | ball_speed_mean | 0,57 [0,55; 0,60] |
| | 4 | offense_min_pair_distance_mean | 0,49 [0,40; 0,57] |
| | 5 | nearest_player_switches | 0,40 [0,35; 0,42] |
| motion: SHAP(pick_and_roll) − SHAP(motion_offense) | 1 | nearest_player_switches | 0,66 [0,64; 0,69] |
| | 2 | offense_min_pair_distance_min | 0,48 [0,44; 0,52] |
| | 3 | ball_longitudinal_displacement | 0,24 [0,19; 0,31] |
| | 4 | nearest_defender_distance_mean | 0,23 [0,22; 0,24] |
| | 5 | ball_speed_std | 0,21 [0,19; 0,22] |

- Những pha isolation mà M4 đoán đúng là những pha mà các đặc trưng của luật isolation (bóng chậm, ít tiến dọc sân, cầu thủ đứng xa nhau, ít đổi người gần bóng) đẩy mạnh về isolation. Những pha isolation theo nhãn người mà không có các dấu hiệu đó thì model bỏ sang `ambiguous`.
- Những pha motion bị đoán thành pick_and_roll chủ yếu do `nearest_player_switches` (ít đổi người gần bóng) và `offense_min_pair_distance_min` (hai cầu thủ tấn công đứng gần nhau). Đây là đúng hai đầu vào của luật weak tương ứng.

## 6. Hình (3e)

Chân mỗi hình ghi file nguồn, commit và nhãn KHÁM PHÁ.

- `paper/figures/shap_importance_global.png`: mean |SHAP| theo đặc trưng (5 đầu ra), tập (a) có thanh min–max qua seed, hình thoi là tập (b); circular14 và noncircular7 tô khác màu và khác hoa văn.
- `paper/figures/shap_beeswarm_global.png`: 4 lớp chiến thuật, seed 42, tập (a).
- `paper/figures/shap_dependence_top3.png`: 3 đặc trưng đứng đầu, SHAP của 4 đầu ra chiến thuật theo giá trị, seed 42.
- `paper/figures/shap_waterfall_correct.png`, `shap_waterfall_wrong.png`: hai possession chọn trước trong plan, seed 42, log-odds của lớp được dự đoán.

## 7. Giới hạn

- M4 được huấn luyện trên nhãn weak. SHAP cho biết M4 dựa vào gì để tái tạo luật, không cho biết đặc trưng nào định nghĩa chiến thuật. Không diễn giải các con số này theo nghĩa nhân quả.
- Đặc trưng có tương quan với nhau (ví dụ `ball_path_length` với T). SHAP interventional chia phần đóng góp giữa các đặc trưng tương quan theo nền 100 possession, nên một đặc trưng có SHAP thấp vẫn có thể mang thông tin.
- Nhãn người của E-main là tạm thời (`single_annotator=true`, chia đôi rồi rà chéo), cho tới khi có kappa của gói mù. Các nhóm ở mục 5 nhỏ, từ 6 đến 46 pha.
- Sai lệch: D36 (run1 bị dừng, không dùng), D37 (run2 chạy ở ưu tiên thường). Sửa đổi 1 được commit sau khi có SHAP thô nhưng trước mọi bảng tổng hợp.
