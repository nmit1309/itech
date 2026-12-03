# Báo cáo 3d-2: mức sử dụng chiến thuật theo bối cảnh (MÔ TẢ, không PPP)

**Trạng thái:** đã xong mục 1–4. Chưa làm dashboard.
- **Tầng B (chênh lệch tỉ số) không qua cổng** (B1 95,97% < 97%; B2 96,84% < 98%; B3 60/60). Vì vậy báo cáo chỉ có tầng A, với 8 phép so sánh (C1, C2).
- **2/8 phép so sánh đạt quy tắc kết luận**, cả hai thuộc C1 (còn < 2 phút so với > 6 phút trong hiệp): isolation cao hơn, motion_offense thấp hơn.
- Mọi bảng còn lại là **mô tả**.
- Không tính điểm, PPP hay kết quả possession nào. Không nối possession với sự kiện PBP theo cách mới nào.

## 1. D18: vì sao chuyển từ 3d-1 sang 3d-2

`reports/deviations.md` D18 (commit `e728d60`). 3d-1 (PPP theo chiến thuật) không thực hiện vì hai lý do:
- **Cổng G1 không đạt.** G1 = 84,07% < 90% ở lần nối 2. Lần nối 3 (tie-break) chỉ đạt 17,89% ở bước kiểm chứng nên không áp dụng.
- **Lệch chọn.** Kiểm tra lệch chọn của 3d-1 cho thấy run bị loại giàu isolation hơn: giữ − loại = −7,29 điểm %, vượt ngưỡng 5.

3d-2 thay thế bằng phân tích mô tả mức sử dụng. Thứ tự thiết kế:
- 3d-2 được thiết kế **sau** khi đã biết kết quả cổng 3d-0 và kết quả lệch chọn.
- Nhưng **trước** khi tính bất kỳ phân bố chiến thuật nào theo hiệp, thời gian còn lại, shot clock hay tỉ số.

D19 (commit `0f0a8e9`, cùng commit với prereg) gồm ba quyết định của tôi:
- **(a)** Ma trận hiệu chỉnh dùng E-main **trừ** các pha của gói mù. Gói mù rút từ chính bảng đã gán, và 57/217 pha E-main nằm trong gói, nên n = 160.
- **(b)** Ma trận dùng dự đoán M4 **đã khóa** của 3.5b, không chấm model OOF trên nhãn tay.
- **(c)** Độ nhạy (ii) "không lọc" trùng phân tích chính.

### Truy vết

| Bước | Commit / file |
|---|---|
| D18 | `e728d60` |
| Prereg `configs/3d2_prereg.yaml` v1.0 + D19, commit **trước** mọi con số theo bối cảnh | **`0f0a8e9`** |
| Code: `src/smartcoach/evaluation/context_usage.py`, `scripts/context_usage_3d2.py`, `tests/test_context_usage.py` (7 test dữ liệu giả; 353 test đạt) | `c141c6c` |
| Lần chạy duy nhất, từ cây sạch `c141c6c`, 8,8 s | `outputs/3d/context_run1/`, `outputs/3d/context_usage.json` (gitignore) |
| Bảng thô | `reports/3d2/`; sha256 ở `reports/3d2/output_sha256.txt` |

Lệnh: `python scripts/context_usage_3d2.py --out outputs/3d/<run>`. Script từ chối chạy khi `outputs/3d/context_usage.json` đã có.

### Đầu vào và kiểm tra
- **Nhãn chiến thuật:** dùng lại `outputs/3d/tactic_oof.parquet`, không chạy lại. sha256 `8ad0243f…` khớp `reports/3d1/output_sha256.txt`.
  - Nguồn: M4 all21, GroupKFold 5 theo trận, 3 seed, trung bình xác suất.
  - Hai cách đếm: (a) ép chọn argmax 4 lớp (chính); (b) trung bình xác suất 4 lớp (mềm).
  - Có kiểm: cột `tactic` = argmax `p4_*` ở cả 12089 dòng.
- **Tập phân tích:** cả **12089 run dùng được**, không bỏ run nào, không lọc.
- **PBP:** sha256 khớp 60/60 trận. PBP chỉ dùng cho tầng B.
- **`runs_joined.csv` / `team_points.csv` của join_run2:** sha256 khớp. Hai file này chỉ dùng làm kiểm định cho cổng B2 và B3, không dùng làm dữ liệu.
- **Shot clock lúc bắt đầu:** thiếu 0/12089 run (0%), nên giữ biến này.

### Kiểm tra vòng lặp đặc trưng (prereg `feature_overlap`)
- Các biến bối cảnh là hiệp, `game_clock_start`, `shot_clock_start` và chênh lệch tỉ số. Không biến nào nằm trong 21 đặc trưng của M4 (`configs/features.yaml`: tốc độ, khoảng cách, bao lồi, độ trải, quãng đường bóng, số lần đổi người gần bóng).
- Vì vậy `feature_overlap: false` cho C1–C4.
- **Liên hệ gián tiếp** (không gắn cờ): độ dài run T không phải đặc trưng, nhưng tương quan 0,93 với `ball_path_length` (3.4c). Nếu độ dài run khác nhau theo bối cảnh, phân bố theo bối cảnh phản ánh một phần điều đó.

## 2. Cổng tầng B (ngưỡng đặt trước ở prereg)

| Điều kiện | Ngưỡng | Số thô | Kết quả |
|---|---|---|---|
| B1: ô chênh lệch không đổi khi tra ở t + 2 s và t − 2 s | ≥ 97% | 11602/12089 = **95,97%** | **KHÔNG ĐẠT** |
| B2: ô tra theo thời gian khớp ô của `score_margin_start` (join_run2, 10001 run nối được) | ≥ 98% | 9685/10001 = **96,84%** | **KHÔNG ĐẠT** |
| B3: tỉ số cuối trận tra theo thời gian khớp `team_points.csv` (cả hai đội) | 60/60 | **60/60** | ĐẠT |

**Tầng B bị bỏ toàn bộ.** Không báo phân bố theo chênh lệch tỉ số hay clutch, và không chạy C3, C4. Họ Holm có m = 8.

Mô tả thêm, không đổi kết luận. Đây là bảng chéo của B2 (`gate_b2_crosstab.csv`; hàng = ô theo join_run2, cột = ô tra theo thời gian):

| join \ tra | lead_gt5 | trail_gt5 | within5 |
|---|---|---|---|
| lead_gt5 | 2663 | 5 | 3 |
| trail_gt5 | 4 | 2901 | 157 |
| within5 | 146 | 1 | 4121 |

- Gần như mọi chỗ lệch nằm ở mép ±5/±6, và lệch theo một chiều: phép tra cho tỉ số "tốt hơn" cho đội tấn công.
- Giá trị chênh lệch trùng chính xác ở 78,62% run.
- Hai cách đo tỉ số ở hai thời điểm khác nhau:
  - join_run2 lấy tỉ số sau sự kiện cuối của chance **trước**;
  - phép tra lấy tỉ số tới hết giây làm tròn lên của đồng hồ bắt đầu.
- Tôi không đổi quy tắc tra nào.

## 3. Mức sử dụng chính (tầng A, ép chọn, mô tả)

Tỉ lệ % kèm CI 95% bootstrap theo trận (2000 lần, seed 3201). Cột "ambiguous (model)" là tỉ lệ có argmax 5 lớp là `ambiguous`; cột "ambiguous (weak)" là tỉ lệ nhãn weak 3.4c là `ambiguous`. Nguồn: `reports/3d2/usage_by_dimension.csv`.

| Chiều | Ô | n | pick_and_roll | isolation | motion_offense | fast_break | ambiguous (model) | ambiguous (weak) |
|---|---|---|---|---|---|---|---|---|
| Toàn bộ | | 12089 | 42,8 [41,2; 44,4] | 13,1 [12,2; 14,1] | 32,7 [31,3; 34,0] | 11,5 [10,8; 12,2] | 32,1 | 45,0 |
| Hiệp | 1 | 3027 | 40,5 [38,5; 42,7] | 12,1 [11,0; 13,3] | 34,4 [32,2; 36,5] | 13,0 [11,8; 14,3] | 32,0 | 44,5 |
| | 2 | 3065 | 43,1 [41,1; 45,3] | 12,9 [11,5; 14,4] | 32,0 [29,7; 34,2] | 12,0 [10,9; 13,1] | 32,5 | 44,4 |
| | 3 | 3053 | 43,6 [41,4; 45,7] | 12,9 [11,5; 14,3] | 33,0 [31,1; 34,9] | 10,5 [9,3; 11,7] | 32,4 | 44,8 |
| | 4 | 2891 | 43,8 [41,1; 46,3] | 14,5 [12,7; 16,5] | 31,2 [29,2; 33,3] | 10,5 [9,4; 11,6] | 31,7 | 46,5 |
| | phụ | 53 | 52,8 [41,2; 68,8] | 15,1 [5,9; 25,0] | 32,1 [18,8; 52,9] | 0,0 [0,0; 0,0] | 30,2 | 35,8 |
| Thời gian còn lại | > 6 phút | 6237 | 42,1 [40,4; 43,8] | 12,4 [11,3; 13,6] | 34,0 [32,6; 35,5] | 11,5 [10,7; 12,3] | 31,8 | 44,6 |
| | 2–6 phút | 4080 | 43,6 [41,6; 45,7] | 12,4 [11,2; 13,6] | 33,3 [31,4; 35,1] | 10,7 [9,6; 11,8] | 32,5 | 44,7 |
| | < 2 phút | 1772 | 43,2 [40,3; 46,3] | 17,2 [15,4; 19,1] | 26,4 [23,8; 28,9] | 13,3 [11,7; 15,0] | 32,4 | 47,1 |
| Nửa trận | hiệp 1–2 | 6092 | 41,8 [40,2; 43,6] | 12,5 [11,6; 13,5] | 33,2 [31,4; 34,9] | 12,5 [11,5; 13,5] | 32,2 | 44,5 |
| | hiệp 3–4 + phụ | 5997 | 43,8 [41,8; 45,7] | 13,7 [12,4; 15,1] | 32,1 [30,6; 33,7] | 10,4 [9,6; 11,2] | 32,0 | 45,5 |
| Shot clock lúc bắt đầu | ≥ 20 s | 10565 | 41,2 [39,6; 42,8] | 10,3 [9,5; 11,3] | 35,6 [34,0; 37,1] | 12,9 [12,1; 13,8] | 29,4 | 43,0 |
| | < 20 s | 1524 | 53,9 [51,5; 56,5] | 32,2 [29,6; 35,0] | 12,5 [10,3; 14,7] | 1,4 [0,8; 2,0] | 51,3 | 58,5 |

Không ô nào có n < 30.
- **Hiệp phụ** có 53 run từ ít trận, nên CI rộng.
- **fast_break ở hiệp phụ** là 0/53, CI bootstrap suy biến [0; 0].
- **Ô shot clock < 20 s**:
  - Không nằm trong phép so sánh đăng ký nào, nên chỉ là mô tả.
  - Đây là các run bắt đầu giữa chừng một lượt shot clock. Pipeline cắt run ở bóng chết, nên phần lớn là run bắt đầu sau một lần dừng trong cùng lượt tấn công.
  - Ô này có `ambiguous` (model) 51,3%.

## 4. Các phép so sánh đã đăng ký (m = 8; C3, C4 không chạy vì tầng B không qua cổng)

Hiệu = tỉ lệ ở bối cảnh X − tỉ lệ ở bối cảnh tham chiếu, tính bằng điểm %.
- **CI thô:** CI 95% bootstrap theo trận.
- **CI Holm:** khoảng phân vị ở mức 1 − 0,05/(m − r + 1), r là hạng theo p. Áp dụng step-down: dừng ở phép đầu tiên có CI chứa 0.
- **Dấu (a)/(b)/(i)/(iii):** dấu của hiệu ở bốn cách tính: (a) ép chọn, (b) mềm, (i) độ tin cậy ≥ 0,6, (iii) nhãn weak.
- **Kết luận** cần đủ ba điều kiện: CI Holm không chứa 0, cùng dấu ở cả bốn cách tính, và không giao đặc trưng.

Nguồn: `reports/3d2/comparisons.csv`.

| | Chiến thuật | n X / n tham chiếu | Hiệu (a) | CI thô | p | Hạng | CI Holm | Dấu a/b/i/iii | Kết luận |
|---|---|---|---|---|---|---|---|---|---|
| **C1** < 2 phút vs > 6 phút | pick_and_roll | 1772 / 6237 | +1,04 | [−1,37; 3,59] | 0,388 | 8 | [−1,37; 3,59] | + / − / + / + | không |
| | **isolation** | | **+4,85** | [3,15; 6,56] | 0,001 | 1 | **[2,30; 7,38]** | + / + / + / + | **phân biệt được** |
| | **motion_offense** | | **−7,68** | [−10,18; −5,27] | 0,001 | 2 | **[−11,26; −4,16]** | − / − / − / − | **phân biệt được** |
| | fast_break | | +1,80 | [0,15; 3,46] | 0,031 | 7 | [−0,06; 3,73] | + / + / + / + | không (Holm) |
| **C2** hiệp 4 + phụ vs hiệp 1 | pick_and_roll | 2944 / 3027 | +3,45 | [0,43; 6,14] | 0,026 | 6 | [−0,20; 6,70] | + / + / + / + | không (Holm) |
| | isolation | | +2,38 | [0,38; 4,55] | 0,018 | 5 | [−0,07; 5,21] | + / + / + / + | không (Holm) |
| | motion_offense | | −3,14 | [−5,34; −0,82] | 0,012 | 4 | [−6,10; 0,04] | − / − / − / − | không (Holm) |
| | fast_break | | −2,69 | [−4,32; −1,24] | 0,001 | 3 | [−4,83; −0,64] | − / − / − / **+** | không (dấu ở iii) |

- p = 0,001 là giá trị nhỏ nhất đo được với 2000 lần lặp, tức 2/2001.
- **C2 fast_break**: CI Holm không chứa 0, nhưng trên nhãn weak hiệu là +0,09 điểm %, ngược dấu. Theo quy tắc đăng ký, phép này không phải kết luận.

## 5. Độ nhạy (hiệu, điểm %)

| | Chiến thuật | (a) ép chọn | (b) mềm | (i) độ tin cậy ≥ 0,6 | (ii) không lọc | (iii) nhãn weak |
|---|---|---|---|---|---|---|
| C1 | pick_and_roll | +1,04 | −0,31 | +1,27 | = (a) | +2,17 |
| | isolation | +4,85 | +4,90 | +5,97 | = (a) | +6,74 |
| | motion_offense | −7,68 | −6,11 | −9,28 | = (a) | −10,46 |
| | fast_break | +1,80 | +1,53 | +2,04 | = (a) | +1,55 |
| C2 | pick_and_roll | +3,45 | +1,67 | +4,62 | = (a) | +4,07 |
| | isolation | +2,38 | +2,54 | +1,83 | = (a) | +1,18 |
| | motion_offense | −3,14 | −1,90 | −3,14 | = (a) | −5,34 |
| | fast_break | −2,69 | −2,31 | −3,31 | = (a) | +0,09 |
| n (X / tham chiếu) | C1 | 1772 / 6237 | 1772 / 6237 | 1218 / 4228 | 1772 / 6237 | 937 / 3458 |
| | C2 | 2944 / 3027 | 2944 / 3027 | 1991 / 2049 | 2944 / 3027 | 1582 / 1679 |

- **(ii)** trùng phân tích chính. Không có PBP để định nghĩa pha không tổ chức (việc đó cần nối possession ↔ sự kiện, bị cấm ở đây), nên mặc định cũng không lọc.
- **(iii)** chỉ tính trên possession có nhãn weak thuộc 4 lớp: 6650/12089 run. Ở nhãn weak, isolation chiếm 5,2% toàn cục, so với 13,1% khi ép chọn.

### Theo đội tấn công (đối chiếu với xlsx, giống 3.5a; chỉ báo, không chỉnh gì)

Nguồn: `reports/3d2/team_spearman.csv` và `team_share.csv`. Kỳ vọng là K1, K3, K4, K5 của `docs/team_expectations.md`. Spearman tính trên 8 đội, mỗi đội khoảng 4 trận.

| Kỳ vọng | Spearman (ép chọn) | Spearman (mềm) | Cặp đúng chiều | 3.5a (nhãn weak) |
|---|---|---|---|---|
| K1 fast_break | 0,055 | 0,151 | 1/2 | −0,220 (0/2) |
| K3 pick_and_roll | 0,784 | 0,784 | 5/5 | 0,632 (5/5) |
| K4 motion_offense | 0,630 | 0,567 | 6/6 | 0,756 (6/6) |
| K5 isolation (chỉ 3 đội có kỳ vọng) | 0,289 | 0,192 | 2/2 | không trích |

### Ước lượng sai số do phân loại (KHÁM PHÁ, chỉ minh họa độ lớn)

**Ma trận nhầm lẫn của M4 ép chọn:**
- Tập: E-main trừ gói mù, n = 160 (D19).
- Dự đoán: trung bình xác suất 3 seed của các file đã khóa ở 3.5b, argmax trên 4 lớp. Không gọi model nào.
- Cách đọc: hàng là nhãn người, cột là dự đoán.

| người \ model | pick_and_roll | isolation | motion_offense | fast_break |
|---|---|---|---|---|
| pick_and_roll | 20 | 1 | 5 | 3 |
| isolation | 18 | 9 | 2 | 1 |
| motion_offense | 20 | 3 | 35 | 4 |
| fast_break | 12 | 3 | 3 | 21 |

**Hiệu chỉnh tỉ lệ toàn cục** bằng ma trận nghịch đảo (π = (Mᵀ)⁻¹ q, M chuẩn hóa theo hàng):

| | pick_and_roll | isolation | motion_offense | fast_break |
|---|---|---|---|---|
| Trước (ép chọn, 12089 run) | 42,8% | 13,1% | 32,7% | 11,5% |
| Sau hiệu chỉnh | 5,3% | 31,7% | 50,9% | 12,2% |

- Trên E-main, model gán pick_and_roll cho 70/160 pha, trong khi chỉ 20 pha trong số đó là pick_and_roll theo nhãn người.
- Vì vậy phép hiệu chỉnh dời phần lớn tỉ lệ pick_and_roll sang isolation và motion_offense. Mức dịch là hàng chục điểm %, lớn hơn mọi hiệu theo bối cảnh ở mục 4.
- **Hạn chế:**
  - E-main được rút đều theo nhãn gợi ý, không đại diện cho phân bố thật.
  - n = 160, không có CI.
  - Ma trận lấy từ checkpoint 3.5b, không phải từ các model OOF.
  - Không hiệu chỉnh các hiệu theo bối cảnh.
- Kết quả này chỉ cho thấy tỉ lệ sử dụng tuyệt đối từ model **không đáng tin**. Các hiệu ở mục 4 là hiệu giữa các tỉ lệ đã bị lệch cùng một kiểu.

## 6. Kết luận (theo quy tắc đã đăng ký)

1. Trong các possession bắt đầu khi hiệp còn dưới 2 phút, tỉ lệ possession được phân loại là isolation **cao hơn 4,85 điểm %** (CI Holm [2,30; 7,38]; 17,2% so với 12,4%) so với các possession bắt đầu khi hiệp còn trên 6 phút.
2. Trong các possession bắt đầu khi hiệp còn dưới 2 phút, tỉ lệ possession được phân loại là motion_offense **thấp hơn 7,68 điểm %** (CI Holm [−11,26; −4,16]; 26,4% so với 34,0%) so với các possession bắt đầu khi hiệp còn trên 6 phút.

Không phép so sánh nào khác đạt quy tắc. So sánh hiệp 4 + hiệp phụ với hiệp 1 không cho kết luận nào. Không có kết luận theo chênh lệch tỉ số hay clutch, vì tầng B không qua cổng.

## 7. Hạn chế

- **Chỉ mô tả.** Không đánh giá điểm số hay kết quả possession, và không nói chiến thuật nào tốt hơn. Đây là tần suất nhãn của model theo bối cảnh, không phải quan hệ nhân quả.
- **Nhãn từ model** có macro-F1 0,49 trên nhãn người (3.5b, tạm thời). Khác biệt có thể bị kéo nhỏ lại hoặc méo đi. Ma trận nhầm lẫn ở mục 5 cho thấy tỉ lệ tuyệt đối lệch tới hàng chục điểm %, đặc biệt là pick_and_roll bị gán thừa (chỉ báo: precision pick_and_roll của M4 trên E-main là 0,383; xem mục bổ sung 1d).
- **Liên hệ gián tiếp với độ dài run.** Độ dài run không phải đặc trưng nhưng tương quan với `ball_path_length`. Nếu possession cuối hiệp ngắn hơn, một phần hiệu ở C1 có thể đến từ độ dài thay vì từ kiểu chơi.
- **Dữ liệu:** 60 trận của một mùa (2015-16), mỗi đội top 8 chỉ khoảng 4 trận.
- **PBP thuộc NBA.com** (dùng phi thương mại). PBP chỉ dùng cho tầng B và cổng B1–B3. Tầng B không qua cổng nên không được báo.
- **3d-1 bị dừng:** G1 84,07% < 90%. Bảng lệch chọn (giữ − loại): pick_and_roll +2,57, isolation **−7,29**, motion_offense **+6,67**, fast_break −1,96 điểm %. Tie-break lần nối 3 chỉ đạt 17,89% (22/123) ở kiểm chứng: kết quả âm, không áp dụng. 3d-2 không dùng tập nối nào làm dữ liệu.
- **Xác suất OOF** đến từ model học trên 36/60 trận mỗi fold (3d-1).
- **3d-2 được thiết kế sau khi biết kết quả cổng 3d-0** (D18). Chỉ prereg `0f0a8e9` có trước các con số theo bối cảnh.

## 3d-2 bổ sung (trả lời người duyệt; MÔ TẢ / KHÁM PHÁ)

Phần này không tính lại 8 phép so sánh đã đăng ký, không đọc lại nhãn tay, không động vào gói mù và không đổi kết luận ở mục 6.

**Truy vết:**
- Code ở `8781f1c`: `scripts/context_usage_3d2_supp.py`, `src/smartcoach/evaluation/context_supplement.py`, 8 test dữ liệu giả ở `tests/test_context_supplement.py`.
- Chạy một lần từ cây sạch, 9,0 s (`supplement.json`), ra `outputs/3d/context_supp1/`. Bảng chép vào `reports/3d2/supplement/`, sha256 ở `output_sha256.txt` trong cùng thư mục.

**Trước khi tính, script kiểm:**
- sha256 của 9 file 3d-2 đã khóa;
- sha256 của `tactic_oof`;
- điểm hiệu chỉnh khớp `summary.json`;
- Spearman theo đội khớp `team_spearman.csv`.

Bootstrap dùng lại đúng 2000 lần rút theo trận của 3d-2 (seed 3201).

### 1a. Kiểm tra vòng lặp đặc trưng (prereg `feature_overlap`)

**21 đặc trưng của M4** (`configs/features.yaml`):

| | | |
|---|---|---|
| ball_speed_mean | ball_speed_max | ball_speed_std |
| ball_path_length | nearest_player_speed_mean | nearest_player_speed_max |
| nearest_player_speed_std | offense_min_pair_distance_mean | offense_min_pair_distance_min |
| offense_min_pair_distance_std | nearest_defender_distance_mean | nearest_defender_distance_min |
| nearest_defender_distance_std | offense_hull_area_mean | offense_hull_area_max |
| offense_hull_area_std | offense_spread_mean | offense_spread_max |
| offense_spread_std | ball_longitudinal_displacement | nearest_player_switches |

Tất cả được tính từ quỹ đạo. Mã nguồn `features/handcrafted.py` không chứa từ khóa nào về đồng hồ hay hiệp (`clock`, `quarter`, `period`, `time_left`).

**Phân loại từng biến bối cảnh tầng A**, kèm |Spearman| lớn nhất với 21 đặc trưng (n = 12089, `reports/3d2/supplement/feature_context_spearman.csv`):

| Biến bối cảnh | Là đặc trưng | Là biến đổi tất định của đặc trưng | Kết quả | |ρ| lớn nhất (đặc trưng) | ρ với độ dài run T |
|---|---|---|---|---|---|
| Hiệp | không | không | không trùng | 0,067 (ball_speed_mean) | 0,027 |
| Thời gian còn lại (`game_clock_start`) | không | không | không trùng | 0,069 (offense_hull_area_mean) | −0,011 |
| Nửa trận (hàm của hiệp) | không | không | không trùng | 0,058 (nearest_player_speed_std) | 0,023 |
| Shot clock lúc bắt đầu | không | không | **không trùng nhưng có liên quan** | **0,486 (ball_longitudinal_displacement)** | 0,130 |

**Kết luận về cờ:**
- `feature_overlap: false` cho C1 và C2, đúng như prereg.
- Kết luận ở mục 6 giữ nguyên.

**Shot clock (khoản 4 của prompt):**
- Shot clock không phải đặc trưng. Nhưng nó tương quan ρ = 0,486 với `ball_longitudinal_displacement`, và ρ từ 0,22 đến 0,30 với 6 đặc trưng khác.
- Cách hiểu: run bắt đầu với shot clock đầy thường bắt đầu từ sân sau, nên bóng đi xa theo chiều dọc hơn.
- Shot clock không nằm trong phép so sánh đăng ký nào. Bảng theo shot clock ở mục 3 vẫn là mô tả, và một phần chênh lệch giữa hai ô shot clock có thể đến từ đặc trưng này.
- Đã ghi vào Hạn chế.

**Thời gian còn lại so với shot clock** (trường hợp ví dụ trong prompt):
- Spearman −0,004 trên toàn bộ (n = 12089), 0,042 trong ô < 2 phút (n = 1772).
- Lý do liên hệ này không thấy được: pipeline 3.4b đã loại run khi shot clock tắt (`drop_reason = shot_clock_off`: 427 run, không nằm trong 12089).

**Weak labeler 3.4c (khoản 5):**
- `label_possession` chỉ nhận `(trajectory, cfg)`.
- Cả `weak.py` lẫn `configs/labeling.yaml` không chứa từ khóa nào về đồng hồ hay hiệp.
- Vì vậy luật không dùng shot clock hay game clock, và độ nhạy (iii) không bị phụ thuộc vào biến bối cảnh theo cấu trúc.
- **Liên hệ gián tiếp:** luật phụ thuộc độ dài và điểm bắt đầu của run:
  - isolation: thời gian cầm bóng ≥ 50% run;
  - motion: ≥ 3 đường chuyền;
  - fast_break: bóng qua giữa sân trong 4 s đầu.
- Đây là cùng một hạn chế "độ dài run" đã ghi ở mục 7.

### 1b. Hiệu chỉnh bằng ma trận nhầm lẫn (KHÁM PHÁ)

**Ma trận đếm** (n = 160; hàng = nhãn người, cột = dự đoán M4) giữ nguyên như mục 5:

| | pick_and_roll | isolation | motion_offense | fast_break |
|---|---|---|---|---|
| pick_and_roll | 20 | 1 | 5 | 3 |
| isolation | 18 | 9 | 2 | 1 |
| motion_offense | 20 | 3 | 35 | 4 |
| fast_break | 12 | 3 | 3 | 21 |

- **Tổng:** tổng hàng 29 / 30 / 62 / 39; tổng cột 70 / 16 / 45 / 29.
- **Số điều kiện** (chuẩn 2): 6,15 cho ma trận đã chuẩn hóa theo hàng (ma trận được nghịch đảo); 8,55 cho ma trận đếm.
- **Âm hoặc cắt về 0:**
  - Không tỉ lệ hiệu chỉnh điểm nào âm.
  - Phương pháp theo prereg không cắt giá trị nào, kể cả ở điểm lẫn ở các lần rút.
  - Trong bootstrap, pick_and_roll âm ở 42,5% số lần rút, isolation 0,6%, motion_offense 0,45%, fast_break 2,2%.

**CI 95%** (`reports/3d2/supplement/correction_ci.csv`, %). Có ba cách rút:
- "cả hai": q bootstrap theo trận và M rút lại;
- "chỉ q": M cố định;
- "chỉ M": q cố định.

| | Quan sát | Sau hiệu chỉnh | CI cả hai | CI chỉ q | CI chỉ M |
|---|---|---|---|---|---|
| pick_and_roll | 42,8 | 5,3 | [−84,8; 37,7] | [−0,5; 10,9] | [−79,1; 36,3] |
| isolation | 13,1 | 31,7 | [13,8; 84,7] | [28,4; 35,5] | [13,9; 83,7] |
| motion_offense | 32,7 | 50,9 | [31,6; 84,4] | [47,3; 54,4] | [32,3; 84,4] |
| fast_break | 11,5 | 12,2 | [0,6; 30,9] | [10,5; 14,0] | [0,5; 32,5] |

**Cách rút M:**
- M được rút **theo hàng bằng đa thức** từ bảng đếm đã khóa (seed 3202), **không theo trận**.
- Rút theo trận cần đọc lại nhãn người từng possession, việc mà prompt này cấm. 160 pha đến từ 9 trận, nên CI phần M có lẽ còn **hẹp hơn thực tế**.
- Gần như toàn bộ độ rộng đến từ M (n = 160), không đến từ q.

**Kết luận của mục này:** tỉ lệ đã hiệu chỉnh không xác định được với độ chính xác có ích. CI của pick_and_roll trùm từ âm tới 38%. Phép hiệu chỉnh chỉ cho thấy độ lớn của sai số phân loại.

**Hạn chế bổ sung:**
- E-main được rút đều theo nhãn gợi ý, và nhãn gợi ý tương quan với dự đoán của model. Vì vậy P(dự đoán | nhãn thật) ước lượng trên E-main có thể lệch so với tập 12089 run: trong cùng một lớp thật, pha có nhãn gợi ý trùng dự đoán có thể bị lấy quá nhiều hoặc quá ít.
- Phép hiệu chỉnh giả định ma trận chuyển giống nhau ở hai tập; giả định này không kiểm được ở đây.

### 1c. Tương quan theo đội (mô tả)

Nguồn: `reports/3d2/supplement/team_spearman_ci.csv`.
- **n** = số đội có kỳ vọng trong xlsx. Spearman xếp hạng cả 8 đội, đội không có kỳ vọng mã 0.
- **CI:** bootstrap theo trận. Chỉ dùng 1772/2000 lần rút; các lần còn lại thiếu hẳn một đội, vì mỗi đội chỉ khoảng 4 trận.

| Kỳ vọng | n đội | Spearman (ép chọn) | CI 95% | Spearman (mềm) | CI 95% |
|---|---|---|---|---|---|
| K1 fast_break | 3 | không đủ để diễn giải | | không đủ để diễn giải | |
| K3 pick_and_roll | 6 | 0,784 | [0,37; 0,87] | 0,784 | [0,32; 0,87] |
| K4 motion_offense | 5 | 0,630 | [0,14; 0,88] | 0,567 | [0,08; 0,94] |
| K5 isolation | 3 | không đủ để diễn giải | | không đủ để diễn giải | |

- K3 và K4 có CI dương nhưng rất rộng.
- Mức trên của CI K3 (0,87) là giá trị lớn nhất mà phép xếp hạng có mã ràng buộc này cho phép. Tức là bootstrap thường cho thứ tự đúng hoàn toàn, nhưng chỉ dựa trên 8 đội, mỗi đội khoảng 4 trận.

### 1d. Bảng tỉ lệ toàn cục (mô tả)

Nguồn: `reports/3d2/supplement/global_shares.csv`, `weak_by_forced.csv`.

| Chiến thuật | OOF argmax (12089) | OOF mềm (12089) | Nhãn weak (6650 run có nhãn 4 lớp) | Nhãn người E-main (160) | M4 3.5b trên cùng 160 pha |
|---|---|---|---|---|---|
| pick_and_roll | 42,8 | 42,7 | 52,3 | 18,1 | 43,8 |
| isolation | 13,1 | 14,8 | 5,2 | 18,8 | 10,0 |
| motion_offense | 32,7 | 29,9 | 34,9 | 38,8 | 28,1 |
| fast_break | 11,5 | 12,6 | 7,6 | 24,4 | 18,1 |

**Mẫu số** (sửa ở v1.0.1; số dẫn xuất ở `reports/derived_numbers.json`, từ `weak_by_forced.csv`):
- Nhãn weak 52,3% = 3478 / 6650: chỉ tính run luật có nhãn 4 lớp, bỏ 5439 run `ambiguous`.
- OOF argmax 42,8% = 5173 / 12089: tính mọi run, kể cả run `ambiguous`.
- Hai mẫu số khác nhau, nên không so trực tiếp hai tỉ lệ này. Trên **đúng 6650 run luật có nhãn**, OOF ép chọn pick_and_roll ở 2776 run, tức **41,7%**.

**Về cột nhãn người E-main:**
- Phân bố E-main là do **lấy mẫu phân tầng** theo nhãn gợi ý, không phải tần suất thật. **Vì vậy không dùng 18,1% để kết luận model gán thừa pick_and_roll.** Con số này không ước lượng tỉ lệ pick_and_roll trên 12089 run.
- Cột này lấy từ tổng hàng và tổng cột của ma trận đã khóa (E-main trừ gói mù), không đọc lại nhãn.

**Chỉ báo gán thừa: precision pick_and_roll của M4 trên E-main** (`reports/3.5b/metrics/metrics.csv`, 4 lớp, n = 217, đã khóa ở 3.5b):
- Precision là 0,377 / 0,381 / 0,391 theo ba seed, trung bình 0,383. Nghĩa là chỉ khoảng 38,3% số pha model gán pick_and_roll được người gán là pick_and_roll (với seed đầu tiên, model dự đoán pick_and_roll ở 61 pha).
- **Hạn chế:** precision phụ thuộc tỉ lệ lớp trong mẫu. E-main được rút theo nhãn gợi ý, nên đây chỉ là chỉ báo, không phải mức gán thừa của toàn tập.

**So với luật weak trên cùng mẫu số, model không khuếch đại:**
- Trên 6650 run luật có nhãn, luật weak cho pick_and_roll 52,3%, OOF cho 41,7%.
- Model học từ chính nhãn này. Phần pick_and_roll sai mà precision cho thấy có thể một phần đến từ luật.

**Phần thêm của model nằm ở run luật không kích hoạt** (bảng chéo nhãn weak × ép chọn):
- Trong 5173 run model gán pick_and_roll, 2397 run (46,3%) có nhãn weak `ambiguous`.
- Trên 5439 run `ambiguous`, model ép chọn: pick_and_roll 44,1%, isolation 21,6%, motion_offense 18,9%, fast_break 15,5%.

**Isolation đi theo chiều ngược lại:** luật weak cho 5,2%, model 13,1%, và trên E-main người gán 18,8% (mẫu phân tầng).

### 1e. C1 khi bỏ các run bị cắt vì hết giờ hiệp (KHÁM PHÁ, thiết kế sau khi thấy kết quả 3d-2)

- **Quy tắc:** bỏ run có `game_clock_end` ≤ 1 s (tracking).
- **Chỉ 2/12089 run bị bỏ**, cả hai trong ô < 2 phút; ô > 6 phút và 2–6 phút không mất run nào. Phần lớn run như vậy đã bị pipeline 3.4b loại từ trước (`shot_clock_off`, 427 run).
- Vì vậy phép lọc này gần như không thay đổi gì. Nó **không** trả lời được câu hỏi về pha ngắn cuối hiệp ngoài tập 12089. Run cuối hiệp bị thiếu do pipeline là một hạn chế đã biết (lệch chọn mẫu).

Nguồn: `reports/3d2/supplement/c1_no_buzzer.csv`. n = 1770 / 6237.

| Chiến thuật | Hiệu (a), điểm % | CI 95% thô | CI ở mức Holm đã đăng ký của cùng phép | Dấu a/b/i/iii | Hiệu đã khóa |
|---|---|---|---|---|---|
| pick_and_roll | +1,08 | [−1,33; 3,64] | (hạng 8) [−1,33; 3,64] | + / − / + / + | +1,04 |
| isolation | +4,76 | [3,05; 6,48] | (hạng 1) [2,26; 7,14] | + / + / + / + | +4,85 |
| motion_offense | −7,65 | [−10,15; −5,22] | (hạng 2) [−11,25; −4,12] | − / − / − / − | −7,68 |
| fast_break | +1,81 | [0,17; 3,47] | (hạng 7) [−0,04; 3,73] | + / + / + / + | +1,80 |

Trả lời câu hỏi: hiệu isolation (+4,76) và motion_offense (−7,65) **vẫn còn** khi bỏ 2 run này. Đây không phải phép thử mới; kết luận đã đăng ký không đổi.

### Bổ sung vào Hạn chế (mục 7)

- **Shot clock lúc bắt đầu tương quan với một đặc trưng của model** (ρ = 0,486 với `ball_longitudinal_displacement`). Bảng theo shot clock (mô tả) có thể phản ánh một phần đặc trưng này. Không ảnh hưởng C1 và C2.
- **Hiệu chỉnh bằng ma trận nhầm lẫn có CI rất rộng** (pick_and_roll [−84,8; 37,7]%). E-main rút đều theo nhãn gợi ý, mà nhãn gợi ý tương quan với dự đoán, nên P(dự đoán | nhãn thật) có thể lệch. CI phần M không tính theo trận.
- **Kiểm tra theo đội:** K1 và K5 chỉ có 3 đội có kỳ vọng nên không diễn giải. K3 và K4 có CI rộng.
- **Thiếu pha cuối hiệp:** pipeline đã bỏ run khi shot clock tắt (427 run). Ô < 2 phút vì vậy không đại diện cho mọi pha cuối hiệp.
