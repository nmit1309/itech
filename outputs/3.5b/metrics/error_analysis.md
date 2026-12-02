# Phần C: phân tích lỗi (single_annotator=true | TẠM THỜI: một người gán, chưa có kappa của gói mù (docs/eval_preregistration.md, Sửa đổi 2))

Model tốt nhất (đăng ký, theo macro-F1 trung bình 3 seed trên E-main): **M4_xgboost_all21**. Đúng/sai tính theo tỉ lệ seed đúng (0, 1/3, 2/3, 1), không gộp seed. E-main n = 217, 9 trận.
Ghi chú chỉ có ở dòng 1–150, nên mọi thẻ chỉ có nghĩa trong E-careful; dòng không ghi chú KHÔNG có nghĩa là không lỗi.

## Tỉ lệ sai theo thẻ ghi chú (A6 v2), E-main

| thẻ | n | tỉ lệ đúng | tỉ lệ sai |
|---|---|---|---|
| possession_cut_error | 1 | 1.000 | 0.000 |
| two_phase | 2 | 1.000 | 0.000 |
| early_offense | 23 | 0.246 | 0.754 |
| player_id_error | 2 | 0.500 | 0.500 |
| screen_false_positive | 10 | 0.200 | 0.800 |
| screen_missed | 1 | 1.000 | 0.000 |
| handler_misassign | 1 | 0.000 | 1.000 |
| pick_and_pop | 2 | 0.500 | 0.500 |
| handoff | 2 | 0.000 | 1.000 |
| post_up | 1 | 0.000 | 1.000 |
| low_confidence | 8 | 0.208 | 0.792 |
| backcourt_time | 2 | 0.500 | 0.500 |
| có ghi chú, không thẻ | 28 | 0.571 | 0.429 |
| không ghi chú (chủ yếu dòng 151–300) | 148 | 0.471 | 0.529 |
| toàn bộ E-main | 217 | 0.456 | 0.544 |

## Đồng ý model–người theo lớp, tách theo thẻ possession_cut_error / early_offense

| lớp (người) | thẻ | nhóm | n | đồng ý model–người |
|---|---|---|---|---|
| pick_and_roll | possession_cut_error | có thẻ | 0 | nan |
| pick_and_roll | possession_cut_error | có ghi chú, không thẻ này | 13 | 0.564 |
| pick_and_roll | possession_cut_error | không ghi chú | 26 | 0.641 |
| pick_and_roll | early_offense | có thẻ | 0 | nan |
| pick_and_roll | early_offense | có ghi chú, không thẻ này | 13 | 0.564 |
| pick_and_roll | early_offense | không ghi chú | 26 | 0.641 |
| isolation | possession_cut_error | có thẻ | 1 | 1.000 |
| isolation | possession_cut_error | có ghi chú, không thẻ này | 17 | 0.059 |
| isolation | possession_cut_error | không ghi chú | 22 | 0.227 |
| isolation | early_offense | có thẻ | 8 | 0.000 |
| isolation | early_offense | có ghi chú, không thẻ này | 10 | 0.200 |
| isolation | early_offense | không ghi chú | 22 | 0.227 |
| motion_offense | possession_cut_error | có thẻ | 0 | nan |
| motion_offense | possession_cut_error | có ghi chú, không thẻ này | 32 | 0.479 |
| motion_offense | possession_cut_error | không ghi chú | 53 | 0.541 |
| motion_offense | early_offense | có thẻ | 13 | 0.308 |
| motion_offense | early_offense | có ghi chú, không thẻ này | 19 | 0.596 |
| motion_offense | early_offense | không ghi chú | 53 | 0.541 |
| fast_break | possession_cut_error | có thẻ | 0 | nan |
| fast_break | possession_cut_error | có ghi chú, không thẻ này | 6 | 0.778 |
| fast_break | possession_cut_error | không ghi chú | 47 | 0.411 |
| fast_break | early_offense | có thẻ | 2 | 0.833 |
| fast_break | early_offense | có ghi chú, không thẻ này | 4 | 0.750 |
| fast_break | early_offense | không ghi chú | 47 | 0.411 |

Ô có n nhỏ (< 5) chỉ mang tính mô tả.

## Tỉ trọng lỗi theo nhóm thẻ, E-careful (n = 102, lỗi kỳ vọng = 56.33)

Một possession có thể thuộc nhiều nhóm nên tổng tỉ trọng có thể > 1. Nhóm `data` = giới hạn dữ liệu (cắt possession, ID, ném phạt/biên, gán handler); `definition` = ranh giới định nghĩa nhãn (early offense, hai giai đoạn, pick-and-pop, handoff, post-up, thời gian ở nửa sân sau); `screen_detector` = detector screen của Stage 2.

| nhóm thẻ | n possession | lỗi kỳ vọng | tỉ trọng lỗi |
|---|---|---|---|
| data | 4 | 2.000 | 0.036 |
| definition | 31 | 21.333 | 0.379 |
| screen_detector | 11 | 8.000 | 0.142 |
| low_confidence | 8 | 6.333 | 0.112 |
| không thẻ nào | 61 | 28.667 | 0.509 |

## 10 possession minh họa (seed 35100, ngoài 60 pha gói mù)

| file | pipe_id | lý do chọn | nhãn người | M4_xgboost_all21 (s42/s43/s44) | thẻ |
|---|---|---|---|---|---|
| outputs/3.5b/figures/01_0021500504_0029.png | 0021500504_0029 | pick_and_roll, đúng | pick_and_roll | pick_and_roll/pick_and_roll/pick_and_roll | — |
| outputs/3.5b/figures/02_0021500491_0195.png | 0021500491_0195 | pick_and_roll, sai | pick_and_roll | fast_break/fast_break/fast_break | low_confidence |
| outputs/3.5b/figures/03_0021500498_0169.png | 0021500498_0169 | isolation, đúng | isolation | isolation/isolation/isolation | — |
| outputs/3.5b/figures/04_0021500492_0253.png | 0021500492_0253 | isolation, sai | isolation | pick_and_roll/ambiguous/ambiguous | screen_false_positive |
| outputs/3.5b/figures/05_0021500491_0145.png | 0021500491_0145 | motion_offense, đúng | motion_offense | motion_offense/motion_offense/motion_offense | — |
| outputs/3.5b/figures/06_0021500493_0200.png | 0021500493_0200 | motion_offense, sai | motion_offense | fast_break/fast_break/fast_break | early_offense |
| outputs/3.5b/figures/07_0021500495_0218.png | 0021500495_0218 | fast_break, đúng | fast_break | fast_break/fast_break/fast_break | — |
| outputs/3.5b/figures/08_0021500504_0237.png | 0021500504_0237 | fast_break, sai | fast_break | ambiguous/ambiguous/ambiguous | — |
| outputs/3.5b/figures/09_0021500495_0057.png | 0021500495_0057 | sai, thẻ early_offense | motion_offense | fast_break/fast_break/fast_break | early_offense |
| outputs/3.5b/figures/10_0021500504_0218.png | 0021500504_0218 | sai, thẻ screen_false_positive | motion_offense | fast_break/fast_break/fast_break | early_offense, screen_false_positive, low_confidence |

