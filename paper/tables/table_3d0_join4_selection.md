# Bảng: lệch chọn của phép nối play-by-play, lần nối 4 (3d-0, khám phá)

> KHÁM PHÁ · phép nối PBP lần 4 (prereg v1.5, `join_v4`, sai lệch D39) chọn sau khi thấy dữ liệu của lần 1–3 và số chẩn đoán. G1 đạt (92,93%) nhưng kiểm tra lệch chọn không đạt, nên phần nối play-by-play đã đóng hẳn. Nguồn: `reports/3d-0_join4_report.md`, bảng thô `reports/3d0/run4/` (`selection_tactic_share.csv`, `selection_tactic_by_drop_kind.csv`, `selection_numeric.csv`, `selection_time_cell.csv`), lần chạy duy nhất từ commit sạch `5e8dba1`. Chiến thuật là dự đoán ngoài fold của M4 (xgboost all21, trung bình 3 seed), ép chọn về 4 lớp; đây là phân bố của model, không phải tần suất thật.

**a. Phân bố chiến thuật ép chọn, run giữ (nối được, biết đội) so với run bị loại**

| Nhóm | n | pick_and_roll | isolation | motion_offense | fast_break |
|---|---|---|---|---|---|
| Giữ | 11072 | 43,27% | 11,93% | 33,43% | 11,37% |
| Loại | 1017 | 37,56% | 25,57% | 24,48% | 12,39% |
| Chênh (giữ − loại), điểm % | | +5,71 | **−13,63** | +8,94 | −1,02 |
| Loại: không nối được | 855 | 38,13% | 23,16% | 26,43% | 12,28% |
| Loại: không xác định đội | 162 | 34,57% | 38,27% | 14,20% | 12,96% |

Ngưỡng lệch đăng ký trước: > 5 điểm %. Quy tắc dừng xét `isolation` và `fast_break`; `isolation` vượt nên kiểm tra lệch chọn không đạt. Lần nối này không còn run khớp mơ hồ.

**b. Bối cảnh và nhãn weak**

| | Giữ | Loại |
|---|---|---|
| T, trung vị (frame) | 59 | 47 |
| `duration_s`, trung vị (p25–p75) | 11,80 (8,04–16,00) | 9,28 (6,44–13,44) |
| Hiệp 4 / hiệp phụ | 24,50% | 22,71% |
| Thời gian còn lại trong hiệp, trung vị (s) | 371,57 | 375,13 |
| `control_confidence`, trung vị | 0,979 | 0,986 |
| Độ tin cậy ép chọn, trung vị | 0,683 | 0,707 |
| Nhãn weak 3.4c: isolation | 2,66% | 5,11% |
| Nhãn weak 3.4c: ambiguous | 43,79% | 58,11% |

Nhãn weak là mô tả thêm ngoài prereg, chỉ để giải thích (`reports/derived_numbers.json`, `scripts/derive_numbers.py`). Kiểu bắt đầu và chênh lệch tỉ số không có cho 855 run không nối được, nên không so sánh.
