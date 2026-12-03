# Bảng: lệch chọn của phép nối play-by-play (3d-1, khám phá)

> KHÁM PHÁ · phép nối PBP lần 2 chọn sau khi thấy dữ liệu; cổng G1 không đạt (84,07% < 90%). Nguồn: `reports/3d-1_report.md` mục 2, bảng thô `reports/3d1/` (`selection_tactic_share.csv`, `selection_tactic_by_drop_kind.csv`, `selection_numeric.csv`), lần chạy duy nhất từ commit sạch `026acc7`. Chiến thuật là dự đoán ngoài fold của M4 (xgboost all21, trung bình 3 seed), ép chọn về 4 lớp; đây là phân bố của model, không phải tần suất thật.

**a. Phân bố chiến thuật ép chọn, run giữ (nối được, biết đội) so với run bị loại**

| Nhóm | n | pick_and_roll | isolation | motion_offense | fast_break |
|---|---|---|---|---|---|
| Giữ | 10001 | 43,24% | 11,82% | 33,83% | 11,12% |
| Loại | 2088 | 40,66% | 19,11% | 27,16% | 13,07% |
| Chênh (giữ − loại), điểm % | | +2,57 | **−7,29** | **+6,67** | −1,96 |
| Loại: không nối được | 1032 | 38,76% | 20,45% | 28,59% | 12,21% |
| Loại: khớp mơ hồ | 894 | 43,96% | 14,09% | 27,85% | 14,09% |
| Loại: không xác định đội | 162 | 34,57% | 38,27% | 14,20% | 12,96% |

Ngưỡng lệch đăng ký trước: > 5 điểm %. Quy tắc dừng xét `isolation` và `fast_break`; `isolation` vượt nên không ước lượng PPP theo chiến thuật.

**b. Bối cảnh và nhãn weak**

| | Giữ | Loại |
|---|---|---|
| T, trung vị (frame) | 60 | 52 |
| `duration_s`, trung vị (p25–p75) | 11,88 (8,16–16,00) | 10,30 (6,64–14,73) |
| Hiệp 4 / hiệp phụ | 23,86% | 26,72% |
| Thời gian còn lại trong hiệp, trung vị (s) | 376,0 | 357,5 |
| `control_confidence`, trung vị | 0,979 | 0,981 |
| Độ tin cậy ép chọn, trung vị | 0,682 | 0,694 |
| Nhãn weak 3.4c: isolation | 2,61% | 4,07% |
| Nhãn weak 3.4c: ambiguous | 43,71% | 51,15% |

Nhãn weak là mô tả thêm ngoài prereg, chỉ để giải thích. Kiểu bắt đầu và chênh lệch tỉ số không có cho 1926 run không nối được, nên không so sánh.
