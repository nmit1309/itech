# Bảng: mức sử dụng chiến thuật theo bối cảnh (3d-2, MÔ TẢ)

> MÔ TẢ, không đo điểm số hay kết quả possession. Nguồn: `reports/3d-2_report.md`, bảng thô `reports/3d2/`, lần chạy duy nhất từ commit sạch `c141c6c`; prereg `configs/3d2_prereg.yaml` (`0f0a8e9`), commit trước mọi con số theo bối cảnh. Chiến thuật là dự đoán ngoài fold của M4 (xgboost all21, trung bình 3 seed), ép chọn về 4 lớp, trên cả 12089 possession; đây là phân bố của model (macro-F1 0,49 trên nhãn người), không phải tần suất thật. CI 95% bootstrap theo trận (60 trận, 2000 lần). Chênh lệch tỉ số (tầng B) không qua cổng ổn định (B1 95,97% < 97%, B2 96,84% < 98%) nên không báo.

**a. Tỉ lệ ép chọn (%) theo bối cảnh**

| Bối cảnh | n | pick_and_roll | isolation | motion_offense | fast_break |
|---|---|---|---|---|---|
| Toàn bộ | 12089 | 42,8 [41,2; 44,4] | 13,1 [12,2; 14,1] | 32,7 [31,3; 34,0] | 11,5 [10,8; 12,2] |
| Hiệp 1 | 3027 | 40,5 [38,5; 42,7] | 12,1 [11,0; 13,3] | 34,4 [32,2; 36,5] | 13,0 [11,8; 14,3] |
| Hiệp 4 | 2891 | 43,8 [41,1; 46,3] | 14,5 [12,7; 16,5] | 31,2 [29,2; 33,3] | 10,5 [9,4; 11,6] |
| Còn > 6 phút trong hiệp | 6237 | 42,1 [40,4; 43,8] | 12,4 [11,3; 13,6] | 34,0 [32,6; 35,5] | 11,5 [10,7; 12,3] |
| Còn 2–6 phút | 4080 | 43,6 [41,6; 45,7] | 12,4 [11,2; 13,6] | 33,3 [31,4; 35,1] | 10,7 [9,6; 11,8] |
| Còn < 2 phút | 1772 | 43,2 [40,3; 46,3] | 17,2 [15,4; 19,1] | 26,4 [23,8; 28,9] | 13,3 [11,7; 15,0] |

Hiệp 2, 3, hiệp phụ (n = 53), nửa trận và shot clock: `reports/3d-2_report.md` mục 3.

**b. Phép so sánh đã đăng ký (Holm, m = 8), hiệu theo điểm %**

| So sánh | Chiến thuật | Hiệu | CI Holm | Cùng dấu ở 4 cách đếm | Kết luận |
|---|---|---|---|---|---|
| < 2 phút vs > 6 phút | isolation | +4,85 | [2,30; 7,38] | có | phân biệt được |
| < 2 phút vs > 6 phút | motion_offense | −7,68 | [−11,26; −4,16] | có | phân biệt được |
| < 2 phút vs > 6 phút | pick_and_roll | +1,04 | [−1,37; 3,59] | không | không |
| < 2 phút vs > 6 phút | fast_break | +1,80 | [−0,06; 3,73] | có | không |
| Hiệp 4 + phụ vs hiệp 1 | pick_and_roll | +3,45 | [−0,20; 6,70] | có | không |
| Hiệp 4 + phụ vs hiệp 1 | isolation | +2,38 | [−0,07; 5,21] | có | không |
| Hiệp 4 + phụ vs hiệp 1 | motion_offense | −3,14 | [−6,10; 0,04] | có | không |
| Hiệp 4 + phụ vs hiệp 1 | fast_break | −2,69 | [−4,83; −0,64] | không (nhãn weak +0,09) | không |

Bốn cách đếm: ép chọn, xác suất mềm, độ tin cậy ≥ 0,6, nhãn weak 3.4c. Hiệu chỉnh bằng ma trận nhầm lẫn (E-main trừ gói mù, n = 160, khám phá) đổi tỉ lệ toàn cục tới hàng chục điểm % (pick_and_roll 42,8% → 5,3%), nên chỉ các hiệu giữa bối cảnh được diễn giải, và chỉ như tần suất nhãn của model.
