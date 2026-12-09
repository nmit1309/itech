> Bản chép ngày 03/12. Một số số đã được đính chính, xem docs/paper_table3_sources.md và reports/4b_report.md mục 8.

# Tổng hợp kết quả để viết phần Kết quả (Results)

Cập nhật ngày 03/12/2026, đến tag `v1.1-results`.

> **Trước khi đưa số nào vào bài:** đối chiếu với `reports/numbers_registry.csv`. Bản tổng hợp này gom lại từ các báo cáo của từng phase. Số trong sổ mới là số chính thức. Ký hiệu "±" là độ lệch chuẩn qua 3 seed. Khoảng trong ngoặc vuông là CI 95% bootstrap theo trận.

---

## Thông điệp chính (dùng cho Tóm tắt và Kết luận)
1. Học từ nhãn weak, XGBoost cho kết quả **ngang luật ở những pha luật có quyết định**, và **mở rộng được sang những pha luật bỏ trống**. Trên nhãn người, model hơn luật +0,159 macro-F1.
2. **Test trên nhãn weak xếp hạng model sai.** Model chuỗi (LSTM) đứng đầu trên test weak nhưng tụt xuống giữa bảng trên nhãn người. Vì vậy phải đánh giá trên nhãn người.
3. **Circularity đo được hai lần**: trên nhãn weak và trên nhãn người. So với nhãn người, nó nhỏ đi nhưng vẫn còn.
4. Theo bối cảnh thời gian: khi hiệp còn dưới 2 phút, tỉ lệ possession **được model phân loại** là isolation tăng, và motion offense giảm.
5. (Kết quả âm) Sau 4 lần nối, G1 lên được 92,93%, nhưng các possession không nối được thiên lệch rõ về isolation (−13,63 điểm %). Vì vậy **không đánh giá được hiệu quả (PPP) của từng chiến thuật**, và không có tầng đề xuất chiến thuật.

---

## R1. Dữ liệu và tập đánh giá
- **Dữ liệu tracking:** SportVU, 60 trận mùa 2015-16, gồm 15.040 run và 12.089 possession.
- **Luật weak 3.4c:** gán nhãn cho 6.650/12.089 run (55,0%). Phần còn lại là `ambiguous`.
- **Nhãn người:** 300 possession thuộc 10 trận.
  - Phân bố: motion 96, fast_break 63, isolation 54, pick_and_roll 54, unclear 33.
  - Mẫu được rút đều 75 pha cho mỗi nhãn gợi ý, nên phân bố này **không phản ánh tần suất thật**.
- **Khớp với pipeline:** 229/300 possession.
- **Rò dữ liệu:** 148/229 possession từng nằm trong train hoặc val. Toàn bộ M1–M6 được huấn luyện lại, loại 602 id (`data/splits/excluded_ids_602.csv`).
- **Tập đánh giá chính E-main:** 217 possession, 9 trận (pick_and_roll 39, isolation 40, motion 85, fast_break 53). CI chỉ dựa trên 9 cluster.
- **Quy trình gán:** chia đôi rồi rà chéo. Không còn nhãn riêng của từng người, nên **không có kappa**.
- **Khác biệt giữa hai người gán:**
  - đồng ý với nhãn gợi ý: A 0,712, B 0,819 (OR 2,03 [1,10; 3,73]);
  - số pha gán unclear: A 32, B 1.

## R2. Khả năng học lại luật (test weak, sau khi huấn luyện lại)

| Model | macro-F1, test weak |
|---|---|
| T-only (M2) | 0,273 |
| XGB noncircular7 (M5) | 0,304 ± 0,036 |
| XGB circular14 | 0,492 |
| XGB all21 (M4) | 0,496 |
| LSTM (M6) | 0,556 ± 0,018 |

Mốc tham chiếu từ 3.5a: chance 0,200, nhãn xáo trộn 0,177. Cần kiểm lại hai mốc này trong sổ, vì có thể là số trước khi huấn luyện lại.

Diễn giải: đây chỉ là mức model **học lại được luật**, chưa phải độ đúng về chiến thuật.

## R3. Kết quả chính trên nhãn người (E-main, đọc nhãn người một lần cho mỗi model × seed)

| Model | macro-F1, nhãn người | Hiệu so với luật weak M3 |
|---|---|---|
| XGB all21 (M4) | **0,491 ± 0,014** | **+0,159 [0,070; 0,239]** |
| LSTM (M6) | 0,390 ± 0,014 | +0,059 [−0,002; 0,118] |
| XGB noncircular7 (M5) | 0,364 ± 0,030 | không vượt |
| T-only (M2) | 0,351 | không vượt |
| Luật weak 3.4c (M3) | 0,331 | — |

## R4. Lợi thế của model nằm ở đâu (khám phá)
- M3 trả về `ambiguous` ở 98/217 pha.
- Trên 119 pha mà luật có quyết định, M4 − M3 = +0,028 [−0,042; 0,104], tức **ngang nhau**.
- Lợi thế của M4 đến từ những pha luật bỏ trống. Khi ép M4 chọn 1 trong 4 lớp, macro-F1 đạt 0,530.

## R5. Circularity
- Khoảng cách all21 − noncircular7:
  - trên test weak: 0,193;
  - trên nhãn người: 0,126 [0,043; 0,212].
- Tách theo người gán: nửa A +0,185, nửa B +0,091 [−0,043; 0,227].
- Lưu ý diễn giải: người gán đã thấy nhãn gợi ý từ một luật dùng các đặc trưng trùng với M4. Vì vậy một phần lợi thế của all21 có thể đến từ việc nhãn bị neo theo gợi ý.

## R6. Test weak xếp hạng model sai
- Spearman giữa thứ hạng trên test weak và thứ hạng trên nhãn người (mức model × seed): 0,58. Bỏ M1 thì còn 0,34 [−0,28; 0,67].
- LSTM: 0,556 trên weak, chỉ 0,390 trên nhãn người.
- M5 seed 43: tệ nhất trên weak, tốt nhất trên nhãn người.

## R7. Phân tích lỗi
- **Isolation là lớp yếu nhất:** F1 0,25–0,31.
- **Nhầm lẫn lớn nhất:** motion → pick_and_roll. Precision của pick_and_roll (M4) chỉ 0,383 (các seed 0,377 / 0,381 / 0,391).
- Ranh giới early offense chiếm 37,9% số lỗi ở nửa A.

## R8. Độ nhạy: gán lại 36 pha bất nhất (review_v2)
- Nguồn: A và B tự gán (`source=human`, xác nhận ngày 03/12; tên file "AI gợi ý" chỉ là tên còn sót lại). Nhãn gán chung, một cột, nên không tính được độ đồng thuận giữa A và B. Chỉ dùng làm độ nhạy, không thay nhãn chính, vì 36 pha được chọn sau khi đã thấy chỗ bất nhất.
- 14/34 pha đổi nhãn. Nửa B có 11 pha chiến thuật chuyển thành unclear. Nửa A có 3 pha unclear chuyển thành chiến thuật.
- **Kết luận chính không đổi:**
  - M4 E-main: 0,491 → 0,490;
  - M4 − M3: +0,159 → +0,149 [0,067; 0,220].
- Trên riêng nửa A, lợi thế của M4 so với luật không chắc chắn ở cả hai phiên bản: v1 +0,120 [0,003; 0,226], v2 +0,102 [−0,012; 0,215].
- Khám phá, dựa trên ghi chú của người gán (mã hóa bằng luật từ khóa viết sau khi đã đọc ghi chú):
  - 61,1% trong 36 pha là bóng chết, ném phạt hoặc tranh bóng bật bảng;
  - 21/25 pha không khớp pipeline thuộc loại này.

  Nghĩa là bất nhất giữa A và B chủ yếu nằm ở các đoạn bóng chết do Stage 1 cắt, và pipeline chính đã loại phần lớn các đoạn này.

## R9. Nối play-by-play (3d-0): kết quả âm
- Cổng chất lượng đặt trước:
  - G1: ≥ 90% possession nối được với sự kiện kết thúc;
  - G2: ≥ 57/60 trận có tổng điểm khớp tỉ số cuối;
  - G3: đội tấn công sai ≤ 2%.
- **Lần 1, nối theo eventId:** G1 38,9%, G3 2,78%. EVENTNUM của PBP không trùng eventId của tracking ở 16–26/60 trận.
- **Lần 2, nối theo đồng hồ:** G1 84,07% (không đạt), G2 và G3 đạt.
- **Kiểm tra lệch chọn:** run không nối được ngắn hơn và có tỉ lệ isolation khác 7,29 điểm %. Quy tắc dừng kích hoạt.
- **Lần 3, tie-break theo khoảng cách:** độ chính xác 17,89%, bị bác.
- **Chẩn đoán trước lần 4:** 1926 run chưa nối (15,93%) được chia thành hai nhóm:
  - mơ hồ, 7,40%: có nhiều chance ứng viên;
  - không có sự kiện trong cửa sổ, 8,54%: lệch đồng hồ có hệ thống (trung vị −0,89 s), sự kiện nằm sát mép cửa sổ, hoặc PBP không ghi lại pha dừng.

  Lần 3 sai có hệ thống: trong 101 run sai, 97 run chọn chance *sau* đáp án.
- **Lần 4, lần cuối, đăng ký trước ở prereg v1.5 (D39):** chọn sự kiện kết thúc sớm nhất cho nhóm mơ hồ, và dời cửa sổ về trung vị độ lệch của từng trận × hiệp. Không dùng cửa sổ dự phòng, vì tham số của nó được chọn sau khi đã xem dữ liệu.

  | Cổng | Ngưỡng | Kết quả lần 4 |
  |---|---|---|
  | G1 | ≥ 90% | **92,93%** (11.234/12.089), đạt |
  | G2 | ≥ 57/60 | 60/60, đạt |
  | G3 | ≤ 2% | 0,46%, đạt |
  | G4a: sự kiện là FGA hoặc lỗi ném, trên run mới nối | ≥ 90% | 93,15%, đạt |
  | G4b: khớp eventId, trên run mới nối | ≥ 85% | 87,88%, đạt |
  | **Lệch chọn** (isolation, nhóm giữ − nhóm loại) | ≤ 5 điểm % | **−13,63**, **trượt** |

- Nối thêm các run dễ làm phần còn lại càng lệch: isolation chiếm 25,57% ở nhóm bị loại, so với 11,93% ở nhóm giữ (ở lần 2 chênh −7,29). Isolation tập trung ở các run không suy được đội và các run không có sự kiện PBP.
- Riêng 1071 run mới nối có G3 = 2,43%: lỗi suy đội cao hơn hẳn so với các run nối được từ lần 2.
- **Hệ quả: phần nối PBP đóng hẳn sau 4 lần.** Không tính PPP theo chiến thuật, nên không có tầng đề xuất chiến thuật (D18, D39). Lý do không phải chỉ thiếu mẫu: PPP tính trên các run nối được sẽ thiếu có hệ thống chính những pha isolation.

## R10. Mức sử dụng chiến thuật theo bối cảnh (3d-2, mô tả)
- **Cổng tầng B (tra tỉ số theo thời gian):** B1 95,97% (ngưỡng 97%), B2 96,84% (ngưỡng 98%), B3 60/60. Không đạt, nên **không có** chênh lệch tỉ số và clutch.
- Còn lại tầng A (bối cảnh thời gian), gồm 8 phép so sánh đăng ký trước, điều chỉnh Holm.
- **Kết luận đạt quy tắc: 2/8.** Cả hai so possession bắt đầu khi hiệp còn < 2 phút với khi còn > 6 phút:
  - isolation: **+4,85 điểm %**, CI Holm [2,30; 7,38];
  - motion offense: **−7,68 điểm %**, CI Holm [−11,26; −4,16].
- **C2 fast_break:** CI Holm không chứa 0, nhưng nhãn weak cho hiệu ngược dấu (+0,09). Không tính là kết luận.
- **Kiểm tra độ vững:**
  - không trùng với đặc trưng của model (`feature_overlap: false`);
  - giữ chiều khi chỉ lấy pha có độ tin cậy ≥ 0,6, khi dùng nhãn weak, và khi đếm theo xác suất mềm;
  - bỏ run bị còi hết hiệp cắt (chỉ 2 run): +4,76 / −7,65.
- **Theo đội, Spearman với nguồn tham chiếu xlsx:**
  - pick_and_roll 0,784 [0,37; 0,87];
  - motion 0,630 [0,14; 0,88];
  - isolation và fast_break chỉ có 3 đội, không diễn giải.
- **Mức gán pick_and_roll:** trên cùng 6.650 run luật có nhãn, luật gán 52,3%, model gán 41,7%. Model giảm mức gán thừa của luật, nhưng precision vẫn chỉ 0,383. Vì vậy **tỉ lệ tuyệt đối không đáng tin**, chỉ diễn giải hiệu giữa các bối cảnh.
- Hiệu chỉnh bằng ma trận nhầm lẫn: pick_and_roll 5,3% [−84,8; 37,7], không xác định được. Chỉ để ở phụ lục.

## R12. SHAP cho M4 (khám phá, tag `v1.2-results`)
- Phạm vi: TreeExplainer interventional, 3 seed của model đã khóa. Kiểm tra đạt cả hai: số dự đoán từng lớp khớp ma trận nhầm lẫn, và xác suất suy từ SHAP lệch dự đoán đã khóa ≤ 8e-6.
- **Tỉ phần |SHAP| của 14 đặc trưng circular** (đầu vào của luật weak), trên test C5 (n = 1763): 77,0% khi tính 5 đầu ra, 76,5% khi tính 4 đầu ra, so với 66,7% nếu 21 đặc trưng chia đều. Đây là bằng chứng thứ ba về circularity, **ở mức vừa phải**: cao hơn mức chia đều khoảng 10 điểm %.
- **Tỉ phần của 5 đặc trưng ghép "không chắc" với luật gợi ý Stage 2:** 44,8% (5 đầu ra) và 44,4% (4 đầu ra), so với 23,8% nếu chia đều, tức gần gấp đôi. Kết quả này phù hợp với giả thuyết nhãn người bị neo theo gợi ý. Không đặc trưng nào khớp tên chính xác với luật Stage 2.
- 6 đặc trưng đứng đầu đều thuộc nhóm circular. Lớp duy nhất có một đặc trưng noncircular đứng đầu là fast_break (`nearest_player_speed_max`).
- Thứ hạng đặc trưng ổn định: Spearman giữa các seed ≥ 0,977, giữa bản 5 và 4 đầu ra ≥ 0,98.
- **Lỗi (dùng dự đoán đã khóa):**
  - Pha isolation đoán sai chủ yếu bị đẩy sang `ambiguous` (khoảng 21–24 trên 32–34 pha, tùy seed). Lớp isolation yếu phần lớn vì model thừa hưởng việc luật bỏ trống. Điều này khớp với R4: khi ép chọn 1 trong 4 lớp, macro-F1 lên 0,530.
  - Motion bị đoán thành pick-and-roll chủ yếu do `nearest_player_switches` và `offense_min_pair_distance_min`. Đây là các proxy cho màn chắn (screen) trong luật weak. Motion offense cũng có nhiều màn chắn không bóng, nên các proxy này không tách được màn chắn có bóng với không bóng.
- Cách viết: SHAP giải thích cách model **bắt chước nhãn weak**, không giải thích chiến thuật thật. Không mang nghĩa nhân quả. Các đặc trưng tương quan với nhau nên phần chia công giữa chúng kém ổn định.

## R11. Tái lập
- Các tag: `v1.0-results`, `v1.0.1-results`, `v1.1-results`.
- Sổ số liệu: khoảng 1.330 dòng, mỗi số truy được về file và commit.
- 412 test đạt.
- `reproduce.sh fast` từ bản clone mới: 23/23 khớp.
- 34 sai lệch quy trình đều ghi ở `reports/deviations.md`.

---

## Không được viết
- "Model dự báo chiến thuật", "đề xuất chiến thuật tối ưu", "chiến thuật X hiệu quả hơn", "gây ra", "nên dùng".
- "Các đội dùng isolation nhiều hơn". Phải viết: "tỉ lệ possession được model phân loại là isolation cao hơn".
- Tỉ lệ tuyệt đối của chiến thuật như tần suất thật, kể cả con số 18,1% của nhãn người.
- Ô "shot clock < 20 s → isolation 32,2%": không đăng ký trước và gần với vòng lặp đặc trưng.
- Kappa: không có. Không viết "nhãn đáng tin cậy cao".

## Gợi ý thứ tự các mục trong phần Kết quả
1. Dữ liệu và tập đánh giá (R1)
2. Học lại luật và đánh giá trên nhãn người (R2, R3)
3. Model hơn luật ở đâu, và circularity (R4, R5)
4. Test weak xếp hạng sai (R6)
5. Phân tích lỗi và độ nhạy (R7, R8)
6. Bối cảnh: kết quả âm của nối PBP, rồi mức sử dụng theo thời gian (R9, R10)
