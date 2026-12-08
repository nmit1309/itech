# Hạn chế (dữ liệu cho mục Hạn chế của bài báo)

Ghi từ Phase 3.5b (03/12/2026). Mỗi điểm kèm số đo và nguồn. Mọi số trên nhãn người là **annotation=split_with_cross_review, tạm thời** (Sửa đổi 3; bản trước ghi `single_annotator=true`).

## Nhãn người

1. **Hai người gán chia đôi rồi rà chéo, không có kappa.** A gán dòng 1–150, B gán dòng 151–300, rồi mỗi người rà nửa của người kia. Bảng nộp là bản sau rà; không có hai nhãn độc lập trên cùng possession, nên không tính được kappa giữa A và B. Mọi kết quả trên nhãn người là tạm thời cho tới khi có Cohen kappa của gói mù 60 pha (`data/annotations/blind_pack_v1/`) do một người ngoài A và B gán. Nếu kappa < 0,6, mọi kết quả trên bộ nhãn này ghi là khám phá (`docs/eval_preregistration.md`, Sửa đổi 2 và 3).
2. **Khác biệt giữa hai người gán.** Cả hai người thấy `suggested_tactic`. Tỉ lệ đồng ý với gợi ý là 0,712 ở nửa A (dòng 1–150) và 0,819 ở nửa B (dòng 151–300), OR điều chỉnh 2,03, p 0,022. Vì người gán và vị trí dòng trùng nhau, không tách được hai giải thích. unclear giảm từ 32 xuống 1, ghi chú từ 109 xuống 0 (`reports/3.5b-0_report.md` A4). Baseline `suggested_tactic` đạt macro-F1 0,762 trên E-main, nhưng con số này bị thổi phồng. Model đăng ký tốt nhất (M4) không đổi điểm giữa hai nửa (E-annA 0,490, E-annB 0,497). Luật weak 3.4c (M3) giảm từ 0,370 xuống 0,300 (`paper/tables/table_human_eval.md`).
   - Một bất nhất cụ thể (đã xác nhận trên file raw, 03/12): với possession bắt đầu sát rổ và ngắn (`ball_x_start > 70`, `duration_sec < 6,5`), nửa A có 19 pha, 17 gán `unclear`; nửa B có 17 pha, 0 `unclear`, 13 `isolation` (B có tổng 26 isolation). 36 pha này đang được A và B gán lại (`data/annotations/review_v2/`); v2 chỉ là phân tích độ nhạy, v1 vẫn là kết quả chính.
   - **Bảng review_v2 (v1.1.1) do A và B gán chung, một nhãn cho mỗi pha** (nguồn người, nhóm xác nhận ngày 03/12/2026; D35 thay D30). Vì nhãn gán chung trong một cột, không có độ đồng thuận A–B trên 36 pha này. 36 pha được chọn sau khi đã thấy chỗ bất nhất, nên v2 chỉ là độ nhạy: không thay nhãn chính, không thay metric v1. Kết quả ở `reports/review_v2_report.md`.
3. **Mẫu không đại diện.** Bảng chọn phân tầng theo `suggested_tactic` (75 dòng mỗi lớp), nên phân bố lớp của E-main (PnR 39, iso 40, motion 85, FB 53) không phải tần suất thật. Không có trọng số.
4. **Không khớp pipeline: 71/300 dòng.** 33 dòng thuộc trận 0021500503, nằm ngoài 60 trận của pipeline. 29 dòng không có possession chồng lấn. 9 dòng có IoU < 0,5. Phần không khớp chứa 21/33 unclear (`reports/3.5b-0_report.md` A2).
5. **Chỉ 9 trận trong E-main, 0 trận test.** Bootstrap theo trận có 9 cluster, nên CI có thể hẹp hơn thực tế. Phân tích "chỉ trận val" chỉ có 2 trận (n = 56).
6. **E-main nằm trong trận train/val.** Mọi possession E-main đã bị loại khỏi train/val sau khi sửa danh sách loại (B0, 602 id). Tuy vậy model đã thấy các possession **khác** cùng trận.

## Dữ liệu và possession

7. **Cắt possession lỗi.** Thẻ `possession_cut_error` có ở 18/109 ghi chú (bộ gắn thẻ v2, cận dưới; v1: 14). Trong 33 unclear, 21 rơi vào phần không khớp pipeline (`reports/3.5b-B0/a6_coverage.md`).
8. **Shot clock.** Gói `stage3_input` của nhóm đánh dấu các cột shot clock của Stage 1/2 là không đáng tin. Không model nào dùng các cột này, nhưng pipeline JSON cắt possession bằng shot clock thô. Vì vậy ranh giới possession, T và mọi đặc trưng phụ thuộc gián tiếp vào shot clock (`docs/followups.md` mục 7).
9. **Lỗi ID cầu thủ** (nhiều hậu vệ cùng ID) và **gán sai người cầm bóng** xuất hiện trong ghi chú (`player_id_error` 4, `handler_misassign` 2).
10. **Không có tỉ số, lỗi đội hay kết quả possession** trong dữ liệu hiện có (`reports/3.5b_report.md`, khảo sát 3d). Đã thử nối với play-by-play NBA.com: **4 lần nối, tốt nhất G1 = 92,93%** (lần 4). Lần 4 không đạt kiểm tra lệch chọn (isolation −13,63 điểm %), nên phép nối đã đóng hẳn và không có kết quả possession nào được dùng (`reports/3d-0_join4_report.md`).

## Định nghĩa nhãn

11. **Ranh giới early offense ↔ fast_break / motion / isolation.** 23 possession E-main có thẻ `early_offense`. M4 đúng trung bình 0,246 ở các possession này, so với 0,456 trên toàn E-main (`outputs/3.5b/metrics/error_analysis.md`).
12. **`ambiguous` ≠ `unclear`.** Luật weak không kích hoạt ở 45% possession. Model học C5 nên cũng đoán `ambiguous`, và mỗi lần như vậy tính là sai. M3 đoán `ambiguous` ở 98/217 possession E-main, M4 khoảng 60/217.
13. **Model chép luật.** Mọi model học trên nhãn weak 3.4c. Đặc trưng trùng đầu vào luật (circular14) vẫn mang phần lớn hiệu năng trên nhãn người: circular14 0,483, noncircular7 0,364.

## Dashboard và lớp LLM (4B)

14. **Văn bản giải thích do một model mở cỡ nhỏ viết, chạy bằng CPU trên máy** (D45; thay Gemini gói miễn phí của D43, bị bỏ vì không có câu trả lời nào sau 2 ngày). Model mở cỡ 8–14B viết tiếng Việt kém các model thương mại lớn: câu có thể vụng, lặp, hoặc trượt bộ kiểm tra nhiều hơn, và khi trượt hai lần thì hiện câu mẫu. Văn bản chỉ diễn giải facts, đã qua bộ kiểm tra tự động (số, từ cấm, độ dài, tên lớp, thẻ `<think>`). Câu rỗng được thay bằng câu mẫu và đếm riêng.
15. **Kết quả gắn với đúng digest của model.** Khóa cache là `tên@digest`; cùng tên tag nhưng bản khác (tải lại, cập nhật) là model khác, cache cũ không dùng được và câu có thể khác. `temperature: 0`, `seed: 42`, chỉ CPU giúp ổn định giữa các lần chạy, nhưng không bảo đảm trùng từng chữ trên máy hay phiên bản Ollama khác; tái lập dựa trên cache.
16. **Chỉ dùng số tổng hợp; không gửi gì ra ngoài máy.** Facts chỉ gồm số đã in sẵn (xác suất, giá trị và SHAP của 3–5 đặc trưng, hiệu và CI của phép so bối cảnh, các số của trang Tổng quan), tên đặc trưng, tên lớp và id possession. Không có nhãn người, tracking, tên cầu thủ hay id của gói mù; test kiểm tra điều này. Nhãn người chỉ hiện trên giao diện. Với Ollama, facts không rời khỏi máy.
17. **Bộ kiểm tra tự động chặn lỗi hình thức, không kiểm nghĩa.** Trên cache demo (43 mục, `reports/4b_llm_auto_metrics.md`): Mọi lần gọi trượt (11/50) đều do độ dài hoặc cách chọn đặc trưng (số lượng, thứ tự); không lần nào trượt vì số lạ, sai chiều, từ cấm hay tên trường. Câu đầu (lớp, xác suất, luật) và câu "Lưu ý" của pha bóng do code viết (D46); phần đặc trưng do AI viết. Câu nào trượt hai lần thì hiện câu mẫu. Đúng nghĩa và dễ hiểu do hai người xây hệ thống (A, B) chấm, nên điểm có thể thiên lệch lên.
18. **Qua bộ kiểm tra không có nghĩa là đúng nghĩa.** Validator kiểm số và hình thức, không kiểm nghĩa; 2/43 câu qua validator nhưng sai nghĩa, đã thay bằng câu mẫu. Nguyên văn và chỗ sai ở `reports/4b_llm_auto_metrics.md`, mục D48. Hai câu AI của ô bối cảnh qua bộ kiểm tra nhưng sai so với facts (một hiệu bị đổi dấu; một lớp bị nói là đạt quy tắc kết luận khi không lớp nào đạt), vì bộ kiểm tra của loại này chỉ so trị tuyệt đối của số. Ô bối cảnh trên dashboard vì vậy luôn hiện câu mẫu tất định (D48). Với pha bóng, bộ kiểm tra có kiểm chiều theo dấu SHAP, còn đúng nghĩa và dễ hiểu do A và B chấm.
