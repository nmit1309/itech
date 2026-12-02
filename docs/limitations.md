# Hạn chế (dữ liệu cho mục Hạn chế của bài báo)

Ghi từ Phase 3.5b (03/12/2026). Mỗi điểm kèm số đo và nguồn. Mọi số trên nhãn người là **single_annotator=true, tạm thời**.

## Nhãn người

1. **Chỉ có một người gán, chưa có kappa.** Mọi kết quả trên nhãn người là tạm thời cho tới khi có Cohen kappa của gói mù 60 pha (`data/annotations/blind_pack_v1/`). Nếu kappa < 0,6, mọi kết quả trên bộ nhãn này ghi là khám phá (`docs/eval_preregistration.md`, Sửa đổi 2).
2. **Neo nhãn / lệch theo thứ tự gán.** Người gán thấy `suggested_tactic`. Tỉ lệ đồng ý với gợi ý tăng từ 0,712 (dòng 1–150) lên 0,819 (dòng 151–300), OR điều chỉnh 2,03, p 0,022. unclear giảm từ 32 xuống 1, ghi chú từ 109 xuống 0 (`reports/3.5b-0_report.md` A4). Baseline `suggested_tactic` đạt macro-F1 0,762 trên E-main, nhưng con số này bị thổi phồng. Model đăng ký tốt nhất (M4) không đổi điểm giữa hai nửa (E-careful 0,490, E-fast 0,497). Luật weak 3.4c (M3) giảm từ 0,370 xuống 0,300 (`paper/tables/table_human_eval.md`).
3. **Mẫu không đại diện.** Bảng chọn phân tầng theo `suggested_tactic` (75 dòng mỗi lớp), nên phân bố lớp của E-main (PnR 39, iso 40, motion 85, FB 53) không phải tần suất thật. Không có trọng số.
4. **Không khớp pipeline: 71/300 dòng.** 33 dòng thuộc trận 0021500503, nằm ngoài 60 trận của pipeline. 29 dòng không có possession chồng lấn. 9 dòng có IoU < 0,5. Phần không khớp chứa 21/33 unclear (`reports/3.5b-0_report.md` A2).
5. **Chỉ 9 trận trong E-main, 0 trận test.** Bootstrap theo trận có 9 cluster, nên CI có thể hẹp hơn thực tế. Phân tích "chỉ trận val" chỉ có 2 trận (n = 56).
6. **E-main nằm trong trận train/val.** Mọi possession E-main đã bị loại khỏi train/val sau khi sửa danh sách loại (B0, 602 id). Tuy vậy model đã thấy các possession **khác** cùng trận.

## Dữ liệu và possession

7. **Cắt possession lỗi.** Thẻ `possession_cut_error` có ở 18/109 ghi chú (bộ gắn thẻ v2, cận dưới; v1: 14). Trong 33 unclear, 21 rơi vào phần không khớp pipeline (`reports/3.5b-B0/a6_coverage.md`).
8. **Shot clock.** Gói `stage3_input` của nhóm đánh dấu các cột shot clock của Stage 1/2 là không đáng tin. Không model nào dùng các cột này, nhưng pipeline JSON cắt possession bằng shot clock thô. Vì vậy ranh giới possession, T và mọi đặc trưng phụ thuộc gián tiếp vào shot clock (`docs/followups.md` mục 7).
9. **Lỗi ID cầu thủ** (nhiều hậu vệ cùng ID) và **gán sai người cầm bóng** xuất hiện trong ghi chú (`player_id_error` 4, `handler_misassign` 2).
10. **Không có tỉ số, lỗi đội hay kết quả possession** trong dữ liệu hiện có (`reports/3.5b_report.md`, khảo sát 3d).

## Định nghĩa nhãn

11. **Ranh giới early offense ↔ fast_break / motion / isolation.** 23 possession E-main có thẻ `early_offense`. M4 đúng trung bình 0,246 ở các possession này, so với 0,456 trên toàn E-main (`outputs/3.5b/metrics/error_analysis.md`).
12. **`ambiguous` ≠ `unclear`.** Luật weak không kích hoạt ở 45% possession. Model học C5 nên cũng đoán `ambiguous`, và mỗi lần như vậy tính là sai. M3 đoán `ambiguous` ở 98/217 possession E-main, M4 khoảng 60/217.
13. **Model chép luật.** Mọi model học trên nhãn weak 3.4c. Đặc trưng trùng đầu vào luật (circular14) vẫn mang phần lớn hiệu năng trên nhãn người: circular14 0,483, noncircular7 0,364.
