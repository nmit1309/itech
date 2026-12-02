# Bảng: kiểm định nhãn tay (bảng Stage 2, hai người gán chia đôi + rà chéo)

> annotation=split_with_cross_review (Sửa đổi 3; file đã khóa ghi `single_annotator=true`). Nguồn: `reports/3.5b-0_report.md`, `reports/3.5b-0/audit.json`, `reports/3.5b-0/tables.md` (commit `a8851b5`), `reports/3.5b-B0/a6_coverage.md` (commit `7096932`).

| Mục | Giá trị |
|---|---|
| Dòng / possession / trận | 300 / 300 / 10 |
| Nhãn: motion / fast_break / isolation / pick_and_roll / unclear | 96 / 63 / 54 / 54 / 33 |
| Mẫu chọn | phân tầng theo `suggested_tactic` (75 mỗi lớp); không phản ánh phân phối thật |
| Khớp pipeline JSON (IoU ≥ 0,5) | 229 / 300 (trận 0021500503 ngoài pipeline: 33 dòng) |
| E-main (khớp, không unclear) | 217: PnR 39, iso 40, motion 85, FB 53; 9 trận; 0 ở trận test |
| Đồng ý với gợi ý, dòng 1–150 (A) / 151–300 (B) | 84/118 = 0,712 / 122/149 = 0,819 |
| OR nửa B so với nửa A (điều chỉnh lớp gợi ý + review); khác biệt giữa hai người gán, không tách được khỏi vị trí dòng | 2,03 (CI Wald 1,10–3,73), p LR 0,022 |
| unclear dòng 1–150 (A) / 151–300 (B) | 32 / 1 |
| Dòng có ghi chú 1–150 (A) / 151–300 (B) | 109 / 0 |
| Ghi chú có ≥ 1 thẻ (v1 / v2) | 63 / 70 trên 109 |
| `possession_cut_error` (v1 / v2, cận dưới) | 14 / 18 |
| `early_offense` | 27 |
| Kappa giữa người | không tính được (không có hai nhãn độc lập trên cùng possession); gói mù 60 pha chờ một người ngoài A, B gán |

