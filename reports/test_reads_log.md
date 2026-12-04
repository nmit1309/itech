> **Báo cáo lịch sử, số chính thức ở numbers_registry.csv (v1.0-results).**

# Nhật ký đọc test / chấm trên nhãn tay

Sai lệch quy trình (vượt thời gian, chạy nền, stash, chấm lại metric) ghi ở `reports/deviations.md`.

Mỗi lần gọi model để dự đoán trên possession có nhãn tay, hoặc đọc test, ghi một dòng. Lần chạy lại do lỗi kỹ thuật cũng ghi, kèm lý do và lần thứ mấy.

Các lần đọc test trên nhãn weak trước 3.5b (lstm raw s42 hai lần ở 3.5a; lần đọc thứ hai của bảng dạng bảng ở `runs/weak_baselines_35b_rerun`; s42 e40 trùng s42 e20) đã ghi ở `docs/stage3_progress.md` và `CLAUDE.md`, không chép lại ở đây.

| Ngày | Phase | Model / seed | Tập | Lần thứ | Lý do / ghi chú |
|---|---|---|---|---|---|
| 02/12/2026 | 3.5b-0 | (không có) | — | 0 | Phần A: chỉ nhập và kiểm định nhãn tay. Không nạp model, checkpoint hay `model.pkl`; không gọi evaluator. Chỉ đọc `fit_ids.json` của 15 run đã đăng ký để biết possession nào nằm trong train/val. |
| 02/12/2026 | 3.5b B0 | M1, M2, M4, M5 (C5) × s42/43/44, kèm cả plan dạng bảng (logreg, circular14, T-only logreg, control nhãn xáo; C4 và C5) | test nhãn weak (1763 possession C5, cùng tập với 3.5b-prep) | 1 (model mới) | Huấn luyện lại với danh sách loại = gói 3.4c ∪ bảng Stage 2 3.4d ∪ bảng đã gán (602 id). `runs/weak_baselines_35b_B0`, commit `c26daed`. Mỗi run đọc test một lần. Không phải chọn cấu hình. |
| 02/12/2026 | 3.5b B0 | M6 lstm resample32 h64 e40 × s42/43/44 | test nhãn weak | 1 (model mới) | Queue `sequence_queue_35b_B0` → `runs/stage35b_B0_convergence`, commit `c26daed`, plan giống `sequence_queue_35b`. Cả 3 dừng sớm (best 10/27/25). |
| 02/12/2026 | 3.5b B1 | lstm raw h64 e40 × s42/43/44 (khám phá) | test nhãn weak | 1 (model mới) | Queue `sequence_queue_35b_B0_raw` → `runs/stage35b_B0_raw`, commit `1ad525c`. s42 test 0,5674; s43 0,5403; s44 0,5698; best 19/21/32, dừng sớm cả 3. Queue dừng một lần sau s42 vì cây bẩn (`require_clean_git`), **trước khi** s43 bắt đầu: s43/s44 không đọc test lần nào trước lần chạy tiếp. Tổng ~37 phút (ước lượng 21 phút, máy chạy ~25 s/epoch). |
| 03/12/2026 | 3.5b B2 | M1, M2, M4, M5, M6 × s42/43/44; M3 luật weak; khám phá: xgboost circular14 × 3, lstm raw × 3; tham khảo: suggested_tactic | **nhãn tay**: 229 possession khớp của bảng Stage 2 đã gán (dự đoán chỉ dùng id, chưa đọc nhãn) | 1 | `scripts/evaluate_stage2_single.py predict --single-annotator` từ commit `87176f9`. Hash checkpoint khớp file đã commit, kiểm tra rò qua. 23 file dự đoán, chỉ đọc, ở `outputs/3.5b/preds/`; manifest sha256 `58bf109b2748881a…`. Không chạy lại. |
| 03/12/2026 | 3.5b B3 | (không gọi model) | tính lại metric từ 23 file khóa | — | `score` lần 1 ghi `22999e2-dirty`, lần 2 từ `5b9e762` sạch, số giống hệt. Sai lệch D4 ở `reports/deviations.md`. |
| 03/12/2026 | 3d-2 | (không gọi model) M4 xgboost all21, trung bình 3 seed từ file đã khóa | nhãn tay E-main trừ 57 pha gói mù (n = 160) | — | Ma trận nhầm lẫn ép chọn 4 lớp tính lại từ `outputs/3.5b/preds/M4_*` (đã khóa), chỉ để hiệu chỉnh khám phá tỉ lệ sử dụng toàn cục (D19). `scripts/context_usage_3d2.py`, commit `c141c6c`. Không đọc nhãn của gói mù. |
| 04/12/2026 | SHAP M4 (v1.2, khám phá) | (không gọi model) M4 xgboost all21 × s42/43/44, dự đoán đã khóa | nhãn tay E-main (217) | — | Phân tích từ dự đoán đã khóa, không gọi predict. `scripts/shap_m4.py analyze --run outputs/shap/run2`, commit `4d6a98e`; sha256 dự đoán khớp `preds_manifest.json`; chỉ đọc `final_label` của join đã khóa cho mục 3d (`reports/shap_report.md` mục 5). |
