# Nguồn của các số ở Bảng 3 bản thảo chưa có trong sổ

Ngày 09/12/2026. Bản thảo `docs/paper_local/SmartCoach_manuscript_revised.docx` chỉ có ở máy local và không sửa ở đây. Bảng 3 là bảng macro-F1 trên test weak và trên E-main, theo model. File này ghi nguồn cho 12 số của Bảng 3 chưa có dòng nào trong `reports/numbers_registry.csv`, khi đối chiếu bản thảo với sổ (bước 5 của HR-FIX, mục P2-01 của checklist duyệt).

Cột "Đúng (sổ)" là giá trị nguồn, làm tròn **một lần** tới 3 chữ số thập phân. Cột "Bản thảo" chép nguyên số trong docx. Nguồn:
- F1 theo lớp: `reports/3.5b/metrics/summary.csv` (dòng `subset = E-main`, `single_annotator = True`; số dòng đếm từ 0, không tính tiêu đề), trung bình qua 3 seed.
- Weak test: `reports/paper_table3/weak_test_summary.json`, do `scripts/paper_table3_sources.py` tính từ `reports/3.5c/run1/1c_points.csv`: trung bình và độ lệch chuẩn mẫu qua 3 seed.

| Ô của Bảng 3 | Bản thảo | Đúng (sổ) | Nguồn (locator) | Giá trị gốc |
|---|---|---|---|---|
| M2 XGB T-only, F1 PnR | `0.168` | 0,168 | `summary.csv` `row=9;col=f1_pick_and_roll_mean` | `0.16793` |
| M2 XGB T-only, F1 MO | `0.606` | 0,606 | `summary.csv` `row=9;col=f1_motion_offense_mean` | `0.60616` |
| M4 XGB all21, F1 PnR | `0.472` | 0,472 | `summary.csv` `row=21;col=f1_pick_and_roll_mean` | `0.47201` |
| M4 XGB all21, F1 FB | `0.583` | 0,583 | `summary.csv` `row=21;col=f1_fast_break_mean` | `0.58292` |
| M5 XGB noncircular7, weak test | `0.304` | **0,303** | `weak_test_summary.json` `models.M5_xgboost_noncircular7.weak_test_macro_f1_mean` | `0.30345` |
| M6 LSTM (32 steps), F1 MO | `0.545` | 0,545 | `summary.csv` `row=33;col=f1_motion_offense_mean` | `0.54472` |
| X XGB circular14, F1 ISO | `0.312` | **0,311** | `summary.csv` `row=39;col=f1_isolation_mean` | `0.31146` |
| X XGB circular14, F1 MO | `0.618` | 0,618 | `summary.csv` `row=39;col=f1_motion_offense_mean` | `0.61830` |
| X LSTM raw, weak test | `0.559` | 0,559 | `weak_test_summary.json` `models.X_lstm_raw_h64_e40.weak_test_macro_f1_mean` | `0.55914` |
| X LSTM raw, weak test (độ lệch chuẩn) | `0.017` | **0,016** | `weak_test_summary.json` `models.X_lstm_raw_h64_e40.weak_test_macro_f1_sd` | `0.01638` |
| X LSTM raw, F1 ISO | `0.326` | **0,325** | `summary.csv` `row=45;col=f1_isolation_mean` | `0.32547` |
| X LSTM raw, F1 MO | `0.565` | 0,565 | `summary.csv` `row=45;col=f1_motion_offense_mean` | `0.56454` |

## Lỗi làm tròn hai lần trong bản thảo

4 trong 12 số trên lệch một đơn vị ở chữ số thứ ba (in đậm).

**M5 weak test.** Giá trị gốc `0.30345` (3 seed: `0.32980`, `0.26305`, `0.31751`) làm tròn một lần thành 0,303, như dòng M5 ở bảng đảo hạng của `reports/3.5b_report.md`. Bản thảo ghi `0.304`: có lẽ đã làm tròn hai lần, `0.30345` → `0.3035` (số 4 chữ số in ở `reports/3.5b-B0_report.md` và `reports/shap/summary.json`) → `0.304`. Số đúng là **0,303**.

Ba số in đậm còn lại cũng khớp với kiểu lỗi đó: `0.31146` → `0.3115` → `0.312`, `0.32547` → `0.3255` → `0.326`. Độ lệch chuẩn của LSTM raw là `0.01638`, làm tròn đúng là 0,016.

## Ô lệch khác khi kiểm lại toàn bộ Bảng 3 theo ô nguồn

Hai ô sau có số trùng với một dòng sổ khác, nên lần đối chiếu theo giá trị không bắt được. Khi so từng ô với đúng ô nguồn của nó thì thấy lệch:

| Ô của Bảng 3 | Bản thảo | Đúng | Nguồn (locator) | Giá trị gốc |
|---|---|---|---|---|
| M4 XGB all21, weak test (độ lệch chuẩn) | `0.013` | **0,012** | `weak_test_summary.json` `models.M4_xgboost_all21.weak_test_macro_f1_sd` | `0.01246` (in 4 chữ số `0.0125` ở `reports/3.5b-B0_report.md`) |
| X LSTM raw, F1 FB | `0.343` | **0,344** | `summary.csv` `row=45;col=f1_fast_break_mean` | `0.34357` |

Các ô khác của Bảng 3 khớp ô nguồn: macro-F1 E-main và độ lệch chuẩn (`summary.csv`), cột "vs. M3" (`reports/3.5b/metrics/paired.csv`), weak test của các model khác, accuracy. Bản thảo không được sửa ở đây; nhóm sửa 6 ô in đậm trong docx.
