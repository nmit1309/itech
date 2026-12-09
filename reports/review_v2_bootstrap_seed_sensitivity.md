> **KHÁM PHÁ, bổ sung sau (09/12/2026).** Không thay số nào đã đăng ký: dòng E-annA của bảng M4 − M3 trong `reports/review_v2_report.md` và dòng sổ tương ứng giữ nguyên.

# review_v2: độ nhạy theo seed của CI bootstrap M4 − M3 trên E-annA-v1

## Câu hỏi

Bảng M4 − M3 của `reports/review_v2_report.md` ghi cho E-annA (nhãn v1): +0,120 [0,003; 0,226]. Cận dưới dương rất sát 0. Một lần chạy lại độc lập (khác seed, khác số lần lặp, khác cách rút) cho cận dưới âm. File này kiểm xem cận dưới dương có phụ thuộc vào seed không.

## Cách bootstrap chính thức

- Hàm `manual_eval.paired_bootstrap_macro_f1`, gọi từ `scripts/labels_v2.py score`; tham số ở `configs/eval_manual_35b.yaml`: 2000 lần lặp, seed 20261111, CI phân vị mức 0,95.
- Đơn vị rút là trận (cụm): mỗi lần lặp rút lại 9 trận có hoàn lại (`rng.multinomial`).
- Ghép cặp: cùng một bộ trận rút cho cả 3 seed của M4 và cho M3.
- Mỗi lần lặp: macro-F1 4 lớp tính từ tổng ma trận nhầm lẫn của các trận được rút, lấy trung bình qua 3 seed của M4, trừ macro-F1 của M3.
- E-annA-v1: 102 pha, 9 trận.

Chạy lại hàm chính thức với đúng seed và số lần lặp của config cho lại đúng cận dưới trong `reports/review_v2/metrics/paired.csv` (0,0026; in 0,003) và cận trên 0,2255.

## Độ nhạy theo seed

`python scripts/review_v2_seed_sensitivity.py --out outputs/3.5b_v2/seed_run1` (cây sạch; kết quả chép ở `reports/review_v2_seed_sensitivity/`). Cùng hàm, cùng dữ liệu; chỉ đổi seed (1 tới 40) và số lần lặp.

| Số lần lặp | Số seed | Cận dưới nhỏ nhất | Trung vị cận dưới | Cận dưới lớn nhất | Số seed có cận dưới < 0 | Tỉ lệ | Trung vị cận trên |
|---|---|---|---|---|---|---|---|
| 2000 | 40 | −0,0111 | −0,0036 | 0,0061 | 35 | 87,5% | 0,2254 |
| 20000 | 40 | −0,0089 | −0,0054 | −0,0007 | 40 | 100% | 0,2247 |

Chi tiết từng seed: `reports/review_v2_seed_sensitivity/seeds.csv`.

## Kết luận

Cận dưới xấp xỉ 0 và phụ thuộc seed; lợi thế của M4 ở nửa A không vững. Với 2000 lần lặp, đa số seed cho cận dưới âm; khi tăng lên 20000 lần lặp để giảm sai số Monte Carlo, mọi seed đều cho cận dưới âm. Cận dưới dương của bảng chính thức là kết quả của một seed cụ thể. Hiệu macro-F1 (+0,120) và cận trên không đổi đáng kể.

Lần chạy lại độc lập trước đó cho cận dưới âm vì khác cách làm ở bốn điểm: ít lần lặp hơn, seed khác, rút trận bằng `choice`, và macro-F1 tính bằng sklearn trên các dòng ghép lại. Khác biệt đó không phải lỗi của hàm chính thức; nó cho thấy cùng hiện tượng.

Số chính thức không đổi. Khi trích dòng E-annA, cần ghi kèm rằng cận dưới phụ thuộc seed (file này).
