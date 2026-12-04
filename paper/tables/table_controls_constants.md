# Bảng: mốc so sánh nhãn weak (B0) và hằng số của chuỗi frame

> Nguồn: `reports/3.5b-B0/controls.json` (chép từ `runs/weak_baselines_35b_B0/results.jsonl` bằng `scripts/export_b0_controls.py`, kiểm từng seed với `test_metrics.json` của chính lần chạy) và `configs/possession.yaml`.

**a. Mốc so sánh trên tập test nhãn weak, C5 (5 lớp), sau huấn luyện lại B0**

CHỈ NHÃN WEAK: macro-F1 trên tập test nhãn weak 3.4c, không phải độ chính xác nhận diện chiến thuật.

| Mốc | macro-F1 |
|---|---|
| Ngẫu nhiên (chance: lớn nhất của đều / theo tỉ lệ lớp / lớp đông nhất) | 0,1997 |
| Đối chứng xáo nhãn (trung bình ± SD, 3 seed) | 0,2016 ± 0,0031 |

Số 0,177 trong báo cáo 3.5a là đối chứng xáo nhãn **trước** huấn luyện lại B0; không dùng số đó.

**b. Hằng số của chuỗi frame (`configs/possession.yaml`, mục `possession`)**

| Hằng số | Giá trị |
|---|---|
| Tần số lấy mẫu của chuỗi frame (`target_fps`) | 5 Hz |
| Độ dài tối đa (`max_T`) | 150 bước |
