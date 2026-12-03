# Báo cáo chốt số (3d-2b): bổ sung 3d-2, sổ số liệu, tag, tái lập, chuẩn bị gán tay

**Trạng thái:** đã xong mục 1–4 của prompt 3d-2b. Chưa làm dashboard, chưa viết bài.
- Không đọc thêm nhãn tay. Không mở nhãn của gói mù (xem D23 về một file manifest có số đếm tổng hợp). Không dùng nhãn tay để chọn gì.
- Sai lệch của phiên này: D20–D24 trong `reports/deviations.md`.

## 1. Bổ sung 3d-2 (chi tiết: `reports/3d-2_report.md`, mục "3d-2 bổ sung")

Phần này chỉ đọc output đã khóa của 3d-2. Không tính lại 8 phép so sánh đã đăng ký, và kết luận ở mục 6 của báo cáo 3d-2 không đổi.
- **Truy vết:** code ở `8781f1c`, chạy một lần từ cây sạch. Bảng ở `reports/3d2/supplement/`.

### 1a. Vòng lặp đặc trưng
- Không biến bối cảnh nào là một trong 21 đặc trưng, cũng không biến nào là phép biến đổi tất định của một đặc trưng. Vì vậy `feature_overlap: false` cho C1 và C2.
- **Shot clock** không phải đặc trưng nhưng tương quan ρ = 0,486 với `ball_longitudinal_displacement`. Điều này đã được ghi vào Hạn chế. Shot clock không nằm trong phép so sánh đăng ký nào.
- **Thời gian còn lại và shot clock:** ρ = −0,004 trên toàn bộ, 0,042 trong ô < 2 phút. Run khi shot clock tắt đã bị pipeline loại từ trước.
- **Weak labeler 3.4c** chỉ nhận quỹ đạo, không dùng đồng hồ hay hiệp. Độ nhạy (iii) chỉ liên hệ với bối cảnh gián tiếp, qua độ dài run.

### 1b. Hiệu chỉnh bằng ma trận nhầm lẫn (khám phá)
- **Ma trận:** n = 160, số điều kiện 6,15.
- **Âm hoặc cắt về 0:** không tỉ lệ điểm nào âm, và không giá trị nào bị cắt về 0.
- **CI 95%** (q bootstrap theo trận; M rút theo hàng, D20):

| | Sau hiệu chỉnh | CI 95% |
|---|---|---|
| pick_and_roll | 5,3% | [−84,8; 37,7] |
| isolation | 31,7% | [13,8; 84,7] |
| motion_offense | 50,9% | [31,6; 84,4] |
| fast_break | 12,2% | [0,6; 30,9] |

- **Diễn giải:** tỉ lệ đã hiệu chỉnh không xác định được với độ chính xác có ích.
- **Hạn chế đã ghi thêm:** E-main được rút theo nhãn gợi ý, mà nhãn gợi ý tương quan với dự đoán, nên P(dự đoán | nhãn thật) có thể lệch.

### 1c. Tương quan theo đội

| Kỳ vọng | Kết quả |
|---|---|
| K3 pick_and_roll (6 đội) | 0,784 [0,37; 0,87] |
| K4 motion_offense (5 đội) | 0,630 [0,14; 0,88] |
| K1 fast_break, K5 isolation (mỗi kỳ vọng 3 đội) | không đủ để diễn giải |

### 1d. Mức gán pick_and_roll (sửa ở v1.0.1)
| Nguồn | pick_and_roll | Mẫu số |
|---|---|---|
| Nhãn weak | 52,3% | 6650 run luật có nhãn 4 lớp |
| OOF ép chọn | 42,8% | 12089 run (mọi run) |
| OOF ép chọn, trên đúng tập luật có nhãn | 41,7% | 6650 |
| Nhãn người E-main (mẫu phân tầng, **không dùng để kết luận gán thừa**) | 18,1% | 160 |

- **Chỉ báo gán thừa:** precision pick_and_roll của M4 trên E-main là 0,383 (trung bình 3 seed). Chỉ báo này phụ thuộc mẫu phân tầng.
- **Trên cùng mẫu số**, model (41,7%) không vượt luật weak (52,3%).
- Ngoài ra, 46,3% số run model gán pick_and_roll có nhãn weak `ambiguous`.

### 1e. C1 khi bỏ run bị cắt vì hết giờ hiệp (khám phá)
- Chỉ 2 run có đồng hồ kết thúc ≤ 1 s, vì pipeline đã loại phần lớn các run này (shot clock tắt: 427 run).
- Sau khi bỏ: isolation +4,76, motion_offense −7,65 điểm %. **Hai hiệu vẫn còn.**
- Phép lọc này gần như không có tác dụng, nên không nói được gì về các pha cuối hiệp nằm ngoài tập 12089.

## 2. Sổ số liệu và tag

| | |
|---|---|
| Sổ | `reports/numbers_registry.csv`: 1234 dòng; mỗi dòng có id, giá trị, đơn vị, file nguồn, ô, commit, script, cách ghép |
| Gán tay / bỏ qua | `reports/numbers_manual.csv` (nguồn gán tay), `reports/numbers_ignore.csv` (49 token có lý do: số mục, hằng số thiết kế, số test/thời gian in ra terminal) |
| Phạm vi đóng băng | 7 file `paper/`, `reports/3d-2_report.md`, `reports/freeze_report.md` (`configs/numbers_scope.yaml`). 8 báo cáo của các giai đoạn trước chỉ được kiểm kê, chưa đóng băng (D22) |
| Kiểm tra | `python scripts/check_numbers.py`: **PASS**; 0 lỗi giá trị, 0 số chưa đăng ký, 0 dòng cũ (`reports/check_numbers_result.json`, ghi trước commit nên chạy với `--no-git`). Phép kiểm "nguồn đổi sau commit được ghi" chạy trên commit gắn tag |
| Test | `tests/test_numbers.py`, gồm 9 test, trong đó có test chạy `check_numbers` trên chính repo |
| Số dẫn xuất | `reports/derived_numbers.json` (35 giá trị, công thức và đầu vào), tính lại bằng `scripts/derive_numbers.py --check` |
| Tag | `v1.0-results` trên commit chứa báo cáo này |

Sau tag:
- đổi bất kỳ số nào trong sổ thì phải có một mục deviation mới;
- số mới (kappa gói mù, metric v2) thì thêm dòng vào sổ và gắn tag `v1.1-results`.

## 3. Tái lập

- **README** có mục "Tái lập kết quả":
  - Windows 11 Pro, Python 3.11.9, `requirements-lock.txt`;
  - nguồn SportVU (`linouk23/NBA-Player-Movements`);
  - PBP từ `sealneaward/nba-movement-data` commit `5c9ee6e`, sha256 từng file ở `docs/pbp_sha256_sealneaward_5c9ee6e.csv`;
  - điều khoản NBA.com;
  - không đóng gói dữ liệu thô hay nhãn tay.
- **`scripts/reproduce.sh`:**
  - Mỗi bảng hoặc hình của `paper/` là một target, kèm thời gian ước lượng.
  - Target đọc nhãn tay hoặc chạy lâu hơn 10 phút được đánh dấu `MANUAL` và chỉ in lệnh: chấm 3.5b, 3.5c, kiểm định nhãn, hình confusion, nối PBP, pipeline dữ liệu, huấn luyện M1–M6.
- **Kiểm tra từ bản clone mới** (thư mục tạm, commit `987cb91`; log: `reports/repro_check/fast_check_987cb91.txt`):
  - `bash scripts/reproduce.sh fast` chạy hết trong 90 s, mã thoát 0.
  - **21/21 phép so sánh trùng byte hoặc trùng nội dung với bản đã khóa.** Kể cả `tactic_oof.parquet`, được huấn luyện lại từ đầu (M4, 5 fold × 3 seed).
  - Bảng 3d-1, 3d-2 (bỏ bước hiệu chỉnh), mục bổ sung, `table_human_eval`, `table_label_audit` và `table_35c` đều trùng.
  - Số dẫn xuất: 35 tính lại, 0 khác. `check_numbers.py` đạt.
- **Target dài**, đưa lệnh cho bạn chạy: `bash scripts/reproduce.sh manual_join_run2` (khoảng 8 phút), `manual_data` và `manual_models_35b` (hơn 10 phút).
- **Cần bạn quyết trước khi công khai repo:**
  - Việc loại 602 id đã gửi gán vẫn đọc cột id của bảng đã gán (không đóng gói). Cần xuất một file chỉ chứa id.
  - `reports/3.5b-0/tables.md` (commit từ 3.5b-0) có nhãn và ghi chú của từng possession, nhưng không có tên người gán.

## 4. Chuẩn bị hai việc gán tay (chưa có nhãn, không chạy đánh giá)

Nguồn: `reports/blind_pack/overlap.json`. Tạo bằng `python scripts/kappa_blind.py overlap`; chỉ đọc cột id, và chỉ đếm số ô đã điền.

| | review_v2 | Gói mù |
|---|---|---|
| Đường dẫn | `data/annotations/review_v2/` (`sheet.csv`, `gifs/`, `images/`, `HUONG_DAN.md`); khóa ở `data/annotations/review_v2_key/` | `data/annotations/blind_pack_v1/` (`sheet.csv`, `gifs/`, `images/`, `HUONG_DAN.md`); khóa ở `data/annotations/blind_key/` |
| Số pha | 36 | 60 |
| Cột người gán thấy | `id, duration_s, label, notes` | `id, label, notes` |
| Cột gợi ý / nhãn cũ | không có. Không cần `review_v2_blind.csv`: id ngẫu nhiên (`R…`), sheet sắp theo id | không có. Id ngẫu nhiên (`Q…`) |
| Ô `label` đã điền | 0 | 0 |
| Trùng E-main | | 57/60, khớp D19 |
| Trùng bảng 300 đã gán / bảng 300 của 3.4d | | 60/60 / 20/60 |
| Script khi có nhãn | `python scripts/eval_review_v2.py --filled <sheet> --out outputs/3.5b_v2/<run>`: build v2 rồi chấm từ 23 file dự đoán đã khóa, chỉ là độ nhạy | `python scripts/kappa_blind.py kappa --filled <sheet> --out outputs/blind/<run>`: "kappa so với nhãn đồng thuận sau rà chéo", 5 lớp và 4 lớp (bỏ cặp có unclear), CI bootstrap theo pha, ma trận nhầm lẫn |
| Test (nhãn giả) | `tests/test_blind_v2_scripts.py` | `tests/test_blind_v2_scripts.py` |

## 5. v1.0.1-results (sau "Duyệt freeze v1.0")

Không số nào của sổ v1.0 đổi. Cả 1234 dòng cũ còn nguyên id, giá trị, nguồn và ô; chỉ cột commit được làm mới (D25). Sổ v1.0.1 thêm dòng mới cho các số mới; số dòng nằm trong `reports/check_numbers_result_v1.0.1.json`; `reports/check_numbers_result.json` giữ nguyên là kết quả của v1.0.

- **D22 đã duyệt:** 8 báo cáo cũ không đóng băng. Đầu mỗi file có banner "Báo cáo lịch sử, số chính thức ở numbers_registry.csv (v1.0-results)".
- **Danh sách loại:** `data/splits/excluded_ids_602.csv` chỉ chứa id; sha256 `076665ec…` ở file `.sha256` và trong config. Code huấn luyện chỉ đọc file này. Test `tests/test_excluded_ids.py` xác nhận file trùng với danh sách dựng từ nguồn thô và trùng cờ `excluded_from_fit` của OOF đã khóa (D27).
- **Mục 1d** đã viết lại theo mẫu số đúng và precision của M4 (D26; bảng ở mục 1d phía trên).
- **`reproduce.sh`:** mọi target chỉ ghi vào `repro/<target>/<thời điểm>/` hoặc bản clone tạm trong đó, và in KHỚP/LỆCH so với bản khóa. `manual_models_35b` chỉ huấn luyện, trong bản clone không có nhãn tay (D28).
- **Lần nối lại (mục B):** không tìm thấy thư mục `outputs/3d0/repro_20261203`, nên chưa so (D29). Run 2 đã khóa vẫn trùng sha256 toàn bộ file. Khi có thư mục: `python scripts/compare_join_run2.py <thư mục>`.
- **Manifest gói mù (mục E):** đã ở `data/annotations/blind_key/` từ 3.5b-0, không nằm trong gói phát. Có test chặn file lạ trong gói (D29).
- **Không công khai trước khi có kappa:** `reports/3.5b-0/tables.md` (README; `export-ignore` trong `.gitattributes`).
- **Tag:** `v1.0.1-results`.
