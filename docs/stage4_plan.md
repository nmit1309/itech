# Giai đoạn 4: kế hoạch dashboard + lớp LLM (4A, chưa code)

Ngày 06/12/2026. Nhánh `stage4-dashboard` (từ `699261a`). Đã áp dụng Phiếu duyệt Stage 4 (06/12/2026); phiếu thắng plan ở mọi chỗ khác nhau. KHÁM PHÁ: dashboard chỉ đọc artifact đã đóng băng.

### 0. Trạng thái và nguồn
HEAD `699261a` (v1.2-results + 19), cây sạch. Plan chỉ đọc artifact; mọi số trong file này là để định hướng. Số hiển thị thật sẽ lấy qua khóa sổ số liệu ở 4B.
Đã áp dụng Phiếu duyệt Stage 4 ngày 06/12/2026 (mục 6). `docs/tong_hop_ket_qua_results.md` sẽ được người duyệt đặt vào ở 4B-1; danh sách từ cấm lấy từ mục "Không được viết" của file đó, cộng với danh sách của prompt 4A.

### 1. Kiểm kê artifact (2a)

| Artifact | Đường dẫn | Định dạng | Kích thước | Số dòng | Commit tạo | Dùng cho |
|---|---|---|---|---|---|---|
| Index possession (15040 run, 12089 dùng được) | `data/real/possessions_index.csv` | CSV, 19 cột | 1,8 MB | 15040 | build 3.4b (gitignore; không có hash chốt) | metadata: hiệp, đồng hồ, shot clock, đội, T (whitelist) |
| Index có eventId | `data/real/events_v1/possessions_index.csv` | CSV, 26 cột | 2,7 MB | 15040 | `46fb798` (regression 100%) | không dùng (PBP đã đóng) |
| Quỹ đạo | `data/real/possessions_unlabeled.pkl` | pickle list[Possession], `trajectory[T,11,2]`, 5 fps | 70,8 MB | 12089 | 3.4b (gitignore, không hash) | hoạt cảnh sân; đọc cả file mất 1,3 s |
| Tracking thô | `data/real/raw/*.json` | JSON SportVU 25 fps | 6,46 GB / 60 trận (~108 MB/trận) | — | tải 3.4b | **không dùng** (parse 1 trận 3,9 s); hoạt cảnh lấy từ pkl đã chuẩn hóa hướng |
| Nhãn weak + điểm luật | `data/real/weak_labels.csv` | CSV, 21 cột | 2,0 MB | 12089 | 3.4c | cờ "luật weak bỏ trống" (`label = ambiguous`), lý do luật |
| 21 đặc trưng / possession | `outputs/shap/run2/features_a.parquet`, `features_b.parquet` | parquet, 21 cột + `pipe_id` | 352 KB / 56 KB | 1763 / 217 | `2cdfbe8` | giá trị đặc trưng cho SHAP waterfall + facts LLM. **Không có cho 12089** (thiếu, xem dưới) |
| Dự đoán OOF M4 (3 seed trung bình) | `outputs/3d/tactic_oof.parquet` | parquet, 16 cột: `p5_*`, `p4_*`, `tactic`, `confidence`, `weak_label`, `fold`, `excluded_from_fit` | 1,16 MB | 12089 | `crossfit_3d1.py`, sha256 ở `reports/3d1/output_sha256.txt` | duyệt mọi possession, trang Bối cảnh |
| Dự đoán khóa M4 B0 (3 seed) trên 229 pha có nhãn người | `outputs/3.5b/preds/M4_xgboost_all21_s{42,43,44}.parquet` (+ M1–M6, X_*, manifest) | parquet, `prob_*` 5 lớp, `pred` | ~20 KB mỗi file | 229 | `87176f9` predict, manifest sha256 | trang possession (pha E-main) |
| Nhãn người (300 → 229 khớp, E-main 217) | `outputs/3.5b/private/joined_predictions_labels.parquet` (gitignore) | parquet, 38 cột | 32 KB | 229 | `5b9e762` score | **chỉ hiển thị đối chiếu**, chỉ E-main trừ gói mù (160) |
| Gói mù 60 (khóa id) | `data/annotations/blind_key/` | CSV | — | 60 (57 trong E-main) | 3.5b-0 | chỉ đọc cột `possession_id` để **loại** |
| Danh sách loại 602 | `data/splits/excluded_ids_602.csv` + sha256 | CSV | 9,6 KB | 602 | D27 | cờ "đã gán tay, loại khỏi fit" |
| SHAP thô (interventional + path-dependent) | `outputs/shap/run2/shap_{a,b}_s{42,43,44}.parquet` | parquet dạng dài: `pipe_id, set, seed, class, expected_value` + 21 cột | 1,8 MB (a) / 233 KB (b) mỗi seed | 8815 = 1763 × 5 lớp (a), 1085 = 217 × 5 (b) | `2cdfbe8`, `checks_pass = true` | SHAP waterfall, top-k đặc trưng cho LLM |
| SHAP tổng hợp | `reports/shap/3a_global.csv`, `3b_per_class.csv`, `3c_shares.csv`, `3d_*.csv`, `summary.json` | CSV/JSON, tracked | < 5 KB | 21 / 25 / … | `4d6a98e` analyze | trang Về mô hình |
| Hình SHAP | `paper/figures/shap_{importance_global,beeswarm_global,dependence_top3,waterfall_correct,waterfall_wrong}.png`, `confusion_best.png` | PNG dpi 300, sha256 ở `reports/shap/figures_sha256.txt` | 0,06–1,5 MB | — | `2519a44` | trang Về mô hình (ảnh tĩnh) |
| 10 hình minh họa 3.5b | `outputs/3.5b/figures/01_…png` … `10_…png` (tracked) | PNG | 61–160 KB | 10 | 3.5b (seed 35100, đã loại gói mù) | tập demo (D1) |
| Output 3d-2: 8 phép so sánh | `reports/3d2/comparisons.csv` | CSV 27 cột: `diff_a`, `holm_ci_lo/hi`, `holm_rank`, dấu a/b/i/iii, `distinguishable` | 2,9 KB | 8 | `53db412` (chạy từ `c141c6c`) | trang Bối cảnh |
| Output 3d-2: tỉ lệ theo ô | `reports/3d2/usage_by_dimension.csv` | CSV 19 cột, 13 ô × 4 lớp | 12,7 KB | 52 | như trên | trang Bối cảnh (mô tả) |
| 3d-2 tổng + bổ sung | `reports/3d2/summary.json`, `reports/3d2/supplement/*` | JSON/CSV | — | — | `53db412`, `8781f1c` | cổng B, ma trận hiệu chỉnh (Về mô hình) |
| Metric nhãn người | `reports/3.5b/metrics/{summary,paired,metrics}.csv`, `info.json` (bản chép tracked, D21) | CSV | 3–67 KB | — | `0386a20` | Tổng quan, Về mô hình |
| 3.5c đảo hạng | `reports/3.5c/run1/*.csv` | CSV | — | — | `79249f9` | Về mô hình (test weak xếp hạng sai) |
| Sổ số liệu | `reports/numbers_registry.csv`; API `src/smartcoach/numbers.py` (`resolve`, `parse_number`, `extract_tokens`, `matches`) | CSV 12 cột | — | 1694 | `699261a` | nguồn mọi số hiển thị + validator LLM |
| Dashboard v0 | `app/streamlit_app.py`, `src/smartcoach/dashboard/{data,aggregate,plots,text}.py`, `tests/test_dashboard.py` | — | — | 21 test | `4c0ecd2` | tái dùng: kiểm sha256, whitelist, vẽ sân, `format_clock` |
| Holder track | `src/smartcoach/labeling/weak.py::holder_track` | hàm thuần | — | — | 3.4c | highlight người cầm bóng (không phải model) |

**Thiếu so với nhu cầu dashboard:**
1. `tong_hop_ket_qua_results.md` (định nghĩa R3–R6, mục "Không được viết") không có trong repo lúc lập plan; người duyệt đặt vào `docs/` ở 4B-1.
2. **SHAP chỉ có cho 1980 possession** (1763 test weak + 217 E-main), tính trên checkpoint B0, không phải trên các model OOF. Với 10109 possession còn lại không có waterfall; không được tính SHAP mới (sẽ cần model, ngoài phạm vi).
3. **Xác suất M4 B0 trên test weak (tập a) không có file riêng**: lấy softmax(expected_value + tổng SHAP) theo từng seed rồi trung bình. Bước này tất định, đã được kiểm khi tính (`pred_counts_equal_saved_confusion`, lệch tối đa khoảng 8e-6 trên tập b). Bundle kiểm lại số dự đoán theo lớp so với `info.json`.
4. **Hai nguồn dự đoán khác nhau**: OOF (12089, model từng fold) và M4 B0 (checkpoint 3.5b, dùng cho SHAP và nhãn người). Cùng một possession có thể có hai nhãn khác nhau (quyết định Q8).
5. 21 đặc trưng cho 12089 run không được lưu thành file (chỉ cache tạm). Facts LLM chỉ dựng được cho possession có SHAP, tức tập demo.
6. Không có từ điển đặc trưng tiếng Việt. Sẽ tạo `configs/feature_dictionary_vi.yaml` (21 mục: mô tả, đơn vị, nhóm circular14/noncircular7, số chữ số).
7. `anthropic` chưa cài trong venv. Cần thêm vào `requirements.txt` ở 4B.
8. pkl quỹ đạo và index chưa có hash chốt. Bundle manifest sẽ ghi sha256 của chúng.
9. Không có `.streamlit/` và chưa có dòng gitignore cho `secrets.toml`.

### 2. Thiết kế dashboard (2b)
Streamlit multipage (`app/Home.py` + `app/pages/`), sân vẽ bằng Plotly (tái dùng `plots.trajectory_figure`). Dashboard **chỉ đọc `outputs/dashboard_bundle/`** và kiểm manifest khi nạp.
Mọi trang có dải cảnh báo cố định ở đầu: "Khám phá. Nhãn do model phân loại (macro-F1 trên nhãn người: ‹khóa›, tạm thời, chưa có kappa). Mô tả, không phải đề xuất; không có dữ liệu hiệu quả (PPP)." Dải dùng `st.container` ở `Home.py`, render qua một hàm chung `text.banner()`.

Đề xuất 4 trang như prompt; gộp "Tổng quan" vào `Home.py`. Không tách thêm trang.

#### 2.1 Tổng quan (`Home.py`)
```
┌ dải cảnh báo ─────────────────────────────────────────────┐
│ 3 thông điệp chính (thẻ chữ, mỗi thẻ 1 câu + 1 số có khóa) │
├──────────────┬──────────────┬──────────────┬──────────────┤
│ R3 metric    │ R4 metric    │ R5 metric    │ R6 metric    │
├──────────────┴──────────────┴──────────────┴──────────────┤
│ [Hạn chế] (luôn mở; 6 gạch đầu dòng từ docs/limitations) │
│ [Giải thích bằng lời] (LLM, facts loại iii)               │
└───────────────────────────────────────────────────────────┘
```
- Số lấy theo `configs/dashboard_numbers.yaml` (tên ngữ nghĩa → `id` của sổ). Bundle gọi `numbers.resolve(source_file, locator)` và so với cột `value` của sổ; lệch thì build dừng.
- Định nghĩa đã duyệt. Tra số bằng khóa sổ có nguồn `reports/3.5b/metrics/*` hoặc `reports/3.5c/*`. Khóa nào không tìm được thì báo, **không** dùng khóa của bảng khác.
  - **R3. Kết quả chính trên nhãn người:** macro-F1 M4 trên E-main và M4 − M3 kèm CI.
  - **R4. Lợi thế nằm ở đâu:** M3 trả `ambiguous` ở 98/217 pha; M4 − M3 trên các pha luật có quyết định; M4 ép chọn 4 lớp.
  - **R5. Circularity:** all21 − noncircular7 trên test weak và trên nhãn người; SHAP circular14 so với mức chia đều.
  - **R6. Test weak xếp hạng sai:** Spearman đủ 21 điểm, và khi bỏ M1 (kèm CI).
  - **Thẻ thứ 4** (không gọi là R): 3d-2 C1, isolation / motion_offense, CI Holm; viết "tỉ lệ possession được model phân loại là …".
- Ghi chú khi tra khóa ở 4A:
  - `table_3d2_context_usage-0002` trỏ đúng nguồn (`reports/3.5b/metrics/summary.csv` row 21), nhưng in "0,49" (2 chữ số).
  - Dòng in "0,491" tìm được (`review_v2_report-1270`) có nguồn là `reports/review_v2/…`, tức bản v2 độ nhạy, **không dùng**.
  - 4B tìm dòng 3 chữ số có nguồn `reports/3.5b/metrics/*`; không có thì báo.
- Không tương tác ngoài nút LLM.

#### 2.2 Xem possession (`pages/1_Possession.py`, trang trung tâm)
```
┌ dải cảnh báo ───────────────────────────────────────────────────────┐
│ Sidebar: [Tập: Demo | Tất cả] [Trận ▼] [Lớp dự đoán ▼]               │
│          [Đúng/sai so với nhãn người ▼ (chỉ pha có nhãn)] [Possession ▼]│
├──────────────────────────────────────┬──────────────────────────────┤
│ SÂN 94×50 ft (Plotly animation)      │ Nhãn: "được model phân loại   │
│ 5 tấn công / 5 phòng thủ / bóng      │ là <lớp>" + nguồn dự đoán     │
│ vòng sáng quanh người cầm bóng       │ Cột xác suất 5 lớp (+4 lớp)   │
│ ▶ ❚❚  ──●──────── thanh thời gian     │ Nhãn người (nếu được phép)    │
│ hiệp · đồng hồ · T · đội             │ Cờ: luật weak bỏ trống / đã    │
│                                      │ loại khỏi fit / lớp yếu        │
├──────────────────────────────────────┴──────────────────────────────┤
│ SHAP waterfall (top 8 + "13 đặc trưng khác"), lớp dự đoán, log-odds │
│ [chỉ khi possession có SHAP; nếu không: "Không có SHAP cho pha này"] │
├─────────────────────────────────────────────────────────────────────┤
│ Giải thích bằng lời (LLM) [Sinh] [chỉ cache ✓] + nguồn: cache/LLM/mẫu│
└─────────────────────────────────────────────────────────────────────┘
```
- Nguồn dữ liệu:
  - Bundle `possessions.parquet`: id, trận, hiệp, `game_clock_start`, `shot_clock_start`, `offense_team`, T, OOF `p5_*`/`p4_*`/`tactic`/`confidence`, `weak_label`, `excluded_from_fit`, `in_demo`, `has_shap`.
  - Bundle `demo_detail.parquet`: xác suất M4 B0 (trung bình 3 seed), 21 giá trị đặc trưng, SHAP (trung bình 3 seed, lớp dự đoán), `human_label` (chỉ khi được phép).
  - Bundle `traj/<possession_id>.npy`: chỉ cho tập demo. Pha ngoài demo đọc pkl, `st.cache_resource`.
- Hoạt cảnh: frame Plotly ở 5 fps (đúng tần số pkl), `holder_track` tính trong bundle và lưu cùng npy.
- Dưới sân ghi "Hướng tấn công đã chuẩn hóa (luôn tấn công sang phải)", **chỉ sau khi** 4B kiểm trên pkl rằng hướng đã được chuẩn hóa và theo chiều nào. Theo 3.4b là đã chuẩn hóa; chiều cụ thể chưa kiểm.
- Cảnh báo bắt buộc trên trang:
  - "được model phân loại là …, không khẳng định chiến thuật thật";
  - khi lớp là PnR: "precision PnR trên nhãn người thấp (‹khóa freeze_report-1249›)";
  - khi lớp là isolation: "lớp yếu nhất";
  - SHAP: "giải thích cách M4 bắt chước luật weak, không nhân quả".

#### 2.3 Tra cứu bối cảnh (`pages/2_Boi_canh.py`, thay "gợi ý chiến thuật")
```
┌ dải cảnh báo cố định: "Mô tả, không phải đề xuất; không có dữ liệu hiệu quả (PPP)" ┐
│ [Chiều ▼: thời gian còn lại | hiệp | nửa trận]  [Ô ▼]   (không có shot clock)      │
├────────────────────────────────────────────────────────────────────────────────────┤
│ Nếu ô thuộc phép so sánh đã đăng ký (C1: <2' vs >6'; C2: hiệp 4+phụ vs hiệp 1):    │
│   4 thanh hiệu (điểm %) + CI Holm; nhãn "phân biệt được" (2 phép) hoặc              │
│   "không đủ bằng chứng" (6 phép), dấu a/b/i/iii                                     │
│ Nếu không: "Không có phép so sánh đã đăng ký cho ô này" (không tự tính hiệu)        │
├────────────────────────────────────────────────────────────────────────────────────┤
│ (Q1 = a: không có khối tỉ lệ tuyệt đối, kể cả bản mờ)                             │
│ Ô LLM: tóm tắt ô (facts loại ii)                                                   │
└────────────────────────────────────────────────────────────────────────────────────┘
```
- Nguồn: `reports/3d2/comparisons.csv` (8 dòng: `diff_a`, `holm_ci_lo/hi`, `sign_*`, `distinguishable`), `usage_by_dimension.csv` (52 dòng).
- Hiệu **chỉ hiển thị cho 8 phép đã đăng ký**. Dashboard không tính hiệu mới, vì số mới sẽ không có trong sổ.
- **Bỏ chiều shot clock.** Cột này không đáng tin (`handoff_manifest.json`), tổng hợp kết quả cấm dùng ô < 20 s, và chiều này không có phép so sánh đăng ký nào.
- **C2 fast_break:** CI Holm không chứa 0, nhưng ghi "không đạt quy tắc kết luận (kiểm tra dấu với nhãn weak thất bại)". Nhãn trạng thái tính từ đủ 3 điều kiện (CI Holm, 4 dấu, `feature_overlap`), không chỉ đọc cột `distinguishable`. Test: trang đánh dấu "phân biệt được" đúng 2 phép, là C1 isolation và C1 motion_offense.
- Không hiện ô tỉ số/clutch (tầng B không qua cổng).
- Ghi vào deviations, mục **D41** (D40 đã dùng cho sự cố sổ số liệu): mục "Hiển thị gợi ý chiến thuật" của roadmap được thay bằng "Tra cứu bối cảnh (mô tả)", và LLM không sinh gợi ý.

#### 2.4 Về mô hình (`pages/3_Mo_hinh.py`)
- Circularity, 3 bằng chứng (M4−M5 trên weak, trên nhãn người, SHAP circular14), mỗi bằng chứng một thẻ có khóa sổ.
- Test weak xếp hạng sai: bảng 3.5c 1c (hạng weak so với hạng E-main) + Spearman.
- Lớp yếu nhất (isolation): F1 theo lớp từ `reports/3.5b/metrics/metrics.csv`.
- Ảnh tĩnh `paper/figures/confusion_best.png`. Bảng ma trận 160 pha (3d-2) kèm cảnh báo hiệu chỉnh có CI rất rộng.
- SHAP toàn cục: ảnh `shap_importance_global.png`, `shap_beeswarm_global.png`, bảng top 5 theo lớp (`3b_per_class.csv`).
- Không gọi LLM ở trang này (tránh diễn giải thêm).

#### 2.5 Tập demo (quy tắc tất định)
Chỉ chọn trong 1980 possession có SHAP, loại toàn bộ id gói mù 60. Thứ tự trong mỗi nhóm theo `sha256(possession_id + "stage4-demo-v1")` tăng dần; lấy k đầu. Không chọn bằng mắt.
- **D1 (10):** 10 possession của `outputs/3.5b/figures/` (E-main, đã loại gói mù, mỗi lớp 1 đúng 1 sai + 2 ca sai có thẻ).
- **D2 (16):** E-main trừ gói mù trừ D1. Với mỗi nhãn người (4 lớp) × {M4 B0 đúng, sai} (argmax 5 lớp của xác suất trung bình 3 seed, `ambiguous` = sai, như bản đăng ký) lấy 2.
- **D3 (14):** tập a (test weak, không có nhãn người). Với mỗi lớp dự đoán M4 B0 (5 lớp) lấy 2, cộng 4 pha có luật weak bỏ trống mà model không đoán `ambiguous`.
- Tổng 40. Nếu một ô thiếu pha, ghi số thiếu vào manifest, không bù bằng ô khác.

### 3. Lớp LLM (2c)
**Kiến trúc:** `facts` (JSON tất định từ bundle) → prompt → LLM → validator → hiển thị. Trượt validator thì gọi lại 1 lần, đưa lỗi vào lời nhắc. Trượt lần 2 thì dùng câu mẫu tất định (`src/smartcoach/llm/templates.py`). Giao diện luôn ghi nguồn: `cache` / `LLM` / `mẫu`.

**Schema facts** (`src/smartcoach/llm/facts.py`, pydantic; số kèm `decimals` để validator làm tròn):
- (i) `possession`: `possession_id`, `pred_class`, `prob` {5 lớp}, `prob_source` (`M4_B0_mean3`), `weak_rule_empty` (bool), `top_features` [3–5: `name`, `vi_desc`, `value`, `unit`, `shap`, `direction` (đẩy lên/xuống), `group`], `class_caveat` (ví dụ PnR precision ‹khóa›), `human_label` (chỉ khi Q2 cho phép, nếu không thì bỏ trường).
- (ii) `context_cell`: `comparison` (C1/C2), `cell_x`, `cell_ref`, `rows` [4: `tactic`, `diff_pp`, `holm_ci`, `passed`, `signs`], `n_x`, `n_ref`, `note` (mô tả, không PPP).
- (iii) `overview`: `messages` [3], `metrics` [R3–R6: tên, giá trị, khóa sổ], `limitations` [≤ 6 câu ngắn].

**System prompt (nháp, tiếng Việt):**
> Bạn diễn giải kết quả của một mô hình phân loại chiến thuật bóng rổ cho huấn luyện viên. Chỉ dùng thông tin và con số có trong khối FACTS; không thêm số nào khác. Viết số kiểu Việt: dấu phẩy thập phân, giữ đúng số chữ số như FACTS. Luôn nói "được model phân loại là …"; không khẳng định đội thật sự chạy chiến thuật đó. Không nói về hiệu quả, điểm số hay kết quả pha bóng; không suy diễn nhân quả; không khuyên nên làm gì. Không nhắc tới đề xuất dưới bất kỳ hình thức nào. Không dùng các từ: đề xuất, nên dùng, hiệu quả, gây ra, dự báo chiến thuật, tối ưu, khuyến nghị, đáng tin cậy cao, tần suất thật; không viết "các đội dùng/chạy … nhiều hơn". Chỉ nhắc tên lớp có trong FACTS. Nếu FACTS có cảnh báo lớp, nêu cảnh báo đó. Tối đa 120 từ, văn xuôi, không tiêu đề.

**Validator** (`src/smartcoach/llm/validator.py`, code thuần):
- Trích số bằng `numbers.extract_tokens`/`parse_number` (đã xử lý dấu phẩy Việt, %, dấu −). Trước khi trích, bỏ các token nằm trong `possession_id`, `game_id` và đồng hồ dạng `m:ss` (có test). Mỗi số phải khớp một số trong facts qua `numbers.matches` (làm tròn tới `decimals` khai báo).
- Số được miễn: chỉ `3` và `5` khi đứng cạnh "seed" hoặc "lớp". Số đứng một mình vẫn phải có trong facts.
- Regex từ cấm (không phân biệt hoa thường, có và không dấu). Danh sách = mục "Không được viết" của `docs/tong_hop_ket_qua_results.md` + prompt 4A + "hiệu quả", "đáng tin cậy cao", "tần suất thật", regex `đội\s+(dùng|sử dụng|chạy)`. Cụm phủ định như "không phải đề xuất" **vẫn tính là vi phạm**.
- Độ dài ≤ 120 từ.
- Tên lớp: mọi tên trong từ điển lớp (tiếng Anh + Việt) xuất hiện trong câu trả lời phải có trong facts.
- Phải chứa cụm "model phân loại" (loại i).

**Gọi API:** Anthropic Python SDK (`anthropic`, thêm vào requirements). `configs/llm.yaml`: `model`, `effort`, `max_tokens`, `prompt_version`, `cache_dir`, `cache_only`.
- **Nhiệt độ 0 không đặt được:** các model hiện tại (Opus 5.5, Sonnet 5.5, Haiku 5.5) từ chối `temperature`/`top_p` (400). Tính tái lập lấy từ cache theo hash và validator, không phải từ nhiệt độ. Ghi rõ điều này trong config và báo cáo.
- Opus 5.5 không tắt được thinking: dùng `output_config.effort: low`.
- Khóa API: `ANTHROPIC_API_KEY` hoặc `ant auth login`, hoặc `.streamlit/secrets.toml`. Thêm `.streamlit/secrets.toml` vào `.gitignore` và test rằng file này bị ignore. Không commit khóa.
- **Cache:** khóa = sha256(JSON facts sắp xếp khóa + `prompt_version` + `model`). Lưu `outputs/dashboard_bundle/llm_cache/<hash>.json` (văn bản, nguồn, kết quả validator, usage). Sinh sẵn cho cả 40 pha demo + các ô bối cảnh + Tổng quan bằng `scripts/build_llm_cache.py`. Công tắc "chỉ dùng cache" mặc định bật khi demo; khi `cache_only = true`, **nút [Sinh] bị ẩn**, nên không ai gọi API được lúc demo.
- **Trần chi phí:** 5 USD cho toàn bộ 4B. Đo `usage` thật sau 5 lần gọi đầu. Nếu ước lượng tổng vượt trần thì dừng và báo.
- **Chi phí** (giá niêm yết 11/2026; khoảng 1,5k token vào, 250 ra, thêm khoảng 300 token thinking ở effort low):

| Model | $/lần gọi (ước) | Tập demo: 40 + 8 ô + 1 tổng quan, ×1,3 gọi lại ≈ 64 lần | Đánh giá 4B-6 (cache sẵn, thêm khoảng 30 lần) |
|---|---|---|---|
| `claude-opus-5-5` ($4/$20 per MTok) | khoảng 0,017 | khoảng 1,1 USD | khoảng 0,5 USD |
| `claude-sonnet-5-5` ($2/$10) | khoảng 0,009 | khoảng 0,6 USD | khoảng 0,3 USD |
| `claude-haiku-5-5` ($0,10/$0,50) | khoảng 0,0004 | < 0,05 USD | < 0,05 USD |

  Ước lượng; đo lại bằng `usage` ở lần chạy đầu.
- **Dữ liệu gửi ra ngoài:** chỉ facts (số tổng hợp, tên đặc trưng, tên lớp, id possession). Không gửi tracking, tên cầu thủ hay nhãn người chi tiết ngoài trường `human_label` khi Q2 cho phép. Ghi một dòng: dữ liệu SportVU/NBA.com chỉ dùng phi thương mại; chỉ số tổng hợp được gửi qua API theo điều khoản thương mại của Anthropic.

### 4. Đánh giá LLM (2d), đăng ký trước, chạy ở 4B
`configs/llm_eval_prereg.yaml` (commit trước khi sinh bất kỳ câu nào), nhãn **khám phá**:
- **Tự động** (toàn tập demo): tỉ lệ đạt validator ở lần gọi đầu; tỉ lệ phải dùng câu mẫu; số "số lạ" (số không có trong facts) trước khi validator chặn; phân bố lý do trượt.
- **Người chấm:** A và B chấm độc lập N = 30 câu loại (i). Lấy mẫu: 30 pha đầu của tập demo theo `sha256(id + "llm-eval-v1")`. Chấm 3 tiêu chí, thang 1–3: đúng với facts, dễ hiểu với HLV, không nói quá. Rubric viết sẵn trong file, mỗi mức có ví dụ.
- Báo cáo: trung bình mỗi tiêu chí, phân bố điểm, tỉ lệ đồng ý chính xác A–B, và kappa có trọng số (khám phá). Không diễn giải kappa nếu > 80% điểm cùng một mức. Dùng cho báo cáo nghiệm thu, không bắt buộc đưa vào bài báo.
- Hạn chế: A và B là người xây hệ thống, nên điểm có thể thiên lệch lên.
- **Thứ tự cố định:**
  1. duyệt giọng văn trên 5 ví dụ (dừng, gửi người duyệt);
  2. đóng băng `prompt_version = v1` và model;
  3. commit `llm_eval_prereg.yaml`;
  4. sinh cache.

  Sau khi prereg đã commit, mọi thay đổi prompt là sai lệch, ghi vào D-log.

### 5. Thư mục, bundle, test, chạy (2e)
- **Cấu trúc:** giữ package hiện có, không tạo `src/dashboard/` mới (Q9):
  - `app/Home.py`, `app/pages/*.py` (chỉ gọi hàm);
  - `src/smartcoach/dashboard/` (mở rộng `data.py`, `plots.py`, `text.py`; thêm `bundle.py`, `context.py`, `shap_view.py`);
  - `src/smartcoach/llm/` (`facts.py`, `prompt.py`, `client.py`, `validator.py`, `templates.py`, `cache.py`);
  - `scripts/build_dashboard_bundle.py`, `scripts/build_llm_cache.py`;
  - `configs/dashboard_numbers.yaml`, `configs/feature_dictionary_vi.yaml`, `configs/llm.yaml`, `configs/llm_eval_prereg.yaml`.
  - `app/streamlit_app.py` v0 giữ nguyên tới khi bạn duyệt bỏ.
- **Bundle** `outputs/dashboard_bundle/` (gitignore, vì chứa nhãn người):
  - nội dung: `possessions.parquet` (12089), `demo_detail.parquet` (40), `traj/*.npy` (40), `context.parquet`, `numbers.json`, `manifest.json` (sha256 mỗi input và output, commit nguồn, `dirty=false` bắt buộc, danh sách id gói mù đã loại tính bằng hash);
  - build tất định: không dấu thời gian trong file dữ liệu, sắp xếp cố định, parquet ghi không nén theo thời gian; chụp trạng thái git trước khi tạo thư mục, như `wb.prepare_output_dir`;
  - ước lượng: build < 30 s (đọc pkl 1,3 s; SHAP 6 file), khoảng 5–10 MB.
- **Test pytest dự kiến:**
  1. validator bắt số bịa, số làm tròn sai, từ cấm (có và không dấu), quá 120 từ, tên lớp lạ, thiếu "model phân loại";
  2. câu mẫu luôn qua validator với mọi facts trong tập demo giả;
  3. bundle tái lập: build 2 lần, cùng sha256 từng file;
  4. mọi số hiển thị tra được: AppTest quét text đã render, mỗi số phải nằm trong `numbers.json` (sinh từ sổ) hoặc trong artifact khai báo;
  5. guard AST: `app/`, `src/smartcoach/dashboard/`, `src/smartcoach/llm/` không import `training`, `models`, `inference`, `advisor`, `xgboost`, `torch`, `shap`, và không gọi `.predict`;
  6. LLM được mock (client giả); test fail nếu có socket mở (monkeypatch);
  7. gói mù: bundle không chứa id nào của gói mù; nhãn người chỉ có ở pha thuộc E-main trừ gói mù;
  8. cache: cùng facts + prompt + model cho cùng khóa; chế độ chỉ cache không gọi client;
  9. test "cấm" của v0 mở rộng sang trang mới và văn bản LLM.
- **Chạy demo:** `python scripts/build_dashboard_bundle.py` → `python scripts/build_llm_cache.py` (cần mạng, một lần) → `streamlit run app/Home.py`.
- **Triển khai online (không tự làm):** Streamlit Community Cloud hoặc máy chủ riêng.
  - Rủi ro: bundle chứa nhãn người chưa công bố (README "không công khai" trước kappa), dữ liệu NBA.com phi thương mại, lộ khóa API qua secrets hoặc log, người xem tự bấm sinh LLM làm tốn chi phí.
  - Nếu triển khai: bỏ nhãn người, bật chỉ cache, không cấu hình khóa.
- **Rủi ro và cách giảm:**
  - hoạt cảnh chậm: 5 fps, chỉ tải possession đang chọn, giới hạn 150 frame;
  - tracking thiếu frame: pkl đã nội suy (`interp_ratio`), hiển thị `interp_ratio` khi > 0;
  - API lỗi lúc demo: chỉ dùng cache, rơi về câu mẫu;
  - nhầm hai nguồn dự đoán: nhãn nguồn luôn hiện;
  - lộ nhãn gói mù: loại ở bundle + test 7;
  - số gõ tay: test 4 + guard grep chữ số trong `text.py`.
- **Ước lượng và mốc commit 4B** (mỗi mốc: pytest đạt, check_numbers exit 0, push):

| Mốc | Nội dung | Phiên |
|---|---|---|
| 4B-1 | Ghi nguyên tắc Giai đoạn 4 vào CLAUDE.md; `.gitignore` (bundle, secrets); 4 file config; từ điển đặc trưng | 0,5 |
| 4B-2 | `build_dashboard_bundle.py` + manifest + test 3, 5, 7 | 1 |
| 4B-3 | Trang Possession (sân, xác suất, SHAP waterfall), Home, Bối cảnh, Mô hình + test 4, 9 | 1,5 |
| 4B-4 | Lớp LLM (facts, prompt, validator, mẫu, cache, mock) + test 1, 2, 6, 8 | 1 |
| 4B-5 | 5 ví dụ → dừng chờ duyệt giọng văn → đóng băng prompt v1 + model → commit `llm_eval_prereg.yaml` → build cache demo (trần 5 USD) → số tự động | 0,5 |
| 4B-6 | (tùy Q5) gói chấm A/B, nhập điểm, báo cáo `reports/4b_llm_eval.md` | 0,5 + thời gian chấm |

### 6. Quyết định (đã duyệt theo Phiếu duyệt Stage 4, 06/12/2026; phiếu thắng plan ở mọi chỗ khác nhau)
| # | Quyết định | Đã chọn |
|---|---|---|
| Q0 | Định nghĩa R3–R6, từ cấm | (b) `docs/tong_hop_ket_qua_results.md` do người duyệt đặt vào (commit ở 4B-1); R3–R6 như mục 2.1; bỏ ánh xạ tạm |
| Q1 | Tỉ lệ tuyệt đối ở trang Bối cảnh | (a) chỉ hiện hiệu, không có bản mờ |
| Q2 | Nhãn người | (b) chỉ E-main trừ gói mù (160), chỉ local, bundle không công khai |
| Q3 | Tập demo | 40 pha (D1 + D2 + D3), quy tắc sha256 |
| Q4 | Model LLM | `claude-opus-5-5`, effort low; trần 5 USD cho 4B; đo sau 5 lần gọi, vượt trần thì dừng. **Đổi ngày 07/12/2026 (D43):** Gemini API gói miễn phí, model Flash (ID chép từ AI Studio), temperature 0, thinking thấp nhất; không gửi `human_label`. **Đổi ngày 08/12/2026 (D45):** bỏ Gemini (503 liên tục, lượt lỗi tính vào hạn mức 20 lượt/ngày, 2 ngày không có câu trả lời); dùng Ollama trên máy, model mở Qwen3 (ứng viên `qwen3:8b`, `qwen3:14b`; chọn `qwen3:8b` sau khi xem 5 câu của mỗi model, trước khi đóng băng prompt và commit prereg), chỉ CPU, temperature 0, seed 42, think tắt; khóa cache `tên@digest`; demo mặc định `cache_only` |
| Q5 | Đánh giá người chấm | Có, N = 30, khám phá |
| Q6 | Ngôn ngữ | Chỉ tiếng Việt; bài báo dùng hình trong `paper/figures/` |
| Q7 | Nhánh | `stage4-dashboard` từ `699261a`, push `origin/stage4-dashboard`; auto-push áp dụng cho nhánh này |
| Q8 | Nguồn dự đoán | (a) M4 B0 cho pha có SHAP, OOF cho pha còn lại, nhãn nguồn luôn hiện cạnh nhãn dự đoán |
| Q9 | Vị trí code | `src/smartcoach/dashboard/`, `src/smartcoach/llm/` |
| Q10 | Dashboard v0 | Giữ tới khi 4B-3 xong, rồi bỏ trong commit riêng |

Sửa bổ sung từ phiếu (mục C):
- bỏ chiều shot clock;
- C2 fast_break ghi "không đạt quy tắc kết luận (kiểm tra dấu với nhãn weak thất bại)", có test đúng 2 phép;
- thứ tự LLM: 5 ví dụ → đóng băng prompt → prereg → cache;
- validator: bỏ id và đồng hồ khi trích số, phủ định vẫn vi phạm, miễn `3`/`5` chỉ khi đứng cạnh "seed"/"lớp";
- ẩn nút [Sinh] khi chỉ dùng cache;
- câu hướng tấn công chuẩn hóa chỉ ghi sau khi kiểm;
- kappa kèm phân bố điểm, thêm hạn chế "A, B là người xây hệ thống";
- thêm từ cấm;
- ghi deviation thay "gợi ý chiến thuật".

**Lệch so với phiếu, cần biết:** phiếu ghi "D40" cho deviation thay "gợi ý chiến thuật", nhưng D40 đã dùng (sự cố sổ số liệu FAIL). Plan dùng **D41**.
