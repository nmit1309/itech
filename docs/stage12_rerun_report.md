# Phase 3.4d: Chạy lại Giai đoạn 1–2 và tác động lên Giai đoạn 3

*06/11/2026. Chỉ đo, không huấn luyện, không đổi ngưỡng labeler, không xuất lại gói gán tay. Thư mục cha chỉ đọc; mọi đầu ra nằm ở `runs/stage12_rerun/` (gitignore).*

Ký hiệu độ chắc: **[đo]** đã đo trong lượt này; **[lưu]** lấy từ output đã lưu trong notebook, chưa chạy lại; **[suy]** suy luận; **[?]** chưa biết.

## 0. An toàn và môi trường

| File (thư mục cha) | sha256 | Byte | Ngày sửa |
|---|---|---|---|
| `Giai đoạn 1.ipynb` | `579bc1a5a847dbb3d76b6c63e39ffc2eb23445731a15b169a310bffd351297a4` | 482086 | 2026-11-03 07:45:28 +0700 |
| `Giai doan 2.ipynb` | `74bf4b8970950feca2a14df7f291ad84d3330b9d8385e712965a63834aa248d7` | 809949 | 2026-11-06 15:19:10 +0700 |

- Đã copy thành `runs/stage12_rerun/stage1_copy.ipynb` và `stage2_copy.ipynb` (hash trùng bản gốc), chỉ chạy bản copy.
- Thư mục cha khác so với CLAUDE.md: thêm hai notebook trên và thư mục `NBA-Player-Movements/` **rỗng** (2026-10-10). Các file khác giữ nguyên.
- Python của notebook (metadata): 3.13.1. Venv: 3.11.9, numpy 2.4.6, pandas 3.0.6, matplotlib 3.11.2, py7zr 1.1.4, psutil 7.2.2.
- Thư viện **thiếu** trong venv và không cài: `nbformat`, `nbconvert`, `nbclient`, `papermill`, `ipykernel`, `IPython`. Vì vậy các cell được chạy bằng `scripts/run_notebook_cells.py`: đọc `.ipynb` bằng `json`, `exec` từng code cell trong một namespace, ghi thời gian, RAM đỉnh và traceback. `display` thay bằng `print`, matplotlib dùng backend Agg, magic `%`/`!` bị bỏ.

## 1. Tóm tắt hai notebook (đọc, chưa chạy)

### Giai đoạn 1 (`Giai đoạn 1.ipynb`, 43 cell)

| Cell | Mục đích | Đầu vào | Đầu ra |
|---|---|---|---|
| 2, 11 | Cấu hình: `N_GAMES=10`, `LOG_DIR`, `OUT_DIR`, 10 trận 01–02/01/2016 | — | tạo `OUT_DIR` |
| 7–10 | Lấy 10 `.7z` đầu tiên theo tên từ hai ZIP `DATASET-20261022T035641Z-1-00{1,2}.zip` (636 trận) | ZIP trong Downloads | `archives/*.7z` |
| 6 | Giải nén bằng py7zr | `archives/` | `extracted/<trận>/<game_id>.json` |
| 4, 5, 14, 15, 16 | Liệt kê JSON, đếm event, xem cấu trúc | `extracted/` | in ra |
| 19 | `load_game_frames`: khử trùng frame theo (quarter, ts), **bỏ nguyên frame** không đủ 1 bóng + 5 + 5 hoặc thiếu game clock, giữ shot clock NaN, clip tọa độ vào sân | JSON | mảng numpy |
| 24 | `segment_frames` cắt khi đổi hiệp, đứt > 500 ms, shot clock tăng > 0,5 s; `build_possessions` bỏ đầu đoạn shot clock ≥ 23,99, giữ 2–24,5 s; đội tấn công = đội của người gần bóng nhất (≤ 3 ft, bóng < 9 ft) nhiều frame nhất (nếu < 10 frame giữ bóng thì lấy mọi frame); hướng = trung vị x bóng nửa sau **của từng possession** | frame | `df_poss` |
| 26 | Dạng dài 11 dòng/frame, `is_offense`, `x_norm/y_norm` (lật cả x và y khi đánh sang trái) | | `df_track` |
| 31 | Chạy 10 trận, ghi file | | `possession_summary.csv` (15 cột: game_id, possession_id, quarter, start_ts, end_ts, n_frames, duration_sec, game_clock_start/end, shot_clock_start/end, shot_clock_off, team_offense, offense_confidence, attack_right); `tracking_data_clean.csv.gz` (16 cột) |
| 32–38 | EDA, kiểm tra | | in, hình |
| 40 | Hình quỹ đạo | | `stage1_visualization.png` |
| 42 | Checklist 10 mục | | in |

Tham số: `gap_ms=500`, `reset_thr=0.5`, `min_sec=2.0`, `max_sec=24.5`, giữ bóng ≤ 3,0 ft và z < 9,0 ft, `clock_off` khi < 50% frame có shot clock, `FPS=25`.

**Đường dẫn hardcode:** `C:\Users\ADMIN\Downloads\SportVU_10_games\{extracted,output,archives}` (cell 2, 4, 5, 6, 11, 14, 29) và `C:\Users\ADMIN\Downloads\DATASET-20261022T035641Z-1-00{1,2}.zip` (cell 7–10).

Vấn đề khi đọc:
- Thứ tự thực thi đã lưu không theo thứ tự trên xuống (execution_count: cell 10 = 50, 9 = 51, …, 4 = 57, 11 = 77, 2 = 88, 12 = 7, 13 = 2). Chạy từ trên xuống thì cell 4 đọc `extracted/` trước khi cell 6 tạo ra (đã xác nhận ở mục 2).
- Output đã lưu của cell 15 ghi trận `10.27.2015.DET.at.ATL` (472 event), không thuộc 10 trận đang cấu hình, tức là output cũ còn sót.
- Hai mục checklist đúng do cấu trúc: "mọi frame có đủ 11 dòng" (frame thiếu đã bị bỏ ở cell 19) và "trung vị x bóng nửa sau > 47 trong ≥ 95%" (đó chính là định nghĩa của `attack_right`, nên sau khi lật luôn đạt 100%).
- `duration_sec = số frame hợp lệ / 25`, không tính từ timestamp.

### Giai đoạn 2 (`Giai doan 2.ipynb`, 25 cell)

| Cell | Mục đích | Đầu vào | Đầu ra |
|---|---|---|---|
| 1 | Đọc output Stage 1 mới, assert 11 dòng/frame | `STAGE1_DIR` (hardcode `C:\Users\ADMIN\Downloads\SportVU_10_games\output`) | |
| 2 | In thư mục làm việc và `os.listdir()` | | in |
| 4 | `handler_track` (cầu thủ **tấn công** gần bóng ≤ 3 ft, bóng < 9 ft, bỏ run < 8 frame); `count_screens` (đồng đội tới ≤ 6 ft rồi rời ≥ 12 ft trong 50/75 frame, ở nửa sân tấn công); `possession_features` (29 đặc trưng + chuỗi 50×8 nội suy) | | |
| 8 | Ghép bối cảnh từ Stage 1 (quarter, game_clock_start, shot_clock_*, duration_sec, offense_confidence, shot_clock_used, is_overtime, clutch); điền NaN | | `stage2_output/feature_matrix.csv` (2388 × 40 cột, gồm `possession_id`, `game_id`), `sequences.npz` (2388, 50, 8) |
| 13–14 | `suggest_tactics`: điểm 0–1 mỗi lớp, nhãn = `idxmax` (hòa thì theo thứ tự cột), `needs_manual_review` khi margin < 0,15 hoặc điểm cao nhất < 0,5 | | `stage2_output/tactic_suggestions.csv` (**trùng tên** với file Stage 1 cũ ở thư mục cha) |
| 16 | Contact sheet 4×4 | | `tactic_contact_sheet.png` |
| 18 | Bảng gán tay 300 possession: 40% từ nhóm cần review, 60% chia đều 4 lớp tự tin | | `labeling_sheet.csv` (cột `final_label`, `note` trống) |
| 19 | `os.startfile(labeling_sheet.csv)` mở Excel | | |
| 21 | Gộp nhãn tay nếu có `labeling_sheet_filled.csv`; chỉ dùng nhãn người | | `dataset_stage2.csv` |
| 23 | Checklist 8 mục | | in |

Ngưỡng luật: fast_break lõi = `ball_x_start < 40` và `t_to_frontcourt ≤ 2.5` s; cộng 0,25 nếu `duration_sec ≤ 10`, 0,25 nếu `off_speed ≥ q60`; pick_and_roll = 0,6·min(n_screens,2)/2 + 0,2·(primary_handler_share ≥ 0,6) + 0,2·(frac_time_frontcourt ≥ 0,7); isolation lõi = `primary_handler_share ≥ 0.85` và `n_handler_changes ≤ 1`, cộng `offball_speed ≤ q35`, `n_screens == 0`, nhân 0,5 nếu ở nửa sân tấn công < 5 s; motion_offense = 0,35·(n_handler_changes ≥ 3) + 0,25·(offball_speed ≥ q50) + 0,2·(n_handlers ≥ 3) + 0,2·(n_screens == 0). Phân vị tính trên toàn bộ 2388 possession.

**Giai đoạn 2 không huấn luyện mô hình, không có chỉ số Accuracy/F1, không có tài liệu tham khảo, không có baseline.**

### TODO(STAGE2) trong repo và khả năng Giai đoạn 2 giải quyết

`grep -rn "TODO(STAGE2)"` trên `configs/` có 10 mục; danh sách trong `CLAUDE.md` thiếu `features.yaml:5` và `model_xgboost.yaml:2`. Không có TODO(STAGE2) nào trong `src/`, `scripts/`, `tests/`.

| Vị trí | Nội dung | Giai đoạn 2 giải quyết? | Lý do |
|---|---|---|---|
| `data.yaml:2` | đường dẫn dữ liệu | **Không** | Stage 2 hardcode đường dẫn Windows; repo đã dùng `possession.yaml` |
| `data.yaml:27–28` | origin_offset_x/y | **Một phần** | Xác nhận tọa độ feet trong [0,94]×[0,50], rổ tại x = 88,75 sau chuẩn hóa: không cần offset, giá trị 0 hiện tại đúng [đo: tọa độ sau clip trong sân] |
| `features.yaml:2` | tên và cách tính đặc trưng | **Một phần** | Cho danh sách ứng viên (người giữ bóng, số lần đổi người giữ bóng, pick action, thời gian qua nửa sân, vùng sơn), nhưng nhiều đặc trưng trùng đầu vào luật 3.4c (xem mục 4) |
| `features.yaml:5` | fps | **Không** | Stage 2 dùng 25 fps và nội suy về 50 bước, không nói gì về 5 fps |
| `features.yaml:36` | chọn đặc trưng | **Không** | Không có bước chọn đặc trưng |
| `model_lstm.yaml:2`, `model_cnnlstm.yaml:2`, `model_xgboost.yaml:2` | siêu tham số | **Không** | Không huấn luyện mô hình |
| `train.yaml:2` | cấu hình huấn luyện | **Không** | Như trên |

Ngoài TODO: Stage 2 cho **một bộ định nghĩa chiến thuật bằng luật** thứ hai (nguồn so sánh cho `docs/label_definitions.md`) và xác nhận rằng điểm số và số lỗi **không có** trong SportVU, cần play-by-play (khớp với `context=None` ở 3.4b).

## 2. Kết quả chạy thử

### Chỉnh sửa trong bản copy (không sửa bản gốc)

| # | Notebook | Cell | Sửa | Lý do |
|---|---|---|---|---|
| 1 | GĐ1 | 2, 4, 5, 6, 7, 8, 9, 10, 11, 14, 29 (14 chỗ) | `C:\Users\ADMIN\Downloads` → `…\smartcoach-model\runs\stage12_rerun\fake_downloads` | Đường dẫn hardcode; trên máy này Windows không phân biệt hoa thường nên đường dẫn gốc sẽ ghi vào `C:\Users\Admin\Downloads` |
| 2 | GĐ1 | — (chuẩn bị) | Copy 10 `.7z` từ `NBA-Player-Movements-master/data/2016.NBA.Raw.SportVU.Game.Logs/` vào `fake_downloads/SportVU_10_games/archives/` | Thay việc cell 7 trích từ ZIP (ZIP không có trên máy) |
| 3 | GĐ1 | 13 | Bỏ qua | `%pip install py7zr` (không cài; venv đã có py7zr 1.1.4) |
| 4 | GĐ2 | 1 | `C:\Users\ADMIN\Downloads\SportVU_10_games\output` → đầu ra GĐ1 trong `fake_downloads` | Đường dẫn hardcode |
| 5 | GĐ2 | 4 | `df["possession_id"].values.reshape(n, 11)` → `df["possession_id"].to_numpy(dtype=object).reshape(n, 11)` | pandas 3.0.6 trả `ArrowStringArray`, không reshape được (lỗi ở lượt 1, xem dưới) |
| 6 | GĐ2 | 19 | Bỏ qua | `os.startfile` mở ứng dụng GUI |

### Giai đoạn 1 [đo]

- 33 code cell khác rỗng: **27 chạy được, 5 lỗi, 1 bỏ qua**. Tổng 576,4 s; RAM đỉnh **4020,6 MB**. Cell 31 (pipeline 10 trận + ghi gz) chiếm 302,9 s.
- Lỗi:
  - cell 4: `FileNotFoundError: [WinError 3] … fake_downloads\SportVU_10_games\extracted`. Đây là lỗi thứ tự cell: cell 6 mới giải nén. Không ảnh hưởng các cell sau.
  - cell 7–10: `FileNotFoundError: … DATASET-20261022T035641Z-1-001.zip`. **Thiếu đầu vào:** hai ZIP `DATASET-20261022T035641Z-1-001.zip` và `-002.zip` không có trên máy. Kết quả của chúng (10 `.7z`) đã được thay bằng bước chuẩn bị số 2.
- File tạo ra: `fake_downloads/SportVU_10_games/output/possession_summary.csv` (sha256 `d2577d99…011e7`, 2388 dòng), `tracking_data_clean.csv.gz` (137,0 MB, 7.009.167 dòng), `stage1_visualization.png`.
- **Tái lập khớp output đã lưu** ở cell 20, 22, 31, 33, 35, 36, 42: 10 trận, 2388 possession, 7.009.167 dòng, duration trung bình 10,67 s, confidence trung bình 0,950, 44 dưới 0,6, 175 dưới 0,8, checklist 10/10. Chỉ cell 15 khác (output lưu là trận cũ).

### Giai đoạn 2 [đo]

- Lượt 1 (chỉ sửa đường dẫn): cell 8 lỗi `NotImplementedError: <class 'pandas.arrays.ArrowStringArray'> does not support reshape as backed by a 1D pyarrow.ChunkedArray.`, kéo theo `NameError` ở cell 9, 11, 14, 16, 18, 23.
- Lượt 2 (thêm sửa số 5): 15 code cell khác rỗng, **14 chạy được, 0 lỗi, 1 bỏ qua (19)**. Tổng 18,9 s; RAM đỉnh **3941,1 MB**.
- File tạo ra trong `runs/stage12_rerun/stage2_work/stage2_output/`: `feature_matrix.csv`, `sequences.npz`, `tactic_suggestions.csv`, `tactic_contact_sheet.png`, `labeling_sheet.csv`. Không có `dataset_stage2.csv` vì chưa có `labeling_sheet_filled.csv`.
- **Tái lập khớp output đã lưu:** 2388 × 38 đặc trưng, chuỗi (2388, 50, 8), NaN 0; nhãn gợi ý motion_offense 45,2%, pick_and_roll 26,5%, isolation 17,5%, fast_break 10,7%; cần review 1092 (46%); sheet 300 (103/84/64/49); checklist 6/8 (thiếu bối cảnh tỉ số/lỗi và nhãn tay).

## 3. Kiểm chứng độc lập (chỉ đo)

### (a) Stage 1 mới [đo]

| Chỉ số | Giá trị |
|---|---|
| Frame đủ 1 bóng + 5 + 5 / frame duy nhất | 99,39%–99,84% theo trận (cell 31: hợp lệ / duy nhất). Pipeline JSON trên cùng 9 trận: 99,39%–99,84% (`complete`), cùng mức |
| Frame trong output thiếu thực thể | 0, do frame thiếu bị bỏ (không nội suy) |
| Frame lặp | 637.197 frame, 637.197 cặp (game, ts) duy nhất; 0 possession chồng lấn thời gian |
| Possession/trận | min 220, trung vị 233, trung bình 238,8, max 271 (10 trận). Pipeline dùng được trên 9 trận chung: 184–221 |
| Shot clock tắt | 156 possession vẫn được giữ (`shot_clock_off=True`) |
| Đội tấn công confidence < 0,6 | 44, vẫn được giữ |
| Hướng từng possession khớp đa số (game, đội, hiệp) của chính nó | **89,49%** (2388) |

Khác 3.4a/3.4b:
- **Possession:** cùng ý tưởng cắt theo shot clock, đổi hiệp, đứt > 500 ms như thiết kế `SmartCoach_Stage1_fixed` mà 3.4a đã đếm thử. Không cắt khi bóng chết (pipeline cắt khi hai clock không cùng chạy), không loại possession không qua nửa sân, giữ possession shot clock tắt.
- **Đội tấn công:** giống 3.4a về nguyên tắc (≤ 3 ft, bóng < 9 ft); pipeline dùng ≤ 4 ft, z ≤ 9 ft và ngưỡng ≥ 60% phiếu, ≥ 5 phiếu. Stage 1 mới không có ngưỡng loại, và khi < 10 frame giữ bóng thì lấy đội gần bóng bất kể độ cao và khoảng cách.
- **Hướng:** từng possession, không dùng đa số theo (game, đội, hiệp) như 3.4a khuyến nghị; 10,51% possession có hướng trái với đa số của chính nó. Khi lật sân theo hướng này, khoảng 10% possession có thể bị lật sai [suy: nếu đa số là đúng].

### (b) Đối chiếu với pipeline JSON trên 9 trận chung [đo]

Trận chung: `0021500490, 491, 492, 493, 494, 495, 498, 502, 504` (`0021500503` chỉ có ở Stage 1). Pipeline được tính lại bằng `segment_runs`/`process_game` từ `data/real/raw/*.json`; index tái lập khớp 9/9 trận. Ghép theo IoU khoảng thời gian (timestamp ms), ngưỡng 0,5. Script: `scripts/compare_stage1_possessions.py`; số liệu: `runs/stage12_rerun/compare/`.

| Chỉ số | Giá trị |
|---|---|
| Possession Stage 1 | 2135 |
| … có chồng lấn với possession pipeline dùng được | 1855 |
| … khớp (IoU ≥ 0,5) | **1687 (79,02%)** |
| Possession pipeline dùng được | 1786 |
| … khớp | **1687 (94,46%)** |
| IoU trung vị (cặp khớp) | 0,9967 |
| Lệch ranh giới đầu / cuối, trung vị \|Δ\| | **0,000 s / 0,000 s** |
| Đội tấn công khớp | **99,76%** (1687) |
| Hướng tấn công khớp (Stage 1 từng possession vs pipeline đa số) | **98,93%** (1687) |
| Possession Stage 1 có > 10% frame bóng chết (theo `live_mask` pipeline) | 19,02% |
| 448 possession Stage 1 không khớp: không chồng lấn gì / > 50% bóng chết / trung vị độ dài | 280 / 277 / 4,96 s (cặp khớp: 11,4 s) |
| Tỉ lệ bóng chết trung vị của phần không khớp | 71,22% |

Đọc: trên đoạn live, hai cách cắt gần như trùng nhau. Phần Stage 1 có thêm phần lớn là đoạn bóng chết (ném phạt, ném biên, đồng hồ dừng) mà pipeline đã loại. Hai phương pháp dùng chung heuristic "người gần bóng nhất", nên mức khớp cao một phần là do cấu trúc, **không phải ground truth** [suy].

### (c) Kết quả Stage 2 và độ tin cậy [đo trừ khi ghi khác]

- Báo cáo: 38 đặc trưng, nhãn gợi ý 4 lớp, 46% cần review, sheet 300. **Không có mô hình, không có chỉ số, không có split train/test** nên câu hỏi về split theo game và rò rỉ mô hình không áp dụng. Bảng gán tay lấy mẫu không theo game (chấp nhận được cho gán nhãn).
- Hòa điểm cao nhất: **171/2388 (7,16%)**, phân xử theo thứ tự cột: `pick_and_roll` thắng 153, `fast_break` 18. Tất cả đều có margin 0 nên bị gắn `needs_manual_review`. Điểm cao nhất < 0,5: 707; margin < 0,15: 706. Không possession nào toàn điểm 0.
- Rò rỉ độ dài: eta²(duration_sec, nhãn gợi ý) = **0,1617**; eta²(shot_clock_used) = 0,1409; Spearman(duration, shot_clock_used) = 0,851; Spearman(duration, n_handler_changes) = 0,727. Trung vị duration: isolation 6,14 s, fast_break 6,62, pick_and_roll 10,54, motion_offense 12,56. `feature_matrix.csv` chứa cả `duration_sec`, `shot_clock_used`: dùng làm đặc trưng sẽ mang T vào model.
- Đặc trưng trùng đầu vào luật của chính Stage 2 (n_handler_changes, primary_handler_share, n_screens, offball_speed, t_to_frontcourt): eta² với nhãn gợi ý 0,10–0,38. Huấn luyện trên nhãn gợi ý với các đặc trưng này là chép luật.
- Phân vị (`off_speed` q60, `offball_speed` q35/q50) tính trên toàn bộ dữ liệu: đổi tập dữ liệu là đổi luật, giống điểm yếu đã nêu ở 3.4a.
- Tuyên bố không có bằng chứng trong notebook:
  - "Vectorize (nhanh hơn ~100 lần)": không có số đo thời gian.
  - "`is_offense` (đội giữ bóng thật)": đội giữ bóng là heuristic, chưa có play-by-play.
  - "Kiểm chứng chéo bằng hướng tấn công": kiểm chứng ở cấp (đội, nửa trận), không phải từng possession; mục checklist hướng là tautology.
  - Các luật là "luật vật lý" phản ánh chiến thuật: chưa kiểm bằng mắt hay bằng nhãn tay.
- So với nhãn weak 3.4c trên 1687 cặp khớp: trên 939 possession 3.4c gán lớp rõ, hai bộ luật **chỉ trùng 53,78%**. 748 possession 3.4c để `ambiguous` thì Stage 2 vẫn ép thành 1 lớp (motion_offense 321, pick_and_roll 165, isolation 135, fast_break 127). Đáng chú ý: 3.4c `pick_and_roll` 494 thì Stage 2 gọi `motion_offense` 226, `isolation` 63.

Bảng chéo (hàng = 3.4c, cột = Stage 2):

| | fast_break | isolation | motion_offense | pick_and_roll | Tổng |
|---|---|---|---|---|---|
| ambiguous | 127 | 135 | 321 | 165 | 748 |
| fast_break | 41 | 1 | 21 | 2 | 65 |
| isolation | 0 | 18 | 8 | 16 | 42 |
| motion_offense | 19 | 2 | 277 | 40 | 338 |
| pick_and_roll | 36 | 63 | 226 | 169 | 494 |
| Tổng | 223 | 219 | 853 | 392 | 1687 |

### (d) Stage 2 có dùng nhãn Stage 1 cũ không? [đo bằng đọc code]

**Không.** Stage 2 chỉ đọc `possession_summary.csv` và `tracking_data_clean.csv.gz` mới của Stage 1, tự tính `suggest_tactics`, và cell 21 chỉ dùng `final_label` của người gán. Các lỗi 3.4a của nhãn cũ (hòa theo thứ tự dict, `team_offense` sai, event lặp) **không truyền sang**. Tuy nhiên file đầu ra trùng tên `tactic_suggestions.csv` với file cũ ở thư mục cha, dễ nhầm khi chia sẻ.

## 4. Kết luận và đề xuất cho Giai đoạn 3

Trạng thái gán tay gói 3.4c: **[?]** (prompt để trống "[ĐÃ / CHƯA]"). Các file `data/real/annotation/sheet_*.csv` trên máy chưa đổi từ 01/11/2026 22:35. Mỗi đề xuất dưới đây nêu tác động cho cả hai trường hợp.

### Câu 1. Giai đoạn 1 mới có thay thế pipeline JSON không?

**Không** (độ chắc: đo, phần lý do về hướng là suy luận).
- Ủng hộ: frame đủ 10+1 tương đương (99,39–99,84%), không frame lặp, possession live gần trùng (94,46% possession pipeline được tìm lại, lệch ranh giới trung vị 0 s, đội 99,76%, hướng 98,93%).
- Chống:
  - 21% possession Stage 1 không có trong pipeline, phần lớn là đoạn bóng chết.
  - Hướng từng possession trái đa số ở 10,51%.
  - Giữ possession confidence < 0,6 và shot clock tắt.
  - Chỉ 10 trận, không test, chạy từ trên xuống bị lỗi, không chạy được trên pandas 3 nếu không sửa.
  - Pipeline JSON đã có 60 trận, test, nội suy, manifest.

Stage 1 mới có giá trị là **kiểm chứng chéo độc lập về cài đặt** cho ranh giới possession live của pipeline. Nó không phải ground truth.

| Phương án | Pipeline JSON | Labeler 3.4c | Gói gán tay | Đặc trưng | Model 3.3 | Kế hoạch 3.5 |
|---|---|---|---|---|---|---|
| **A. Giữ pipeline (đề xuất)** | không đổi | không đổi | không đổi (đã phát hay chưa đều an toàn) | không đổi | không đổi | thêm một dòng hạn chế: đã đối chiếu với Stage 1 nhóm |
| B. Thay bằng Stage 1 mới | viết lại parser, mất 50 trận nếu không chạy lại | phải chạy lại trên possession mới | **vô hiệu**: possession_id đổi; nếu đã gán thì phải ánh xạ lại qua IoU, 38/250 nằm trong 9 trận chung | tính lại | không đổi code | lùi lịch, gán lại |

### Câu 2. Giai đoạn 2 cung cấp gì để điền TODO(STAGE2)?

- **Định nghĩa chiến thuật:** có một bộ luật thứ hai (mục 1), làm nguồn so sánh khi nhóm duyệt `docs/label_definitions.md`. Hai bộ chỉ trùng 53,78% trên lớp rõ, nên định nghĩa nhãn **chưa hội tụ trong nhóm** [đo]. Không bộ nào là ground truth.
- **Đặc trưng:** ứng viên mới: `n_handler_changes`, `primary_handler_share`, `n_screens`, `t_to_frontcourt`, `frac_off_in_paint`, `offball_speed`, `ball_dist_basket_*`, `spread_early/mid/late`. Phần lớn tương ứng đầu vào luật 3.4c (`motion_offense.n_passes`, `isolation.hold_share`, `pick_and_roll.n_screens`, `fast_break.cross_s`, `isolation.off_ball_speed`), nên thêm vào là tăng circularity [suy, chưa đo Spearman trên dữ liệu 3.4c]. `duration_sec` và `shot_clock_used` không được dùng vì là T.
- **Ngưỡng:** ngưỡng hình học (6/12 ft pick, 3 ft giữ bóng, 2,5 s qua nửa sân) là giả định khác; ngưỡng phân vị không dùng được cho train/test.
- **Baseline, siêu tham số, tài liệu tham khảo:** không có.
- **Bối cảnh:** xác nhận cần play-by-play cho tỉ số và lỗi.

### Câu 3. Thay đổi nào an toàn áp dụng ngay, thay đổi nào phải chờ duyệt?

| # | Thay đổi | Loại | Giữ nguyên | Đổi | Tác động (pipeline / labeler / gói / đặc trưng / model / 3.5) | Độ chắc |
|---|---|---|---|---|---|---|
| 1 | Cập nhật danh sách TODO(STAGE2) trong `CLAUDE.md` (thiếu 2 mục) | **An toàn, đã làm trong commit này** | danh sách sai | danh sách đúng | không / không / không / không / không / không | đo |
| 2 | Ghi chú `data.yaml` origin_offset: xác nhận 0 | An toàn (chỉ comment), chưa làm vì lượt này chỉ sửa docs | TODO còn | đóng TODO | không ảnh hưởng gì | đo |
| 3 | Lưu `docs/stage2_findings.md` từ báo cáo này | An toàn, chờ nhóm xác nhận Stage 2 đã chốt chưa | chưa có | có | không | — |
| 4 | Thêm nhóm đặc trưng Stage 2 vào `features.yaml` như **bộ tùy chọn** cho ablation 3.5 | **Chờ duyệt** | 21 đặc trưng | 21 + ứng viên Stage 2 (trừ duration/shot_clock_used) | không / không / không / đổi / đổi số chiều đầu vào logreg/xgboost / thêm ablation, tăng circularity | suy |
| 5 | Đổi luật 3.4c theo định nghĩa Stage 2 | **Chờ duyệt** | nhãn weak hiện tại | nhãn mới | không / viết lại / **chưa phát: phải xuất lại trước khi gán; đã phát: không xuất lại, gói giữ nguyên, nhãn weak trong `key.csv` lệch luật mới** / không / không / huấn luyện lại trên nhãn mới | đo (53,78% trùng) |
| 6 | Dùng bảng gán tay 300 của Stage 2 thay hoặc bổ sung gói 250 | **Chờ duyệt** | 1 gói | 2 gói hoặc thay | không / không / **chưa phát: chọn một gói, tránh gán hai lần; đã phát: giữ gói 3.4c, possession Stage 2 ánh xạ qua IoU (79% khớp)** / không / không / tập đánh giá đổi | đo |
| 7 | Hướng theo từng possession như Stage 1 | **Không đề xuất** | đa số theo hiệp | từng possession | đổi chuẩn hóa / chạy lại / vô hiệu / tính lại / không / làm lại | đo (10,51% trái đa số) |
| 8 | Giữ đoạn bóng chết hoặc shot clock tắt như Stage 1 | **Không đề xuất** | loại | giữ | thêm ~21% đoạn / chạy lại / vô hiệu / tính lại / không / làm lại | đo |

### Câu 4. Có cần chỉnh thuyết minh, bảng tiến độ, mục hạn chế không?

Có (đề xuất, nhóm quyết định):
- **Bảng tiến độ:**
  - Giai đoạn 1 mới: hoàn thành trên 10 trận nhưng chưa tái lập được khi chạy từ trên xuống. Cần sửa thứ tự cell, bỏ đường dẫn hardcode, xóa output cũ của cell 15.
  - Giai đoạn 2: hoàn thành đặc trưng, luật gợi ý và bảng gán tay. **Chưa có nhãn tay, chưa có bối cảnh tỉ số/lỗi, không có mô hình.**
- **Hạn chế:**
  - Hai bộ luật weak của nhóm chỉ trùng 53,78% trên lớp rõ, nên nhãn weak phụ thuộc mạnh vào thiết kế luật.
  - Possession và đội tấn công vẫn chưa có ground truth. Hai cài đặt độc lập khớp nhau trên đoạn live (lệch ranh giới 0 s, đội 99,76%) nhưng dùng chung heuristic.
  - Rò rỉ độ dài cũng có trong luật Stage 2 (eta² 0,16).
- **Thuyết minh:** nếu thuyết minh nói Giai đoạn 2 đã xong "bộ nhãn chiến thuật", cần ghi rõ đó là nhãn gợi ý bằng luật, chưa kiểm tay.

## 5. Việc chưa làm, giả định, lỗi

- Chưa chạy: notebook gốc trong Jupyter; Python 3.13 và pandas 2.x (môi trường gốc) [?]. Kết quả khớp output đã lưu nên khác biệt môi trường không làm đổi số, trừ lỗi reshape ở pandas 3.
- Chưa đo Spearman giữa đặc trưng Stage 2 và đầu vào luật 3.4c trên 12089 possession; chưa xem hình bằng mắt.
- Trận `0021500503` không có trong 60 trận nên không đối chiếu.
- Giả định: đa số (game, đội, hiệp) là mốc đúng cho hướng (như 3.4a/3.4b); `live_mask` của pipeline là mốc cho "bóng chết".
- Hai ZIP `DATASET-20261022T035641Z-1-00{1,2}.zip` không có trên máy; dùng `.7z` cùng tên trong `NBA-Player-Movements-master` (giả định cùng nội dung; JSON giải nén cho cùng `game_id` và số event như output đã lưu).
- **Riêng tư:** output đã lưu của cell 2 Giai đoạn 2 chứa danh sách thư mục Downloads của người chạy (29.001 ký tự, có tên file giấy tờ cá nhân). Nên xóa output trước khi commit hoặc chia sẻ notebook.
- `NBA-Player-Movements/` ở thư mục cha rỗng, chưa rõ mục đích.
