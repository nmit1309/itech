# SmartCoach AI: Basketball Tactic Recommendation System

## Project Context
**Objective**: Build and train models to recognize/classify offensive tactics at possession level: pick-and-roll, isolation, motion offense, fast break.

**Metrics**: Accuracy, Precision, Recall, F1 (macro + per-class)

**Data Sources**: 
- NBA SportVU 2015-16 (tracking: 10 players + ball coordinates, 25 fps)
- hoopR (event/play-by-play) 
- Basketball Strategy Dataset

**Current Status**: 3.0–3.3, 3.4a, 3.4b, 3.4d hoàn thành, đã duyệt. 3.4c hoàn thành về kỹ thuật, CHỜ NHÓM QUYẾT ĐỊNH (isolation 2,86% < 3%, ambiguous 44,99%, A/B pick-and-pop, chọn gói gán tay). **3.5a hoàn thành, chờ duyệt** (baseline trên nhãn weak, WEAK-LABEL ONLY): bảng C4/C5, kiểm tra cấp đội, `docs/tactics_reference.md`, queue lstm 12/12 job (mỗi run đọc test đúng một lần); bảng cuối ở `docs/stage3_progress.md` mục 3.5a. **3.5b-prep xong, chờ duyệt** (đăng ký trước `docs/eval_preregistration.md`, commit `2a09cb9`, sửa đổi 1 `9cb13f7`; queue hội tụ; evaluator nhãn tay): bảng dạng bảng chạy lại từ commit sạch khớp 3.5a 62/62 dòng; queue hội tụ 3/3 job dừng sớm, không chạm trần. 3.5b (đánh giá trên nhãn tay) chưa bắt đầu; chưa có nhãn tay.
- Phase 2 (model research, feature definition, label specification) NOT completed
- Building "foundation layer" first - everything depends on Stage 2 for placeholder configuration
- **Đang chặn 3.5** (chi tiết `docs/stage3_progress.md` mục 4): (a) nhóm chọn một gói gán tay duy nhất (đề xuất gói 3.4c, 250 possession, 50 chung); (b) chốt `docs/label_definitions.md` trước khi gán; (c) gán tay CHƯA bắt đầu, chỉ dùng khi kappa ≥ 0,6.
- Real data: `python scripts/extract_real_games.py`, `python scripts/build_real_possessions.py`, `python scripts/check_real_possessions.py` (đọc `configs/possession.yaml`, ghi `data/real/`, gitignore)
- Weak label và gán tay: `python scripts/run_weak_labeler.py`, `python scripts/export_annotation_pack.py`, `python scripts/import_annotations.py --A ... --B ... --C ...` (đọc `configs/labeling.yaml`, ghi `data/real/`, gitignore)
- Train: `python scripts/train.py --model <majority|logreg|xgboost|dummy|lstm|cnnlstm> --seed 42` (SYNTHETIC - not for reporting)
- Compare: `python scripts/compare_models.py --seeds 42,43,44`, ghi vào `runs/compare_<thời gian>/` (SYNTHETIC - not for reporting)
- Order sensitivity of a run: `python scripts/eval_shuffle.py runs/<run> --split val`
- 3.5a (WEAK-LABEL ONLY, đọc `configs/weak_baseline.yaml`): `python scripts/run_weak_baselines.py <stage0|tabular|summarize> --out runs/weak_baselines_35a` (`summarize` chỉ đọc kết quả đã lưu, không đọc test); đội: `python scripts/team_profile.py --out runs/weak_baselines_35a`
- 3.5a queue lstm (người chạy trong terminal riêng, Claude KHÔNG chạy job huấn luyện hay lệnh nền): `python scripts/run_stage35a_queue.py --measure`, `--status`, `cmd /c start /low /b /wait python scripts/run_stage35a_queue.py --max-jobs 1`
- 3.5b-prep (người chạy): bảng dạng bảng từ commit sạch `python scripts/run_weak_baselines.py tabular --require-clean --out runs/weak_baselines_35b_rerun`, so với 3.5a `python scripts/run_weak_baselines.py compare --out runs/weak_baselines_35b_rerun --ref runs/weak_baselines_35a`; queue hội tụ `python scripts/run_stage35a_queue.py --queue sequence_queue_35b --status`, rồi `cmd /c start /low /wait python scripts/run_stage35a_queue.py --queue sequence_queue_35b --max-jobs 3`
- 3.5b (chỉ khi có `manual_labels.csv` do `import_annotations.py` tạo và Fleiss kappa ≥ 0,6): `python scripts/evaluate_on_manual.py` (đọc `configs/eval_manual.yaml`). Fleiss < 0,6: mặc định từ chối (mã 2); `--force-low-agreement` chạy thăm dò, mọi bảng/file gắn `LOW AGREEMENT` (sửa đổi 1 của bản đăng ký trước)
- Check Phase 3.1 data with `python scripts/sanity_check.py` (T distribution, split report, TRAIN/TEST accuracy; SYNTHETIC - not for reporting)
- Phase 4 (later): Context-aware tactic recommendations + LLM explanations

## Repository Structure
```
smartcoach-model/
  CLAUDE.md, README.md, requirements.txt, pyproject.toml
  configs/        (data.yaml, features.yaml, possession.yaml, labeling.yaml, train.yaml, weak_baseline.yaml, eval_manual.yaml, model_<dummy|majority|logreg|xgboost|lstm|cnnlstm>.yaml)
  data/           (raw/, interim/, processed/, synthetic/, real/)
  src/smartcoach/
    schema.py        (Pydantic: Possession, TrackingFrame, TacticLabel, PredictionResult, Context)
    data/            (synthetic.py, dataset.py, augment.py, sportvu.py, possession.py)
    labeling/        (weak.py: luật hình học; annotation.py: gói gán tay, kappa, import; report.py: eta², so nhãn weak với nhãn tay)
    features/        (sequence.py: per-frame; handcrafted.py: per-possession)
    models/          (registry.py, dummy.py, baselines.py, baseline_xgb.py, lstm.py, cnn_lstm.py)
    training/        (trainer.py, tabular.py, metrics.py, callbacks.py, experiment.py, weak_baselines.py, stage35a_queue.py)
    evaluation/      (shuffle.py, team_profile.py, manual_eval.py; planned: report.py, confusion.py, error_analysis.py)
    inference/       (predictor.py)
    advisor/         (rules.py, explainer.py)   # Foundation for Phase 4
  app/streamlit_app.py
  scripts/         (make_synthetic.py, train.py, compare_models.py, eval_shuffle.py, sanity_check.py, evaluate.py, run_app.py, extract_real_games.py, build_real_possessions.py, check_real_possessions.py, run_weak_labeler.py, export_annotation_pack.py, import_annotations.py, run_weak_baselines.py, run_stage35a_queue.py, team_profile.py, evaluate_on_manual.py)
  tests/
  runs/            (gitignore)
```

## Repository Notes
This repository (`smartcoach-model`) is a **nested git repository** inside the parent repository at `D:\nmit\github\itech`. The parent repository contains the Stage 1 data files which are **read-only** for this project:
- Only read access to parent directory files
- No modifications or commits to parent directory data
- Parent repo maintains its own git history for Stage 1 work

## Tài sản có sẵn ở thư mục cha (Available Assets in Parent Directory)
The following Stage 1 files are available in the parent directory `D:\nmit\github\itech` (read-only):
- `tracking_data_clean.csv` - Cleaned tracking data
- `sequences_raw.pkl` - Raw sequence data
- `possession_summary.csv` - Possession summaries
- `tactic_suggestions.csv` - Tactic suggestions
- `NBA-Player-Movements-master/` - NBA player movement data
- `data_extracted/` - Extracted data files
- `[iTECH] _ CODE.ipynb` - Original iTECH notebook
- `cell13_source.txt`, `cell_22.txt`, `cell_23.txt` - Source code files
- `possession_summary.csv`, `tactic_suggestions.csv` - Additional CSV files
- `stage1_visualization.png` - Stage 1 visualization
- `.gitattributes` - Git attributes file

**Important**: These files are provided for reference and data loading only. Do not modify, add, or commit changes to these files from within the smartcoach-model repository.

## Stack
- Python 3.11+ (using 3.11.9)
- PyTorch (CPU version: 2.14.1+cpu)
- scikit-learn, xgboost, pandas/numpy, PyYAML, pydantic
- pytest, Streamlit, plotly
- Virtual environment: .venv

## Setup Commands
```bash
# Navigate to smartcoach-model directory (already cloned)
cd D:\nmit\github\itech\smartcoach-model

# Create and activate virtual environment
python -m venv .venv
source .venv/Scripts/activate  # PowerShell: .venv\Scripts\Activate.ps1

# Install PyTorch CPU version (as specified in requirements)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
pip install -r requirements.txt

# Install package in editable mode
pip install -e .
# Generate synthetic data for sanity check
python scripts/make_synthetic.py

# Run tests
pytest -q
```

## Conventions
- **Config files**: YAML format, UTF-8 encoding
- **Seed**: Fixed seed = 42 for reproducibility
- **Train/Val/Test Split**: By game (not possession) to prevent leakage
- **Synthetic Data Labels**: Clearly marked as "SYNTHETIC - not for reporting"
- **Path Handling**: Use pathlib, no hardcoded absolute paths
- **Encoding**: All text/YAML/CSV files use encoding="utf-8"

## Phases Status
| Phase | Objective | Status |
|-------|-----------|--------|
| 3.0 | Foundation: repo, venv, structure, config, schema, CLAUDE.md, README, pytest | ✅ Complete |
| 3.1 | Synthetic data + Dataset: possession generation, Dataset/DataLoader, normalization, padding/masking | ✅ Complete |
| 3.2 | Training framework: Trainer class, train/val/test split, class weights, early stopping, metrics | ✅ Complete (đã duyệt) |
| 3.3 | Models: registry, invariant features, baselines, XGBoost, LSTM, CNN-LSTM, run on synthetic data | ✅ Complete (đã duyệt) |
| 3.4a | Real data survey | ✅ Complete (đã duyệt) |
| 3.4b | Real data pipeline: extract 30 games, SportVU parser, possession splitter, tensors, `RealPossessionDataset` | ✅ Complete (đã duyệt) |
| 3.4c | 60 games, weak labeler, annotation pack, import/kappa, dataset label flags | ✅ Complete về kỹ thuật, CHỜ NHÓM QUYẾT ĐỊNH |
| 3.4d | Rerun parent notebooks "Giai đoạn 1/2" on copies, compare with JSON pipeline (measurement only) | ✅ Complete (đã duyệt) |
| 3.5a | Label-free baselines on weak labels (WEAK-LABEL ONLY): tabular C4/C5, team check, tactics reference, lstm queue | ✅ Complete, chờ duyệt |
| 3.5b-prep | Preregistration, convergence queue, manual-label evaluator (no hand label) | ✅ Complete (rerun khớp 62/62, queue 3/3), chờ duyệt |
| 3.5b-0 | Import + audit of Stage 2 hand labels (one annotator), blind pack 60, proposed eval sets (no model run) | ✅ Đã duyệt có điều kiện (02/12) |
| 3.5b B0/B0.5 | Retrain M1–M6 with corrected exclusion list; preregistration amendment 2 | ✅ Complete, chờ duyệt (báo cáo `reports/3.5b-B0_report.md`) |
| 3.5b | One-time evaluation on hand labels (single annotator, TẠM THỜI), error analysis, 3d survey | ✅ Complete, chờ duyệt (`reports/3.5b_report.md`) |
| 3.5c | Exploratory analyses from the 23 locked prediction files (ambiguous split, per-half circular gap, weak-vs-human rank); Amendment 3; review_v2 pack | ✅ Complete, chờ duyệt (`reports/3.5b_report.md` mục 9–10); v2 đã nhập (v1.1.1, `source=human`, A+B gán chung, D35), chỉ là độ nhạy (`reports/review_v2_report.md`) |
| 3d-0 | eventId per possession (2a, regression 100%), PBP sources (2b); PBP join (2c) | ❌ **ĐÓNG HẲN** sau 4 lần nối (tốt nhất G1 = 92,93%). Lần 1: G1 38,9%, G3 2,78%. Lần 2 (Sửa đổi 2, khám phá): G1 84,07%, G3 0,25%, G2 60/60. Lần 3: tie-break không qua kiểm chứng. Lần 4 (cuối, D39, prereg v1.5 `join_v4`): G1 92,93%, G2 60/60, G3 0,46%, G4a/G4b đạt, nhưng lệch chọn isolation −13,63 điểm % > 5 → không đạt. Không có lần 5 (`reports/3d-0_report.md`, `reports/3d-0_join4_report.md`) |
| 3d-1 | Exploratory tactic × PPP on 10001/12089 runs: prereg v1.3 (`c3ba5ce`, D13), OOF M4 cross-fitting, selection check | ⚠️ 3d tiếp tục có điều kiện (D14): quy tắc dừng 3d-1 đã kích hoạt (lệch chọn isolation −7,29 điểm % > 5); người duyệt cho tiếp tục sau khi thấy kết quả, lần nối 3 (Sửa đổi 3, prereg v1.4 `join_v3`, tie-break khoảng cách tới bóng), mọi kết quả là khám phá. **Lần nối 3 dừng ở kiểm chứng: độ chính xác 22/123 = 17,89% < 90%, không áp dụng**; tập nối giữ như lần 2. Trước D14: Không tính PPP, không v1.4. Hiệu quả theo chiến thuật → Hướng phát triển (`reports/3d-1_report.md`; paper: `paper/tables/table_3d1_selection.md`, `paper/limitations_3d1.md`) |
| 3d-2 | Tactic usage by tracking context (DESCRIPTIVE, no PPP; D18, D19): prereg `configs/3d2_prereg.yaml` (`0f0a8e9`), run from `c141c6c` | ✅ Complete, chờ duyệt (`reports/3d-2_report.md`). Tầng B (tỉ số) KHÔNG qua cổng (B1 95,97%, B2 96,84%); m = 8; 2 kết luận ở C1 (< 2 phút vs > 6 phút: isolation +4,85, motion_offense −7,68 điểm %). Chưa làm dashboard |
| SHAP (v1.2) | SHAP của M4 xgboost all21 trên test weak (1763) và E-main (217), KHÁM PHÁ, không nhân quả: plan `configs/shap_plan.yaml` (`bd76b9d`, Sửa đổi 1 `4d6a98e`: độ nhạy 4 đầu ra chiến thuật) | ✅ Complete, chờ duyệt (`reports/shap_report.md`). Compute (người chạy, > 10 phút): `python scripts/shap_m4.py compute --out outputs/shap/<run>`; analyze (khoảng 10 s, cây sạch): `python scripts/shap_m4.py analyze --run outputs/shap/run2`. circular14 mang 77,04% \|SHAP\| (chia đều 66,67%); D36, D37 |
| 3.6/4 | Streamlit dashboard nhận diện chiến thuật (CHỈ HIỂN THỊ, KHÁM PHÁ): bảng possession theo trận, xác suất p5/p4, quỹ đạo, phân bố ép chọn theo trận/đội với ngưỡng độ tin cậy. Không có kết quả possession, không gọi advisor/explainer/predictor | ✅ Complete, chờ duyệt (`reports/4_report.md`) |
| 4B | Dashboard multipage + lớp LLM (KHÁM PHÁ, chỉ đọc artifact đóng băng), nhánh `stage4-dashboard`: plan `docs/stage4_plan.md` | 🔄 Đang làm (mốc 4B-1 → 4B-6) |

## TODO(STAGE2) Items
Find with `grep -rn "TODO(STAGE2)" configs src scripts tests`. As of 3.4d there are 10, all in `configs/` (none in code):
- `data.yaml:2` paths; `data.yaml:27-28` origin_offset_x/y (3.4d: coordinates are feet in [0,94]x[0,50], 0 is correct; not yet closed)
- `features.yaml:2` feature names; `features.yaml:5` fps; `features.yaml:36` feature selection
- `model_lstm.yaml:2`, `model_cnnlstm.yaml:2`, `model_xgboost.yaml:2` hyperparameters; `train.yaml:2`
Giai đoạn 2 của nhóm (3.4d) không huấn luyện model nên không giải quyết siêu tham số, fps hay chọn đặc trưng; chỉ cho ứng viên đặc trưng và một bộ luật thứ hai (`docs/stage12_rerun_report.md`).

## Quy ước chỉ số thực thể
`trajectory[T, 11, 2]` (xác nhận từ `src/smartcoach/data/synthetic.py`: docstring dòng 4-5, `OFFENSE = range(5)`, `_add_defense` đặt hậu vệ tại `5 + i`, `BALL = 10`): **0-4 = đội tấn công** (trong synthetic 0 = ball-handler, 1 = screener), **5-9 = đội phòng thủ**, **10 = bóng**. Đo độ bền bằng `scripts/eval_shuffle.py <run_dir> --split val|test`: xáo trong từng đội, bóng giữ nguyên; `test` chỉ đọc số đã lưu vì `Trainer.test()` đo cả gốc và xáo trong cùng một lượt đọc.

## Phát hiện từ khảo sát dữ liệu thật (3.4a)
Chi tiết và số đo: `docs/data_survey.md`. Mọi nhãn Stage 1 là `label_source=weak`.
- **`event_id` KHÔNG phải possession**: frame lặp trung bình 2,60 lần giữa các event.
- **Nhãn Stage 1 KHÔNG phải ground truth**: 27,6% do hòa điểm, quyết định theo thứ tự dict; `team_offense` tính sai (khớp đội giữ bóng 32,8%); `duration_sec` lệch >25% ở 74,7%; 31/31 possession toàn điểm 0 thành `fast_break`.
- **Dựng lại từ JSON gốc**: CSV thiếu 11,4% frame đủ 10+1, trong khi JSON gốc đủ ~99,8% (đo trên 1 trận).
- **Circularity**: `duration_sec`/`avg_variance` ~ `ball_path_length`; `ball_speed_*` ~ `ball_speed_mean`; `avg_speed` ~ `nearest_player_speed_mean`.
- **Số game**: CSV chỉ có 9 game, split 6/1/2 quá ít; trên đĩa có 636 file `.7z` (5 file <1MB cần loại).
- **`sequences_raw.pkl`**: bỏ.
- **Hướng tấn công**: suy bằng đa số theo (game, đội, hiệp); chưa có ground truth.

## Dữ liệu thật đã dựng (3.4b)
Chi tiết và số đo: `docs/stage3_progress.md`. Đơn vị đang lưu: phương án A (mỗi possession là một đoạn live liên tục); `team_possession_id` trong meta/index cho phép gộp theo phương án B.
- 30 trận được parse, **28 trận có possession**: `0021500050`, `0021500052` có shot clock null 100% nên 0 possession; `0021500042` null 27%.
- 5612 possession dùng được, `label=None`, `label_source=unlabeled`, `context=None` (JSON không có điểm số). T: 10/58/111/150 (min/median/p95/max); phủ 78,75% thời gian trận.
- Dữ liệu thật dùng `RealPossessionDataset`: đã chuẩn hóa hướng sẵn, không lật sân, không đọc `meta`; nhãn `UNLABELED = -1`, context NaN.
- **`shot_clock` có nhiễu**: nhảy lên vài frame rồi quay lại, và có đoạn chỉ báo số giây nguyên; phải lọc trung vị và dùng ngưỡng đứng clock trong `configs/possession.yaml`.
- **JSON không có play-by-play**: chỉ có `eventId`, ranh giới event gần như không phân biệt được với mốc dịch thời gian (26,85% so với 23,99%), nên chưa có ground truth cho possession và đội tấn công.

## Weak labeler và gói gán tay (3.4c)
Chi tiết và số đo: `docs/stage3_progress.md`, `docs/label_definitions.md`, `docs/annotation_guide.md`. Mọi ngưỡng trong `configs/labeling.yaml` là giả định, nhóm chưa duyệt.
- 60 trận (`docs/real_games_manifest.csv`, trận bị loại ở `docs/real_games_rejected.csv`), 12089 possession, split 42/9/9 trận. `build_real_possessions.py` đọc danh sách trận từ manifest, không glob `data/real/raw`.
- Nhãn weak ở `data/real/weak_labels.csv`, không nằm trong pkl. `apply_labels` gắn vào `Possession`: giá trị ngoài 4 lớp thành `label=None` kèm `label_source` của bảng. `RealPossessionDataset` trả `AMBIGUOUS = -2`, `UNLABELED = -1`; lọc bằng `training_subset(policy)`, mặc định `clear_only` ở `labeling.yaml`. **Trainer chưa nối vào, việc của 3.5.**
- **Không đưa `key.csv` cho người gán.** Sheet chỉ có ID ngẫu nhiên.
- **Circularity, 3.5 phải chạy ablation bỏ 14 đặc trưng này:** `ball_longitudinal_displacement`, `ball_path_length`, `ball_speed_max`, `ball_speed_mean`, `ball_speed_std`, `nearest_defender_distance_mean`, `nearest_defender_distance_min`, `nearest_player_speed_mean`, `nearest_player_switches`, `offense_hull_area_mean`, `offense_min_pair_distance_mean`, `offense_min_pair_distance_min`, `offense_min_pair_distance_std`, `offense_spread_mean`. Danh sách gồm đặc trưng trùng đầu vào luật theo cấu trúc (`circularity` trong `labeling.yaml`) và đặc trưng có |Spearman| ≥ 0,5 với đầu vào luật. Model chuỗi nhận quỹ đạo nên vẫn có thể tính lại luật dù bỏ các đặc trưng này.
- Điểm cao trên nhãn weak chỉ nói model chép luật tốt đến đâu; kết luận phải dựa trên tập gán tay.

## Quyết định đã chốt về nguồn dữ liệu và nhãn
- **Pipeline JSON (3.4b/3.4c) là nguồn chính** cho possession và tensor. Giai đoạn 1 mới của nhóm chỉ dùng để kiểm chứng chéo, không thay pipeline.
- **Hai bộ luật nhãn (3.4c và Giai đoạn 2) trùng 53,78%** (n=939 possession lớp rõ của 3.4c).
- **Giai đoạn 2 không có model**, không có chỉ số; chỉ có đặc trưng, luật gợi ý và bảng gán tay chưa điền.
- **Không gửi `key.csv` cho người gán.**

## Chạy lại Giai đoạn 1–2 của nhóm (3.4d)
Chi tiết: `docs/stage12_rerun_report.md`. Notebook ở thư mục cha chỉ chạy trên bản copy trong `runs/stage12_rerun/` bằng `scripts/run_notebook_cells.py` (venv không có nbconvert/papermill). Đối chiếu: `scripts/compare_stage1_possessions.py`.
- **Giai đoạn 1 mới KHÔNG thay pipeline JSON.** Trên 9 trận chung, 94,46% possession pipeline được tìm lại (lệch ranh giới trung vị 0 s, đội 99,76%, hướng 98,93%), nhưng 21% possession Stage 1 không khớp, phần lớn là đoạn bóng chết; hướng từng possession trái đa số hiệp ở 10,51%; giữ confidence < 0,6 và shot clock tắt.
- **Giai đoạn 2 không có model hay chỉ số**: 38 đặc trưng, luật gợi ý, bảng gán tay 300 chưa điền. Không dùng nhãn Stage 1 cũ.
- **Hai bộ luật weak chỉ trùng 53,78%** trên lớp rõ của 3.4c (939 possession), nên định nghĩa nhãn chưa hội tụ.
- Notebook chạy lỗi trên pandas 3 (reshape ArrowStringArray) và khi chạy từ trên xuống (cell 4 trước cell 6); có đường dẫn hardcode `C:\Users\ADMIN\Downloads`.
- Không đổi config, labeler hay gói gán tay; các thay đổi đề xuất chờ nhóm duyệt.

## Phase 3.5a: baseline trên nhãn weak (hoàn thành, chờ duyệt)
Chi tiết, số đo: `docs/stage3_progress.md` mục 3.5a. **Mọi số là WEAK-LABEL ONLY**: đo khả năng học lại luật weak 3.4c, không phải độ chính xác nhận diện chiến thuật.
- **Quy tắc cứng:** không đọc/tạo nhãn tay; không sửa `labeling.yaml`, `label_definitions.md`, `annotation_guide.md`, gói gán tay; test đọc đúng một lần mỗi run; chọn cấu hình chỉ bằng val; possession đã đưa đi gán (gói 3.4c và bảng 300 Giai đoạn 2 khớp IoU ≥ 0,5) bị loại khỏi cả 3 split. Bảng Stage 2 (300) lộ nhãn gợi ý và `game_id` nên **không** dùng làm tập đánh giá.
- **Ngoại lệ (02/12/2026, sửa 03/12/2026):** Claude được chạy job huấn luyện/đánh giá/pipeline nếu ước lượng **≤ 10 phút**, ưu tiên thấp, trực tiếp trong terminal (**không chạy nền**), từ commit sạch. Job ước lượng > 10 phút: đưa lệnh chính xác cho người chạy trong terminal riêng. Sai lệch 3.5b (vượt 30 phút, chạy nền, stash, chấm lại) ghi ở `reports/deviations.md`.
- **Thư mục output:** chụp trạng thái git (commit + dirty) trước khi tạo thư mục output, và thư mục output phải nằm trong .gitignore (`wb.prepare_output_dir`, `tests/test_provenance.py`).
- **Claude không chạy job huấn luyện hay lệnh nền.** Người chạy `scripts/run_stage35a_queue.py` trong terminal riêng. Queue: lstm raw và lstm resample32 × seed 42/43/44; cnnlstm bỏ. Epoch và hidden chọn **chỉ theo thời gian đo** (`--measure`, ngân sách 300 s/job), plan chốt ở `runs/stage35a_plan.json`. Giới hạn CPU ở `configs/train.yaml` mục `cpu` (3 luồng torch/OMP, xgboost n_jobs 2).
- **Run lstm cũ KHÔNG vào bảng cuối:** lstm raw seed 42 đã đọc test **hai lần** ở hai cấu hình (20 epoch: 0,5685, 601 s, vượt ngân sách 10 phút; rồi 15 epoch: 0,5400); lý do đổi là thời gian, không phải kết quả. `runs/weak_baselines_35a/runs/C5_lstm_raw_s42`, `C5_lstm_raw_s43` (dở, epoch 11) và `runs/weak_baselines_35a/excluded/*` chỉ là phụ lục kèm ghi chú; bảng cuối chỉ dùng run do queue tạo (tên `C5_lstm_<variant>_h<H>_e<E>_s<seed>`). Dòng `perframe54_raw` của s42 cũ trong `results.jsonl` cũng không đưa vào bảng.
- **Job matched-epoch (bổ sung 11/11, trước khi có kết quả resample32 nào):** plan theo thời gian cho raw h64/8 epoch, resample32 h64/20 epoch; raw s42 có best epoch = 8/8 (chưa hội tụ), nên so raw với time-normalized sẽ trộn tác động của T với lượng huấn luyện. Thêm 3 job `C5_lstm_resample32_h64_e8_s{42,43,44}` qua `sequence_queue.addenda` (`configs/weak_baseline.yaml`), ghi một lần vào `runs/stage35a_plan.json` mục `addenda`; mục `variants` cũ và 6 job cũ không đổi. Phép so T chính là raw e8 với resample32 e8; resample32 e20 chỉ để tham khảo. **Nếu không chạy được job matched thì so sánh raw với time-normalized phải ghi là bị nhiễu bởi số epoch.**
- **Job raw e20 (addendum thứ hai, 11/11 lúc 12:24, trước khi có kết quả resample32 nào):** raw h64 e8 chưa hội tụ ở **cả 3 seed** (best epoch = 8/8, val_macro_f1_shuffled còn tăng); thời gian thực khoảng 13 s/epoch (s43, s44), thấp hơn 32,24 s lúc đo. Thêm 3 job `C5_lstm_raw_h64_e20_s{42,43,44}` (hidden của plan raw, epoch của plan resample32, qua `epochs_from`), ghi một lần vào `addenda` của plan. `variants`, addendum thứ nhất và các run đã xong không đổi; raw e20 chạy sau cùng. Test raw e8 người dùng đã thấy, nên căn cứ thêm job chỉ là đường cong val và thời gian.
- **Hai phép so T:** (a) raw e8 với resample32 e8; (b) raw e20 với resample32 e20. Việc resample32 e20 chạy trước raw e20 không ảnh hưởng căn cứ. **Nếu (a) và (b) khác chiều thì báo cả hai, không chọn phép đẹp hơn.**
- **Kết quả cuối (C5 test macro-F1, mean±std mẫu, 3 seed; bảng chẩn đoán, không đưa vào bài; không xếp hạng lstm với xgboost vì đặc trưng khác nhau):**
  - lstm: raw e8 0,4449±0,0132; raw e20 0,5513±0,0186; resample32 e8 0,4995±0,0040; resample32 e20 0,5678±0,0079.
  - xgboost all21: 0,5064±0,0050.
  - Chưa chắc hội tụ (best epoch = epoch cuối): raw e8 cả 3 seed, resample32 e8 s44. raw e20 có best 19/17/19 trên 20.
  - Cảnh báo noncircular7 < circular14 − 0,10 kích hoạt ở cả C4 và C5. T-only và control nhãn xáo không kích hoạt.
  - `summarize` chỉ nhận dòng model chuỗi có `job_id`, tức do queue tạo; std là ddof=1.
- **Phép so T cùng chiều nhưng yếu:**
  - (a) e8: raw − resample32 = −0,0546, lớn hơn std seed.
  - (b) e20: −0,0165, không vượt std 0,0186; seed 43 ngược chiều.
  - Số epoch ảnh hưởng lớn hơn T: raw +0,1065, resample32 +0,0683 từ e8 lên e20.
  - Không kết luận chuẩn hóa thời gian tốt hơn hay kém hơn.
- **Kiểm tra cấp đội** (kỳ vọng đăng ký trước ở `docs/team_expectations.md`, commit `6e258d6` trước khi tính): K3 `pick_and_roll` Spearman 0,632 (5/5 cặp) và K4 `motion_offense` 0,756 (6/6) nhất quán với tài liệu; K1 `fast_break` −0,220 (0/2) **không tái hiện**; K2 tempo −0,097 (1/2); K5 `isolation` chỉ 2 cặp đội nên không trích Spearman. Phòng thủ (thăm dò): switch-heavy và hedge/funnel/drop không khác nhau. **Không tinh chỉnh ngưỡng `fast_break` theo kết quả này.** Mỗi đội ~4 trận, nhiều ô xlsx "Not verified": chỉ là hạn chế cho bài báo; trọng tài là nhãn tay.
- **Truy vết mã nguồn của run dạng bảng chưa chắc:** run C4/C5 (06/11 16:47–16:48) chạy khi cây làm việc có file sửa chưa commit và không ghi `git_commit.txt`; `scripts/run_weak_baselines.py` bị sửa lúc 16:51:49, sau các run đó.

## Phase 3.5b-prep: chuẩn bị đánh giá trên nhãn tay
Chi tiết: `docs/stage3_progress.md` mục 3.5b-prep. Không đọc, tạo hay import nhãn tay.
- **Đăng ký trước** `docs/eval_preregistration.md`, commit riêng `2a09cb9`, trước khi có nhãn tay. Nhóm chưa chốt gói, nên đăng ký cả P1 (gói 3.4c 250) và P2 (bảng 300 ẩn nhãn; chưa có bộ nhập). Danh sách model đóng M1–M6 (C5): majority, xgboost T-only, luật weak trực tiếp, xgboost all21, xgboost noncircular7, lstm resample32 h64 tới hội tụ. Chỉ số chính: macro-F1 4 lớp trên possession có nhãn tay thuộc 4 lớp; `ambiguous` dự đoán tính là sai. **Sửa tài liệu này sau khi thấy nhãn tay phải ghi mục "Sửa đổi".**
- **Queue hội tụ** `sequence_queue_35b` trong `configs/weak_baseline.yaml`: plan cố định (`fixed_plan`) đóng băng ở `runs/stage35b_plan.json`, tách khỏi queue 3.5a (output `runs/stage35b_convergence`, progress riêng); 3 job `C5_lstm_resample32_h64_e40_s{42,43,44}`, patience 5 theo `val_macro_f1_shuffled`; `require_clean_git` nên job chỉ chạy từ commit sạch.
- **Run mới ghi provenance:** `git_commit.txt`, `fit_ids.json` (id train/val), `run_info.json` (`exclude_annotated`), `model.pkl` cho model dạng bảng (lưu trước khi đọc test). `tabular --require-clean` từ chối cây bẩn và từ chối `--out` đã có `results.jsonl`.
- **Chạy lại bảng dạng bảng** (`runs/weak_baselines_35b_rerun`) là **lần đọc test thứ hai** cho cùng cấu hình 3.5a, chỉ để truy vết mã nguồn và có `model.pkl`; không dùng để chọn gì. `compare` báo "xác nhận tái lập, không có thông tin mới" hoặc liệt kê từng trường lệch.
- **Evaluator** (`evaluation/manual_eval.py`, `scripts/evaluate_on_manual.py`): thoát mã 2 khi thiếu/sai nhãn tay hoặc Fleiss < 0,6 (trừ khi có `--force-low-agreement`: chỉ bỏ ngưỡng, thiếu Fleiss vẫn từ chối, mọi bảng in và mọi file kết quả gắn `LOW AGREEMENT`, thêm `LOW_AGREEMENT.txt`; kết quả chỉ để thăm dò và vẫn tính là lần chấm duy nhất trên bộ nhãn đó, xem `docs/eval_preregistration.md` mục Sửa đổi 1, commit `9cb13f7`); thoát mã 3 khi run thiếu provenance, `exclude_annotated` không bật, hoặc possession gán tay nằm trong train/val; CI bootstrap 2000 lần theo possession và theo trận (cụm); trọng số hậu phân tầng (nhãn weak × nhóm T) cho P1; tập con val/test và đồng thuận. Đã kiểm thử bằng nhãn tay giả do test sinh.

- **Kết quả chạy (11/11, người chạy):**
  - `tabular --require-clean` → `runs/weak_baselines_35b_rerun`: 60 run, `git_commit.txt` đều là `d786e7c`, không "-dirty"; mỗi run có đúng một `test_metrics.json`, có `model.pkl`, `fit_ids.json`, `run_info.json` (`exclude_annotated: true`). `compare` với 3.5a: 62/62 dòng khớp mọi trường, "xác nhận tái lập, không có thông tin mới". Run dạng bảng 3.5a giờ đã truy vết được về `d786e7c`.
  - Queue `sequence_queue_35b` → `runs/stage35b_convergence`: 3/3 job xong, commit `d786e7c`, đều **dừng sớm** do patience 5, không chạm trần 40. s42: best 13/18 epoch; s43: 23/28; s44: 23/28. Best val_macro_f1_shuffled 0,6047±0,0164; test macro-F1 0,5734±0,0232 (WEAK-LABEL ONLY, chỉ chẩn đoán). Có `best.pt` và `fit_ids.json` cho evaluator.
  - s42 e40 trùng hệt s42 e20 của 3.5a (cùng dừng ở epoch 18, best 13, test 0,5611): huấn luyện tất định, và test của mô hình này đã đọc lần thứ hai. s43/s44 có best 23 > 20, tức trần 20 epoch ở 3.5a đã cắt sớm hai seed này.

## Phase 3.5b-0: nhãn tay bảng Stage 2 (CỔNG A, chờ duyệt)
Chi tiết: `reports/3.5b-0_report.md`. Không chạy model hay evaluator. `data/annotations/` gitignore (raw chỉ đọc, sha256 ở `configs/annotations_manifest_3.5b.yaml`).
- Nhập: `python scripts/import_annotations.py --stage2 data/annotations/raw/labeling_sheet_clean_v2-1.csv`; kiểm định: `python scripts/audit_stage2_labels.py`; gói mù: `python scripts/export_blind_pack.py` (chỉ phát `data/annotations/blind_pack_v1/`); kappa: `python scripts/blind_agreement.py --filled <sheet>`.
- **Bảng đã gán là mẫu 300 KHÁC bảng 3.4d** (trùng 101 id); id vẫn đúng possession Stage 1 của 3.4d (39 cột khớp 300/300). Hàm khớp 3.4d cho **229/300** (không phải 205). Trận `0021500503` không có trong pipeline (33 dòng).
- **148/229 possession khớp nằm trong train (116) / val (32) của mọi model M1–M6**, vì `exclude_annotated` lấy bảng cũ. Không possession nào ở trận test. Chỉ E-unseen (n=78) qua `check_not_in_training`.
- Một người gán: nửa sau đồng ý gợi ý nhiều hơn (OR điều chỉnh 2,03, p 0,022), unclear 32 vs 1, ghi chú 109 vs 0. Bản đăng ký trước (Fleiss ≥ 0,6, P2 ẩn gợi ý, `other`) chặn Phần B: cần "Sửa đổi 2" viết sau khi đã thấy nhãn.

## Phase 3.5b B0/B0.5 (chờ duyệt)
Chi tiết: `reports/3.5b-B0_report.md`, `reports/3.5b-B0/b0_check.md`.
- Danh sách loại = gói 3.4c ∪ bảng Stage 2 3.4d ∪ bảng đã gán (`annotated_sources.stage2_sheet_labeled`), 602 id. Nguồn khai báo mà thiếu file thì huấn luyện dừng (trước đây lặng lẽ không loại).
- M1–M6 huấn luyện lại từ `c26daed`: dạng bảng `runs/weak_baselines_35b_B0`, M6 queue `sequence_queue_35b_B0` → `runs/stage35b_B0_convergence`. Kiểm tra rò: `python scripts/check_b0_retrain.py` (0/217 E-main, 0/229 khớp trong train/val). Hash checkpoint `reports/3.5b-B0/checkpoint_sha256.json`.
- **Checkpoint M1–M6 cũ (`weak_baselines_35b_rerun`, `stage35b_convergence`) và run lstm 3.5a không được chạy trên nhãn tay.**
- Sửa đổi 2 của bản đăng ký trước: commit `3d61db8`. E-main = 217, `--single-annotator`, `unclear` ≡ `other`, kết quả "tạm thời" tới khi có kappa gói mù.
- Gói `stage3_input` của nhóm: chỉ `labels_FINAL` (trùng byte với raw) là nguồn; không nạp `train_sequences.npz`.

## Phase 3.5b B–C: đánh giá trên nhãn người (chờ duyệt)
Chi tiết: `reports/3.5b_report.md`. **single_annotator=true, TẠM THỜI** tới khi có kappa gói mù.
- `python scripts/evaluate_stage2_single.py predict --single-annotator` (một lần; đã chạy, `outputs/3.5b/preds/` chỉ đọc, đừng chạy lại), `... score --single-annotator` (tính lại từ dự đoán đã khóa, cây sạch, out mới), `python scripts/error_analysis_35b.py`, `python scripts/paper_tables_35b.py`. Config `configs/eval_manual_35b.yaml`.
- E-main (217, 9 trận, CI theo trận 9 cluster): M4 xgboost all21 0,491 ± 0,014 là model duy nhất vượt luật weak M3 (0,331; Δ +0,159 [0,070; 0,239]); M6 lstm 0,390; M5 noncircular7 0,364; M2 T-only 0,351; `suggested_tactic` 0,762 bị thổi phồng. Isolation yếu nhất.
- `outputs/3.5b/private/` (gitignore) có nhãn người theo possession; hình minh họa loại 60 pha của gói mù.
- 3d: không có tỉ số, lỗi đội, kết quả hay play-by-play trên đĩa; pipeline không lưu eventId.

## Phase 3.5c + 3d-0 (chờ duyệt)
- **Sửa đổi 3** (`4b8845a`): bảng 300 do hai người gán chia đôi (A dòng 1–150, B dòng 151–300) rồi rà chéo; cờ `annotation=split_with_cross_review` (file đã khóa vẫn ghi `single_annotator=true`); E-careful → E-annA, E-fast → E-annB; không có kappa; tạm thời tới khi gói mù do người ngoài A, B gán.
- 3.5c (khám phá): `python scripts/analysis_35c.py --out outputs/3.5c/<run>`. Lợi thế M4 − M3 nằm chủ yếu ở possession không luật nào kích hoạt (trên phần luật kích hoạt: +0,028 [−0,042; 0,104]).
- review_v2 (36 pha `ball_x_start>70`, `duration_sec<6,5`, chỉ để chọn pha): `python scripts/export_review_v2.py` (đã xuất), nhập: `python scripts/eval_review_v2.py --filled <sheet> --source <human|ai_suggested|unknown> --out outputs/3.5b_v2/<run>` (đã chạy: `run2`, `--source human`; `run1` với `ai_suggested` bị thay bởi D35), bảng tổng hợp `python scripts/review_v2_report.py --run outputs/3.5b_v2/run2 --out reports/review_v2`. Ô trống = thiếu, không phải `unclear`. v1 vẫn là kết quả chính.
- 3d-0: index có `event_ids`, `event_id_at_end`, `frame_start/end` (bản dựng `data/real/events_v1/`); regression `scripts/regress_pipeline_events.py`. PBP: người tải theo `scripts/fetch_pbp.md` vào `data/external/pbp/`.
- 3d-0 2c: prereg `configs/3d_prereg.yaml` (`16c0889`, sửa đổi 1 `2aeba4f`). Nối: `python scripts/join_pbp_3d0.py --out outputs/3d0/<run>` (khoảng 200 s, cây sạch); chẩn đoán post-hoc `scripts/diag_pbp_3d0.py`. Module `src/smartcoach/data/pbp.py` (chance = đoạn một đội cầm bóng, OREB mở chance mới). Bảng thô `reports/3d0/2c/`.
  - **`EVENTNUM` ≠ `eventId` SportVU ở khoảng 16–26/60 trận** (lệch đồng hồ trung vị > 3 s hoặc IQR > 5 s); PBP ghi muộn hơn cuối run khoảng 0,3–1,4 s. Đừng dùng `event_ids` làm khóa nối duy nhất.
  - Điểm dẫn xuất khớp tỉ số 120/120 đội × trận và 486/486 dòng đội × hiệp, nhưng kiểm tra này không kiểm việc gán đội (bằng chứng thắng). Đội tấn công của pipeline lệch PBP 2,78%; lệch khoảng 7,7% khi `control_confidence` ≤ 0,8.
  - Lần nối 2 (prereg v1.2, `6ebd6c7`): `python scripts/join_pbp_3d0_v2.py --out outputs/3d0/<run>` (khoảng 8 phút). Khóa hiệp + đồng hồ [−2,8; +1,4] s + loại sự kiện, không dùng eventId; nhiều chance ứng viên → `ambiguous_match`; đội từ người thực hiện sự kiện. Bảng thô `reports/3d0/2c_v2/`. Cột `efficiency_eligible` (10001/12089) là tập duy nhất được dùng cho phân tích hiệu quả.
  - `0021500503` chỉ có trong `runs/stage12_rerun/`. `0021500494_0172` bị rơi khỏi `stage3_input` có lẽ vì danh sách `unclear` chỉ lấy từ nửa A.
  - File xlsx chiến thuật: `docs/external/i TECH _ NBA 2015-16 Top8 offense defense tactics.xlsx` (sha256 `4f2e8ce6…`).

## 3d-1 (khám phá; 3d tiếp tục có điều kiện (D14): lần nối 3 theo prereg v1.4, chưa chạy mục 3)
Chi tiết: `reports/3d-1_report.md`, bảng thô `reports/3d1/`.
- Kế hoạch ở prereg v1.3 (`analysis_3d1`, `c3ba5ce`). Định nghĩa là đề xuất của Claude, người duyệt chấp nhận (D13: prompt nói đã đăng ký nhưng thực tế chưa có).
- `python scripts/crossfit_3d1.py --out outputs/3d/<run>` (khoảng 1 phút, cây sạch): ghi `outputs/3d/tactic_oof.parquet` một lần, rồi kiểm tra lệch chọn.
- Cross-fitting: GroupKFold 5 fold theo trận, fold cố định; val = fold (k+1) mod 5; 602 id loại bỏ khỏi fit ở mọi fold.
- Ép chọn = argmax trên 4 lớp chiến thuật của M4 (trung bình 3 seed). Ở nhóm giữ, isolation ép chọn 11,8% so với 2,6% nhãn weak rõ.
- Kết quả: run giữ so với run loại lệch isolation −7,29 và motion_offense +6,67 điểm %. Quy tắc dừng kích hoạt: chưa tính PPP, OLS hay độ nhạy.
- Lần nối 3 (prereg v1.4 `join_v3`): `python scripts/join_pbp_3d0_v3.py calibrate|validate|apply --out outputs/3d0/<dir>` (khoảng 6 phút mỗi bước; `apply` cần `--validation` đã đạt). Kiểm chứng không đạt (17,89%): ở frame cuối run, bóng gần người của sự kiện kế tiếp, nên khoảng cách người thực hiện tới bóng chọn nhầm chance sau. Bảng thô `reports/3d0/2c_v3/`.
- Lần nối 4, LẦN CUỐI (prereg v1.5 `join_v4`, D39): chẩn đoán `python scripts/diag_join4_3d0.py --out outputs/3d0/<dir>` (khoảng 30 s, bảng `reports/3d0/diag4/`); nối `python scripts/join_pbp_3d0_v4.py --out outputs/3d0/<dir>` (khoảng 30 s, bảng `reports/3d0/run4/`). Quy tắc trong `src/smartcoach/data/pbp_join4.py`. Lệch chọn isolation −13,63 điểm % → **phần nối PBP đóng hẳn, không nối lần 5, không có PPP** (`reports/3d-0_join4_report.md`).

## 3d-2 (mô tả, chờ duyệt)
Chi tiết: `reports/3d-2_report.md`, bảng thô `reports/3d2/`, paper `paper/tables/table_3d2_context_usage.md`, `paper/limitations_3d2.md`.
- `python scripts/context_usage_3d2.py --out outputs/3d/<run>` (khoảng 10 s, cây sạch); ghi `outputs/3d/context_usage.json` một lần (từ chối nếu đã có).
- Cấm trong 3d-2: PPP/điểm/kết quả possession, nối possession ↔ sự kiện PBP mới, từ "hiệu quả", "nên dùng", "gây ra" trong báo cáo.
- Tầng B chỉ tra tỉ số theo thời gian (không gán sự kiện); không qua cổng, nên không có ô chênh lệch tỉ số / clutch.
- Ma trận hiệu chỉnh: E-main trừ 57 pha gói mù (n = 160), dự đoán M4 đã khóa của 3.5b (D19); hiệu chỉnh đổi tỉ lệ toàn cục tới hàng chục điểm %.

## Giai đoạn 4: dashboard (chỉ hiển thị, chờ duyệt)
Chi tiết: `reports/4_report.md`.
- Chạy: `streamlit run app/streamlit_app.py`. Logic ở `src/smartcoach/dashboard/` (app chỉ gọi); test `tests/test_dashboard.py` (dữ liệu giả, AppTest).
- Nạp `outputs/3d/tactic_oof.parquet` chỉ khi sha256 khớp `reports/3d1/output_sha256.txt`; metadata chỉ 5 cột whitelist (`METADATA_COLUMNS`) của `data/real/possessions_index.csv`.
- CẤM trên dashboard: điểm/PPP/kết quả possession, xếp hạng chiến thuật theo chất lượng, từ ngữ khuyến nghị, gọi `advisor/`. Test "cấm" quét mã nguồn và text hiển thị.

## Giai đoạn 4 (4B: dashboard + lớp LLM, nhánh `stage4-dashboard`)
Kế hoạch: `docs/stage4_plan.md`; tổng hợp kết quả: `docs/tong_hop_ket_qua_results.md` (mục R11 đã cũ, không dùng; trạng thái lấy từ git và pytest). Sai lệch: D41 (thay "gợi ý chiến thuật" bằng "Tra cứu bối cảnh (mô tả)").

**Nguyên tắc Giai đoạn 4** (chép nguyên văn từ prompt 4B, mục 1):

1. **Chỉ đọc artifact đã đóng băng.**
   - Không huấn luyện lại, không chỉnh model, không tính SHAP mới.
   - Không gọi `predict` ở bất kỳ đâu, kể cả trên E-main hay gói mù 60.
2. **Mọi số hiển thị trên giao diện hoặc đưa cho LLM phải tra được về sổ số liệu** (qua `configs/dashboard_numbers.yaml`) hoặc về một artifact có sha256 trong manifest. Không gõ số tay.
3. **Ngôn ngữ:**
   - luôn viết "được model phân loại là …";
   - không dùng các từ trong danh sách cấm (mục 4c);
   - không đưa tỉ lệ tuyệt đối của chiến thuật như tần suất thật;
   - không có tầng đề xuất chiến thuật.
4. **Gói mù 60:** không có id nào của gói mù trong bundle, trong tập demo hay trong bất kỳ thứ gì gửi qua API.
5. **Nhãn người:** chỉ hiện cho E-main trừ gói mù (160 pha), chỉ chạy local. Bundle nằm trong gitignore và không công khai.
6. **Job ước lượng chạy > 10 phút:** đưa lệnh cho tôi chạy, không tự chạy.
7. **Quyết định đi được hai hướng và ảnh hưởng tới kết quả hay nội dung hiển thị:** dừng và hỏi, không tự chọn.

("mục 4c" là mục validator của prompt 4B: danh sách từ cấm nằm ở `src/smartcoach/llm/validator.py` khi viết xong.)
- Số hiển thị: `configs/dashboard_numbers.yaml` (strict trong `configs/numbers_scope.yaml`, nguồn tay ở `reports/numbers_manual.csv`). Từ điển đặc trưng: `configs/feature_dictionary_vi.yaml`.
- Gitignore: `outputs/dashboard_bundle/` (chứa nhãn người, cache LLM), `.streamlit/secrets.toml` (khóa API). Không bao giờ commit khóa.
- LLM (D45): `provider: ollama`, chỉ CPU (`num_gpu: 0`), `think: false`, khóa cache `tên@digest`; ứng viên ở `ollama.candidates`, thử bằng `python scripts/llm_trial.py --n 5 --model <tag>`. Code Gemini/Anthropic giữ lại. Demo `cache_only: true` không cần Ollama; sinh trực tiếp ghi `outputs/llm/live/`, không đụng cache đã chốt. Không tự `ollama pull`.
- Mỗi mốc 4B: pytest đạt, `python scripts/check_numbers.py` exit 0, commit, push `origin/stage4-dashboard` (không `--force`), không merge vào `smartcoach-model`.

## Rủi ro đã biết
- **Thứ tự thực thể trong synthetic**: synthetic có quy ước thực thể 0=ball-handler, 1=screener; model thật không được dựa vào thứ tự này. lstm/cnnlstm/xgboost/logreg nhận đặc trưng bất biến nên chênh lệch gốc-xáo bằng 0 **do cấu trúc**; con số 0 đó không nói lên chất lượng model. Model dummy cố ý giữ nguyên làm mốc: test macro-F1 93,4% xuống 61,2% khi xáo (SYNTHETIC - không dùng cho báo cáo).
- **Đặc trưng vẫn giả định biết đội**: bất biến chỉ trong từng đội; dữ liệu thật đã tự xác định 0-4 là đội tấn công bằng người gần bóng nhất, chưa có ground truth.
- **`attack_direction` từ meta**: `PossessionDataset` đọc `attack_direction` từ `meta` cho synthetic; dữ liệu thật phải dùng `RealPossessionDataset`, lớp này không đọc `meta`.
- **Lệch chọn mẫu**: bỏ possession cuối hiệp khi shot clock tắt và possession không qua nửa sân, nên có thể thiếu các pha cuối hiệp và mất bóng sớm.
- **Rò rỉ T trên dữ liệu thật**: eta²(T, nhãn weak) = 0,2063 trên 4 lớp rõ, 0,2598 khi tính cả `ambiguous`; trung vị T: `fast_break` 28, `motion_offense` 78. T không phải đầu vào luật, nhưng số đường chuyền có Spearman 0,679 với T. 3.5 phải đo độ chính xác khi chỉ dùng T.
- **`ambiguous` 44,99%**: gần như toàn bộ là không luật nào kích hoạt (44,84%). Train chỉ trên lớp rõ nghĩa là bỏ gần nửa dữ liệu, và phần bỏ đi có T ngắn hơn (trung vị 46).
- **`isolation` 2,86%**: dưới mốc 3%, có trận 0%; nhóm chưa chọn phương án (`docs/label_definitions.md`).
- **Mẫu gán tay có hoán đổi**: 31/250 possession được hoán đổi theo nhãn weak, nên tỉ lệ lớp trên tập gán tay không phải tỉ lệ thật; số so sánh ở 3.5 phải nêu rõ.
- **T gián tiếp**: T không phải đặc trưng, nhưng `ball_path_length` tương quan 0,93 với T trên train, và model chuỗi vẫn thấy độ dài chuỗi. Logreg chỉ dùng T đạt val macro-F1 0,23 trên synthetic (SYNTHETIC - không dùng cho báo cáo), tức rò rỉ yếu ở đây; phải đo lại trên dữ liệu thật.
- **Synthetic dễ với đặc trưng mới**: logreg đạt test macro-F1 ~92%, nên so sánh giữa các model trên synthetic không có ý nghĩa khoa học.
- **Accuracy synthetic 84%**: con số này là do chỉnh độ khó, không phải kết quả khoa học.
- **Test set**: không dùng test để chọn cấu hình. Mỗi run chỉ đánh giá test một lần, gồm cả gốc và xáo trong cùng một lượt; run đã có `test_metrics.json` không resume được, muốn train thêm thì tạo run mới. Chọn epoch/vòng boosting theo `val_macro_f1_shuffled`.
- **Giá trị float trong YAML**: phải viết có dấu chấm (`1.0e-4`); PyYAML đọc `1e-4` thành chuỗi.

## Notes
- Synthetic data results must be clearly labeled as "SYNTHETIC - not for reporting"
- All config values dependent on Stage 2 are marked with # TODO(STAGE2):
- Weak labeler may cause model to simply learn the rules - this limitation should be acknowledged
- Device configuration set to "auto" in train.yaml (uses CUDA if available, otherwise CPU)
- Project uses PyTorch CPU version for accessibility on student hardware