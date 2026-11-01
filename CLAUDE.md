# SmartCoach AI: Basketball Tactic Recommendation System

## Project Context
**Objective**: Build and train models to recognize/classify offensive tactics at possession level: pick-and-roll, isolation, motion offense, fast break.

**Metrics**: Accuracy, Precision, Recall, F1 (macro + per-class)

**Data Sources**: 
- NBA SportVU 2015-16 (tracking: 10 players + ball coordinates, 25 fps)
- hoopR (event/play-by-play) 
- Basketball Strategy Dataset

**Current Status**: Phase 3.4b - Real data pipeline ✅ COMPLETED (chờ duyệt); 3.4c (weak labeler) chưa bắt đầu
- Phase 2 (model research, feature definition, label specification) NOT completed
- Building "foundation layer" first - everything depends on Stage 2 for placeholder configuration
- Next phase: 3.4c - Weak labeler, xuất tập gán tay (chưa bắt đầu, chờ duyệt 3.4b)
- Real data: `python scripts/extract_real_games.py`, `python scripts/build_real_possessions.py`, `python scripts/check_real_possessions.py` (đọc `configs/possession.yaml`, ghi `data/real/`, gitignore)
- Train: `python scripts/train.py --model <majority|logreg|xgboost|dummy|lstm|cnnlstm> --seed 42` (SYNTHETIC - not for reporting)
- Compare: `python scripts/compare_models.py --seeds 42,43,44`, ghi vào `runs/compare_<thời gian>/` (SYNTHETIC - not for reporting)
- Order sensitivity of a run: `python scripts/eval_shuffle.py runs/<run> --split val`
- Check Phase 3.1 data with `python scripts/sanity_check.py` (T distribution, split report, TRAIN/TEST accuracy; SYNTHETIC - not for reporting)
- Phase 4 (later): Context-aware tactic recommendations + LLM explanations

## Repository Structure
```
smartcoach-model/
  CLAUDE.md, README.md, requirements.txt, pyproject.toml
  configs/        (data.yaml, features.yaml, possession.yaml, train.yaml, model_<dummy|majority|logreg|xgboost|lstm|cnnlstm>.yaml)
  data/           (raw/, interim/, processed/, synthetic/, real/)
  src/smartcoach/
    schema.py        (Pydantic: Possession, TrackingFrame, TacticLabel, PredictionResult, Context)
    data/            (synthetic.py, dataset.py, augment.py, sportvu.py, possession.py; planned: weak_labeler.py)
    features/        (sequence.py: per-frame; handcrafted.py: per-possession)
    models/          (registry.py, dummy.py, baselines.py, baseline_xgb.py, lstm.py, cnn_lstm.py)
    training/        (trainer.py, tabular.py, metrics.py, callbacks.py, experiment.py)
    evaluation/      (shuffle.py; planned: report.py, confusion.py, error_analysis.py)
    inference/       (predictor.py)
    advisor/         (rules.py, explainer.py)   # Foundation for Phase 4
  app/streamlit_app.py
  scripts/         (make_synthetic.py, train.py, compare_models.py, eval_shuffle.py, sanity_check.py, evaluate.py, run_app.py, extract_real_games.py, build_real_possessions.py, check_real_possessions.py)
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
| 3.2 | Training framework: Trainer class, train/val/test split, class weights, early stopping, metrics | ✅ Complete (chờ duyệt) |
| 3.3 | Models: registry, invariant features, baselines, XGBoost, LSTM, CNN-LSTM, run on synthetic data | ✅ Complete (chờ duyệt) |
| 3.4a | Real data survey | ✅ Complete |
| 3.4b | Real data pipeline: extract 30 games, SportVU parser, possession splitter, tensors, `RealPossessionDataset` | ✅ Complete (chờ duyệt) |
| 3.4c | Weak labeler, export for manual labeling | ⏳ Pending |
| 3.5 | Training & comparison: train/evaluate scripts, comparison table, error analysis | ⏳ Pending |
| 3.6 | Interface: predictor.py, Streamlit app, rules foundation, explainer foundation | ⏳ Pending |

## TODO(STAGE2) Items
./CLAUDE.md:grep -r "# TODO(STAGE2):" . --include="*.py" --include="*.yaml" --include="*.yml" --include="*.md"
./CLAUDE.md:- configs/data.yaml: All values marked with # TODO(STAGE2): 
./CLAUDE.md:- Throughout code: Placeholder implementations marked with # TODO(STAGE2):
./CLAUDE.md:- All config values dependent on Stage 2 are marked with # TODO(STAGE2):
./configs/data.yaml:# TODO(STAGE2): Update paths based on actual data location
./configs/data.yaml:origin_offset_x: 0.0  # TODO(STAGE2): Offset if needed
./configs/data.yaml:origin_offset_y: 0.0  # TODO(STAGE2): Offset if needed
./configs/features.yaml:# TODO(STAGE2): Define actual feature names and calculations
./configs/features.yaml:feature_selection_method: none  # TODO(STAGE2): Consider mutual information, etc.
./configs/model_cnnlstm.yaml:# TODO(STAGE2): Tune hyperparameters based on validation performance
./configs/model_lstm.yaml:# TODO(STAGE2): Tune hyperparameters based on validation performance
./configs/train.yaml:# TODO(STAGE2): Adjust based on actual data and experiments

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

## Rủi ro đã biết
- **Thứ tự thực thể trong synthetic**: synthetic có quy ước thực thể 0=ball-handler, 1=screener; model thật không được dựa vào thứ tự này. lstm/cnnlstm/xgboost/logreg nhận đặc trưng bất biến nên chênh lệch gốc-xáo bằng 0 **do cấu trúc**; con số 0 đó không nói lên chất lượng model. Model dummy cố ý giữ nguyên làm mốc: test macro-F1 93,4% xuống 61,2% khi xáo (SYNTHETIC - không dùng cho báo cáo).
- **Đặc trưng vẫn giả định biết đội**: bất biến chỉ trong từng đội; dữ liệu thật đã tự xác định 0-4 là đội tấn công bằng người gần bóng nhất, chưa có ground truth.
- **`attack_direction` từ meta**: `PossessionDataset` đọc `attack_direction` từ `meta` cho synthetic; dữ liệu thật phải dùng `RealPossessionDataset`, lớp này không đọc `meta`.
- **Lệch chọn mẫu**: bỏ possession cuối hiệp khi shot clock tắt và possession không qua nửa sân, nên có thể thiếu các pha cuối hiệp và mất bóng sớm.
- **Rò rỉ T trên dữ liệu thật**: chưa đo vì chưa có nhãn (3.4c).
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