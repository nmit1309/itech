# SmartCoach AI: Basketball Tactic Recommendation System

## Project Context
**Objective**: Build and train models to recognize/classify offensive tactics at possession level: pick-and-roll, isolation, motion offense, fast break.

**Metrics**: Accuracy, Precision, Recall, F1 (macro + per-class)

**Data Sources**: 
- NBA SportVU 2015-16 (tracking: 10 players + ball coordinates, 25 fps)
- hoopR (event/play-by-play) 
- Basketball Strategy Dataset

**Current Status**: Phase 3.0 - Foundation (this phase) ✅ COMPLETED
- Phase 2 (model research, feature definition, label specification) NOT completed
- Building "foundation layer" first - everything depends on Stage 2 for placeholder configuration
- Next phase: 3.1 - Synthetic data + Dataset
- Phase 4 (later): Context-aware tactic recommendations + LLM explanations

## Repository Structure
```
smartcoach-model/
  CLAUDE.md, README.md, requirements.txt, pyproject.toml
  configs/        (data.yaml, features.yaml, model_lstm.yaml, model_cnnlstm.yaml, train.yaml)
  data/           (raw/, interim/, processed/, synthetic/)
  src/smartcoach/
    schema.py        (Pydantic: Possession, TrackingFrame, TacticLabel, PredictionResult, Context)
    data/            (synthetic.py, sportvu_parser.py, possession_splitter.py, weak_labeler.py, dataset.py)
    features/        (handcrafted.py, sequence.py)
    models/          (base.py, registry.py, baseline_xgb.py, lstm.py, cnn_lstm.py)
    training/        (trainer.py, metrics.py, callbacks.py)
    evaluation/      (report.py, confusion.py, error_analysis.py)
    inference/       (predictor.py)
    advisor/         (rules.py, explainer.py)   # Foundation for Phase 4
  app/streamlit_app.py
  scripts/         (make_synthetic.py, train.py, evaluate.py, run_app.py)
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
| 3.1 | Synthetic data + Dataset: possession generation, Dataset/DataLoader, normalization, padding/masking | ⏳ Pending |
| 3.2 | Training framework: Trainer class, train/val/test split, class weights, early stopping, metrics | ⏳ Pending |
| 3.3 | Models: BaseModel interface, registry, baseline XGBoost, LSTM, CNN-LSTM, run on synthetic data | ⏳ Pending |
| 3.4 | Real data pipeline: SportVU parser, possession splitter, weak labeler, export for manual labeling | ⏳ Pending |
| 3.5 | Training & comparison: train/evaluate scripts, comparison table, error analysis | ⏳ Pending |
| 3.6 | Interface: predictor.py, Streamlit app, rules foundation, explainer foundation | ⏳ Pending |

## TODO(STAGE2) Items
The following items depend on Stage 2 completion and will be updated automatically:
```bash
# To regenerate this list, run:
grep -r "# TODO(STAGE2):" . --include="*.py" --include="*.yaml" --include="*.yml" --include="*.md"
```

Current TODO(STAGE2) items (run the above command to get updated list):
- configs/data.yaml: All values marked with # TODO(STAGE2): 
- configs/features.yaml: Feature definitions and enable/disable flags
- configs/model_lstm.yaml: Hyperparameter tuning notes
- configs/model_cnnlstm.yaml: Hyperparameter tuning notes
- configs/train.yaml: Actual hyperparameter values based on experiments
- src/smartcoach/schema.py: Validation logic notes where assumptions are made
- Throughout code: Placeholder implementations marked with # TODO(STAGE2):

## Notes
- Synthetic data results must be clearly labeled as "SYNTHETIC - not for reporting"
- All config values dependent on Stage 2 are marked with # TODO(STAGE2):
- Weak labeler may cause model to simply learn the rules - this limitation should be acknowledged
- Device configuration set to "auto" in train.yaml (uses CUDA if available, otherwise CPU)
- Project uses PyTorch CPU version for accessibility on student hardware