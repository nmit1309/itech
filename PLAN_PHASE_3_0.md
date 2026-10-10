# Phase 3.0 - Foundation Plan

## Goals
- Set up repository structure and basic files
- Create virtual environment and install dependencies
- Define Pydantic schemas for data models
- Create configuration files (YAML)
- Write CLAUDE.md and README.md
- Set up pytest to ensure testing framework works

## Directory Structure
```
smartcoach-model/
  CLAUDE.md, README.md, requirements.txt, pyproject.toml
  configs/        (data.yaml, features.yaml, model_lstm.yaml, model_cnnlstm.yaml, train.yaml)
  data/           (raw/, interim/, processed/, synthetic/ - gitignore data)
  src/smartcoach/
    schema.py        (pydantic: Possession, TrackingFrame, TacticLabel, PredictionResult, Context)
    data/            (synthetic.py, sportvu_parser.py, possession_splitter.py, weak_labeler.py, dataset.py)
    features/        (handcrafted.py, sequence.py)
    models/          (base.py, registry.py, baseline_xgb.py, lstm.py, cnn_lstm.py)
    training/        (trainer.py, metrics.py, callbacks.py)
    evaluation/      (report.py, confusion.py, error_analysis.py)
    inference/       (predictor.py)   # predict_possession(possession, context) -> PredictionResult
    advisor/         (rules.py, explainer.py)   # foundation for Phase 4
  app/streamlit_app.py
  scripts/         (make_synthetic.py, train.py, evaluate.py, run_app.py)
  tests/
  runs/            (gitignore)
```

## Technical Stack
- Python 3.11+
- PyTorch
- scikit-learn
- xgboost
- pandas/numpy
- PyYAML
- pydantic
- pytest
- Streamlit
- plotly
- Virtual environment management: venv (or uv if approved)

## Phase 3.0 Tasks
1. Initialize repository and set up .gitignore
2. Create virtual environment and install core dependencies
3. Define directory structure
4. Create configuration templates (YAML files)
5. Implement Pydantic schemas in src/smartcoach/schema.py
6. Write CLAUDE.md with project info and TODO list
7. Write README.md with setup and usage instructions
8. Create basic pytest configuration and dummy test
9. Initial commit with clear message

## Dependencies to Install
- Core: torch, torchvision, scikit-learn, xgboost, pandas, numpy, pyyaml, pydantic
- Testing: pytest
- Visualization: streamlit, plotly
- Development: black, flake8, isort (optional)

## Files to Create
1. .gitignore
2. requirements.txt
3. pyproject.toml (optional)
4. configs/data.yaml
5. configs/features.yaml
6. configs/model_lstm.yaml
7. configs/model_cnnlstm.yaml
8. configs/train.yaml
9. src/smartcoach/schema.py
10. CLAUDE.md
11. README.md
12. tests/test_basic.py
13. runs/.gitignore

## Validation Criteria
- Repository initialized with correct structure
- Virtual environment created and activatable
- Dependencies installable without errors
- Pydantic schemas defined and importable
- CLAUDE.md and README.md created with proper content
- Pytest runs successfully (even if just a dummy test)
- All files committed with descriptive commit message

## Next Phase Preparation
After Phase 3.0 completion, Phase 3.1 will focus on:
- Synthetic data generation
- Dataset and DataLoader implementation
- Coordinate normalization and padding/masking