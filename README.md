# SmartCoach AI

Basketball tactic recommendation system using AI to analyze player tracking data and suggest offensive strategies.

## Project Overview
SmartCoach AI analyzes basketball possession data to classify offensive tactics into four categories:
- Pick-and-roll
- Isolation  
- Motion offense
- Fast break

The system is designed to eventually provide context-aware recommendations (shot clock, score difference, quarter) with natural language explanations.

## Current Status
**Phase 3.0 Foundation Complete** - Repository structure, dependencies, data schemas, and basic configuration are set up.
Next phases will implement synthetic data generation, model training, and evaluation capabilities.

## Features
- ✅ Repository foundation with proper structure
- ✅ Pydantic schemas for data validation
- ✅ Configuration management with YAML files
- ✅ Virtual environment setup
- ✅ Basic test suite
- ✅ Synthetic data generation (Phase 3.1)
- ⏳ Model implementations (LSTM, CNN-LSTM, XGBoost baseline) (Phase 3.3)
- ✅ Training framework (Phase 3.2)
- ⏳ Evaluation and comparison tools (Phase 3.5)
- ✅ Streamlit dashboard nhận diện chiến thuật, chỉ hiển thị (Giai đoạn 4)

## Setup Instructions

### Prerequisites
- Windows 10/11
- Python 3.10-3.12 (tested with 3.11.9)
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone [repository-url]
   cd smartcoach-model
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate virtual environment**
   - **PowerShell**: `.venv\Scripts\Activate.ps1`
   - **Bash/Git Bash**: `source .venv/Scripts/activate`

4. **Install PyTorch (CPU version)**
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
   *Note: For CUDA-capable systems with NVIDIA GPU, use:*
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu121  # or appropriate version
   ```

5. **Install remaining dependencies**
   ```bash
   pip install -r requirements.txt
   ```

6. **Install package in editable mode**
   ```bash
   pip install -e .
   ```

7. **Verify installation**
   ```bash
   pytest -q
   # Should see all tests passing
   ```

8. **Test PyTorch installation**
   ```bash
   python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
   ```

## Directory Structure
```
smartcoach-model/
├── CLAUDE.md          # Project context, TODOs, conventions
├── README.md          # This file
├── requirements.txt   # Python dependencies (torch installed separately)
├── pyproject.toml     # Package configuration
├── configs/           # YAML configuration files
│   ├── data.yaml
│   ├── features.yaml
│   ├── model_lstm.yaml
│   ├── model_cnnlstm.yaml
│   └── train.yaml
├── data/              # Data directories (gitignored)
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── synthetic/
├── src/smartcoach/    # Source code
│   ├── schema.py      # Pydantic data models
│   ├── config.py      # Configuration loading
│   ├── data/          # Data handling
│   ├── features/      # Feature extraction
│   ├── models/        # Model definitions
│   ├── training/      # Training utilities
│   ├── evaluation/    # Evaluation tools
│   ├── inference/     # Prediction utilities
│   └── advisor/       # Rule-based advisor (Phase 4 foundation)
├── app/               # Streamlit application
├── scripts/           # Utility scripts
├── tests/             # Unit tests
└── runs/              # Training outputs, checkpoints, logs
```

## Configuration
All configuration files are in the `configs/` directory:
- `data.yaml`: Data paths, splitting ratios, normalization parameters
- `features.yaml`: Feature definitions and toggles
- `model_lstm.yaml`: LSTM architecture hyperparameters
- `model_cnnlstm.yaml`: CNN-LSTM architecture hyperparameters  
- `model_dummy.yaml`: Dummy model for framework testing
- `train.yaml`: Training parameters (batch size, learning rate, etc.)

## Usage
After completing subsequent phases, you'll be able to:

1. Generate synthetic data for testing
2. Train models (XGBoost baseline, LSTM, CNN-LSTM)
3. Evaluate model performance
4. Run inference on possessions
5. Launch Streamlit interface for visualization

## Dashboard nhận diện chiến thuật (Giai đoạn 4, chỉ hiển thị, khám phá)
```bash
streamlit run app/streamlit_app.py
```
Đọc `outputs/3d/tactic_oof.parquet` (sha256 phải khớp `reports/3d1/output_sha256.txt`), 5 cột metadata của `data/real/possessions_index.csv` và tensor quỹ đạo của `data/real/possessions_unlabeled.pkl`. Chỉ hiển thị chiến thuật model nhận diện kèm xác suất. Chi tiết: `reports/4_report.md`.

## Huấn luyện (Phase 3.2)
Chạy trong thư mục `smartcoach-model`, đã activate venv. Hiện chỉ có model `dummy` để kiểm thử framework; mọi kết quả trên synthetic đều là "SYNTHETIC - không dùng cho báo cáo".

```bash
python scripts/make_synthetic.py
python scripts/train.py --model dummy --config configs/train.yaml --data data/synthetic/possessions.pkl --seed 42
```

Kết quả nằm trong `runs/<YYYYmmdd_HHMMSS>_<model>/`:

| File | Nội dung |
|---|---|
| `config_snapshot.yaml` | Toàn bộ cấu hình của run, kèm hash dữ liệu |
| `metrics_history.csv` | `train_loss`, `val_loss`, `val_acc`, `val_macro_f1` theo epoch |
| `best.pt`, `last.pt` | Checkpoint tốt nhất theo val macro-F1 và mới nhất, có trạng thái RNG |
| `test_metrics.json`, `confusion_matrix.csv` | Kết quả test, đánh giá đúng một lần bằng `best.pt` |
| `git_commit.txt` | Commit của code (`-dirty` nếu có thay đổi chưa commit) |

File CSV của dữ liệu synthetic có dòng cảnh báo bắt đầu bằng `#` ở đầu file; đọc bằng `pandas.read_csv(path, comment="#")`.

Tiếp tục run bị ngắt: thêm `--resume runs/<run>/last.pt` với cùng config và dữ liệu. Run đã đánh giá test không resume được, vì sẽ làm test bị đọc lần hai; muốn train thêm thì tạo run mới.

Trong `configs/train.yaml`, số thực phải viết có dấu chấm (`1.0e-4`), vì PyYAML đọc `1e-4` thành chuỗi.

## Development
- **Testing**: Run `pytest -q` to execute test suite
- **Code Quality**: Consider using black, flake8, isort (optional)
- **Documentation**: Update CLAUDE.md with new TODOs as phases progress

## License
MIT

## Acknowledgments
- NBA SportVU dataset
- hoopR package for play-by-play data
- Basketball Strategy Dataset contributors