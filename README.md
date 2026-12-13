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

4. **Install every dependency from the lock file** (`requirements-lock.txt`: exact versions, torch included; use
   this file for the demo and for reproduction)
   ```bash
   python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu   # torch==2.14.1+cpu is only on the CPU index
   ```
   If pip ends with an error, the environment is incomplete: fix the error and rerun this command before going on.
   *`requirements.txt` holds only lower bounds, for development on another Python/torch; with it, install torch
   first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`, or `.../whl/cu121` for CUDA), then
   `python -m pip install -r requirements.txt`.*

5. **Install package in editable mode**
   ```bash
   python -m pip install -e .
   ```

6. **Check the environment right after installing** (the printed path must be inside this repo's `.venv`; if not,
   the venv is not activated)
   ```bash
   python -c "import sys, yaml, pandas, pyarrow, streamlit, plotly; print(sys.executable)"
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

## Dashboard (Giai đoạn 4B, khám phá, chỉ đọc artifact đóng băng)
```bash
python scripts/build_dashboard_bundle.py   # dựng outputs/dashboard_bundle/ (gitignore, có nhãn người: chỉ chạy local)
streamlit run app/Home.py
```
Bốn trang: Tổng quan, Possession, Tra cứu bối cảnh (mô tả), Mô hình. Bản v0 một trang (`app/streamlit_app.py`, `reports/4_report.md`) đã bỏ. Kế hoạch: `docs/stage4_plan.md`. Báo cáo tổng kết 4B: `reports/4b_report.md`.

**Tóm tắt chế độ chạy**
- **Mặc định: chế độ cache.** `configs/llm.yaml` có `cache_only: true`: câu giải thích lấy từ cache đã sinh sẵn và đã đánh giá; không gọi model.
- **Demo không cần mạng:** sau khi giải nén gói demo (mục "Chạy demo trên máy khác"), `streamlit run app/Home.py` chạy được khi không có mạng và không có Ollama.
- **Chế độ AI trực tiếp (D53), chỉ để trình diễn:** bật bằng biến môi trường `SMARTCOACH_LLM_LIVE=1`, cần Ollama với đúng model và digest. Câu sinh trực tiếp không ghi vào cache và không dùng trong số liệu đánh giá (chi tiết ở mục dưới).
- **Bundle chứa nhãn người, không công khai.** `outputs/dashboard_bundle/` và gói demo `outputs/demo_pack_*.zip` nằm trong gitignore; chỉ chép tay giữa máy của nhóm.

### Lớp LLM (giải thích bằng lời)
- **Chạy demo không cần mạng và không cần Ollama:** mặc định `cache_only: true`, dashboard chỉ đọc cache đã sinh sẵn (`outputs/llm/cache/`); mục chưa có cache hiện câu mẫu tất định.
- Nhà cung cấp: **Ollama, model mở chạy trên máy** (`configs/llm.yaml`, `provider: ollama`, D45). Dữ liệu không rời khỏi máy, không có hạn mức, model có digest cố định nên tái lập được. `temperature: 0`, `seed: 42`, `num_gpu: 0` (chỉ CPU: iGPU Intel Arc qua Vulkan có lỗi sinh chữ rác), `num_ctx: 4096`, `think: false`. Khóa cache là `tên@digest`. Sổ gọi `outputs/llm/cost_ledger.jsonl` ghi token và thời gian (giây) mỗi lần gọi.
- Client Gemini (D43) và Anthropic vẫn giữ, đổi bằng `provider: gemini` / `provider: anthropic` (khóa `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` trong biến môi trường hoặc `.streamlit/secrets.toml`, gitignore, không commit).
- **Facts:** chỉ số tổng hợp, tên đặc trưng, tên lớp, id possession. Không có nhãn người, tracking, tên cầu thủ hay id của gói mù. Mỗi ô LLM có ô mở rộng "Xem dữ liệu đưa cho AI" hiện đúng facts.
- Gọi lại: chỉ khi timeout hoặc lỗi kết nối, tối đa 1 lần mỗi mục. Câu rỗng tính là từ chối, đếm riêng, hiện câu mẫu. Câu có thẻ `<think>` không qua bộ kiểm tra.

Cài Ollama (https://ollama.com/download), rồi tải model và kiểm tra digest:
```bash
ollama pull qwen3:8b        # và/hoặc qwen3:14b; ứng viên ở ollama.candidates của configs/llm.yaml
ollama list                 # cột ID = 12 ký tự đầu của digest
curl http://localhost:11434/api/tags   # trường "digest" đầy đủ; phải khớp model_digest (hoặc candidates) trong configs/llm.yaml
```
Ba lệnh chạy:
```bash
python scripts/llm_trial.py --n 5 --model qwen3:8b   # 5 pha thử, cache riêng outputs/llm/trial_cache, ghi outputs/llm/trial_4b4f_qwen3_8b.json
python scripts/build_llm_cache.py --dry-run          # đếm mục đã có / còn thiếu
python scripts/build_llm_cache.py                    # sau khi chốt model và commit configs/llm_eval_prereg.yaml; bị ngắt thì chạy lại để tiếp tục
```
Chế độ AI trực tiếp (D53, chỉ để trình diễn): khởi động với biến môi trường `SMARTCOACH_LLM_LIVE=1` (PowerShell: `$env:SMARTCOACH_LLM_LIVE = "1"; streamlit run app/Home.py`); `configs/llm.yaml` giữ `cache_only: true`. Thanh bên ghi "Chế độ AI trực tiếp"; trang Possession có nút **Sinh lại bằng AI** cho pha đang xem (cùng prompt đã đóng băng, model và digest, temperature 0, seed 42, qua validator, trượt hai lần thì câu mẫu; thanh tiến trình, tối đa 120 s, quá hạn thì hiện lại câu của cache). Câu sinh trực tiếp mang nguồn "AI trực tiếp, chưa được người chấm", ghi vào `outputs/llm_live/` (gitignore, kèm facts, kết quả validator, thời gian sinh và sổ gọi riêng), không ghi đè cache đã đóng băng, không dùng trong số liệu đánh giá. Ollama không chạy hoặc digest lệch: nút ẩn, hiện lý do, dùng chế độ cache. Ô bối cảnh C1, C2 luôn là câu mẫu (D48). `scripts/check_demo.py` luôn kiểm chế độ mặc định (bỏ biến này nếu có).

Chỉ số tự động của cache: `python scripts/llm_auto_metrics.py` (ghi `reports/llm/auto_metrics.json`). Câu AI qua validator nhưng sai nghĩa (D48): `python scripts/d48_semantic_errors.py` (ghi `reports/llm/d48_semantic_errors.json` từ cache và facts; nguồn số của mục D48 trong `reports/4b_llm_auto_metrics.md`, sổ tách mục này thành tài liệu con `#d48`, `#d48-c1`, `#d48-c2` trong `configs/numbers_scope.yaml`).

Prompt v1 đã đóng băng (`prompt_sha256` trong `configs/llm.yaml`, D46). Khóa cache gồm sha256 của prompt và `tên@digest` của model; mục cache viết với prompt hay model khác bị bỏ qua (hiện câu mẫu), và thanh bên hiện cảnh báo vàng.

### Chạy demo trên máy khác
> **Gói demo chứa nhãn người** (trong bundle) và cache LLM. Chỉ chép tay giữa máy của nhóm; **không chia sẻ công khai**, không đưa lên git hay dịch vụ lưu trữ công khai.

Trên máy đã có bundle và cache, đóng gói (zip tất định, kèm `demo_manifest.json` với sha256 từng file, commit, `prompt_sha256`, model và digest):
```bash
python scripts/pack_demo.py      # ghi outputs/demo_pack_<commit>.zip (gitignore)
```
Trên máy khác, ba bước. Windows PowerShell 5.1 (không hỗ trợ `&&`; mỗi lệnh một dòng, lệnh cài thư viện và lệnh cài gói chạy riêng):
```powershell
# 1. clone đúng commit ghi trong tên gói
git clone <url> smartcoach-model
cd smartcoach-model
git checkout <commit>
# 2. tạo venv từ file khóa môi trường
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -c "import sys, yaml, pandas, pyarrow, streamlit, plotly; print(sys.executable)"
# 3. giải nén gói
python scripts/unpack_demo.py <đường dẫn>\demo_pack_<commit>.zip
```
Lệnh `pip install -r` báo lỗi thì sửa và chạy lại nó, chưa chạy `pip install -e .` (torch==2.14.1+cpu chỉ có ở index CPU). Đường dẫn in ra ở lệnh kiểm phải nằm trong `.venv` của bản clone.

Git Bash:
```bash
# 1. clone đúng commit ghi trong tên gói
git clone <url> smartcoach-model && cd smartcoach-model && git checkout <commit>
# 2. tạo venv từ file khóa môi trường
python -m venv .venv && source .venv/Scripts/activate      # PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu   # torch==2.14.1+cpu chỉ có ở index CPU; pip báo lỗi thì sửa và chạy lại, không đi tiếp
python -m pip install -e .
python -c "import sys, yaml, pandas, pyarrow, streamlit, plotly; print(sys.executable)"   # đường dẫn in ra phải nằm trong .venv của bản clone
# 3. giải nén gói vào outputs/dashboard_bundle/ và outputs/llm/cache/
python scripts/unpack_demo.py <đường dẫn>/demo_pack_<commit>.zip
```
`unpack_demo.py` và `check_demo.py` kiểm môi trường khi khởi động: ngoài venv thì in cảnh báo; thiếu gói thì in tên gói và lệnh cài (không in traceback).
Bản clone phải checkout LF (`.gitattributes`: `* text=auto eol=lf`); bundle kiểm sha256 của file text như `configs/feature_dictionary_vi.yaml`. `unpack_demo.py` kiểm sha256 từng file, và kiểm `prompt_sha256`, model, digest của gói khớp `configs/llm.yaml` của bản clone; lệch thì dừng, không ghi gì. Sau đó `streamlit run app/Home.py`: không cần mạng, không cần Ollama (`cache_only: true`), thanh bên báo "Câu giải thích AI: đã sinh sẵn (không gọi AI trực tiếp)".

Kiểm demo tự động (4 trang, 40 pha demo, Streamlit AppTest; Ollama tắt): `python scripts/check_demo.py [--json <file>]`. Kịch bản trình bày: `docs/demo_script.md`.

**Bắt buộc trước khi chuyển gói demo (D50):** `python scripts/check_demo.py --fresh-clone` (sau `pack_demo.py`, cây đã commit). Script clone HEAD sang thư mục tạm, tạo venv MỚI, cài từ `requirements-lock.txt` (log pip ở `outputs/fresh_clone_check/<commit>/`; pip lỗi thì FAIL ngay), giải nén gói và chạy 4 trang + 40 pha trong bản clone. Cần mạng (hoặc cache pip) để cài; khoảng 30 phút (lần --fresh-clone ngày 09/12 mất 29 phút). Mọi file bundle khai báo sha256 đều được so: file app đọc khi chạy (`view.RUNTIME_INPUTS`, file trang Mô hình, kể cả `docs/limitations.md`) lệch thì trang hiện dải cảnh báo; input chỉ dùng khi dựng lệch thì `check_demo` báo "bundle cũ". Sửa một file input có hash (ví dụ `docs/limitations.md`) thì phải dựng lại bundle, chạy `--fresh-clone` và đóng gói lại.

### Gói chấm câu giải thích (người A, B)
Theo `configs/llm_eval_prereg.yaml`: 30 pha, chỉ đọc cache demo, không gọi LLM.
```bash
python scripts/export_llm_eval_pack.py   # ghi outputs/llm_eval/rating_A.csv, rating_B.csv và khóa outputs/llm_eval/private/key.csv (gitignore)
```
Tính điểm (đã chạy 09/12/2026; báo cáo `reports/4b_llm_eval.md`, KHÁM PHÁ; D56: hai phiếu trùng nhau, báo như một phiếu đồng thuận, không tính kappa):
```bash
python scripts/llm_eval_score.py blind     # không mở khóa; ghi ratings_A_final.csv, ratings_B_final.csv và reports/llm/llm_eval_scores.json
python scripts/llm_eval_score.py unblind   # sau bước blind và sau khi đủ bản tự khai: tách theo nguồn câu (không mù)
```
Phát `rating_A.csv` cho A, `rating_B.csv` cho B, kèm `docs/llm_eval_rubric.md`. **Không phát `key.csv`.** Gói đã có thì script từ chối ghi đè (`--overwrite` chỉ dùng khi chưa phát).

### Triển khai lên Streamlit Community Cloud

- `requirements.txt` có dòng `-e .`, nên Cloud cài luôn gói `smartcoach`. Main file path: `app/Home.py`.
- Bundle có nhãn người nên không nằm trong git. Đóng gói bằng `python scripts/pack_cloud_bundle.py` (ghi `outputs/cloud_bundle.zip`, gitignore, in sha256), rồi để file zip ở chỗ lưu trữ riêng tư (ví dụ release asset của một repo GitHub riêng tư).
- Khi khởi động, app đọc `SMARTCOACH_BUNDLE_URL`, `SMARTCOACH_BUNDLE_TOKEN`, `SMARTCOACH_BUNDLE_SHA256` từ App settings → Secrets, tải zip, kiểm sha256 rồi giải nén (`src/smartcoach/dashboard/remote.py`). Trên máy đã có bundle thì bước này bỏ qua.
- Dựng lại bundle thì phải đóng gói lại, tải file mới lên và cập nhật sha256 trong Secrets.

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
## Tái lập kết quả (gói `v1.0-results`)

Mọi con số trong `paper/` và `reports/3d-2_report.md` nằm trong sổ `reports/numbers_registry.csv`, gồm file nguồn, ô, commit và script sinh ra. Kiểm tra bằng `python scripts/check_numbers.py`.

### Mã nguồn
- Repo: https://github.com/nmit1309/itech (riêng tư), nhánh `smartcoach-model`. Nhánh `main` của repo đó là notebook giai đoạn 1, không liên quan.
- Bản kết quả mới nhất: tag `v1.2-results` (SHAP M4, khám phá, `reports/shap_report.md`). Các tag trước: `v1.0-results`, `v1.0.1-results`, `v1.1-results`, `v1.1.1-results` (`63aec4f`).

```bash
git clone --branch v1.2-results https://github.com/nmit1309/itech.git smartcoach-model
```

### Môi trường
- Đã chạy trên Windows 11 Pro (10.0.26300), Python 3.11.9, CPU. Dùng Git Bash cho `scripts/reproduce.sh`.
- File khóa môi trường: `requirements-lock.txt` (`pip freeze --exclude-editable`). Các phiên bản chính: torch 2.14.1+cpu, xgboost 3.2.0, pandas 3.0.6, numpy 2.4.6, scikit-learn 1.9.1, scipy 1.17.1, pyarrow 25.0.1.

```bash
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu   # torch==2.14.1+cpu chỉ có ở index CPU
pip install -e .
```

### Dữ liệu (không nằm trong git, không đóng gói)
- **Tracking SportVU 2015-16.**
  - Nguồn: các file `.7z` trong `data/2016.NBA.Raw.SportVU.Game.Logs` của repo `linouk23/NBA-Player-Movements` (636 file), đặt tại `../NBA-Player-Movements-master/` (`configs/possession.yaml`, mục `extraction.archive_dir`).
  - 60 trận dùng trong nghiên cứu nằm ở `docs/real_games_manifest.csv`.
  - Dựng lại: `bash scripts/reproduce.sh manual_data` (> 10 phút).
- **Play-by-play.**
  - Nguồn: `sealneaward/nba-movement-data`, thư mục `data/events/`, commit `5c9ee6e1387e052c19ab2d22e12120c2210cbe54`.
  - Tải bằng `powershell -ExecutionPolicy Bypass -File scripts\fetch_pbp.ps1` vào `data/external/pbp/sealneaward_5c9ee6e/`.
  - sha256 của từng file (60 trận) ở `docs/pbp_sha256_sealneaward_5c9ee6e.csv`. Các script dừng khi hash không khớp.
- **Điều khoản sử dụng.**
  - Play-by-play và tracking là dữ liệu của NBA / NBA.com (stats.nba.com). Giấy phép MIT của các repo trên chỉ áp dụng cho mã, không cấp quyền với dữ liệu.
  - Chỉ dùng cho nghiên cứu phi thương mại, không phân phối lại file thô.
  - Nhóm cần đọc nguyên văn điều khoản của NBA.com trước khi công bố (`scripts/fetch_pbp.md`).
- **Không đóng gói:**
  - dữ liệu thô (`data/real/`, `data/external/`);
  - nhãn tay và ghi chú của người gán (`data/annotations/`, `outputs/3.5b/private/`);
  - checkpoint model.

### Intermediate đã khóa mà target nhanh cần

| File | sha256 (đầu) | Sinh bởi |
|---|---|---|
| `data/real/events_v1/possessions_index.csv` | `5993cce1` | pipeline 3.4b/3d-0 (`manual_data`) |
| `data/real/possessions_unlabeled.pkl` | `c16275d0` | `build_real_possessions.py` |
| `data/real/weak_labels.csv` | `c8cd9b88` | `run_weak_labeler.py` |
| `outputs/3d0/join_run2/runs_joined.csv`, `team_points.csv` | `0820c50a`, `bd3ef0af` (đầy đủ trong `reports/3d0/2c_v2/output_sha256.txt`) | `join_pbp_3d0_v2.py` (`manual_join_run2`, khoảng 8 phút) |
| `runs/weak_baseline_cache/possession_features.npz` | `3acf11b5` | tự tính nếu thiếu (`run_weak_baselines.load_data`) |
| `outputs/3d/tactic_oof.parquet` | `8ad0243f` (`reports/3d1/output_sha256.txt`) | target `table_3d1` tự sinh lại nếu thiếu |

**Danh sách loại (từ v1.0.1):** 602 possession đã gửi gán tay nằm ở `data/splits/excluded_ids_602.csv`. File chỉ có cột `possession_id`, được commit; sha256 ở `data/splits/excluded_ids_602.sha256` và `configs/weak_baseline.yaml` (`annotated_sources.excluded_ids_sha256`).
- Huấn luyện chỉ đọc file này, nên không cần bảng đã gán trên đĩa.
- Nếu có nguồn thô, kiểm tra lại bằng `python scripts/export_excluded_ids.py --check`. Test hồi quy: `tests/test_excluded_ids.py`.

**Không công khai trước khi có kappa gói mù:** `reports/3.5b-0/tables.md`. File có nhãn và ghi chú theo từng possession của bảng 300, không có tên người gán.
- Vẫn nằm trong git, vì là nguồn của 17 dòng sổ (`paper/tables/table_label_audit.md`).
- Đã đánh dấu `export-ignore` trong `.gitattributes`, nên `git archive` không đóng gói file này.
- Repo phải giữ riêng tư cho tới khi có kappa. Trước khi công khai, cần quyết định bỏ file khỏi lịch sử hay thay bằng bản tổng hợp.

### Chạy

```bash
bash scripts/reproduce.sh list    # mọi target, thời gian ước lượng, loại
bash scripts/reproduce.sh fast    # các target nhanh (tổng khoảng 2 phút), sau đó check_numbers.py
```

- **Mọi target chỉ ghi vào `repro/<target>/<thời điểm>/`** (gitignore), hoặc vào một bản clone tạm của HEAD trong thư mục đó. Không target nào ghi vào `data/`, `runs/`, `outputs/`, `reports/`, `paper/` hay `configs/` đã khóa.
  - Mỗi target kết thúc bằng các dòng `KHỚP` / `LỆCH` so với bản đã khóa: sha256, hoặc nội dung nếu file có ghi commit hay thời gian.
  - Ngoại lệ duy nhất: trong bản clone mới, `table_3d1` đặt OOF dựng lại vào `outputs/3d/tactic_oof.parquet`. Việc này chỉ xảy ra khi chỗ đó còn trống và sha256 đã KHỚP.
- Target nhanh tính lại từ dự đoán và intermediate đã khóa.
- Target `MANUAL` do bạn chạy. Chúng gồm hai loại: job dài hơn 10 phút, và mọi bước đọc nhãn tay (chấm 3.5b, 3.5c, kiểm định nhãn, hình confusion).
  - `manual_data` và `manual_models_35b` chạy trong bản clone; input được chép vào, kho SportVU chỉ được đọc.
  - `manual_models_35b` **chỉ huấn luyện**. Bản clone không có `data/annotations/` và không có bước predict, nên không thể chạy dự đoán trên nhãn người.
  - Ma trận hiệu chỉnh 3d-2 không có target: số của nó lấy từ `reports/3d2/summary.json` đã khóa.
- So một lần nối lại với run 2 đã khóa: `python scripts/compare_join_run2.py <thư mục>` (cổng G1/G2/G3 và sha256).
- `table_3d2` chạy với `--no-hand-labels`, nên bỏ đúng bước hiệu chỉnh khám phá. Mọi bảng khác giữ nguyên.

### Sau tag `v1.0-results`
- Đổi bất kỳ số nào đã có trong sổ thì phải có một mục mới trong `reports/deviations.md`.
- Số mới (ví dụ kappa của gói mù, metric v2) thì thêm dòng vào sổ (`scripts/build_numbers_registry.py`; nguồn gán tay ở `reports/numbers_manual.csv`) và gắn tag `v1.1-results`.
