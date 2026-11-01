# SmartCoach AI: Tóm tắt tiến độ Giai đoạn 3

*Cập nhật: 01/11/2026. Đề tài: "SmartCoach AI: Mô hình hỗ trợ đề xuất chiến thuật bóng rổ dựa trên dữ liệu và trí tuệ nhân tạo" (We-iTech Innovators, Khoa CN&KHDL, ĐH Ngoại thương).*

---

## 1. Bối cảnh và cách tiếp cận

- Giai đoạn 3 (theo thuyết minh: 1/9 – 30/9) là **xây dựng và huấn luyện mô hình** nhận diện 4 chiến thuật tấn công ở cấp possession: `pick_and_roll`, `isolation`, `motion_offense`, `fast_break`. Chỉ số: Accuracy, Precision, Recall, F1 (macro và theo lớp).
- **Kết quả Giai đoạn 2 chưa có.** Vì vậy áp dụng nguyên tắc *contract-first*: chốt trước schema, interface, định dạng output; mọi thứ phụ thuộc Stage 2 là placeholder cấu hình được, đánh dấu `# TODO(STAGE2)`. Khi có kết quả Stage 2, chỉ điền vào config và một vài file.
- Dùng **dữ liệu synthetic** để chạy thông toàn bộ pipeline và giao diện từ sớm.
- Rủi ro khoa học đã ghi nhận: SportVU **không có nhãn play-type**. Hướng thực tế là gán nhãn yếu (weak label) bằng luật hình học, rồi kiểm tay ~200–300 possession làm tập đánh giá. Phải nêu rõ trong bài báo rằng model có thể chỉ học lại luật.
- Người giữ repo: Lê Anh Minh (phụ trách Nội dung 3 theo thuyết minh).

## 2. Roadmap các phase

| Phase | Nội dung | Phụ thuộc Stage 2 | Trạng thái |
|---|---|---|---|
| 3.0 | Repo, môi trường, config, schema, CLAUDE.md, README, pytest | Không | Hoàn thành |
| 3.1 | Synthetic data, Dataset/DataLoader, split theo game | Không | **Hoàn thành, đã duyệt** (commit 88dcc67) |
| 3.2 | Training framework: trainer, metrics, early stopping, checkpoint | Không | **Hoàn thành, đã duyệt** |
| 3.3 | Baseline XGBoost, LSTM, CNN-LSTM, model registry | Một phần | **Hoàn thành, đã duyệt** |
| 3.4a | Khảo sát dữ liệu thật (`docs/data_survey.md`) | Không | **Hoàn thành (44b6b08)** |
| 3.4 | Pipeline dữ liệu thật: parser SportVU, tách possession, weak labeler, xuất tập gán nhãn tay | Có | Chưa bắt đầu |
| 3.5 | Huấn luyện, so sánh, error analysis | Có | Chưa bắt đầu |
| 3.6 | Predictor, app Streamlit, advisor rule-based, explainer (nền cho Giai đoạn 4) | Không | Chưa bắt đầu |

## 3. Đã thực hiện

### Phase 3.0: Nền móng (hoàn thành, đã xác minh)

- Repo lồng tại `D:\nmit\github\itech\smartcoach-model` (repo cha `itech` có dữ liệu thô, **không** `git add` ở repo cha).
- Python 3.11.9, venv `.venv`, PyTorch bản **CPU** (`2.14.1+cpu`, `cuda.is_available() = False`; máy không có GPU NVIDIA). Cài editable bằng `pip install -e .` (layout `src/`).
- Schema Pydantic: `Possession` (trajectory `[T, 11, 2]`, `game_id` bắt buộc, `label_source`), `Context`, `PredictionResult`, `TacticRecommendation`.
- Config YAML trong `configs/`: `data`, `features`, `model_lstm`, `model_cnnlstm`, `train`; hàm `load_config`.
- Tài liệu: `CLAUDE.md`, `README.md`.
- Xác minh: `pytest` 9/9 pass, commit `Phase 3.0: repo foundation, schemas, configs, docs`.

### Phase 3.1: Synthetic data + Dataset (Hoàn thành, đã duyệt; commit 88dcc67)

*Ghi chú:*
- *Hai commit 3.1 gần trùng tên (`9efcc38` và `88dcc67`) là có chủ đích, không sửa lịch sử.*
- *Số liệu 96,07% dưới đây và bảng ở mục 4 là trạng thái trước khi sửa. Kết quả lúc duyệt (SYNTHETIC - không dùng cho báo cáo): accuracy test 84,00%, train 83,71%, T 20–100, 30 test pass.*

Đã tạo:
- `configs/synthetic.yaml`, `src/smartcoach/data/synthetic.py` (`generate_possession`, `generate_dataset`; quy ước thực thể 0 = ball-handler, 1 = screener, 2–9 = cầu thủ còn lại, 10 = bóng).
- `src/smartcoach/data/dataset.py` (`PossessionDataset`, `collate_fn` có pad/mask, `split_by_game` 70/15/15, `compute_class_weights`, `flip_court`).
- `scripts/make_synthetic.py` (lưu `data/synthetic/possessions.pkl`), `scripts/sanity_check.py`, `tests/test_synthetic.py`.
- Migrate `schema.py` sang Pydantic v2; đổi nhánh `master` thành `main` (theo báo cáo; log git thực tế từng hiển thị `master`, cần xác minh lại).

**Kết quả sanity check do Claude local báo (SYNTHETIC, không dùng cho báo cáo):**

- Accuracy **96,07% trên tập train** (logistic regression, 3 đặc trưng).
- Confusion matrix (hàng = thật; cột = dự đoán; thứ tự: pick_and_roll, isolation, motion_offense, fast_break):

```
[[421   2   9   6]
 [  4 222   5   4]
 [  4   4 570   1]
 [  8   1  11 228]]
```

### Phase 3.2: Training framework (Hoàn thành, đã duyệt)

Đã tạo: `training/metrics.py`, `training/callbacks.py`, `training/trainer.py`, `training/experiment.py`, `models/dummy.py`, `configs/model_dummy.yaml`, `tests/test_training.py`; viết lại `scripts/train.py`; mở rộng `configs/train.yaml`.

Quyết định:
- Chia train/val/test dùng `seed` trong `configs/data.yaml`, không dùng `--seed`, để đổi seed huấn luyện không đổi tập test.
- Macro-F1 tính trên cả 4 lớp cố định; lớp vắng mặt được tính là 0.
- Checkpoint nạp với `weights_only=True`. Ngoài các trường yêu cầu còn lưu trạng thái early stopping và lịch sử, vì thiếu chúng thì resume không khớp.
- `--resume` chỉ dùng cho run bị ngắt (chưa có `test_metrics.json`). Khác config, model, seed hoặc hash dữ liệu thì từ chối; riêng `epochs` được phép đổi.
- `configs/train.yaml`: đổi `learning_rate` thành `lr`, `gradient_clip_val` thành `grad_clip`; `epochs` từ 100 xuống 20, `patience` từ 10 xuống 5 cho CPU; bỏ các khóa không được đọc (`save_top_k`, `metrics`, `average`, `loss_function`, `class_weights`, `deterministic`, `monitor`, `mode`, `log_every_n_steps`).

Xác minh: resume 2+2 và chạy liên tục 4 epoch khớp bit-exact trên CPU; cùng seed cho output giống hệt giữa hai tiến trình. Chưa kiểm trên GPU vì máy không có.

**Kết quả dummy (SYNTHETIC - không dùng cho báo cáo):** val accuracy 96,5% (epoch tốt nhất), giảm còn 70,5% khi xáo thứ tự cầu thủ trong mỗi đội. Model dummy đang khai thác quy ước thực thể của synthetic (0 = ball-handler, 1 = screener), nên con số này không nói lên chất lượng model. Phase 3.3 phải xử lý bằng augmentation hoán vị và đo accuracy khi xáo trộn.

### Phase 3.3: Baseline, model, registry (Hoàn thành, đã duyệt)

Đã tạo: `features/sequence.py`, `features/handcrafted.py`, `data/augment.py`, `models/registry.py`, `models/baselines.py`, `models/baseline_xgb.py`, `models/lstm.py`, `models/cnn_lstm.py`, `training/tabular.py`, `evaluation/shuffle.py`, `scripts/eval_shuffle.py`, `scripts/compare_models.py`, `configs/model_{majority,logreg,xgboost}.yaml`, `tests/test_eval_shuffle.py`, `tests/test_features.py`, `tests/test_models.py`.

Quyết định:
- Đặc trưng theo frame gồm 54 cột: bóng (vị trí, vận tốc) và 10 cầu thủ sắp theo khoảng cách tới bóng trong từng đội. Tie-break theo giá trị (vị trí, vận tốc), không theo chỉ số, vì theo chỉ số sẽ phá tính bất biến.
- Đặc trưng theo possession tính trực tiếp từ `Possession.trajectory` theo feet, không đi qua `PossessionDataset`, nên xgboost/logreg không đọc `meta`. Dịch chuyển dọc sân lấy trị tuyệt đối để không cần `attack_direction`.
- Model torch tự tính đặc trưng trong `forward(x, mask)`, nên giữ nguyên giao diện Trainer.
- Epoch và vòng boosting chọn theo `val_macro_f1_shuffled` (bật ở `configs/train.yaml`). Thiếu khóa `selection_metric` thì giữ hành vi 3.2 (`val_macro_f1`).
- `Trainer.test()` đo gốc và xáo trong cùng một lượt đọc loader; `eval_shuffle --split test` chỉ đọc số đã lưu và từ chối run cũ chưa có số xáo.
- Augmentation hoán vị và lật sân bật bằng mục `augmentation` trong config model, chỉ chạy trong `train_epoch`. Mặc định tắt: đặc trưng đã bất biến nên hoán vị không có tác dụng với lstm/cnnlstm, còn dummy phải giữ nguyên để làm mốc.
- Mỗi model một cấu hình, không quét siêu tham số; lựa chọn chỉ gồm epoch/vòng boosting và dấu `selected_by_val` trong bảng.

**Kết quả `compare_models.py`, 3 seed 42/43/44, commit `8d9349b` (SYNTHETIC - không dùng cho báo cáo):**

| Model | Vai trò | Test acc | Test macro-F1 | Macro-F1 sau xáo | Chênh lệch (điểm %) | Val macro-F1 xáo | Tham số | Train (s) |
|---|---|---|---|---|---|---|---|---|
| majority | mốc | 0,4000±0,0000 | 0,1429±0,0000 | 0,1429±0,0000 | 0,00±0,00 | 0,1491±0,0000 | 0 | 0,7±0,0 |
| logreg | mốc | 0,9320±0,0000 | 0,9218±0,0000 | 0,9218±0,0000 | 0,00±0,00 | 0,9331±0,0000 | 88 | 0,7±0,0 |
| dummy | mốc | 0,9373±0,0497 | 0,9336±0,0483 | 0,6115±0,0167 | **32,20±3,61 (cảnh báo)** | 0,6084±0,0120 | 788 | 1,7±0,6 |
| xgboost | ứng viên | 0,9320±0,0069 | 0,9262±0,0079 | 0,9262±0,0079 | 0,00±0,00 | 0,9320±0,0035 | n/a | 1,1±0,2 |
| lstm | ứng viên | 0,9453±0,0241 | 0,9438±0,0251 | 0,9438±0,0251 | 0,00±0,00 | 0,9692±0,0095 | 64260 | 50,0±14,0 |
| cnnlstm | ứng viên, chọn theo val | 0,9493±0,0359 | 0,9463±0,0369 | 0,9463±0,0369 | 0,00±0,00 | 0,9786±0,0167 | 39172 | 33,5±12,4 |

Cách đọc: chênh lệch 0 của các model bất biến là do cấu trúc, không phải thành tích. Tập test chỉ có 250 possession từ 5 game nên chênh lệch giữa lstm, cnnlstm và xgboost nằm trong dao động giữa các seed; không kết luận model nào tốt hơn. Logreg đạt ~92% cho thấy synthetic dễ với bộ đặc trưng này.

## 4. Vấn đề còn mở của Phase 3.1

| # | Vấn đề | Việc cần làm |
|---|---|---|
| 1 | Synthetic quá dễ (96% > ngưỡng 70–88%) và đo trên **train**, không phải test | Đo trên tập test chia theo game; tăng nhiễu, tỉ lệ lai (~15%), chồng lấn tốc độ trong `synthetic.yaml` |
| 2 | `pytest` báo 7 passed, trong khi 3.0 đã có 9 test | Chạy `pytest -v`, khôi phục test cũ nếu bị ghi đè |
| 3 | `egg-info/SOURCES.txt` bị git theo dõi | `git rm -r --cached`, thêm `*.egg-info/` vào `.gitignore` |
| 4 | Đặc trưng sanity check có "court diagonal nếu không có screener" và "trajectory length" | Tính hoàn toàn từ trajectory, không đọc `meta`; bỏ đặc trưng độ dài |
| 5 | Chưa thấy test cho: lật 2 lần ra bản gốc, mask/pad, đủ 4 lớp mỗi split, 30 vs 31 game giống nhau, không rò rỉ game | Viết bổ sung và dán danh sách test |
| 6 | Chưa báo phân bố độ dài T (kỳ vọng ~20–100 bước ở 5 fps), `git log` | Bổ sung vào báo cáo |

**Điều kiện duyệt 3.1:** ≥ 9 + N test đều pass; accuracy test 70–88% với chênh lệch train–test nhỏ; `git status` sạch; T khoảng 20–100.

Prompt sửa lỗi đã được gửi cho Claude local; đang chờ báo cáo.

## 5. Dữ liệu Stage 1 ở thư mục cha (chỉ đọc, chưa dùng)

Khảo sát sơ bộ do Claude local báo (chưa kiểm chứng sâu):

| File | Nội dung | Ghi chú |
|---|---|---|
| `possession_summary.csv` | 3313 possession; game_id, event_id, quarter, shot_clock, duration... | Không có nhãn |
| `tactic_suggestions.csv` | 3313 dòng; `suggested_tactic`, `confidence`, `score_*`, `needs_manual_review` | Weak labeler đã chạy; luật nằm ở cell 19 của `[iTECH] _ CODE.ipynb`, đã tái hiện khớp 100% |
| `sequences_raw.pkl` | dict 3313 mục, mỗi mục mảng (50, 6) | Là đặc trưng tổng hợp, **không phải** `[T, 11, 2]`; khóa là float64 |
| `tracking_data_clean.csv` | ~20,25 triệu dòng; x, y, z theo player_id | Nguồn để dựng `[T, 11, 2]` thật; cần đọc theo chunk |

**Quyết định:** giữ Phase 3.1 bản gốc, độc lập với dữ liệu này. Khảo sát sâu (số game, luật gán nhãn, khả năng dựng tensor thật, rủi ro model học lại luật) để dành cho **Phase 3.4**.

## 6. Quy ước và bài học đã chốt

- Chia train/val/test **theo `game_id`**, không theo possession, để tránh rò rỉ.
- Mọi kết quả trên synthetic gắn nhãn "SYNTHETIC - không dùng cho báo cáo". Không bịa metric.
- Seed cố định, `np.random.default_rng`, seed con theo game (`SeedSequence.spawn`).
- `meta` (ball_handler_idx, screener_idx, attack_direction) **không** được làm đầu vào model hay đặc trưng.
- Config bằng YAML, `pathlib`, `encoding="utf-8"`, không hardcode đường dẫn.
- Code viết một ngôn ngữ nhất quán (tiếng Anh); tài liệu bằng tiếng Việt.
- Luôn kiểm tra thực tế (`pytest -v`, `git status`, `git log`) thay vì tin vào báo cáo tóm tắt của Claude local; chạy lệnh đúng trong thư mục `smartcoach-model` và đã activate venv.
- Sau mỗi phase lớn: cập nhật `CLAUDE.md`, commit, rồi mới clear context; phiên mới bắt đầu bằng "đọc CLAUDE.md và tóm tắt 5 dòng".

## 7. Bước tiếp theo

1. Duyệt báo cáo Phase 3.2 và 3.3.
2. Khi được duyệt: viết prompt Phase 3.4 (pipeline dữ liệu thật; tự suy ra đội tấn công và `attack_direction`, đo lại rò rỉ T).
3. Song song (việc nhóm phải tự làm): tải dữ liệu SportVU gốc nếu cần, gán nhãn tay tập kiểm chứng, chốt định nghĩa nhãn cùng phần Nội dung 1/2.
4. Khi có kết quả Stage 2: lưu vào `docs/stage2_findings.md` và yêu cầu Claude local giải quyết toàn bộ `TODO(STAGE2)`.
