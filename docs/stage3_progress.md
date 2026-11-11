# SmartCoach AI: Tóm tắt tiến độ Giai đoạn 3

*Cập nhật: 11/11/2026. Đề tài: "SmartCoach AI: Mô hình hỗ trợ đề xuất chiến thuật bóng rổ dựa trên dữ liệu và trí tuệ nhân tạo" (We-iTech Innovators, Khoa CN&KHDL, ĐH Ngoại thương).*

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
| 3.0 | Repo, môi trường, config, schema, CLAUDE.md, README, pytest | Không | **Hoàn thành, đã duyệt** |
| 3.1 | Synthetic data, Dataset/DataLoader, split theo game | Không | **Hoàn thành, đã duyệt** (commit 88dcc67) |
| 3.2 | Training framework: trainer, metrics, early stopping, checkpoint | Không | **Hoàn thành, đã duyệt** |
| 3.3 | Baseline XGBoost, LSTM, CNN-LSTM, model registry | Một phần | **Hoàn thành, đã duyệt** |
| 3.4a | Khảo sát dữ liệu thật (`docs/data_survey.md`) | Không | **Hoàn thành, đã duyệt** (44b6b08) |
| 3.4b | Pipeline dữ liệu thật: giải nén 30 trận, parser SportVU, tách possession, tensor, dataset | Không | **Hoàn thành, đã duyệt**; đã chốt phương án A |
| 3.4c | 60 trận, weak labeler, gói gán tay, import và kappa | Có | **Hoàn thành về kỹ thuật, CHỜ NHÓM QUYẾT ĐỊNH** (isolation 2,86% < 3%, ambiguous 44,99%, A/B pick-and-pop, chọn gói gán tay) |
| 3.4d | Chạy lại notebook Giai đoạn 1–2 của nhóm, đối chiếu với pipeline JSON (chỉ đo) | Có | **Hoàn thành, đã duyệt** |
| 3.5a | Baseline trên nhãn weak (WEAK-LABEL ONLY): bảng C4/C5, kiểm tra cấp đội, tham chiếu chiến thuật, queue lstm | Không cần nhãn tay | **Hoàn thành, chờ duyệt**; queue lstm 12/12 job xong, mỗi run đọc test đúng một lần; bảng cuối ở mục 3.5a |
| 3.5b-prep | Đăng ký trước, queue lstm tới hội tụ, evaluator nhãn tay (không có nhãn tay) | Không cần nhãn tay | **Mã xong**; chờ người chạy bảng dạng bảng từ commit sạch và queue hội tụ |
| 3.5b | Huấn luyện, so sánh, error analysis trên nhãn tay | Có | Chưa bắt đầu; bị chặn (mục 4) |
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

### Phase 3.4b: Pipeline dữ liệu thật (Hoàn thành, đã duyệt)

Đã tạo: `data/sportvu.py`, `data/possession.py`, `configs/possession.yaml`, `scripts/extract_real_games.py`, `scripts/build_real_possessions.py`, `scripts/check_real_possessions.py`, `tests/test_real_pipeline.py`, `docs/real_games_manifest.csv`, `docs/figures/stage34b_direction_check.png`. Đã sửa: `dataset.py` (thêm `RealPossessionDataset`), `schema.py` (thêm `LabelSource.unlabeled`).

Chọn trận: 631 file dùng được, chọn tham lam theo tên file. Được 30 trận, phủ 30 đội (mỗi đội 2 trận) và cả 4 tháng có trong kho (10/2015–01/2016). Giải nén 3,14 GB, 0,7 s/trận. Không đổi trận sau khi thấy dữ liệu.

Quy tắc possession:
- Cắt khi shot clock reset (tăng ≥ 1 s sau lọc trung vị 1 s), đổi hiệp, đứt thời gian > 500 ms, bóng chết (hai clock không cùng chạy), và khi shot clock chuyển sang tắt.
- Đội tấn công: đội của người gần bóng nhất (≤ 4 ft, bóng ≤ 9 ft), cần ≥ 60% phiếu và ≥ 5 phiếu.
- Hướng: đa số trong từng hiệp, hai đội cùng bỏ phiếu cho một dấu vì tấn công hai rổ ngược nhau. Không dùng vị trí ném; vị trí ném chỉ để kiểm tra.
- Tensor 5 fps, 0-4 tấn công, 5-9 phòng thủ (mỗi đội theo `player_id` tăng dần), 10 bóng; nội suy tối đa khoảng trống 400 ms và 10% số bước.

**Hai phương án định nghĩa possession (30 trận):**

| | A: đoạn live liên tục (đang lưu) | B: gộp các đoạn liên tiếp của một đội |
|---|---|---|
| Số lượng/trận | 210,2 ứng viên, 187,1 dùng được | 165,6 nhóm, 144,5 nhóm dùng được hết |
| T (min/p5/median/p95/max) | 10/19/58/111/150 | 10/26/69/128/326 |
| Ưu | Quỹ đạo liên tục, không có bước nhảy vị trí | Gần khái niệm possession của bóng rổ |
| Nhược | Bật bảng tấn công và ném biên tách thành nhiều mục | Vị trí nhảy tại chỗ nối qua bóng chết; 21,40% nhóm có hơn một đoạn |

Mặc định chọn A vì tensor không có bước nhảy; đổi sang B được nhờ `team_possession_id`, nhưng cần người duyệt quyết định. Chưa có số possession thật để đối chiếu.

**Kết quả:** 6957 đoạn, 650 mảnh < 0,5 s, 6307 ứng viên, **5612 dùng được (88,98% ứng viên; phủ 78,75% thời gian trận)**. Lý do loại: shot_clock_off 205, too_short 166, no_frontcourt 147, low_control_confidence 84, interp_gap_exceeded 83, too_long 8, lineup_change 2. Theo hiệp (dùng được/ứng viên): Q1 1396/1528, Q2 1416/1578, Q3 1432/1603, Q4 1352/1576, Q5 16/22 (1 trận có hiệp phụ). Frame đủ 10+1: thấp nhất 97,83%, trung vị 99,67%. Hai trận `0021500050`, `0021500052` không có shot clock nên 0 possession; split seed 42 cho 19/4/5 trận (3815/826/971 possession).

**Kiểm tra hướng:** có cú ném ở 4514/5612 possession. Khớp rổ mục tiêu 94,20% khi tính thô; 99,61% (4136/4152) khi bỏ độ cao vành trong 3 giây đầu đoạn. Đoạn 3 giây đầu chỉ khớp 32,04% (116/362); các trường hợp này được diễn giải là bóng bật bảng sau reset ở rổ đối phương, dựa trên phân bố thời điểm ở mẫu 5 trận, chưa kiểm tay. Ngưỡng 3 giây được chọn sau khi xem số liệu. Phép kiểm tra không độc lập hoàn toàn với cách suy hướng vì cả hai đều dựa vào vị trí bóng. Đa số từng đội: hai đội ngược rổ 114/114 hiệp, cùng rổ trong một nửa trận 113/114, đổi rổ sau giờ nghỉ 58/58.

**Giới hạn:** JSON không có play-by-play, chỉ có `eventId`. Đầu đoạn gần ranh giới event trong 1 s ở 26,85%, mốc dịch +7 s là 23,99%, nên event gần như không dùng để kiểm chứng được. Đội tấn công và ranh giới possession chưa có ground truth.

### Phase 3.4c: Weak labeler và gói gán tay (Hoàn thành về kỹ thuật, CHỜ NHÓM QUYẾT ĐỊNH)

Đã tạo: `labeling/weak.py`, `labeling/annotation.py`, `labeling/report.py`, `configs/labeling.yaml`, `scripts/run_weak_labeler.py`, `scripts/export_annotation_pack.py`, `scripts/import_annotations.py`, `tests/test_weak_labeling.py`, `docs/label_definitions.md`, `docs/annotation_guide.md`, `docs/real_games_rejected.csv`. Đã sửa: `scripts/extract_real_games.py`, `scripts/build_real_possessions.py`, `configs/possession.yaml`, `data/dataset.py`, `requirements.txt`, `docs/real_games_manifest.csv`.

**Dữ liệu:** 60 trận, mỗi đội 4 trận, mỗi tháng 15 trận; 6,24 GB, thêm 32 trận trong 4,0 phút. Giữ 28 trận cũ. Loại `0021500050`, `0021500052` theo yêu cầu; loại thêm 3 trận mới vì shot clock null: `0021500009` 50,40%, `0021500040` 100%, `0021500046` 100%. 60/60 trận có possession; shot clock null cao nhất 27,07% (`0021500042`). 15040 đoạn, 13603 ứng viên, **12089 possession dùng được** (88,87% ứng viên; phủ 84,55% thời gian trận). T: 10/58/111/150 (min/median/p95/max). Split seed 42: **42/9/9 trận, 8386/1904/1799 possession**, không trùng trận, mỗi split đủ 4 lớp.

**Phân bố nhãn weak** (sha256 CSV `c8cd9b88...`, chạy hai lần giống hệt):

| Nhãn | Số lượng | Tỉ lệ | Min/trung vị/max theo trận | Trung vị T |
|---|---|---|---|---|
| `pick_and_roll` | 3478 | 28,77% | 14,0/29,5/44,2% | 69 |
| `motion_offense` | 2322 | 19,21% | 10,8/18,5/32,1% | 78 |
| `fast_break` | 504 | 4,17% | 1,6/4,1/8,6% | 28 |
| `isolation` | 346 | 2,86% | 0/2,7/9,1% | 48 |
| `ambiguous` | 5439 | 44,99% | 31,5/44,9/61,9% | 46 |

`ambiguous` gồm 5421 possession không luật nào kích hoạt (44,84%) và 18 do margin hoặc hòa (0,15%). Có 58 possession kích hoạt hai luật. Margin: 5421 bằng 0; 18 dưới 0,1; 40 trong 0,1–0,5; 6610 từ 0,5 trở lên. Lưu ý margin phần lớn lớn là do cấu trúc: thường chỉ một luật kích hoạt, và luật kích hoạt có điểm ít nhất 0,5, nên margin không phải độ tin cậy đã hiệu chỉnh.

**T và đặc trưng:** eta²(T, nhãn) = 0,2063 trên 4 lớp rõ, 0,2598 khi tính cả `ambiguous`. eta² đặc trưng lớn nhất trên 4 lớp rõ: `nearest_player_speed_mean` 0,3829, `ball_speed_mean` 0,3165, `ball_path_length` 0,1911, `nearest_player_switches` 0,1826, `offense_min_pair_distance_min` 0,1792.

**Circularity:** đầu vào luật có |Spearman| ≥ 0,5 với đặc trưng: `motion_offense.n_passes` ~ `nearest_player_switches` 0,808 và `ball_path_length`; `isolation.hold_share` ~ `nearest_player_switches` -0,674 và `ball_speed_std`; `isolation.off_ball_speed` ~ `nearest_player_speed_mean` 0,530; `motion_offense.n_moving` ~ `ball_longitudinal_displacement` 0,510. 14 đặc trưng cho ablation ở 3.5 được ghi trong `CLAUDE.md`.

**Lớp lệch cực đoan: `isolation` 2,86% < 3%.** Không tự chỉnh. Số possession qua từng điều kiện: giữ bóng 6123, đồng đội xa 4810, đồng đội ít di chuyển 2723, không có khoảng chắn 7035, cả bốn 352. Phương án A: giữ nguyên, dùng class weight, đánh giá lớp này trên tập gán tay (val 47, test 41 possession weak). Phương án B: đổi "cách xa" từ 12 ft thành 10 ft nếu nhóm thấy hợp lý về hình học, được 3,94%.

**Định nghĩa chưa chắc, đã đo cả hai:** pick-and-pop (A chỉ roll, đang dùng: `pick_and_roll` 28,77%, `motion_offense` 19,21%, `ambiguous` 44,99%; B thêm pop: 37,24%, 15,91%, 39,90%; đổi 8,54% nhãn). Đường chuyền tính theo số lần có Spearman với T 0,679; theo tần suất mỗi 10 s là 0,150.

**Gói gán tay** (`data/real/annotation/`, gitignore, 43 MB): 250 possession từ 60 trận, mỗi trận 4–5. Theo nhóm T (2–6/6–12/12–18/18–30 s): 36/99/66/49. Nhãn weak trong mẫu: `ambiguous` 85, `pick_and_roll` 84, `motion_offense` 41, `isolation` 20, `fast_break` 20. Hoán đổi 31/250 possession để đạt sàn lớp hiếm. Chia: 50 chung, riêng A/B/C 67/67/66. PNG 36,8 s, GIF 5 fps 117,0 s.

Quyết định:
- Thêm `sheet_A/B/C.csv` ngoài `annotation_sheet.csv` vì import đọc 3 file và mỗi người phải biết mình gán dòng nào; pha chung và pha riêng trông như nhau.
- `docs/annotation_guide.md` cố ý không nêu ngưỡng số, để nhãn tay không bị kéo theo luật.
- `motion_offense` chỉ kích hoạt khi ba luật còn lại không kích hoạt, theo đề xuất, nên lớp này không bao giờ hòa với lớp khác.
- `compare_weak_to_manual` tính `ambiguous` là sai trong accuracy, và báo riêng coverage cùng accuracy trên phần đã trả lời.

Chưa làm: chưa có nhãn tay nên import chỉ chạy trên nhãn giả trong test; so nhãn weak với nhãn tay để lại cho 3.5; Trainer chưa nối với `training_subset`; ngưỡng chưa được nhóm duyệt; luật chưa được kiểm trên possession thật bằng mắt.

### Phase 3.4d: Chạy lại Giai đoạn 1–2 (Hoàn thành, đã duyệt)

Chi tiết, output thô và phương án: `docs/stage12_rerun_report.md`. Đã tạo: `scripts/run_notebook_cells.py`, `scripts/compare_stage1_possessions.py`, báo cáo trên. Không đổi config, labeler hay gói gán tay; đầu ra chạy thử ở `runs/stage12_rerun/` (gitignore). Notebook gốc ở thư mục cha không bị sửa (hash trước và sau trùng nhau).

- **Giai đoạn 1 mới** (10 trận 01–02/01/2016): tái lập đúng output đã lưu, 2388 possession; chạy 576 s, RAM đỉnh 4,0 GB. Chạy từ trên xuống thì cell 4 lỗi do thứ tự, cell 7–10 lỗi vì thiếu hai ZIP `DATASET-20261022T035641Z-1-00{1,2}.zip` (thay bằng `.7z` có sẵn).
- **Đối chiếu 9 trận chung với pipeline JSON** (IoU ≥ 0,5): Stage 1 khớp 79,02%, pipeline khớp 94,46%; lệch ranh giới trung vị 0 s; đội 99,76%; hướng 98,93%. Phần Stage 1 không khớp có trung vị 71% frame bóng chết. Hướng từng possession của Stage 1 trái đa số hiệp ở 10,51%. **Kết luận: giữ pipeline JSON.**
- **Giai đoạn 2:** chạy được sau khi sửa một chỗ tương thích pandas 3. Có 38 đặc trưng, luật gợi ý (hòa 7,16%, eta²(duration, nhãn) 0,16) và bảng gán tay 300 chưa điền. Không có model, chỉ số hay tài liệu tham khảo; không dùng nhãn Stage 1 cũ.
- **Hai bộ luật weak (3.4c và Giai đoạn 2) trùng 53,78%** trên 939 possession 3.4c gán lớp rõ. 38/250 possession của gói gán tay nằm trong 9 trận chung.
- **Chờ nhóm quyết định:** có đổi định nghĩa nhãn theo Giai đoạn 2 không; dùng gói 250 (3.4c) hay bảng 300 (Giai đoạn 2) làm tập gán tay; có thêm đặc trưng Giai đoạn 2 làm bộ ablation ở 3.5 không. Trạng thái gán tay của gói hiện tại chưa được xác nhận.

### Phase 3.5a: Baseline trên nhãn weak (hoàn thành, chờ duyệt)

**WEAK-LABEL ONLY: đo khả năng học lại luật weak 3.4c, KHÔNG phải độ chính xác nhận diện chiến thuật.** Không đọc hay tạo nhãn tay. Possession đã đưa đi gán (gói 3.4c qua cột `possession_id` của `key.csv`; bảng 300 của Giai đoạn 2 qua đối chiếu 3.4d, IoU ≥ 0,5) bị loại khỏi train/val/test. Bảng Stage 2 lộ nhãn gợi ý và `game_id` nên không dùng làm tập đánh giá. Split theo trận, seed 42: 42/9/9 trận. C5 = 4 lớp + `ambiguous` (chế độ chính); C4 = bỏ `ambiguous`.

Đã tạo: `training/weak_baselines.py`, `training/stage35a_queue.py`, `evaluation/team_profile.py`, `scripts/run_weak_baselines.py`, `scripts/run_stage35a_queue.py`, `scripts/team_profile.py`, `configs/weak_baseline.yaml`, `tests/test_weak_baselines.py`, `tests/test_stage35a_queue.py`, `docs/team_expectations.md` (commit riêng `6e258d6`), `docs/tactics_reference.md`. Đã sửa: `models/baselines.py`, `models/baseline_xgb.py` (số lớp tùy chọn), `training/trainer.py` (`class_names` tùy chọn; ghi `test_metrics.json` qua file tạm), `configs/train.yaml` (mục `cpu`).

**Bảng dạng bảng, test macro-F1, trung bình ± độ lệch chuẩn mẫu qua seed 42/43/44** (bảng cuối có cả lstm ở phần "Kết quả queue lstm" bên dưới) (`runs/weak_baselines_35a/results.jsonl`, đã đối chiếu 55/55 dòng model với `test_metrics.json`):

| Model / đặc trưng | C5 | C4 |
|---|---|---|
| majority | 0,1233 | 0,1672 |
| logreg T-only | 0,2538 | 0,3711 |
| xgboost T-only | 0,2673±0,0088 | 0,3832±0,0090 |
| logreg circular14 | 0,4012 | 0,5548 |
| logreg noncircular7 | 0,2437 | 0,3726 |
| logreg all21 | 0,4001 | 0,5591 |
| xgboost circular14 | 0,4726±0,0054 | 0,6579±0,0091 |
| xgboost noncircular7 | 0,3219±0,0065 | 0,4614±0,0409 |
| xgboost all21 | 0,5064±0,0050 | 0,6722±0,0033 |
| control nhãn xáo (xgboost all21), 3 seed | 0,188 / 0,155 / 0,189 | 0,254 / 0,259 / 0,233 |
| chance test (max uniform/stratified/majority) | 0,1997 | 0,2488 |

Cách đọc: noncircular7 thấp hơn circular14 nhiều (xgboost C5: 0,32 so với 0,47), tức model chủ yếu dựa vào đặc trưng trùng đầu vào luật. Control nhãn xáo nằm quanh mức chance nên không thấy rò rỉ pipeline.

**Truy vết mã nguồn của các run dạng bảng: không chắc chắn.** Run C4/C5 chạy 06/11 lúc 16:47–16:48, khi cây làm việc có 4 file sửa chưa commit (`baselines.py`, `baseline_xgb.py`, `trainer.py`, cùng các file 3.5a chưa track). Script 3.5a không ghi `git_commit.txt`, nên không có dấu "-dirty" nào được lưu. Thời điểm sửa file:
- Sửa trước khi chạy: `baselines.py`, `baseline_xgb.py` (16:44:20), `weak_baselines.py` (16:45:59). Các file `model_*.yaml`, `features.yaml`, `handcrafted.py`, `metrics.py` sửa từ 01/11.
- `scripts/run_weak_baselines.py` sửa lúc **16:51:49**, **sau** các run dạng bảng, có thể là lúc thêm lệnh cho model chuỗi. Vì vậy không khẳng định được rằng commit `Phase 3.5a: queue runner, team check, tactics reference` chứa đúng mã đã tạo các run dạng bảng; chỉ chắc phần thư viện (`weak_baselines.py`, `baselines.py`, `baseline_xgb.py`).
- `configs/weak_baseline.yaml` và `configs/train.yaml` được sửa ngày 11/11 (chỉ thêm mục `sequence_queue` và `cpu`, không đổi khóa cũ). Đường chạy dạng bảng không đọc `train.yaml`.
- Muốn chắc chắn thì phải chạy lại bảng dạng bảng từ commit, vào thư mục mới. Việc đó đọc test thêm một lần, nên cần nhóm quyết định.

**Model chuỗi: lstm raw seed 42 đã đọc test hai lần.**
- Lần 1: 20 epoch, test macro-F1 0,5685, chạy 601 s, vượt ngân sách 10 phút. Run này được chuyển vào `runs/weak_baselines_35a/excluded/`.
- Lần 2: 15 epoch, 0,5400, 422 s.
- Lý do đổi cấu hình là thời gian chạy, không phải kết quả.
- **Quy tắc:** `runs/weak_baselines_35a/runs/C5_lstm_raw_s42`, `C5_lstm_raw_s43` (dở, epoch 11/15, chưa chạm test) và `runs/weak_baselines_35a/excluded/*` (gồm `C5_lstm_raw_s43_interrupted_no_test`, dở ở epoch 7) **không đưa vào bảng cuối**. Chúng được giữ làm phụ lục kèm ghi chú này. Bảng cuối chỉ dùng run do queue tạo.

**Queue lstm** (`scripts/run_stage35a_queue.py`, do người chạy trong terminal riêng):
- Gồm lstm raw và lstm resample32 (chuẩn hóa thời gian về 32 bước), mỗi loại 3 seed; cnnlstm bỏ.
- Epoch và hidden chọn **chỉ theo thời gian đo** (`--measure`: 1 epoch train và 1 lượt val, không dùng chỉ số), ngân sách 300 s/job. Lấy hidden đầu tiên trong [64, 32] chạy được ít nhất 8 epoch, tối đa 20 epoch. Plan chốt ở `runs/stage35a_plan.json`.
- Job đã có `test_metrics.json` thì bỏ qua. Job dở có `last.pt` thì resume; resume khớp chính xác vì thứ tự xáo train được seed lại theo (seed, epoch), có test kiểm tra. Job dở không có checkpoint thì xóa và chạy lại.
- Nếu có dấu hiệu đã đọc test mà chưa lưu kết quả (marker `TEST_STARTED`, có confusion matrix mà không có `test_metrics.json`, hoặc file hỏng), queue dừng và chờ người quyết định.
- Tiến độ ghi ở `runs/stage35a_progress.csv`.
- **Plan đã chốt** (`runs/stage35a_plan.json`, 11:33:15): raw h64, 8 epoch (32,24 s/epoch); resample32 h64, 20 epoch (6,67 s/epoch).
- **Job matched-epoch (bổ sung 11/11 lúc 11:50, trước khi có kết quả resample32 nào).** Vì plan chọn theo thời gian, hai biến thể có số epoch khác nhau (8 so với 20). Run raw s42 đã xong có best epoch = 8/8, tức chưa hội tụ. So raw với resample32 e20 vì thế sẽ trộn tác động của T với lượng huấn luyện. Đã thêm 3 job `C5_lstm_resample32_h64_e8_s{42,43,44}`, cùng hidden 64 và 8 epoch với raw:
  - Khai báo ở `sequence_queue.addenda` trong `configs/weak_baseline.yaml`. Queue ghi một lần vào mục `addenda` của plan (hidden/epoch chép từ plan raw), sau đó đóng băng.
  - Mục `variants` cũ, 6 job cũ và run raw s42 đã xong không đổi. Job addendum chạy sau 6 job cũ.
  - Phép so T chính: raw e8 với resample32 e8. Resample32 e20 chỉ để tham khảo.
  - **Nếu không chạy được job matched thì so sánh raw với time-normalized phải ghi là bị nhiễu bởi số epoch.**
- **Raw e8 chưa hội tụ ở cả 3 seed.** Best epoch = 8/8 ở s42, s43, s44, và val_macro_f1_shuffled ở epoch cuối là lớn nhất: s42 0,4486→0,4593; s43 0,4313→0,4405; s44 0,4076→0,4494. Thời gian thực khoảng 13 s/epoch (s43, s44); s42 khoảng 33 s/epoch, máy bận hơn. Mức 32,24 s lúc đo vì thế cao hơn thực tế.
- **Job raw e20 (addendum thứ hai, 11/11 lúc 12:24:34, trước khi có kết quả resample32 nào).** Thêm 3 job `C5_lstm_raw_h64_e20_s{42,43,44}`: hidden 64 lấy từ plan raw, 20 epoch lấy từ plan resample32 (`epochs_from: resample32` trong `sequence_queue.addenda`).
  - Ghi một lần vào `addenda` của plan qua `freeze_addenda` (`--status`), rồi đóng băng. `variants`, addendum thứ nhất, 3 run raw e8 đã xong và 2 run cũ không đổi.
  - Thứ tự: resample32 e20, rồi resample32 e8, raw e20 chạy sau cùng.
  - Lý do: đường cong val chưa hội tụ, và thời gian thực thấp hơn dự kiến. Test raw e8 người dùng đã thấy, nên căn cứ chỉ là val và thời gian, không dựa vào test.
  - Rủi ro thời gian: với 13 s/epoch, 20 epoch mất khoảng 260 s, vừa ngân sách 300 s. Nếu máy chậm như lúc chạy s42 (khoảng 33 s/epoch), job sẽ vượt ngân sách; ghi lại, không đổi cấu hình.
- **Hai phép so T:** (a) raw e8 với resample32 e8; (b) raw e20 với resample32 e20. Việc resample32 e20 chạy trước raw e20 không ảnh hưởng căn cứ (cả hai job đã khai báo trước khi có kết quả). **Nếu (a) và (b) khác chiều thì báo cả hai, không chọn phép đẹp hơn.**

**Kết quả queue lstm (11/11, 12/12 job, C5).** Output đầy đủ: `runs/weak_baselines_35a/summary_final_35a.txt` (`python scripts/run_weak_baselines.py summarize --out runs/weak_baselines_35a`), `compare_C4.csv`, `compare_C5.csv`, `confusion_*.csv`.

Kiểm tra đọc test một lần, cả 12 run:
- mỗi run có đúng một `test_metrics.json` hợp lệ;
- không còn marker `TEST_STARTED` hay file `.tmp`;
- mỗi `job_id` có đúng một dòng trong `results.jsonl`, `test_macro_f1` và `best_epoch` khớp `test_metrics.json`.

Queue ghi một dòng mỗi lần đọc test, nên điều này cũng đúng cho run từng resume. Riêng việc run nào đã resume thì không có dấu trên đĩa (`epoch_times.csv` liên tục).

| Job | Epoch chạy/trần | Best epoch | Train (s) | Ghi chú |
|---|---|---|---|---|
| raw e8 s42/s43/s44 | 8/8 cả 3 | 8/8/8 | 265/111/101 | **chưa chắc hội tụ** (best = cuối) cả 3 |
| resample32 e8 s42/s43/s44 | 8/8 cả 3 | 7/6/8 | 17/15/24 | s44 **chưa chắc hội tụ** |
| resample32 e20 s42/s43/s44 | 18 (early stop)/20/20 | 13/17/19 | 37/42/41 | s44 best 19/20, sát cuối |
| raw e20 s42/s43/s44 | 20/20 cả 3 | 19/17/19 | 340/255/257 | best sát cuối; s42 vượt ngân sách 300 s (epoch 12–14 khoảng 40 s, máy bận), dưới mức cảnh báo 1,2× |

**Bảng compare cuối, test macro-F1, trung bình ± std mẫu (ddof=1) qua seed 42/43/44.**

Phạm vi bảng:
- **Bảng chẩn đoán, không đưa vào bài.** Run dạng bảng không truy vết chính xác được về một commit (xem trên).
- Hàng lstm chỉ lấy từ run do queue tạo; dòng `perframe54_raw` s42 cũ bị lọc tự động.
- lstm nhận quỹ đạo theo frame, model dạng bảng nhận đặc trưng theo possession. Vì đặc trưng khác nhau, bảng chỉ báo số, **không kết luận model nào hơn**.

| Model / đặc trưng | C5 | C4 |
|---|---|---|
| majority | 0,1233±0,0000 | 0,1672±0,0000 |
| logreg T-only | 0,2538±0,0000 | 0,3711±0,0000 |
| xgboost T-only | 0,2673±0,0088 | 0,3832±0,0090 |
| logreg circular14 | 0,4012±0,0000 | 0,5548±0,0000 |
| logreg noncircular7 | 0,2437±0,0000 | 0,3726±0,0000 |
| logreg all21 | 0,4001±0,0000 | 0,5591±0,0000 |
| xgboost circular14 | 0,4726±0,0054 | 0,6579±0,0091 |
| xgboost noncircular7 | 0,3219±0,0065 | 0,4614±0,0409 |
| xgboost all21 | 0,5064±0,0050 | 0,6722±0,0033 |
| lstm raw h64 e8 | 0,4449±0,0132 | (không chạy) |
| lstm raw h64 e20 | 0,5513±0,0186 | (không chạy) |
| lstm resample32 h64 e8 | 0,4995±0,0040 | (không chạy) |
| lstm resample32 h64 e20 | 0,5678±0,0079 | (không chạy) |
| control nhãn xáo (xgboost all21) | 0,1771±0,0194 | 0,2487±0,0139 |
| chance test | 0,1997 | 0,2488 |

F1 theo lớp C5 (test, trung bình ± std):

| Model | pick_and_roll | isolation | motion_offense | fast_break | ambiguous |
|---|---|---|---|---|---|
| xgboost all21 | 0,4914±0,0119 | 0,3343±0,0424 | 0,5746±0,0107 | 0,4942±0,0172 | 0,6376±0,0052 |
| lstm raw e8 | 0,1713±0,0530 | 0,2549±0,0220 | 0,5222±0,0143 | 0,6679±0,0377 | 0,6080±0,0378 |
| lstm raw e20 | 0,5183±0,0394 | 0,3045±0,0606 | 0,5375±0,0547 | 0,7540±0,0504 | 0,6424±0,0316 |
| lstm resample32 e8 | 0,4041±0,0724 | 0,3153±0,0673 | 0,5139±0,0486 | 0,5939±0,0425 | 0,6704±0,0162 |
| lstm resample32 e20 | 0,5467±0,0498 | 0,3420±0,0384 | 0,5581±0,0385 | 0,7211±0,0231 | 0,6712±0,0166 |

F1 theo lớp của các model còn lại nằm trong `compare_C5.csv`/`compare_C4.csv`.

**Cảnh báo tự động.** Ngưỡng lấy từ `configs/weak_baseline.yaml`.
- **T-only ≥ 0,8 × tốt nhất: không kích hoạt.**
  - C5: tỉ lệ 0,447 (logreg) và 0,471 (xgboost) so với 0,5678.
  - C4: tỉ lệ 0,552 và 0,570 so với 0,6722.
- **noncircular7 < circular14 − 0,10: KÍCH HOẠT** ở cả 4 trường hợp, tức model chủ yếu học lại đầu vào luật. Khoảng cách:
  - C5: logreg 0,1575, xgboost 0,1507.
  - C4: logreg 0,1822, xgboost 0,1966.
- **Control nhãn xáo > chance + 0,05: không kích hoạt**, xét từng seed.
  - C5 test: 0,1881/0,1546/0,1885, ngưỡng 0,2497.
  - C4 test: 0,2536/0,2595/0,2330, ngưỡng 0,2988.

**Confusion matrix 3 model tốt nhất.** Chọn theo **val** macro-F1 trung bình, không theo test. Ma trận lấy trên tập test, cộng qua 3 seed; hàng = thật.

C5: chọn được lstm resample32 e20 (val 0,5943), lstm raw e20 (0,5548), lstm resample32 e8 (0,5162). Recall/precision của hai lớp khó:

| Model | `ambiguous` recall/precision | `isolation` recall/precision |
|---|---|---|
| lstm resample32 e20 | 0,613/0,743 | 0,546/0,249 |
| lstm raw e20 | 0,567/0,744 | 0,704/0,190 |
| lstm resample32 e8 | 0,661/0,682 | 0,417/0,241 |

Hỗ trợ trên test (3 seed): `ambiguous` 2358, `isolation` 108.

Lỗi chính lặp lại ở cả 3 model:
- `pick_and_roll` bị đoán thành `motion_offense` (373–464 trên 1473).
- `ambiguous` bị đoán thành các lớp khác. Riêng `ambiguous` → `isolation` là 115–274, nên precision của `isolation` thấp (0,19–0,25).

C4: chọn được xgboost all21, xgboost circular14, logreg circular14. `isolation` có recall 0,648/0,676/0,806, precision 0,543/0,493/0,284. `pick_and_roll` → `motion_offense` khoảng 530 trên 1473.

**So sánh T (lstm C5, test macro-F1; hiệu = raw − resample32).** (a) và (b) **cùng chiều** (resample32 cao hơn), nhưng mức độ khác:
- **(a) e8:** 0,4449±0,0132 so với 0,4995±0,0040. Hiệu −0,0546; theo seed −0,0443/−0,0670/−0,0525. |hiệu| lớn hơn std seed lớn nhất (0,0132).
- **(b) e20:** 0,5513±0,0186 so với 0,5678±0,0079. Hiệu −0,0165; theo seed −0,0259/**+0,0058**/−0,0293. |hiệu| **không vượt** std seed (0,0186), và seed 43 ngược chiều. Phép này không phân biệt được hai biến thể.

Ảnh hưởng của số epoch lớn hơn ảnh hưởng của T:
- raw e20 − raw e8: +0,1065 (theo seed +0,0762/+0,1389/+0,1043).
- resample32 e20 − resample32 e8: +0,0683 (+0,0578/+0,0661/+0,0811).

Ba yếu tố gây nhiễu khi đọc phép so T:
1. **Số epoch.** Raw học chậm hơn theo epoch; khoảng cách ở e8 thu hẹp mạnh ở e20.
2. **Độ dài chuỗi.** resample32 có 32 bước, raw tối đa 150 bước (trung vị 58). Vì vậy cùng số epoch không có nghĩa cùng lượng tính toán, và resample32 làm mất thông tin T tuyệt đối mà raw vẫn có.
3. **Best epoch sát cuối.** raw e8 (cả 3 seed), resample32 e8 s44, raw e20 (19/17/19) và resample32 e20 s44 (19) đều có best epoch bằng hoặc sát epoch cuối, nên chưa model nào chắc đã hội tụ. Hiệu ở (a) có thể chủ yếu phản ánh tốc độ học.

Không suy ra rằng chuẩn hóa thời gian tốt hơn hay kém hơn.

**Kiểm tra cấp đội (Bước 3).** Kỳ vọng K1–K5 và phương pháp được đăng ký trước ở `docs/team_expectations.md` (commit `6e258d6` lúc 17:05, bảng tính lúc 17:07; chạy lại 11/11 cho kết quả giống hệt). Spearman giữa hướng kỳ vọng (+1/0/−1, 8 đội) và tỉ lệ nhãn weak trên possession tấn công; cột cuối là số cặp đội (+1, −1) xếp đúng thứ tự:

| Kỳ vọng | Spearman | Cặp đúng | Đọc |
|---|---|---|---|
| K3 `pick_and_roll` | 0,632 | 5/5 | nhất quán với tài liệu |
| K4 `motion_offense` | 0,756 | 6/6 | nhất quán với tài liệu |
| K1 `fast_break` | −0,220 | 0/2 | **không tái hiện** (GSW 3,7% < SAS 4,5%; CLE 3,4%) |
| K2 tempo (trung vị độ dài possession) | −0,097 | 1/2 | không tái hiện |
| K5 `isolation` | (không trích) | 2/2 | chỉ 2 cặp đội và lớp chiếm 2,86%, nên không trích Spearman |

- **Phần thăm dò về phòng thủ** (chỉ mô tả, tính trên possession mà đội phòng thủ): nhóm switch-heavy (GSW, ATL; n=833) và nhóm hedge/funnel/drop (MIA, TOR, LAC; n=1226) **không khác nhau**: `pick_and_roll` 29,3% so với 28,6%, `ambiguous` 43,0% so với 45,3%.
- **Hạn chế cho bài báo:**
  - Mỗi đội chỉ có ~4 trận, nên CI bootstrap theo trận rộng.
  - 8 đội là quá ít điểm cho Spearman.
  - Nhiều ô xlsx ghi "Not verified" hoặc là snapshot, playoffs hay mùa khác.
  - File xlsx không có danh sách nguồn.
- **Không tinh chỉnh ngưỡng `fast_break` (hay bất kỳ ngưỡng nào) theo kết quả này.** Trọng tài là nhãn tay ở 3.5b.

**Tham chiếu chiến thuật (Bước 4):** `docs/tactics_reference.md` liệt kê hành động theo đội và các hành động nằm ngoài 4 lớp, kèm ô nguồn và mức tin cậy, để dùng cho error analysis ở 3.5b. Đã kiểm:
- 43/43 ô trích dẫn đều có nội dung trong xlsx.
- 4 ô ghi "Not verified" (`Offense!L6/L8/L9/L10`) khớp với file.
- Dòng 3–10 của cả hai sheet ứng với GSW, SAS, OKC, LAC, CLE, TOR, MIA, ATL.
- Các ngưỡng luật được nhắc tới (roll 4,0 ft, fast break qua nửa sân trong 4,0 s, `allow_pop: false`) khớp `labeling.yaml`.
- Tài liệu không đổi định nghĩa nhãn.

### Phase 3.5b-prep: chuẩn bị đánh giá trên nhãn tay (hoàn thành, chờ duyệt)

Không đọc, tạo hay import nhãn tay. Lúc commit bản đăng ký trước, `data/real/annotation/` chỉ có `annotation_sheet.csv`, `key.csv`, `sheet_A/B/C.csv`, `images/`, `gifs/`; chưa có `manual_labels.csv`.

**Bước 1: đăng ký trước.** `docs/eval_preregistration.md`, commit riêng `2a09cb9` ("Docs: pre-registered manual-label evaluation"). Nhóm chưa chọn gói, nên đăng ký cả hai phương án: P1 gói 3.4c (250; có trọng số hậu phân tầng theo ô nhãn weak × nhóm T của `key.csv`) và P2 bảng 300 Giai đoạn 2, ẩn nhãn gợi ý (chưa có bộ nhập; chỉ số chưa trọng số). Model đóng M1–M6, chỉ số chính/phụ, bootstrap theo possession và theo trận, lệch mẫu, phân tích nhạy cảm (trận val/test; bỏ possession có bất đồng) và quy tắc "mỗi model chấm nhãn tay một lần" đúng như prompt.

**Bước 2: queue lstm tới hội tụ.** Mục `sequence_queue_35b` trong `configs/weak_baseline.yaml`:
- plan cố định `resample32: {hidden: 64, epochs: 40}`, đóng băng một lần vào `runs/stage35b_plan.json` (`freeze_fixed_plan`); sửa config sau đó không đổi plan;
- patience 5 theo `val_macro_f1_shuffled` (`sequence.patience`, như 3.5a), seed 42/43/44, `exclude_annotated: true` giữ nguyên;
- output, plan và progress riêng (`runs/stage35b_convergence`, `runs/stage35b_progress.csv`), nên queue 3.5a, plan 3.5a và 12 run đã xong không bị đụng tới (có test kiểm tra);
- `require_clean_git: true`: job mới chỉ chạy từ commit sạch; job resume phải cùng commit với lúc bắt đầu;
- mỗi run ghi `git_commit.txt`, `fit_ids.json`, `run_info.json`.
Không quét siêu tham số. Nếu best epoch = 40 thì ghi là chưa hội tụ, không thêm epoch.

**Bước 3: chạy lại bảng dạng bảng.** `run_weak_baselines.py tabular --require-clean --out runs/weak_baselines_35b_rerun`: cùng 4 bộ đặc trưng × logreg/xgboost (và majority), C4/C5, 3 seed, control nhãn xáo. Mỗi run giờ có thêm `model.pkl` (lưu trước khi đọc test), `git_commit.txt` (từ chối nếu "-dirty"), `fit_ids.json`, `run_info.json`. **Đây là lần đọc test thứ hai cho cùng cấu hình 3.5a, không dùng để chọn gì.** `compare --out runs/weak_baselines_35b_rerun --ref runs/weak_baselines_35a` chỉ đọc hai `results.jsonl` và in "xác nhận tái lập, không có thông tin mới" khi mọi trường (val/test macro-F1, accuracy, confusion, best_epoch; mọi trường của dòng chance) khớp hệt, ngược lại liệt kê từng trường lệch. Đã thử `compare` 3.5a với chính nó: 62/62 dòng, "xác nhận tái lập". **Chưa chạy lại thật** (người chạy).

**Bước 4: evaluator.** `src/smartcoach/evaluation/manual_eval.py`, `scripts/evaluate_on_manual.py`, `configs/eval_manual.yaml`. Thứ tự kiểm tra trước mọi dự đoán: nhãn tay có và hợp lệ (định dạng `import_annotations.py`, `label_source=manual`, nhãn trong 4 lớp + `other`, Fleiss ≥ 0,6), thư mục output mới (mã 2); mọi run có provenance, `exclude_annotated` bật và không possession gán tay nào trong train/val (mã 3). Ghi `metrics.csv` (mỗi model × seed × tập con × 4/5 lớp × trọng số), `summary.csv` (trung bình ± std qua seed), `confusion.json`, `predictions.csv`, `info.json` (kappa người–người, tỉ lệ `other`, n từng tập con, commit từng run). Bootstrap dùng tổng confusion theo đơn vị (possession hoặc trận) nhân số lần được chọn, tương đương lấy lại toàn bộ possession của trận được chọn (có test so với cách lấy lại tường minh). Chạy thử khi chưa có nhãn tay: `NOT RUN: No hand labels at ...`, mã 2.

**Kiểm thử:** `tests/test_manual_eval.py` 15 test trên nhãn tay GIẢ do test sinh; toàn bộ 274 test pass trong khoảng 46 s.

**Bước 5: kết quả chạy lại và hội tụ (11/11, người chạy; Claude chỉ đọc kết quả, không chạy job huấn luyện).**

*Chạy lại bảng dạng bảng* (`runs/weak_baselines_35b_rerun`): 60 run (C4/C5 × logreg/xgboost × 4 bộ đặc trưng + majority + control nhãn xáo, 3 seed). `git_commit.txt` của thư mục và của cả 60 run là `d786e7c600f0…`, không có "-dirty". Mỗi run có đúng một `test_metrics.json`, có `model.pkl`, `fit_ids.json`, `run_info.json` (`exclude_annotated: true` ở cả 60). `compare --ref runs/weak_baselines_35a`: 62/62 dòng (54 model + 6 control nhãn xáo + 2 dòng chance) khớp ở mọi trường so sánh (val/test macro-F1, accuracy, confusion, best_epoch; mọi trường của dòng chance); không dòng nào thiếu; kết luận "xác nhận tái lập, không có thông tin mới". `compare` không ghi file nên Claude chạy lại nó để đọc kết quả; lệnh chỉ đọc hai `results.jsonl`, không đọc split nào. Hệ quả: các số dạng bảng của 3.5a giờ truy vết được về commit sạch `d786e7c`.

*Queue hội tụ* (`runs/stage35b_plan.json` tạo 17:41:33, plan `resample32 h64 e40`; `runs/stage35b_progress.csv`). Số trên nhãn weak, WEAK-LABEL ONLY, chỉ để chẩn đoán:

| job | trạng thái | epoch chạy | best epoch | dừng | best val_macro_f1_shuffled | test macro-F1 | s/epoch |
|---|---|---|---|---|---|---|---|
| `C5_lstm_resample32_h64_e40_s42` | done | 18 | 13 | sớm (patience 5) | 0,5866 | 0,5611 | ~2,0 |
| `C5_lstm_resample32_h64_e40_s43` | done | 28 | 23 | sớm (patience 5) | 0,6185 | 0,6002 | ~2,0 |
| `C5_lstm_resample32_h64_e40_s44` | done | 28 | 23 | sớm (patience 5) | 0,6091 | 0,5589 | ~2,0 |
| trung bình ± std (ddof=1) | | | | | 0,6047±0,0164 | 0,5734±0,0232 | |

- Không run nào chạm trần 40 và không run nào có best epoch sát epoch cuối: cả ba dừng đúng best + 5. Coi là hội tụ theo tiêu chí đã đăng ký.
- Mỗi run có đúng một `test_metrics.json`, `results.jsonl` có đúng 3 dòng (mỗi `job_id` một dòng), `git_commit.txt` = `d786e7c` (không "-dirty"), `run_info.json` có `exclude_annotated: true` và `class_names`, `fit_ids.json` có 8054 train / 1818 val, `best.pt` có sẵn (evaluator đọc `best.pt`).
- **s42 trùng hệt 3.5a:** `C5_lstm_resample32_h64_e20_s42` cũng dừng ở epoch 18, best 13, val 0,5866, test 0,5611. Huấn luyện tất định với cùng seed; với mô hình s42 thì đây là lần đọc test thứ hai, không đem lại thông tin mới.
- s43/s44 có best epoch 23, lớn hơn trần 20 của 3.5a (resample32 e20 3.5a: best 13/17/19): trần 20 epoch đã cắt sớm hai seed này. Không dùng chênh lệch test giữa e20 và e40 để chọn gì.

**Bước 6: quy tắc đồng thuận thấp.** Sửa đổi 1 của `docs/eval_preregistration.md`, commit riêng `9cb13f7` ("Docs: preregistered low-agreement rule"), trước khi sửa mã và trước khi có nhãn tay. `evaluate_on_manual.py --force-low-agreement`: mặc định vẫn từ chối Fleiss < 0,6 (mã 2); cờ chỉ bỏ kiểm tra ngưỡng, thiếu hoặc Fleiss không hữu hạn vẫn từ chối; mọi kiểm tra khác (định dạng, output mới, provenance, không chồng train/val) giữ nguyên. Khi Fleiss < ngưỡng: hai bảng in ra được kẹp giữa dòng `### LOW AGREEMENT…`, `metrics.csv`/`summary.csv`/`predictions.csv` có cột đầu `agreement_flag = LOW AGREEMENT`, mỗi mục `confusion.json` và `info.json` có `agreement_flag`, thêm `LOW_AGREEMENT.txt`. Kết quả chỉ để thăm dò và tính là lần chấm duy nhất trên bộ nhãn đó. Thêm 3 test (`tests/test_manual_eval.py`); toàn bộ 277 test pass trong 48 s.

## 4. Việc đang chặn 3.5

| # | Việc | Trạng thái |
|---|---|---|
| a | Nhóm chọn **một** gói gán tay duy nhất. Đề xuất: gói 3.4c (250 possession, 50 chung để tính kappa, riêng A/B/C 67/67/66) thay vì bảng 300 của Giai đoạn 2 | Chưa chọn |
| b | Chốt `docs/label_definitions.md` **trước khi** gán: phương án `isolation` (2,86% < 3%), pick-and-pop A/B, cách đo đường chuyền, có đổi luật theo Giai đoạn 2 không (hai bộ luật trùng 53,78%, n=939). Nếu đổi thì chạy lại `run_weak_labeler.py` và `export_annotation_pack.py` | Chưa chốt |
| c | Gán tay theo `docs/annotation_guide.md`. Không đưa `key.csv` cho người gán. Chỉ dùng nhãn tay khi kappa ≥ 0,6 trên 50 possession chung | **Chưa bắt đầu** |

*Mục "Vấn đề còn mở của Phase 3.1" (synthetic quá dễ, số test, egg-info, đặc trưng sanity check, test bổ sung, phân bố T): **ĐÃ GIẢI QUYẾT (88dcc67)**, 3.1 đã duyệt.*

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

0. 3.5a: xong (queue 12/12, bảng cuối ở mục 3.5a), chờ duyệt. 3.5b-prep: xong, chờ duyệt (chạy lại bảng dạng bảng khớp 62/62; queue hội tụ 3/3 dừng sớm; cờ `--force-low-agreement`). Model M1–M6 đã sẵn sàng cho evaluator. Chưa bắt đầu 3.5b.
1. Nhóm giải quyết ba việc ở mục 4 theo thứ tự (a) → (b) → (c).
2. Nếu (b) đổi định nghĩa: chạy lại `run_weak_labeler.py` và `export_annotation_pack.py` trước khi phát gói.
3. Khi có nhãn tay và kappa ≥ 0,6: viết prompt Phase 3.5.
4. Khi có kết quả Stage 2: lưu vào `docs/stage2_findings.md` và giải quyết toàn bộ `TODO(STAGE2)`.
