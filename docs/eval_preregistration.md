# Đăng ký trước: đánh giá trên nhãn tay (Phase 3.5b)

*Viết và commit ngày 11/11/2026, TRƯỚC khi có bất kỳ nhãn tay nào. Lúc commit: chưa có file `manual_labels.csv`, chưa ai gán tay, nhóm chưa chọn gói gán tay. Mọi thay đổi sau commit này phải ghi thành mục "Sửa đổi" có ngày và lý do, và phải nói rõ đã thấy nhãn tay hay chưa.*

## 1. Tập đánh giá

Nhóm **chưa chốt** gói gán tay. Đăng ký cả hai phương án; khi nhóm chọn, chỉ phương án được chọn được chạy, phương án kia không chạy.

| | Phương án P1: gói 3.4c | Phương án P2: bảng 300 Giai đoạn 2, ẩn nhãn gợi ý |
|---|---|---|
| Nguồn | `data/real/annotation/` (`sheet_A/B/C.csv`, `key.csv`) | bảng 300 của Giai đoạn 2, bỏ cột `suggested_tactic`, `top_score`, `margin`, `needs_manual_review` và `game_id` trước khi phát |
| Số possession | 250 (50 chung cho 3 người, riêng 67/67/66) | 300 hàng Stage 1; chỉ hàng khớp possession pipeline với IoU ≥ 0,5 (đối chiếu 3.4d) được chấm |
| Nhập nhãn | `scripts/import_annotations.py` → `manual_labels.csv`, `agreement.json` | chưa có bộ nhập; phải viết bộ nhập ra **cùng định dạng** `manual_labels.csv`/`agreement.json` trước khi gán, và cập nhật tài liệu này |
| Trọng số chọn mẫu | có (mục 5) | không: cách Giai đoạn 2 chọn 300 hàng không được ghi lại, nên chỉ báo số chưa trọng số |

Điều kiện dùng nhãn tay (cả hai phương án): Fleiss' kappa trên phần gán chung ≥ 0,6 (`configs/eval_manual.yaml`: `kappa_min`). Dưới ngưỡng thì **không** chạy đánh giá; không đổi ngưỡng sau khi thấy kappa.

Possession đã đưa đi gán (cả P1 và P2) đã bị loại khỏi train/val/test của mọi model dưới đây (`exclude_annotated: true` trong `configs/weak_baseline.yaml`). Evaluator kiểm tra lại điều này cho từng run và từ chối chạy nếu có possession gán tay nằm trong train hoặc val của model.

## 2. Mô hình đánh giá (danh sách đóng)

Tất cả ở chế độ C5 (4 lớp + `ambiguous`), seed 42/43/44 nếu là model học. **Không thêm model nào sau khi thấy nhãn tay.**

| # | Tên | Nguồn dự đoán |
|---|---|---|
| M1 | majority | `runs/weak_baselines_35b_rerun/runs/C5_majority_all21_s{seed}/model.pkl` |
| M2 | T-only (XGBoost) | `.../C5_xgboost_T_only_s{seed}/model.pkl` |
| M3 | luật weak áp dụng trực tiếp | cột `label` của `data/real/weak_labels.csv` (luật 3.4c, không huấn luyện) |
| M4 | XGBoost all21 | `.../C5_xgboost_all21_s{seed}/model.pkl` |
| M5 | XGBoost noncircular7 | `.../C5_xgboost_noncircular7_s{seed}/model.pkl` |
| M6 | LSTM time-normalized | `runs/stage35b_convergence/runs/C5_lstm_resample32_h64_e40_s{seed}/best.pt`: resample 32 bước, hidden 64, tối đa 40 epoch, early stopping patience 5 theo `val_macro_f1_shuffled` |

M1, M2, M4, M5 lấy từ lần chạy lại bảng dạng bảng từ commit sạch (Bước 3 của 3.5b-prep), có `git_commit.txt` không "-dirty". M6 lấy từ queue hội tụ (Bước 2). Các run 3.5a cũ (không có `model.pkl`, lstm e8/e20) không được chấm trên nhãn tay. Nếu M6 có best epoch = 40 (chưa hội tụ) thì vẫn chấm, nhưng ghi rõ, và không chạy thêm epoch sau khi thấy nhãn tay.

## 3. Chỉ số

Nhãn tay hợp lệ: `pick_and_roll`, `isolation`, `motion_offense`, `fast_break`, `other`.

**Chỉ số chính.** Macro-F1 trên 4 lớp (`pick_and_roll`, `isolation`, `motion_offense`, `fast_break`), tính trên possession có nhãn tay thuộc 4 lớp đó. Dự đoán `ambiguous` trên các possession này tính là sai (giảm recall của lớp thật), không bị loại.

**Chỉ số phụ.**
- Macro-F1 5 lớp với ánh xạ `other` (nhãn tay) ↔ `ambiguous` (dự đoán) thành một lớp chung. **Hai khái niệm KHÔNG tương đương:** `ambiguous` = không luật weak nào kích hoạt (hoặc margin/hòa), là tính chất của luật; `other` = người gán thấy possession không thuộc loại nào trong 4 loại, là đánh giá của người. Ánh xạ chỉ để có một con số so sánh, không được diễn giải là model "nhận ra" `other`.
- Accuracy (4 lớp và 5 lớp).
- Precision, recall, F1 từng lớp; confusion matrix (hàng = nhãn tay, cột = dự đoán).
- Cohen's kappa model–người (5 lớp đã ánh xạ, trên toàn bộ possession có nhãn tay), đặt cạnh kappa người–người (Cohen từng cặp và Fleiss trên phần gán chung, từ `agreement.json`).
- Tỉ lệ `other` trong nhãn tay.

Model có seed: báo từng seed và trung bình ± độ lệch chuẩn mẫu (ddof=1) qua 3 seed. Không ghép các seed thành ensemble.

## 4. Khoảng tin cậy

Bootstrap percentile 95%, 2000 lần lặp, seed cố định trong `configs/eval_manual.yaml`. Báo **cả hai**:
- theo possession: lấy lại possession có hoàn lại;
- theo trận (cụm): lấy lại `game_id` có hoàn lại, mỗi trận được chọn mang theo toàn bộ possession của nó.

Lần lặp nào thiếu hẳn một lớp trong nhãn thật vẫn được tính (F1 lớp đó = 0, như cách tính macro-F1 ở 3.2); số lần lặp như vậy được báo kèm.

## 5. Lệch mẫu và trọng số

P1 **không đại diện** cho phân bố possession: mẫu phân tầng theo trận rồi theo nhóm T, sau đó **31/250 possession được hoán đổi theo nhãn weak** để đạt sàn ≥ 20% `ambiguous` và ≥ 20 possession mỗi lớp, trần 50% mỗi nhãn. Vì vậy:
- Số chính là **số chưa trọng số** trên mẫu như đã chọn.
- Kèm số **có trọng số hậu phân tầng**: ô = (nhãn weak, nhóm T) lấy từ `key.csv` (`weak_label`, `T_bin`); trọng số mỗi possession = (số possession trong ô ở toàn bộ 12089 possession dùng được) / (số possession có nhãn tay trong ô). Đây là xấp xỉ: xác suất chọn chính xác không tính được vì bước hoán đổi phụ thuộc vào thứ tự lặp; ô (nhãn weak, T) được chọn vì cả phân tầng T và hoán đổi đều chỉ phụ thuộc vào hai biến này (cộng với trận). Ô của tổng thể không có possession nào trong mẫu thì không được đại diện; tỉ lệ possession tổng thể nằm ở các ô đó được báo kèm.
- Bootstrap cho số có trọng số dùng cùng trọng số, không tính lại trọng số trong từng lần lặp.

P2: chỉ số chưa trọng số; ghi rõ mẫu không biết cách chọn.

## 6. Phân tích nhạy cảm

1. Chỉ possession thuộc các trận val/test (split theo trận, seed 42: 9 + 9 trận); báo n. Lý do: possession gán tay ở trận train đã bị loại khỏi train, nhưng model đã thấy các possession khác cùng trận.
2. Loại possession có bất đồng giữa người gán (`unanimous = False` trong `manual_labels.csv`; chỉ có ở phần gán chung).

Mỗi phân tích nhạy cảm báo đủ chỉ số chính, chỉ số phụ và hai loại CI như mục 3–4.

## 7. Quy tắc

- Không chọn model, ngưỡng, epoch, số vòng boosting, cách ánh xạ hay tập con bằng nhãn tay. Mọi lựa chọn đã chốt ở trên hoặc chọn theo val nhãn weak trước khi có nhãn tay.
- Nhãn tay chỉ dùng để đánh giá **một lần cho mỗi model**. `scripts/evaluate_on_manual.py` từ chối ghi đè thư mục kết quả đã có.
- Không sửa luật weak, `labeling.yaml`, `label_definitions.md` sau khi thấy nhãn tay rồi chấm lại trên cùng tập nhãn tay đó.
- Báo mọi model trong danh sách mục 2, kể cả khi kết quả xấu; không bỏ model nào khỏi bảng.
- Mọi số trên nhãn weak (3.5a) vẫn ghi WEAK-LABEL ONLY; chỉ số ở đây là số trên nhãn tay và phải ghi rõ phương án (P1/P2), n, và mẫu không đại diện.

## Sửa đổi

### Sửa đổi 1 (11/11/2026): quy tắc khi đồng thuận thấp

*Ghi TRƯỚC khi có nhãn tay: lúc sửa, `data/real/annotation/` chưa có `manual_labels.csv` hay `agreement.json`, chưa ai gán tay, chưa ai biết Fleiss kappa. Không đổi mục 1–7 ở trên.*

Lý do: nếu Fleiss < 0,6, nhóm vẫn có thể cần xem model khớp nhãn tay đến đâu để quyết định gán lại hay sửa định nghĩa nhãn. Không có quy tắc đăng ký trước thì đó sẽ là phân tích tùy tiện sau khi thấy kappa.

1. **Mặc định không đổi.** Fleiss < `kappa_min` (0,6) hoặc thiếu Fleiss thì `scripts/evaluate_on_manual.py` từ chối chạy (mã 2), như mục 1. Ngưỡng 0,6 không đổi.
2. **Cờ `--force-low-agreement`** chỉ bỏ qua kiểm tra ngưỡng Fleiss. Mọi kiểm tra khác vẫn giữ: định dạng nhãn tay, phải có giá trị Fleiss (thiếu hoặc không hữu hạn thì vẫn từ chối), thư mục output phải mới, provenance của từng run, không có possession gán tay trong train/val.
3. **Đánh dấu.** Khi dùng cờ và Fleiss < `kappa_min`, mọi bảng in ra màn hình và mọi file kết quả (`metrics.csv`, `summary.csv`, `predictions.csv`, `confusion.json`, `info.json`) mang nhãn `LOW AGREEMENT` kèm giá trị Fleiss và ngưỡng; thư mục output có thêm `LOW_AGREEMENT.txt`. Nếu dùng cờ mà Fleiss ≥ ngưỡng thì cờ không có tác dụng, kết quả không gắn nhãn.
4. **Diễn giải.** Kết quả `LOW AGREEMENT` chỉ là thăm dò: không phải kết quả chính, không đưa vào bài như độ chính xác nhận diện chiến thuật, không dùng để xếp hạng model hay chọn bất cứ thứ gì (mục 7 vẫn áp dụng). Khi trích dẫn phải nêu Fleiss, n phần gán chung và Cohen từng cặp.
5. **Một lần cho mỗi model.** Lần chạy có cờ tính là lần chấm duy nhất của mỗi model trên **bộ nhãn tay đó**. Nếu sau đó nhóm gán lại hoặc sửa định nghĩa nhãn để kappa đạt ngưỡng, bộ nhãn mới là một tập đánh giá mới: phải ghi một mục "Sửa đổi" mới, nói rõ nhóm đã thấy kết quả `LOW AGREEMENT` của model, và báo cả hai lần chấm; không được thay lần trước bằng lần sau.

### Sửa đổi 2 (02/12/2026): một người gán, bảng Stage 2 đã gán, model huấn luyện lại

*Viết sau khi đã thấy nhãn tay và báo cáo 3.5b-0; chưa thấy bất kỳ dự đoán nào của model trên nhãn tay.* Lúc viết đã thấy: nhãn tay của bảng `labeling_sheet_clean_v2-1.csv` (sha256 `4ce5814c…e467d489`), mọi bảng của `reports/3.5b-0_report.md`, và macro-F1 trên **test nhãn weak** của các model huấn luyện lại ở B0 (`reports/3.5b-B0/b0_check.md`). Chưa có model nào được gọi trên possession có nhãn tay. Mục 1–7 và Sửa đổi 1 giữ nguyên, trừ những điểm ghi dưới đây.

1. **Tập đánh giá: phương án P2, bảng đã gán.** Nhóm không dùng P1. Bảng được gán là một mẫu 300 khác bảng P2 nói tới ở mục 1 (trùng 101 id), và người gán **thấy** `suggested_tactic`, các `score_*`, `needs_manual_review` và `game_id`. **Đây là sai lệch so với đăng ký** (P2 đăng ký bảng ẩn gợi ý). Biện pháp:
   - Phân tích độ nhạy theo thứ tự dòng: E-careful (dòng 1–150) và E-fast (dòng 151–300), định nghĩa và id ở `configs/eval_sets_3.5b.yaml`. Báo đủ chỉ số chính, phụ và hai loại CI như mục 3–4.
   - Baseline `suggested_tactic` (nhãn gợi ý người gán đã thấy) được báo, nhưng mọi bảng ghi nó là **bị thổi phồng**, vì nhãn tay có thể bị neo vào chính gợi ý này. Không dùng nó làm mốc để kết luận model "tốt hơn/kém hơn luật Stage 2".
2. **E-main** = mọi possession của bảng đã gán khớp pipeline (hàm khớp 3.4d, IoU ≥ 0,5) và có nhãn tay khác `unclear`: n = 217 (pick_and_roll 39, isolation 40, motion_offense 85, fast_break 53), 9 trận, tập `E-all-matched` trong `configs/eval_sets_3.5b.yaml`. Không possession nào thuộc trận test; điều này được ghi, không sửa. **E-unseen** (n = 78) là phân tích độ nhạy. Trọng số: không có (như P2, mẫu cân bằng theo `suggested_tactic`, 75 mỗi lớp, không phản ánh phân phối thật).
3. **Model: M1–M6 huấn luyện lại (B0), không phải các run ở mục 2.** Lý do: danh sách loại của các run 3.5b-prep chỉ lấy bảng Stage 2 cũ, nên 148/229 possession khớp nằm trong train/val. B0 huấn luyện lại với danh sách loại = gói 3.4c ∪ bảng 3.4d ∪ bảng đã gán, giữ nguyên cấu hình, seed, split theo trận, trần epoch và patience (commit `c26daed`). Đây là sửa lỗi quy trình, không phải chọn cấu hình. Nguồn mới:
   - M1, M2, M4, M5: `runs/weak_baselines_35b_B0/runs/C5_<model>_<features>_s{seed}/model.pkl`.
   - M3: không đổi (luật weak, không huấn luyện).
   - M6: `runs/stage35b_B0_convergence/runs/C5_lstm_resample32_h64_e40_s{seed}/best.pt`.
   - sha256 từng checkpoint ở `reports/3.5b-B0/checkpoint_sha256.json`. Evaluator phải kiểm hash trước khi dự đoán.
   - **Checkpoint cũ của M1–M6 (`runs/weak_baselines_35b_rerun`, `runs/stage35b_convergence`) không được chạy trên nhãn tay**, kể cả trên E-unseen.
4. **Ngưỡng đồng thuận (thay điều kiện Fleiss ở mục 1 cho bộ nhãn này).** Chỉ có một người gán nên không có Fleiss. Evaluator có thêm chế độ `--single-annotator`: chạy được khi không có Fleiss, nhưng ghi cờ `single_annotator=true` vào mọi file output và tiêu đề mọi bảng in ra. **Không dùng `--force-low-agreement`** cho bộ nhãn này. Mọi kết quả mang nhãn **"tạm thời"** cho tới khi có Cohen kappa của gói mù 60 pha (`data/annotations/blind_pack_v1/`, người gán thứ hai chưa thấy bảng gốc). Nếu kappa đó < 0,6, bài báo ghi mọi kết quả trên bộ nhãn này là **khám phá**. Ngưỡng 0,6 không đổi sau khi thấy kappa. Chạy `--single-annotator` vẫn là lần chấm duy nhất của mỗi model × seed trên bộ nhãn này (mục 7, Sửa đổi 1 điểm 5).
5. **`unclear` xử lý đúng như `other`.** Cụ thể:
   - Chỉ số chính (macro-F1 4 lớp) và accuracy 4 lớp: possession có nhãn tay `unclear` **bị loại** (không thuộc 4 lớp), như `other`. Vì E-main đã bỏ `unclear`, phần này chỉ ảnh hưởng chỉ số phụ.
   - Chỉ số phụ 5 lớp: `unclear` (nhãn tay) ↔ `ambiguous` (dự đoán) gộp thành một lớp, với cùng cảnh báo hai khái niệm không tương đương. Chỉ số 5 lớp tính trên possession khớp kể cả `unclear` (n = 229).
   - Báo tỉ lệ `unclear` trong nhãn tay (12/229 possession khớp; 33/300 dòng).
6. **Gộp seed:** theo mục 3, không ghép seed thành ensemble, không bỏ phiếu đa số. Báo từng seed và mean ± sd (ddof=1).
7. **Phân tích khám phá, không đăng ký trước** (bảng riêng, tiêu đề "khám phá", không đưa vào bảng chính, không dùng để xếp hạng):
   - xgboost **circular14** (`runs/weak_baselines_35b_B0/runs/C5_xgboost_circular14_s{seed}/model.pkl`), để trả lời so sánh circular với noncircular. Phép so đã đăng ký vẫn là M4 all21 với M5 noncircular7.
   - **LSTM raw**: chỉ chấm nếu có run huấn luyện lại với danh sách loại B0. Run lstm raw của 3.5a dùng danh sách loại cũ, nên **không** được chấm. Nếu không có run mới thì ghi "không chấm".
   - Baseline `suggested_tactic` (điểm 1) và chance.
8. **Phân tích độ nhạy ở mục 6:**
   - (1) Chỉ trận val/test: E-main có 0 possession ở trận test. Chỉ còn tập con 2 trận val (0021500490, 0021500492), báo n.
   - (2) Loại bất đồng: không áp dụng được với một người gán. Không thay bằng phân tích nào khác ở đây.
9. **Giữ nguyên:** chỉ số chính, chỉ số phụ (trừ điểm 5), CI bootstrap 2000 lần theo possession và theo trận, seed bootstrap trong `configs/eval_manual.yaml`, mục 7.

### Sửa đổi 3 (03/12/2026): hai người gán chia đôi rồi rà chéo

*Viết sau khi thấy kết quả 3.5b; không thay đổi bất kỳ dự đoán hay metric nào đã khóa.* Lúc viết đã thấy: toàn bộ `reports/3.5b_report.md` (metric trên nhãn người của M1–M6, khám phá và tham khảo), và các bảng khám phá 3.5c (`scripts/analysis_35c.py`, tính từ 23 file dự đoán đã khóa).

1. **Thông tin mới về quy trình gán** (nhóm xác nhận 03/12/2026). Bảng 300 dòng (`labeling_sheet_clean_v2-1.csv`, sha256 `4ce5814c…e467d489`) được gán như sau:
   - Người A gán dòng 1–150, người B gán dòng 151–300 (theo `row_order`).
   - Sau đó mỗi người xem lại nửa của người kia.
   - Bảng nộp là bản cuối sau rà chéo. Không còn nhãn riêng của từng người trước khi rà.

   Vì vậy giả định "một người gán" của Sửa đổi 2 là sai.
2. **Cờ:** `single_annotator=true` đổi thành **`annotation=split_with_cross_review`**.
   - Không possession nào có hai nhãn độc lập, nên **không tính được kappa** giữa A và B.
   - Các file đã khóa của 3.5b (`outputs/3.5b/preds/`, `outputs/3.5b/metrics/`) giữ nguyên byte và giữ cờ cũ, vì sửa chúng sẽ đổi hash. Mọi output mới mang cờ mới.
   - Tùy chọn `--single-annotator` của `scripts/evaluate_stage2_single.py` giữ tên để chạy lại được trên dự đoán đã khóa.
3. **Đổi tên tập con.** Id và hash trong `configs/eval_sets_3.5b.yaml` không đổi; khóa YAML giữ tên cũ để hash còn khớp.
   - E-careful → **E-annA** (dòng 1–150, người A gán, B rà).
   - E-fast → **E-annB** (dòng 151–300, người B gán, A rà).
4. **Diễn giải A4** (`reports/3.5b-0_report.md`): mọi diễn giải "neo nhãn theo thứ tự" hay "mệt mỏi ở nửa sau" đổi thành **"khác biệt giữa hai người gán"**.
   - OR 2,03 (CI Wald 1,10–3,73, p 0,022) giữ nguyên số.
   - Hai nửa khác nhau cả về người gán lẫn vị trí dòng, nên không tách được hai giải thích.
   - Việc cả hai người thấy `suggested_tactic` vẫn đúng: baseline `suggested_tactic` vẫn bị thổi phồng.
5. **Tạm thời:** mọi kết quả trên bộ nhãn này vẫn là "tạm thời" cho tới khi có nhãn gói mù 60 pha (`data/annotations/blind_pack_v1/`) do **một người ngoài A và B** gán.
   - Kappa tính giữa người đó và bảng nộp (bản sau rà chéo).
   - Ngưỡng 0,6 và hệ quả "khám phá" của Sửa đổi 2 điểm 4 giữ nguyên.
   - Gói mù giữ nguyên (cùng 60 pha, cùng sheet). Chỉ thêm vào `HUONG_DAN.md` dòng "người gán không được là A hoặc B".
6. **Phân tích độ nhạy "làm sạch nhãn" (v2), đăng ký trước khi có nhãn v2:**
   - **Chọn pha** bằng tiêu chí mô tả `ball_x_start > 70` và `duration_sec < 6,5` trên bảng raw. Có 36 dòng: 19 ở nửa A (17 `unclear`), 17 ở nửa B (0 `unclear`, 13 `isolation`).
   - Tiêu chí chỉ dùng để chọn pha cần xem lại. Không dùng làm nhãn, không đưa vào model.
   - **Gán lại:** A và B gán lại 36 pha trong cùng một buổi, trên gói `data/annotations/review_v2/` (id mới, hình quỹ đạo, thời lượng; không nhãn cũ, không gợi ý, không dự đoán). Quy tắc: putback / bóng bật bảng / bóng chết / ném phạt / ném biên → `unclear`; còn lại gán theo hành động tạo cú dứt điểm.
   - **`labels_v2`** = v1 thay 36 dòng này. Ghi log từng thay đổi.
   - **Tính lại** trên E-main-v2, E-annA-v2, E-annB-v2 từ 23 file dự đoán đã khóa; không gọi model. Tập v2 = possession khớp pipeline có nhãn v2 thuộc 4 lớp.
   - Báo đủ chỉ số như E-main, nêu riêng F1 isolation và M4 − M3 (bootstrap ghép cặp theo trận).
   - **v1 vẫn là kết quả chính.**
   - Chỉ 11/36 pha khớp pipeline (7 trong E-main: 1 ở E-annA, 6 ở E-annB), nên v2 chỉ có thể đổi tối đa 11 dòng của tập đánh giá.
7. **3.5c** (tách `ambiguous`, khoảng cách all21 − noncircular7 theo nửa bảng, đảo hạng giữa test weak và nhãn người) là **khám phá, thiết kế sau khi thấy kết quả 3.5b**. Không thay kết quả đăng ký nào.
8. **Giữ nguyên:** mục 1–7, Sửa đổi 1, Sửa đổi 2 (trừ điểm 4 về cờ và kappa, và tên tập con ở điểm 1).
