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
