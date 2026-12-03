> **Báo cáo lịch sử, số chính thức ở numbers_registry.csv (v1.0-results).**

# Báo cáo 3d-1: kiểm tra lệch chọn của phép nối PBP (KHÁM PHÁ, trên tập con có chọn lọc 10001/12089 run)

**Trạng thái: 3d DỪNG tại đây (người duyệt quyết định, 03/12/2026).** Không viết prereg v1.4, không chạy mục 3.

**Kết quả chính của 3d-1 là kiểm tra lệch chọn (mục 2).** Tập 10001 run nối được với PBP không đại diện cho 12089 run: chênh lệch ở `isolation` là −7,29 điểm phần trăm, vượt ngưỡng 5 đã đăng ký. Quy tắc dừng đã kích hoạt, nên không tính PPP theo chiến thuật, không chạy OLS hay độ nhạy, và không tạo `recommendations.json`. Phần hiệu quả theo chiến thuật được chuyển sang **Hướng phát triển**. Không có kết luận nào về hiệu quả chiến thuật.

## 0. Trạng thái cổng và định nghĩa

**Cổng 3d-0 (từ lần nối 2):**
- G1 = 84,07%: **KHÔNG ĐẠT**. Ngưỡng 90% không đổi.
- G2 = 60/60: đạt.
- G3 = 0,25%: đạt, nhưng chỉ đo trên tập đã nối và biết đội (10001 run).

Toàn bộ 3d-1 là **khám phá, trên tập con có chọn lọc (10001/12089 run)**. Người duyệt cho chạy dù G1 không đạt.

**Định nghĩa `ambiguous_match`** (prereg v1.2 `join_v2.match`; D9–D12): một run là `ambiguous_match` khi xảy ra một trong hai trường hợp:
- các sự kiện PBP ứng viên của run thuộc **từ hai chance trở lên**;
- đội tấn công suy từ người thực hiện các ứng viên (quy tắc `offense_from_actor`, bỏ qua ứng viên không xác định) **mâu thuẫn nhau**.

Không chọn ứng viên nào cho những run này. "Ứng viên" là mọi sự kiện PBP cùng hiệp, thuộc loại kết thúc (FG, FT không kỹ thuật, mất bóng, lỗi, vi phạm, timeout, nhảy tranh bóng, hết hiệp), có đồng hồ PBP − `game_clock_end` nằm trong [−2,8; +1,4] s.

Nhiều ứng viên trong **cùng một** chance thì lấy một cái theo thứ tự ưu tiên. Cách chọn này tất định và không ảnh hưởng đội. Con số 894/12089 phụ thuộc định nghĩa "nhiều ứng viên" mà tôi tự đặt (D11a).

## 1. Đăng ký trước

| Bước | Commit |
|---|---|
| Prereg v1.3, mục `analysis_3d1`, kèm D13. Commit **trước** khi tính PPP hay tạo `tactic_oof`. | `c3ba5ce` |
| Code cross-fitting và kiểm tra lệch chọn (`src/smartcoach/evaluation/tactic_ppp.py`, `scripts/crossfit_3d1.py`, `tests/test_tactic_ppp.py`; 318 test đạt) | `026acc7` |
| Lần chạy duy nhất, từ cây sạch `026acc7` | `outputs/3d/crossfit_run1/`, `outputs/3d/tactic_oof.parquet` (gitignore) |
| Bảng thô | `reports/3d1/`; sha256 ở `reports/3d1/output_sha256.txt` |

**D13:** prompt ghi bộ lọc, ô bối cảnh, họ Holm và MDE là "như bản đã đăng ký trước", nhưng các mục này chưa có ở đâu (lỗi ở phía người viết prompt). Định nghĩa trong v1.3 là đề xuất của tôi; người duyệt chấp nhận kèm 3 chỉnh sửa:
- thêm ô clutch: hiệp 4 hoặc hiệp phụ, còn ≤ 5 phút, chênh lệch tỉ số ≤ 5;
- ô clutch mặc định gắn `low_power`;
- ô clutch nằm ngoài họ Holm chính.

Họ chính có 6 cặp × 10 mức = 60 phép so sánh. Các trường thời gian còn lại và chênh lệch tỉ số đều có trong `runs_joined.csv`, nên giữ ô clutch.

Lệnh chạy lại: `python scripts/crossfit_3d1.py --out outputs/3d/<run>`, khoảng 1 phút. Script từ chối chạy khi `tactic_oof.parquet` đã có.

## 2. Cross-fitting và kiểm tra lệch chọn

### Cross-fitting (`fold_log.csv`)
- Mô hình: M4, tức xgboost all21 C5, học trên nhãn weak 3.4c, `model_xgboost.yaml` không đổi.
- Chia fold: GroupKFold 5 fold theo `game_id`, mỗi fold 12 trận. Cách chia cố định, không phụ thuộc seed.
- Early stopping cần tập val: ở fold k, val là các trận của fold (k+1) mod 5, train là 3 fold còn lại. Số run mỗi fold: train 6849–6980, val 2213–2373, dự đoán 2396–2425.
- 3 seed (42, 43, 44); xác suất lấy trung bình qua 3 seed.
- **Ép chọn chiến thuật** = argmax trên 4 lớp chiến thuật, bỏ `ambiguous`. Độ tin cậy = xác suất lớn nhất sau khi chuẩn hóa lại 4 lớp về tổng 1.
- 602 id loại bị bỏ khỏi train và val của **mọi** fold, nhưng vẫn nhận dự đoán ngoài fold.
- Hai phép kiểm chạy ở từng fold (`check_fold`) và có unit test riêng; cả hai đạt:
  1. không id loại nào nằm trong train/val;
  2. không trận nào vừa nằm trong train/val vừa nằm trong fold được dự đoán.
- Thời gian: 30,9 s cho 15 lần fit. `best_round` 121–297, chưa lần nào chạm trần 300.
- Kết quả: `outputs/3d/tactic_oof.parquet`, 12089 dòng, sha256 `8ad0243f…`.

**Lưu ý về tỉ lệ:** khi ép chọn, `isolation` chiếm 11,8% ở nhóm giữ, so với 2,6% nhãn weak rõ. Phần lớn possession mà luật weak để `ambiguous` bị ép vào một trong 4 lớp, nên tỉ lệ ép chọn không phải tỉ lệ chiến thuật thật.

### Kiểm tra lệch chọn: 10001 run giữ so với 2088 run loại

Nhóm loại gồm 1032 `unmatched`, 894 `ambiguous_match` và 162 `offense_unknown`.

**Phân bố chiến thuật ép chọn** (`selection_tactic_share.csv`, `selection_tactic_by_drop_kind.csv`):

| Nhóm | n | pick_and_roll | isolation | motion_offense | fast_break |
|---|---|---|---|---|---|
| giữ | 10001 | 4324 (43,24%) | 1182 (11,82%) | 3383 (33,83%) | 1112 (11,12%) |
| loại | 2088 | 849 (40,66%) | 399 (19,11%) | 567 (27,16%) | 273 (13,07%) |
| **chênh (giữ − loại), điểm %** | | +2,57 | **−7,29** | **+6,67** | −1,96 |
| loại: `unmatched` | 1032 | 38,76% | 20,45% | 28,59% | 12,21% |
| loại: `ambiguous_match` | 894 | 43,96% | 14,09% | 27,85% | 14,09% |
| loại: `offense_unknown` | 162 | 34,57% | 38,27% | 14,20% | 12,96% |

Ngưỡng "lệch đáng kể" là > 5 điểm %:
- **`isolation` vượt (−7,29)**, nên quy tắc dừng kích hoạt;
- `motion_offense` cũng vượt (+6,67), nhưng không thuộc quy tắc dừng;
- `fast_break` không vượt (−1,96).

**Bối cảnh** (`selection_time_cell.csv`, `selection_start_type.csv`, `selection_numeric.csv`):

| | giữ | loại |
|---|---|---|
| Hiệp 4 / hiệp phụ | 23,86% | 26,72% |
| Thời gian còn lại trong hiệp, trung vị (s) | 376,0 | 357,5 |
| `duration_s`, trung vị (p25–p75) | 11,88 (8,16–16,00) | 10,30 (6,64–14,73) |
| T, trung vị (frame) | 60 | 52 |
| `control_confidence`, trung vị | 0,979 | 0,981 |
| Độ tin cậy ép chọn, trung vị | 0,682 | 0,694 |
| Kiểu bắt đầu, chênh lệch tỉ số | đủ cho 10001 | chỉ có cho 162/2088 (`offense_unknown`); 1926 run không nối được thì không có trường PBP, nên **không so được** |

**Mô tả thêm, ngoài prereg** (chỉ để giải thích, không dùng cho quy tắc dừng). Tỉ lệ nhãn weak 3.4c ở hai nhóm:

| Nhóm | ambiguous | pick_and_roll | isolation | motion_offense | fast_break |
|---|---|---|---|---|---|
| giữ | 43,71% | 29,89% | 2,61% | 19,87% | 3,93% |
| loại | 51,15% | 23,42% | 4,07% | 16,04% | 5,32% |

Chênh `isolation` cùng chiều ở nhãn weak (−1,46 điểm %), nên không phải chỉ do model. Run bị loại ngắn hơn (trung vị T 52 so với 60) và có nhiều `ambiguous` hơn. Ép chọn khuếch đại chênh lệch này.

**Đọc kết quả:**
- Run bị loại thiên về các pha ngắn và khó nối, mà model gán nhiều `isolation` hơn.
- Nếu chỉ phân tích hiệu quả trên 10001 run giữ thì `isolation` bị đánh giá thiếu: 11,82% ở nhóm giữ, so với 13,08% (1581/12089) trên toàn bộ run và 19,11% ở nhóm loại.
- Nếu PPP của isolation ở run bị loại khác ở run giữ, so sánh isolation với chiến thuật khác sẽ bị lệch theo hướng không biết trước.
- Cách nối (chọn sau khi thấy dữ liệu lần 1) và việc ép chọn trên một model chỉ đạt macro-F1 0,49 đều góp phần, nhưng không tách được.

## 3. Phân tích

**Không làm, và 3d dừng tại đây.** Lý do: quy tắc dừng của mục 2, và người duyệt quyết định không đi tiếp. Chưa tính PPP theo chiến thuật nào, chưa mở `points` cùng với `tactic`. Bộ lọc possession không có tổ chức, OLS, sáu phép độ nhạy và `recommendations.json` đều chưa chạy. Prereg v1.3 giữ nguyên làm hồ sơ; không có v1.4. Xem **Hướng phát triển**.

## 4. Kết luận (kết quả chính của 3d-1)

Không có kết luận nào về chiến thuật và hiệu quả. Kết quả chính là kiểm tra lệch chọn:
- tập 10001 run nối được **không đại diện** cho 12089 run về phân bố chiến thuật ép chọn: `isolation` −7,29 điểm %, `motion_offense` +6,67 điểm %;
- nhóm bị loại gồm các run ngắn hơn (trung vị T 52 so với 60 frame);
- nhãn weak 3.4c lệch cùng chiều (isolation 4,07% ở nhóm loại so với 2,61% ở nhóm giữ), nên chênh lệch không chỉ do model.

Hệ quả: mọi phân tích hiệu quả chỉ trên 10001 run nối được sẽ đánh giá thiếu `isolation`, theo hướng không biết trước.

## Hạn chế (cho những gì đã làm)

- Khám phá: phép nối lần 2 chọn sau khi thấy dữ liệu; G1 không đạt; tỉ lệ loại theo trận không đều (8,7–45,1%).
- Chiến thuật là dự đoán của M4. M4 học trên nhãn weak và chỉ đạt macro-F1 0,49 trên nhãn người (3.5b, tạm thời). Ép chọn đưa possession mà luật để `ambiguous` vào một lớp, nên phân bố chiến thuật ở đây là phân bố của model, không phải của trận đấu.
- Kiểm tra bối cảnh chỉ so được thời gian, thời lượng, T và `control_confidence`. Kiểu bắt đầu và chênh lệch tỉ số không có cho 1926 run không nối được.
- 60 trận của một mùa (2015-16). PBP thuộc NBA.com (sử dụng phi thương mại).
- `0021500494_0172`: ghi nhận như ở 3d-0, không điều tra thêm.
- Không có phân tích nhân quả nào được làm hay đề xuất.
- **Run bị loại khác run giữ một cách có hệ thống.** Run bị loại ngắn hơn (trung vị T 52 so với 60 frame; `duration_s` 10,30 so với 11,88 s) và giàu `isolation` hơn (19,11% so với 11,82% khi ép chọn). Nhãn weak 3.4c lệch cùng chiều (isolation 4,07% so với 2,61%; `ambiguous` 51,15% so với 43,71%), nên lệch này không chỉ do model. Không có kiểu bắt đầu hay chênh lệch tỉ số cho 1926 run không nối được để kiểm tra thêm.
- **Xác suất ngoài fold đến từ model học trên 3/5 số trận.** Early stopping cần tập val tách theo trận, nên ở mỗi fold, 1 fold (12 trận) dùng làm val và chỉ 3 fold (36/60 trận) dùng để fit. Model OOF vì vậy học trên ít dữ liệu hơn một model fit trên 4/5 số trận, và phân bố chiến thuật ép chọn có thể khác phân bố của model đó.

## Quyết định

Người duyệt quyết định (03/12/2026): **dừng 3d tại đây.** Không viết prereg v1.4, không chạy mục 3. `paper/` được cập nhật chỉ với bảng lệch chọn (`paper/tables/table_3d1_selection.md`) và đoạn Hạn chế (`paper/limitations_3d1.md`).

`outputs/3d/tactic_oof.parquet` (12089 dòng, sha256 `8ad0243f…`, gitignore) được giữ làm đầu vào cho giai đoạn 4 (dashboard). Dashboard chỉ hiển thị chiến thuật nhận diện và xác suất, không hiển thị PPP hay "đề xuất tối ưu".

## Hướng phát triển: hiệu quả theo chiến thuật

Phần này **chưa làm**. Nếu làm sau này, mọi hướng dưới đây đều được chọn sau khi đã thấy kết quả kiểm tra lệch chọn, nên phải viết thành sửa đổi prereg mới và kết quả vẫn là khám phá.

1. **Sửa phép nối trước.** Chỉ tính hiệu quả khi tỉ lệ nối đạt cổng G1 (≥ 90%) và kiểm tra lệch chọn không vượt ngưỡng. Nguồn có thể giúp: PBP có tọa độ hoặc thời điểm chính xác hơn, hoặc nối theo chuỗi sự kiện thay vì từng run.
2. **Cân lại nhóm giữ.** Dùng trọng số nghịch đảo xác suất được giữ (ví dụ theo trận × T × chiến thuật), rồi kiểm tra lệch chọn sau khi cân.
3. **Nhãn chiến thuật tốt hơn.** M4 chỉ đạt macro-F1 0,49 trên nhãn người (tạm thời). Ép chọn đưa possession `ambiguous` vào một lớp. Một model tốt hơn, hoặc chỉ dùng possession có độ tin cậy cao, sẽ cho PPP có ý nghĩa hơn.
4. **OOF trên 4/5 số trận.** Chọn số vòng boosting cố định (ví dụ từ trung vị `best_round` của 3d-1) để mỗi fold fit trên 4 fold, không cần fold val riêng.
5. **Các phương án đã cân nhắc và không chọn:** (a) chạy mục 3 kèm cờ lệch chọn trên mọi so sánh có isolation; (b) bỏ isolation khỏi họ so sánh, nhưng cách này không xử lý được lệch `motion_offense` (+6,67 điểm %).

Mọi hướng trên vẫn chỉ cho kết quả tương quan, không cho kết luận nhân quả về chiến thuật nào "tốt hơn".
