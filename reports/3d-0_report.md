> **Báo cáo lịch sử, số chính thức ở numbers_registry.csv (v1.0-results).**

# Báo cáo 3d-0: nối play-by-play (chưa phân tích chiến thuật)

Trạng thái: **2a, 2b, 2c xong. Lần nối 1: CỔNG KHÔNG ĐẠT** (G1 38,9%, G3 2,78%; G2 60/60). **Lần nối 2 (Sửa đổi 2, khám phá): CỔNG VẪN KHÔNG ĐẠT** (G1 84,07% < 90%; G2 60/60 và G3 0,25% đạt). Dừng ở đây, không làm 3d-1. Không ghép chiến thuật với kết quả, không tính hiệu quả theo chiến thuật, không làm dashboard.

**Cập nhật 04/12/2026: lần nối 4 (cuối cùng, D39) KHÔNG ĐẠT, phần nối play-by-play ĐÓNG HẲN.** G1 92,93%, G2 60/60, G3 0,46%, G4a 93,15%, G4b 87,88% đạt; kiểm tra lệch chọn không đạt (isolation −13,63 điểm %). 4 lần nối, tốt nhất G1 = 92,93%. Chi tiết, kể cả chẩn đoán bước 1: `reports/3d-0_join4_report.md` (mục cuối báo cáo này chỉ tóm tắt).

## 2a. Lưu eventId cho từng possession

**Thay đổi** (`src/smartcoach/data/possession.py`, commit `46fb798`):
- Hàm mới `run_events(frames, run)`. Ghi vào mỗi dòng index:
  - `event_ids`: mọi eventId SportVU có cửa sổ [đầu, cuối] chồng lấn run, phân cách `;`.
  - `event_id_max_overlap`: event chồng lấn dài nhất.
  - `event_id_at_end`: event bao frame cuối của run; nếu nhiều event thì lấy event bắt đầu muộn nhất.
  - `frame_start`, `frame_end`, `timestamp_start_ms`, `timestamp_end_ms`.
- `meta` của mỗi possession thêm `event_ids`.
- Các trường này chỉ được ghi lại, sau mọi quyết định về ranh giới, đội, hướng và tensor; không bước nào sau đó đọc chúng.

**Vì sao lưu danh sách eventId:** event SportVU chồng lấn nhau (frame lặp trung bình 2,6 lần, 3.4a), nên một possession nằm trong nhiều event. Chọn event nào làm khóa nối là việc của 2c, kiểm chéo bằng hiệp, đồng hồ và đội.

**Regression test** (`scripts/regress_pipeline_events.py`):
- Chạy cùng script trên mã cũ (git worktree của `02f440a`) và mã mới, cả 60 trận. Mỗi lần khoảng 6 phút, chạy trực tiếp trong terminal.
- Kết quả `reports/3d0/regression_eventid.json`: **15040 run, 12089 possession dùng được, 100% trùng**. Các trường được so: `possession_id`, `frame_start/end`, hiệp, `game_clock_start/end`, `duration_s`, `offense_team`, hướng, lý do loại, T, `interp_ratio`, sha256 của quỹ đạo, `ball_z` và 21 đặc trưng, `player_ids`.
- Kiểm thêm với file đang dùng cho model: `data/real/possessions_index.csv` trùng 15040/15040 dòng trên mọi cột cũ; quỹ đạo trong `data/real/possessions_unlabeled.pkl` trùng 12089/12089.
- Bản dựng mới ở `data/real/events_v1/` (pkl, index có cột event, audit). File `data/real/` cũ **không bị ghi đè**.
- Possession dùng được nào cũng có ít nhất 1 eventId (trung vị 4, tối đa 14); không possession nào thiếu `event_id_at_end`.
- Unit test: `tests/test_real_pipeline.py::test_run_events_overlap_main_and_end`.

## 2b. Nguồn play-by-play

Chi tiết và lệnh: `scripts/fetch_pbp.md`.

| | Nguồn 1 (chính) | Nguồn 2 (dự phòng) |
|---|---|---|
| Nguồn | `sealneaward/nba-movement-data`, `data/events/<game_id>.csv`, commit `5c9ee6e` | stats.nba.com `playbyplayv2` qua `nba_api` |
| Cùng event number với SportVU | `EVENTNUM` (giả định, kiểm ở 2c) | `EVENTNUM` |
| Giấy phép | repo MIT; dữ liệu thuộc NBA.com (phi thương mại) | `nba_api` MIT; dữ liệu NBA.com |
| Dung lượng | khoảng 5 MB / 60 trận | tương đương; giới hạn tốc độ gọi |
| Rủi ro | chưa kiểm hết độ phủ 60 trận (lệnh ghi `_missing.txt`) | chưa xác minh v2 còn trả dữ liệu mùa 2015-16 |

Lưu ở `data/external/pbp/` (gitignore, có test). Không dùng hoopR/ESPN vì không có `EVENTNUM`.

## 2c. Nối possession ↔ play-by-play (03/12/2026)

**Truy vết:**

| Bước | Commit / file |
|---|---|
| Script tải PBP mà bạn đã chạy (lúc mở phiên nó chưa được commit) | `ef593b4` |
| Đăng ký trước: quy tắc, phép nối, kiểm tra, ngưỡng cổng | `16c0889`, `configs/3d_prereg.yaml` |
| Sửa đổi 1 (`run_points`), commit **trước** lần nối đầu tiên | `2aeba4f` |
| Code: `src/smartcoach/data/pbp.py`, `scripts/join_pbp_3d0.py`, `tests/test_pbp.py` | `0eb48a5` |
| Lần chạy duy nhất của phép nối, từ cây sạch `0eb48a5` | `outputs/3d0/join_run1/` (gitignore) |
| Chẩn đoán **post-hoc**, viết sau khi thấy cổng không đạt; không đổi quy tắc nào | `0eea030`, `scripts/diag_pbp_3d0.py`, chạy ra `outputs/3d0/diag_run1/` |
| Bảng thô đã chép vào repo | `reports/3d0/2c/`; sha256 của mọi file output ở `reports/3d0/2c/output_sha256.txt` |

Lệnh chạy lại:
- `python scripts/join_pbp_3d0.py --out outputs/3d0/<run>`, khoảng 200 s.
- `python scripts/diag_pbp_3d0.py --join outputs/3d0/<run> --out outputs/3d0/<diag>`.

### Đầu vào

**PBP:**
- sha256 khớp `_sha256.csv` ở 60/60 file.
- Tập file PBP trùng đúng 60 trận của manifest.
- Đội nhà/khách của PBP khớp manifest 60/60.
- `EVENTNUM` không trùng lặp trong trận nào.
- Đồng hồ không chạy ngược trong hiệp nào (0 lần).

**Trận `0021500503`:**
- Không có trong manifest, index hay `data/real`.
- Script quét theo byte 1123 file thuộc `data/real/`, `outputs/` và `runs/`; bỏ qua `outputs/3.5b/private` vì đó là nhãn người.
- Trận này chỉ xuất hiện trong 7 file của `runs/stage12_rerun/`. Đó là lần chạy lại notebook Giai đoạn 1–2 của nhóm ở 3.4d, không thuộc pipeline JSON.
- **Không bảng dẫn xuất nào của pipeline chứa trận này.** Chi tiết: `reports/3d0/2c/out_of_scope_0021500503.json`.

### Quy tắc (chi tiết ở `configs/3d_prereg.yaml`, mục `possession_rules`)

**Đơn vị PBP là "chance".** Một chance kết thúc khi có một trong các sự kiện sau:
- FG trúng (sau quả and-one, nếu có);
- FG trượt;
- quả FT cuối;
- mất bóng;
- mất quyền kiểm soát do lỗi hoặc nhảy tranh bóng;
- hết hiệp.

Rebound tấn công mở một chance mới của **cùng đội**. Các chance liên tiếp của một đội gộp thành `pbp_possession`.

**Cách tính điểm cho từng trường hợp biên:**

| Trường hợp | Tính cho đội | Ném phạt |
|---|---|---|
| And-one | đội ném | FG và FT cùng một chance |
| Ném 3 điểm bị phạm lỗi | đội ném | có, cả 3 quả |
| FT kỹ thuật | không possession nào | không; ghi vào quỹ `nonpossession_points` của đội ném, vẫn cộng khi so tỉ số |
| Flagrant / clear path | đội bị phạm lỗi | có; đội này vẫn giữ bóng |
| FT không gắn với chance (lỗi của đội đang cầm bóng khi đối thủ đã vào bonus) | chance của đội đang cầm bóng đóng lại với kết quả `foul_change`; chance mới của đội ném phạt | có |
| Lỗi tấn công | possession đổi ở dòng turnover; dòng lỗi trung tính | không |
| Hết giờ hiệp | chance đóng với `end_of_period` | điểm ghi trước còi vẫn tính |

**Gán run vào chance:**
- Sự kiện kết thúc của run phải thỏa cả ba điều kiện:
  - `EVENTNUM` nằm trong `event_ids` của run;
  - cùng hiệp;
  - đồng hồ PBP trừ `game_clock_end` nằm trong **[−1; +3] s**.
- Nếu không có sự kiện kết thúc: gán vào chance có khoảng đồng hồ chứa `game_clock_end` (`time_only`).
- Nếu cả hai cách đều không được: giữ run lại với cờ `unmatched`.

**Unit test:** `tests/test_pbp.py`, một trận giả có and-one, OREB/DREB, rebound bóng chết sau FT trượt, FT kỹ thuật, `foul_change`.

### Kết quả nối

| | Run dùng được (12089) | Mọi run (15040) |
|---|---|---|
| `ending` (khớp sự kiện kết thúc) | **4708 (38,9%)** | 6121 |
| `time_only` | 7381 | 8869 |
| `ending_no_chance` | 0 | 36 |
| `unmatched` | **0** | 14 |

- **Run `unmatched` theo trận** (mọi run; không run dùng được nào bị `unmatched`):
  - 3 run: `0021500273`.
  - 2 run mỗi trận: `0021500493`, `0021500498`.
  - 1 run mỗi trận: `0021500028`, `0021500047`, `0021500058`, `0021500071`, `0021500263`, `0021500272`, `0021500492`.
- **Mọi run dùng được đều có trường dẫn xuất** (lấy từ chance qua `ending` hoặc `time_only`):
  - chênh lệch tỉ số;
  - thời gian còn lại;
  - lỗi đội và trạng thái bonus;
  - điểm;
  - kiểu bắt đầu.
- **Kết quả theo sự kiện kết thúc** chỉ có cho 4708 run `ending`:
  - FG2: 810 trúng, 1060 trượt;
  - FG3: 295 trúng, 542 trượt;
  - mất bóng: 906;
  - bị phạm lỗi khi ném: 510;
  - lỗi khác: 481;
  - còn lại: 104.
- **Kiểu bắt đầu** (12089 run dùng được):

  | Kiểu | Số run |
  |---|---|
  | Sau rebound phòng thủ | 3644 |
  | Sau bị ghi điểm | 3580 |
  | Bóng chết giữa cùng một chance | 1517 |
  | Sau mất bóng | 1397 |
  | Sau ném phạt | 1010 |
  | Sau rebound tấn công | 770 |
  | Đầu hiệp | 161 |
  | Khác | 10 |

- Phòng thủ đang trong bonus: 2971 run.

### Kiểm tra bắt buộc

**1. Điểm theo đội, theo trận** (`reports/3d0/2c/team_points.csv`, 120 dòng):
- **Khớp chính xác 120/120 dòng (đội × trận), 60/60 trận. Không trận nào lệch.**
- 0 điểm bị gán sai đội, 0 điểm ghi lúc không có chance nào mở.
- **Hạn chế:** quy tắc `chance_team` cho bằng chứng thắng khi đội dự kiến khác đội của sự kiện kết thúc (đổi đội có 8 lần). Vì vậy kiểm tra này chủ yếu xác nhận phần đếm điểm:
  - FG 2/3;
  - FT trúng/trượt;
  - FT kỹ thuật;
  - and-one;
  - không sự kiện nào bị đếm hai lần hay bị bỏ sót.

  Nó **không** kiểm độc lập việc gán đội cho possession. Việc đó do kiểm tra 4 đảm nhận.
- **Độ phủ ở cấp run** (không có cổng): run dùng được mang 9244/12028 điểm (76,9%); mọi run mang 10490 (87,2%).

**2. Điểm theo hiệp** (`period_points.csv`): khớp **486/486** dòng (đội × hiệp × trận).

**3. Proxy "có cú ném" so với FGA trong PBP** (12089 run dùng được; FGA tìm bằng `event_ids` và đồng hồ):

| | Kết quả |
|---|---|
| TP / FP / FN / TN | 6061 / 3667 / 862 / 1499 |
| **Precision** | **0,623** |
| **Recall** | **0,875** |
| Chỉ trên 4708 run `ending` (chẩn đoán) | precision 0,911, recall 0,854 |

- 3366 trong 3667 FP rơi vào run `time_only`. Ở các trận lệch số (xem chẩn đoán), phép tra FGA dùng `event_ids` nên không tìm thấy FGA, dù cú ném vẫn có.
- Con số tổng vì vậy bị nhiễu bởi chính lỗi khóa nối. Proxy không được chỉnh.

**4. Đội tấn công:**
- Lệch ở **336/12089 = 2,78%**. Trung vị theo trận 2,34%; cao nhất 7,88%; 38/60 trận vượt 2%.
- Theo cách nối:
  - `ending`: 3,38%;
  - `time_only`: 2,40%.
- Theo `control_confidence`:
  - (0,6–0,7]: 7,8%;
  - (0,7–0,8]: 7,6%;
  - (0,8–0,9]: 3,7%;
  - (0,9–1]: 2,45%.
- Bảng theo trận: `per_game.csv` (cột `c4_*`).

**5. Nối chuỗi:**
- Xét 11847 cặp run dùng được liền kề.
- **Thời gian:** 359 vi phạm (đồng hồ của run sau lớn hơn run trước). Trung vị độ chồng 0,32 s, p90 0,66 s, tức là chồng nhẹ, không phải đảo thứ tự.
- **Đội:** 378 vi phạm. Chi tiết: `chain_violations.csv`.
- Ở cấp PBP, có 8 chance mà đội dự kiến khác đội của sự kiện kết thúc.

### Cổng chất lượng (ngưỡng đăng ký trước)

| Điều kiện | Ngưỡng | Số thô | Kết quả |
|---|---|---|---|
| G1: possession nối được với sự kiện kết thúc | ≥ 90% | 4708/12089 = **38,94%** | **KHÔNG ĐẠT** |
| G2: số trận mà cả hai đội khớp tỉ số cuối | ≥ 57/60 | **60/60** | ĐẠT (xem hạn chế ở kiểm tra 1) |
| G3: tỉ lệ possession lệch đội tấn công so với PBP | ≤ 2% | 336/12089 = **2,78%** | **KHÔNG ĐẠT** |

**Cổng 3d-0 không đạt. Dừng; không làm 3d-1.**

### Chẩn đoán vì sao G1 thấp (POST-HOC, viết sau khi thấy kết quả)

Không số nào dưới đây thay số của cổng. Nguồn: `reports/3d0/2c/diag_summary.json` và `clock_offset_per_game.csv`. Có hai nguyên nhân chồng lên nhau.

**1. Cửa sổ đồng hồ đăng ký trước bị sai hướng.**
- Tôi giả định sự kiện PBP xảy ra **trước** cuối run (cú ném rời tay trước khi chạm vành).
- Thực tế PBP thường ghi **muộn hơn** cuối run. Ở các run đã khớp, đồng hồ PBP trừ đồng hồ cuối run có trung vị **−0,31 s**, p5 −0,92. Phân phối này đã bị cửa sổ cắt ở mép −1, và phần lớn dồn về phía mép đó.
- Một phần tư số run dùng được có sự kiện gần nhất nằm ngoài mép −1 (xem phân vị bên dưới).
- Trên mọi run dùng được, độ lệch tới sự kiện gần nhất trong `event_ids` có phân vị: p25 −1,36; trung vị −0,47; p75 +4,38.

**2. `EVENTNUM` ≠ `eventId` SportVU ở một phần các trận.**
- Đây là giả định của 2b; nó chỉ được kiểm ở bước này.
- 16/60 trận có trung vị độ lệch \|·\| > 3 s (tới +28 s); 26/60 trận có IQR > 5 s.
- Ở các trận này, sự kiện có cùng số thứ tự nằm ở thời điểm khác hẳn.
- 2 trận khớp `ending` ở 0% (`0021500499`, `0021500502`); 3 trận khác ≤ 2% (`0021500262`, `0021500498`, `0021500028`).
- Tương quan giữa độ lệch trung vị của trận và tỉ lệ `ending`: −0,72.
- Hệ quả: khóa `game_id + eventId` mà bước này yêu cầu **không dùng được như khóa chính** ở các trận đó. `time_only` (chỉ dùng đồng hồ) vẫn gán được mọi run dùng được, nhưng chưa được kiểm định như khóa chính.

**Về G3:** 2,78% không phụ thuộc vào cách nối (`time_only` 2,40%, `ending` 3,38%). Tỉ lệ lệch cao gấp khoảng 3 lần ở `control_confidence` ≤ 0,8 (cách suy đội của pipeline: người gần bóng). Tôi không đổi ngưỡng confidence nào.

### `0021500494_0172` (từng bị rơi khỏi gói `stage3_input`)

**Có hai id trùng dạng nhưng là hai thứ khác nhau.**
- Id trong gói `stage3_input` là id Stage 1: Q3, đồng hồ 48,1, dài 5,24 s.
- Run pipeline mang cùng chuỗi id là một pha khác: Q3, 69,73 → 67,19, đã bị loại vì `no_frontcourt`. Theo PBP, pha này là FG2 trượt của đội nhà sau rebound tấn công, còn pipeline suy ra đội khách.
- Cửa sổ Stage 1 tương ứng với run pipeline `0021500494_0176` (dùng được, `time_only`, đội khớp PBP) và một phần nhỏ của `_0175` (bị loại vì `too_short`).
- Pha này **không** bị `unmatched` ở 2c.

**Vì sao gói `stage3_input` làm rơi pha này (nguyên nhân có khả năng cao nhất, chưa xác nhận vì không có code của nhóm):**
- Bảng raw có 33 pha `unclear`: 32 ở nửa A (dòng 1–150), 1 ở nửa B (dòng 151–300).
- `unclear_possessions.csv` có đúng 32 pha, cả 32 thuộc nửa A.
- Pha bị rơi là **pha `unclear` duy nhất của nửa B** (dòng dữ liệu 232).
- Pha này không có ô trống nào ngoài `note` (một pha `unclear` của nửa A cũng có `note` trống mà vẫn nằm trong file). Vì vậy nguyên nhân không phải lọc theo `note`.
- Khả năng cao nhất: danh sách `unclear` được dựng từ phần của người A. Cần nhóm xác nhận.

### Mục 5: file chiến thuật cấp đội (xlsx)

**Tìm thấy:** `docs/external/i TECH _ NBA 2015-16 Top8 offense defense tactics.xlsx` (đã track trong git).
- sha256 `4f2e8ce68db42292a71bf634c5491e0833fceac2e2bbb03ad952c8b0df8371a2`.
- Đây là file mà `docs/tactics_reference.md` (3.5a) ghi là nguồn.
- Không có file xlsx nào khác trong repo hay thư mục cha.

### Chờ bạn quyết (tôi không tự làm)

1. **Sửa đổi 2 của prereg trước khi chạy lại:**
   - cửa sổ đồng hồ đối xứng hoặc lệch về phía âm;
   - cách xử lý các trận có `EVENTNUM` lệch. Có hai hướng:
     - (a) bỏ yêu cầu `EVENTNUM ∈ event_ids` và nối chỉ bằng đồng hồ + hiệp + loại sự kiện;
     - (b) ước lượng độ dịch số thứ tự cho từng trận.

   Mọi lựa chọn đều được đưa ra **sau khi đã thấy** phân phối ở trên, nên kết quả mới phải ghi là lần chạy thứ hai và không phải đăng ký trước thuần túy.
2. **G3:** chấp nhận 2,78%, hay coi đây là lỗi suy đội của pipeline cần sửa trước 3d-1.
3. **G2:** có cần một phép kiểm độc lập cho việc gán đội ở cấp PBP không (ví dụ không cho bằng chứng thắng, mà đếm mọi chance có đội dự kiến khác đội của sự kiện kết thúc là lỗi).

## Lần nối 2 (Sửa đổi 2, 03/12/2026). KHÁM PHÁ

**Đây là lần nối thứ hai.** Phương pháp được chọn **sau khi đã thấy** kết quả lần nối 1, phân phối lệch đồng hồ và lỗi `EVENTNUM` ≠ `eventId`. Mọi số dưới đây thuộc loại **khám phá**, không phải kết quả đăng ký trước thuần túy. Ngưỡng cổng giữ nguyên (G1 ≥ 90%, G2 ≥ 57/60, G3 ≤ 2%).

**Truy vết:**

| Bước | Commit / file |
|---|---|
| Sửa đổi 2 vào prereg (v1.2, `join_v2`, `checks_v2`), commit **trước** khi chạy nối | `4f5d655`; sửa cú pháp YAML `fa700de` (D9) |
| Code: `find_ending_v2`, `offense_from_actor` (`src/smartcoach/data/pbp.py`), `scripts/join_pbp_3d0_v2.py`, 2 test mới trong `tests/test_pbp.py` (311 test đạt) | `6ebd6c7` |
| Lần chạy duy nhất, từ cây sạch `6ebd6c7`, 462,6 s | `outputs/3d0/join_run2/` (gitignore) |
| Bảng thô | `reports/3d0/2c_v2/`; sha256 của mọi file output ở `output_sha256.txt` |

Lệnh: `python scripts/join_pbp_3d0_v2.py --out outputs/3d0/<run>` (khoảng 8 phút).

### Phương pháp (chi tiết ở `configs/3d_prereg.yaml`, mục `join_v2`)

- **Khóa nối:** hiệp + đồng hồ + loại sự kiện kết thúc (cùng tập và thứ tự ưu tiên như v1.1; bỏ FT kỹ thuật). **Không dùng `EVENTNUM`/`event_ids`.** Không còn `time_only`.
- **Cửa sổ** (đồng hồ PBP − `game_clock_end`): **[−2,8; +1,4] s**, chọn **một lần**:
  - tập E = 34 trận có |trung vị lệch| ≤ 3 s và IQR ≤ 5 s trong `clock_offset_per_game.csv` (ngưỡng đã dùng ở chẩn đoán);
  - tâm = trung vị các trung vị của E = −0,7375; độ rộng điển hình = trung vị các IQR của E = 1,365;
  - cửa sổ = tâm ± 1,5 × độ rộng = [−2,785; 1,310], làm tròn ra ngoài 0,1 s. Script tính lại và dừng nếu khác prereg.
  - Không thử cửa sổ nào khác.
- **`ambiguous_match`:** ứng viên thuộc ≥ 2 chance, hoặc đội suy từ người thực hiện mâu thuẫn nhau. Không chọn. Nhiều ứng viên trong **cùng một** chance (ví dụ lỗi + ném phạt cùng giây) thì lấy theo thứ tự ưu tiên đã đăng ký (tất định, không ảnh hưởng đội).
- **Đội tấn công lấy từ PBP** (`offense_from_actor`): FG, FT thường, mất bóng → đội của người thực hiện; lỗi phòng thủ (cá nhân, ném, take, block, clear path, flagrant) → đội kia; lỗi tấn công → đội phạm lỗi; lỗi khác, timeout, hết hiệp → không xác định; vi phạm goaltending/đá bóng → đội kia; nhảy tranh bóng → đội giành được.
- **Loại khỏi phân tích hiệu quả:** `unmatched`, `ambiguous_match`, và `ending` mà không xác định được đội (`offense_unknown`).

### Kết quả nối (12089 run dùng được)

| | Số run | Tỉ lệ |
|---|---|---|
| `ending` | **10163** | **84,07%** |
| `ambiguous_match` | 894 | 7,40% |
| `unmatched` | 1032 | 8,54% |
| trong đó `ending` nhưng `offense_unknown` | 162 | |
| **Dùng được cho phân tích hiệu quả** | **10001** | 82,73% |

- Mọi run (15040): `ending` 12134, `ambiguous_match` 1376, `unmatched` 1530.
- Loại sự kiện kết thúc: FG trượt 4022, FG trúng 3194, lỗi 1497, mất bóng 1271, timeout 124, vi phạm 48, nhảy tranh bóng 7.
- Lệch đồng hồ của run `ending`: p5 −2,33; p25 −1,53; trung vị −0,84; p75 −0,32; p95 +0,23 s (cửa sổ cắt ở −2,8 và +1,4).
- Tỉ lệ `ending`: trong E 85,0%, ngoài E 82,7%. Khóa đồng hồ không còn phụ thuộc trận có `EVENTNUM` lệch như lần 1 (lần 1: 0% ở 2 trận). Theo trận: thấp nhất 57,4% (`0021500192`), trung vị 85,7%, cao nhất 92,0%; chỉ 6/60 trận ≥ 90%.

### Cổng chất lượng (ngưỡng không đổi)

| Điều kiện | Ngưỡng | Số thô | Kết quả |
|---|---|---|---|
| G1: possession nối được với sự kiện kết thúc | ≥ 90% | 10163/12089 = **84,07%** | **KHÔNG ĐẠT** |
| G2: số trận cả hai đội khớp tỉ số cuối | ≥ 57/60 | **60/60** (120/120 đội × trận, 486/486 đội × hiệp) | ĐẠT |
| G3: lệch đội tấn công, pipeline so với người thực hiện sự kiện kết thúc | ≤ 2% | 25/10001 = **0,25%** | ĐẠT |

**Cổng 3d-0 vẫn không đạt (G1). Dừng; không làm 3d-1.**

- **G2** không đổi so với lần 1, vì bộ dựng chance không đổi. Phủ điểm ở cấp run (không có cổng): run dùng được mang 8553/12028 điểm (71,1%), mọi run 9416 (78,3%); thấp hơn lần 1 vì bỏ `time_only`.
- **G3 chỉ đo trên 10001 run đã nối và biết đội.** 2088 run bị loại không được kiểm; nếu lỗi suy đội tập trung ở các run khó nối thì 0,25% đánh giá thấp lỗi thật. Không so trực tiếp được với 2,78% của lần 1 (lần 1 dùng đội của chance, kể cả `time_only`, trên 12089 run).

### Các phép kiểm thêm

**1. Phép kiểm độc lập đội tấn công** (bảng `per_game.csv` cột `g3_*`, danh sách run lệch `offense_mismatch_runs.csv`):
- Tổng: 25/10001 = 0,25%. 15/60 trận có ít nhất 1 run lệch; trung vị theo trận 0%; cao nhất 2,80% (`0021500192`, 3/107), là trận duy nhất > 2%.
- Theo loại sự kiện kết thúc: mất bóng 0,87% (11/1271); lỗi 0,27%; FG 0,12–0,13%; nhảy tranh bóng 1/7.
- Theo `control_confidence`: (0,6–0,7] 5,66%; (0,7–0,8] 1,66%; (0,8–0,9] 0,39%; (0,9–1] 0,13%. Chiều giống lần 1: lỗi suy đội của pipeline tập trung ở confidence thấp.
- Trong E 0,31%, ngoài E 0,17%.
- Nội bộ PBP: đội theo người thực hiện so với đội của chance khớp 10001/10001.

**2. Đối chiếu phụ: nối bằng đồng hồ so với nối bằng `eventId`** (34 trận E, 7028 run dùng được; `eventid_agreement.csv`):
- Nối `eventId` (quy tắc v1.1, cửa sổ [−1; 3]) cho `ending` ở 3703 run; nối đồng hồ ở 5976.
- 3340 run được cả hai nối: **95,81% cùng chance**.
- Cách nối đồng hồ xếp 3703 run `ending` của v1.1: cùng chance 3200, chance khác 140, `ambiguous_match` 311, `unmatched` 52.

**3. Possession bị loại theo trận** (`excluded_per_game.csv`, gồm `unmatched` + `ambiguous_match` + `offense_unknown`):
- Tỉ lệ loại theo trận: thấp nhất 8,7%; p25 13,1%; trung vị 16,0%; p75 19,1%; cao nhất 45,1%.
- Cao nhất: `0021500192` 45,1% (71 unmatched), `0021500042` 36,5%, `0021500007` 34,8%, `0021500494` 26,9%, `0021500017` 26,9%.
- Trong E 16,3%, ngoài E 18,6%. Việc loại **không đều giữa các trận**; phân tích hiệu quả theo trận hoặc theo đội phải tính tới điều này. `0021500042` là trận có shot clock null 27% (3.4b).

**4. Proxy "có cú ném"** (không chỉnh proxy; FGA của PBP tìm theo hiệp và đồng hồ [`game_clock_end` − 2,8; `game_clock_start` + 1,4], không dùng `event_ids`):

| | TP / FP / FN / TN | Precision | Recall |
|---|---|---|---|
| 12089 run dùng được | 9236 / 492 / 1269 / 1092 | **0,949** | **0,879** |
| Chỉ 10163 run `ending` (chẩn đoán) | 8000 / 271 / 1043 / 849 | 0,967 | 0,885 |

Lần 1 (0,623 / 0,875) bị nhiễu bởi khóa `event_ids`. Khoảng đồng hồ mở rộng có thể bắt cú ném của run liền kề, nên số này hơi lạc quan về recall.

**5. Nối chuỗi:** 11847 cặp; vi phạm thời gian 359 (không phụ thuộc phép nối, như lần 1); vi phạm đội 24 (lần 1: 378).

### Hạn chế

- Kết quả khám phá: phương pháp chọn sau khi thấy dữ liệu của lần 1.
- G3 điều kiện trên run đã nối và biết đội (xem trên); 2088 run không được kiểm đội.
- Quy tắc suy đội cho lỗi/vi phạm (`offense_from_actor`) là của tôi, không có trong yêu cầu; viết vào prereg trước khi chạy (D11).
- `unmatched` gồm cả run kết thúc không có sự kiện PBP (ví dụ bóng ra ngoài mà đội giữ bóng, shot clock reset); không tách được nếu không có nguồn khác.
- `0021500494_0172`: ghi nhận như ở lần 1; không điều tra thêm.

### Chờ bạn quyết

1. G1 84,07% < 90%: giữ ngưỡng và dừng 3d, hay quyết định khác. Tôi không đổi ngưỡng, không chạy cửa sổ khác.
2. Nếu đi tiếp: chấp nhận phân tích hiệu quả chỉ trên 10001 run `efficiency_eligible`, với tỉ lệ loại khác nhau theo trận (8,7–45,1%)?

## Lần nối 3 (Sửa đổi 3, prereg v1.4, 03/12/2026). KHÁM PHÁ. KIỂM CHỨNG KHÔNG ĐẠT, KHÔNG ÁP DỤNG

**Đây là lần nối thứ ba.** Quy tắc dừng của 3d-1 đã kích hoạt; người duyệt cho tiếp tục sau khi thấy kết quả (D14). Tie-break được chọn sau khi đã thấy 894 `ambiguous_match` và phân phối lệch chọn. Mọi số dưới đây là khám phá.

**Kết quả:** kiểm chứng ở 34 trận E cho độ chính xác **17,89% (22/123 run được giải)**, dưới ngưỡng 90%. Theo prereg: **không áp dụng** cho 60 trận, không tạo `runs_joined_v3`, không tính lại cổng, không chạy lại kiểm tra lệch chọn. Dừng.

**Truy vết:**

| Bước | Commit / file |
|---|---|
| Prereg v1.4 (`join_v3`, `analysis_3d1_v14`), D14, D15, dòng trạng thái CLAUDE.md; commit **trước** mọi code và lần chạy | `dc6ecec` |
| Code: `src/smartcoach/data/pbp_tiebreak.py`, `scripts/join_pbp_3d0_v3.py`, `tests/test_pbp_tiebreak.py` (7 test dữ liệu giả; 346 test đạt) | `1dc2d10` |
| Hiệu chỉnh (chỉ run `ending` nối đúng ở 34 trận E; không đọc run ambiguous nào), từ cây sạch `1dc2d10`, 344 s | `outputs/3d0/tiebreak_calib1/` |
| Ghi D_max, margin vào prereg **trước** kiểm chứng | `1133d15` |
| Kiểm chứng (một lần), từ cây sạch `1133d15`, 339 s | `outputs/3d0/tiebreak_valid1/` |
| Bảng thô (kèm `output_sha256.txt` của từng thư mục) | `reports/3d0/2c_v3/calib1/`, `reports/3d0/2c_v3/valid1/` |

Lệnh: `python scripts/join_pbp_3d0_v3.py calibrate|validate --out outputs/3d0/<dir>`; `apply --validation <validation.json> --out ...` **không chạy** (script từ chối khi kiểm chứng không đạt).

### Phương pháp (chi tiết `configs/3d_prereg.yaml`, mục `join_v3`)
- Chỉ áp cho run `ambiguous_match` của lần nối 2, cùng tập ứng viên (script kiểm số ứng viên và số chance khớp join_run2 ở từng run).
- Khoảng cách 2D từ PLAYER1 của từng ứng viên tới bóng ở frame cuối run (`frame_end − 1`; đồng hồ tracking khớp `game_clock_end`, đã kiểm).
- Chọn ứng viên gần nhất nếu d1 ≤ D_max và (d2 − d1) ≥ margin, d2 = ứng viên gần nhất cho kết quả khác (chance khác, hoặc đội khác). Ứng viên nào không có cầu thủ trong tracking (kể cả sự kiện cấp đội) → giữ `ambiguous_match` (D15).

### Hiệu chỉnh (34 trận E, run nối đúng = v2 `ending` và eventId v1.1 cùng chance)
| | Giá trị |
|---|---|
| Run nối đúng / có khoảng cách | 3200 / 3104 (96 không có: 57 timeout, 25 mất bóng, 14 khác) |
| Khoảng cách người thực hiện tới bóng: p10 / p50 / p90 / p95 (ft) | 2,18 / 12,25 / 30,58 / 33,86 |
| Chênh lệch gần nhất − gần thứ hai (10 cầu thủ): p25 / p50 / p75 (ft) | 0,80 / 1,86 / 3,51 |
| **D_max** (p90, làm tròn lên) | **30,6 ft** |
| **margin** (trung vị, làm tròn) | **1,9 ft** |

Trung vị 12,25 ft: ở frame cuối run, người thực hiện sự kiện kết thúc thường **không** ở gần bóng (ví dụ cú ném đã rời tay, bóng tới vành).

### Kiểm chứng (34 trận E, run dùng được, `ambiguous_match` ở lần 2 và có đáp án eventId)

| | Số thô |
|---|---|
| n | **311** (≥ 100: đủ để đo) |
| Được giải (resolved) | 123 (39,5%) |
| Đúng chance của eventId | **22/123 = 17,89%** |
| Giữ ambiguous: thiếu cầu thủ trong tracking | 135 |
| Giữ ambiguous: margin < 1,9 ft | 52 |
| Giữ ambiguous: d1 > 30,6 ft | 1 |

Theo số chance ứng viên: 2 chance: 290 run, giải 116, đúng 20; 3 chance: 18, giải 6, đúng 1; 1 chance (mâu thuẫn đội): 2, giải 1, đúng 1; 4 chance: 1, không giải.

| Điều kiện áp dụng | Ngưỡng | Kết quả |
|---|---|---|
| n run ambiguous có đáp án | ≥ 100 | 311, đạt |
| Độ chính xác trên run được giải | ≥ 90% | **17,89%, KHÔNG ĐẠT** |

**Mô tả thêm, POST-HOC, ngoài prereg** (không đổi kết luận; tính từ `reports/3d0/2c_v3/valid1/validation_runs.csv`, sha256 trong `output_sha256.txt` cùng thư mục; D17): trong 101 run chọn sai, 92 run chọn **chance ngay sau** đáp án, 5 chọn chance sau 2, 4 chọn chance trước. Trung vị d2 ở run chọn sai 21,2 ft so với 9,9 ft ở run chọn đúng. Đọc: ở frame cuối run, bóng thường đã ở gần người của sự kiện **kế tiếp** (người bắt bóng bật bảng, người nhận bóng sau mất bóng), còn người thực hiện sự kiện kết thúc đã ở xa. Quy tắc vì vậy lệch có hệ thống về chance sau; 17,89% thấp hơn cả đoán ngẫu nhiên giữa 2 chance. Tôi **không** thử biến thể nào (frame khác, đảo hướng) vì prereg cấm thử biến thể.

### Cổng, phần còn lại và lệch chọn

Không áp dụng tie-break, nên tập nối **không đổi so với lần nối 2**:
- G1 = 10163/12089 = 84,07%: **không đạt**. G2 60/60 và G3 25/10001 = 0,25%: đạt.
- Run dùng được còn `ambiguous_match` 894, `unmatched` 1032, `offense_unknown` 162.
- Tỉ lệ loại theo trận: min 8,7%, trung vị 16,0%, max 45,1%. Trận > 30%: `0021500192` 45,1%, `0021500042` 36,5%, `0021500007` 34,8% (`reports/3d0/2c_v2/excluded_per_game.csv`).
- Kiểm tra lệch chọn **không chạy lại** (không có tập mới). Kết quả còn hiệu lực là của 3d-1: isolation −7,29 điểm %, motion_offense +6,67, fast_break −1,96 (giữ − loại); quy tắc dừng vẫn kích hoạt.

### Chờ bạn quyết
1. Kiểm chứng không đạt, nên lần nối 3 không thay đổi gì. Theo kế hoạch ghi sẵn (`analysis_3d1_v14.if_g1_fails`): **không nối lần thứ tư**. Nếu đi tiếp thì IPW chỉ là một phép độ nhạy, và mọi kết quả gắn "tập con chọn lọc". Tuy nhiên kiểm tra lệch chọn của 3d-1 vẫn đang ở trạng thái DỪNG. Việc chạy mục 3 vẫn là quyết định của bạn.
2. Trạng thái 3d trong CLAUDE.md đã đổi thành: tiếp tục có điều kiện (D14), lần nối 3 dừng ở kiểm chứng.

## Lần nối 4 (Sửa đổi 4, prereg v1.5, 04/12/2026). KHÁM PHÁ. LẦN CUỐI, KHÔNG ĐẠT

Báo cáo đầy đủ ở `reports/3d-0_join4_report.md` (số ở đó nằm trong sổ số liệu). Tóm tắt:
- Chẩn đoán trước (`reports/3d0/diag4/`): 1926 run chưa nối của lần 2 = 894 mơ hồ (A0–A3) + 1032 `unmatched` (U0–U5). Lần 3 sai vì chọn chance **sau** (97/101).
- Quy tắc (chỉ cho run chưa nối): (i) mơ hồ → chance có sự kiện kết thúc sớm nhất; (ii) `unmatched` → cửa sổ dời theo lệch đồng hồ của trận × hiệp, không mở rộng.
- Kết quả: G1 11234/12089 = 92,93%, G2 60/60, G3 0,46%, G4a 93,15%, G4b 87,88%: đạt. **Lệch chọn: isolation −13,63 điểm % (giữ − loại), không đạt.**
- Theo prereg: đóng hẳn phần nối play-by-play; không có lần 5; không chạy 3d-1.
