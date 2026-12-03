# Báo cáo 3d-0: nối play-by-play (chưa phân tích chiến thuật)

Trạng thái: **2a, 2b, 2c xong. CỔNG 3d-0 KHÔNG ĐẠT** (G1 38,9% < 90%, G3 2,78% > 2%; G2 60/60 đạt). Dừng ở đây, không làm 3d-1. Không ghép chiến thuật với kết quả, không tính hiệu quả theo chiến thuật, không làm dashboard.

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
