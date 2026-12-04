# Việc muốn sửa nhưng KHÔNG làm (do đã thấy nhãn tay)

Quy tắc 3.5b: không dùng nhãn tay để chọn ngưỡng, đặc trưng, epoch, seed, model; không sửa weak labeler hay detector screen dựa trên nhãn tay. Mỗi mục dưới đây chỉ ghi lại, chờ nhóm quyết định. Mục nào được làm phải tạo tập đánh giá mới hoặc ghi "Sửa đổi" trong `docs/eval_preregistration.md`.

## Ghi ngày 02/12/2026 (3.5b-0)

1. **Danh sách loại possession gán tay trỏ tới bảng Stage 2 cũ.** `configs/weak_baseline.yaml` → `annotated_sources.stage2_sheet` = `runs/stage12_rerun/stage2_work/stage2_output/labeling_sheet.csv` (mẫu 300 do 3.4d chạy lại), không phải bảng nhóm đã gán (`labeling_sheet_clean_v2-1.csv`, mẫu 300 khác, trùng 101 id). Hậu quả: 148/229 possession đã gán và khớp pipeline nằm trong train (116) hoặc val (32) của mọi model M1–M6. Sửa danh sách thì phải huấn luyện lại toàn bộ model, tức là quyết định của nhóm (đọc test lần nữa, xem `reports/test_reads_log.md`).
2. **Trận `0021500503` không có trong 60 trận của pipeline** (không ở `docs/real_games_manifest.csv`, cũng không ở danh sách bị loại). 33 dòng gán tay của trận này không khớp được. Thêm trận vào pipeline là việc của 3.4b/3.4c, không làm ở đây.
3. **Bộ gắn thẻ ghi chú (A6) bắt thiếu lỗi cắt possession.** Các ghi chú như "bóng gần như đứng yên", "bóng bắt đầu cách rổ ~14 ft", "không thấy hành động kết thúc" không khớp từ khóa nào. Không mở rộng từ khóa sau khi đã xem kết quả; nếu cần, gắn thẻ tay toàn bộ 109 ghi chú. **Cập nhật B0:** người duyệt cho phép mở rộng (thống kê mô tả). Bộ gắn thẻ v2 (`NOTE_TAGS`, v1 giữ ở `NOTE_TAGS_V1`) phủ 5 ghi chú bị sót. Trên 15 ghi chú mới (seed 20261203), 7/10 ghi chú cần gắn có thẻ: `reports/3.5b-B0/a6_coverage.md`.
4. **Detector screen của Stage 2** (`n_screens` cũ, `n_screens_new`): chỉ báo cáo bảng chéo ở `reports/3.5b-0/tables.md`, không chỉnh.
5. **Gói mù phân bố trận không đều** (4–10 pha/trận) vì phân tầng theo nhãn trước, trận sau. Không chọn lại sau khi đã xuất.

## Ghi ngày 02/12/2026 (3.5b B0)

6. **Mục 1 đã xử lý ở B0** (DUYỆT 3.5b-0): danh sách loại thêm `annotated_sources.stage2_sheet_labeled`, M1–M6 huấn luyện lại (`c26daed`), xem `reports/3.5b-B0/b0_check.md`.
7. **Hạn chế: shot clock.** Gói `stage3_input` của nhóm đánh dấu `shot_clock_start/end/used/off` là không đáng tin. Không model nào trong M1–M6 dùng các cột này: đặc trưng tính từ quỹ đạo (`features.yaml`), M2 chỉ dùng T, luật weak 3.4c (M3) không đọc clock, `RealPossessionDataset` không đọc `meta`, `context=None`. **Nhưng** pipeline JSON cắt possession bằng shot clock thô của JSON (lọc trung vị, `configs/possession.yaml`), nên ranh giới possession, T và mọi đặc trưng phụ thuộc gián tiếp vào shot clock. Ghi vào mục Hạn chế của bài; không sửa.
8. **Gói `stage3_input` làm rơi một possession:** `train_labeled.csv` (267) + `unclear_possessions.csv` (32) = 299, thiếu `0021500494_0172` (nhãn raw `unclear`, không có khoảng trắng). Nguyên nhân chưa rõ, đã hỏi nhóm. Nguồn nhãn tay vẫn là file raw A1, không phải hai file này.

## Phần D (chỉ làm sau khi Phần B đã đóng băng dự đoán)

Manifest của nhóm đề xuất học có giám sát trên nhãn tay bằng GroupKFold theo `game_id`, báo macro-F1. Chưa làm. Điều kiện bắt đầu:
- File dự đoán của Phần B đã khóa (hash ghi vào log).
- Mọi số Phần D là tập đánh giá khác, báo riêng, không thay số Phần B.
- Cùng một người gán, 217–267 possession, 9–10 trận: GroupKFold có ít fold, CI rộng. Phải ghi số trận mỗi fold.
- Nhãn tay đã bị neo bởi `suggested_tactic` (Sửa đổi 2 điểm 1). Model học trên nhãn này có thể học lại luật gợi ý. Cần so với baseline `suggested_tactic` trên cùng fold.

## Ghi ngày 03/12/2026 (3.5b B–C, khảo sát 3d)

9. **Không có play-by-play, tỉ số, lỗi đội hay kết quả possession trên đĩa** (khảo sát ở `reports/3.5b_report.md` mục 7). Nguồn ngoài khả dĩ, **chưa tải gì**:
   - stats.nba.com `playbyplayv2` qua gói `nba_api`. Trường `EVENTNUM` thường khớp `eventId` của SportVU 2015-16.
   - hoopR (đã ghi trong nguồn dữ liệu của dự án): play-by-play NBA theo mùa.
   - Các repo cộng đồng ghép sẵn file event với log SportVU 2015-16. Cần kiểm tra giấy phép và độ khớp trước khi dùng.
10. **Pipeline không lưu `eventId` cho từng possession.** Muốn nối với play-by-play thì phải thêm cột này ở 3.4b, hoặc suy lại từ (quarter, game_clock).
11. **`find_last_shot` chỉ là proxy "có cú ném"**: 9726/12089 possession, chưa kiểm định, không phân biệt trúng/trượt.

## Ghi ngày 03/12/2026 (3.5c, 3d-0)

12. **Mục 10 đã xử lý ở 3d-0 (2a):** pipeline ghi `event_ids` (mọi eventId SportVU chồng lấn run), `event_id_max_overlap`, `event_id_at_end`, `frame_start/end`, `timestamp_start/end_ms` vào index; ranh giới không đổi (`reports/3d0/regression_eventid.json`: 15040 run, 12089 possession, 100% trùng). Bản dựng mới ở `data/real/events_v1/`; file `data/real/` cũ không bị ghi đè.
13. **Trước khi phân tích chiến thuật trên 60 trận (3d), cần bộ lọc "possession không có tổ chức"**: putback (bắt bật bảng tấn công rồi ném lại ngay), bóng chết, ném phạt, ném biên sát rổ. Định nghĩa bằng tiêu chí bóng rổ, ví dụ dựa trên sự kiện play-by-play (`EVENTMSGTYPE` ném phạt, bật bảng tấn công ngay trước cú ném) và thời lượng. **Ngưỡng cố định ghi trước** (commit riêng, trước khi chạy), không tinh chỉnh theo nhãn tay hay theo kết quả. Bối cảnh: 36 pha ngắn bắt đầu sát rổ được hai người gán xử lý khác nhau (A: 17/19 `unclear`; B: 13/17 `isolation`), xem `reports/3.5b_report.md` mục 10.
14. **3 pha review_v2 của trận 0021500503** không có dữ liệu Stage 1 chạy lại: 1 pha suy đội/hướng từ bóng (hình RHRAC có thể đảo màu), 2 pha hiệp phụ đồng hồ đứng nên không cắt được. Cả 3 nằm ngoài mọi tập đánh giá.
15. **Proxy "có cú ném" (`find_last_shot`)** sẽ được so với play-by-play ở 3d-0 (2c), chỉ báo precision/recall, không chỉnh proxy.
14. **Sửa đổi 2 cho phép nối PBP (3d-0) chờ bạn chọn:** cửa sổ đồng hồ và cách xử lý các trận có `EVENTNUM` lệch. Có hai hướng: chỉ nối bằng đồng hồ, hiệp và loại sự kiện; hoặc ước lượng độ dịch số thứ tự cho từng trận. Mọi lựa chọn đều có sau khi đã thấy phân phối, nên lần chạy sau ghi là lần thứ hai. Bộ lọc ở mục 13 phải đợi phép nối đạt cổng.

## Ghi ngày 04/12/2026 (SHAP M4, v1.2-results, khám phá)

Nguồn: `reports/shap_report.md`, bảng thô `reports/shap/`. Theo `configs/shap_plan.yaml`: không huấn luyện lại, không đổi siêu tham số, không chọn đặc trưng dựa trên SHAP. Các mục dưới đây chỉ ghi lại, chờ nhóm quyết định. E-main đã được dùng ở mục 3d của SHAP, nên mục nào được làm phải đánh giá trên tập mới, hoặc ghi rõ là khám phá.

16. **Định nghĩa weak của isolation bỏ sót isolation theo nhãn người.** Trên E-main, khoảng 32–34 pha isolation (tùy seed) bị M4 đoán sai; phần lớn (21–24 pha) bị đẩy sang `ambiguous`. Những pha đoán đúng là những pha có đủ dấu hiệu của luật `isolation.hold_share` và `isolation.far_share`: bóng chậm, ít tiến dọc sân, cầu thủ tấn công đứng xa nhau, ít đổi người gần bóng (`reports/shap_report.md` mục 5). Hướng xử lý: nhóm xem lại `docs/label_definitions.md` cho isolation, cùng lúc với quyết định đang treo về isolation 2,86% (3.4c). Không chỉnh ngưỡng theo các pha E-main này.
17. **motion_offense bị nhầm thành pick_and_roll vì hai proxy thô.** Chênh lệch SHAP lớn nhất ở `nearest_player_switches` (proxy số đường chuyền) và `offense_min_pair_distance_min` (proxy screen). Đây là đầu vào của luật `motion_offense.n_passes` và `pick_and_roll.max_screen_s`. Muốn cải thiện thì cần bộ đếm đường chuyền và bộ phát hiện screen thật, dựa trên sự kiện hoặc quỹ đạo. Việc này liên quan mục 4 (detector screen của Stage 2) và cần định nghĩa ghi trước, không chỉnh theo nhãn tay.
18. **Ghép tên đặc trưng với luật Stage 2 chưa chốt.** Không đặc trưng nào khớp tên chính xác, nên tỉ phần khớp chính xác bằng 0. 5 đặc trưng M4 thuộc 9 cặp "không chắc" (`UNCERTAIN_PAIRS` trong `scripts/analysis_35c.py`) mang 44,83% tổng |SHAP|, so với mức chia đều 23,81%. Hướng xử lý: nhóm xác nhận từng cặp có cùng định nghĩa hay không (công thức, đơn vị, cửa sổ thời gian). Cho tới khi đó, số 44,83% chỉ là cận trên, không phải mức trùng đã kiểm định.
19. **`ambiguous` gắn với possession ngắn.** Đầu ra `ambiguous` được đẩy lên chủ yếu bởi đường đi bóng ngắn (`ball_path_length`, tương quan 0,93 với T) và ít đổi người gần bóng. Đây là thêm một dấu hiệu của rò rỉ T (mục Rủi ro trong `CLAUDE.md`). Có thể làm: so SHAP của M4 với M2 (T-only), hoặc phân tầng SHAP theo nhóm T, trên test weak (không cần nhãn tay). Phải ghi trước như một phân tích khám phá.
20. **fast_break là lớp ít phụ thuộc luật nhất.** Trên test weak, circular14 chỉ mang 55,63% |SHAP| của đầu ra fast_break (thấp hơn mức chia đều 66,67%), và đặc trưng đứng đầu là `nearest_player_speed_max` (noncircular). `ball_longitudinal_displacement` có quan hệ không đơn điệu với SHAP (Spearman −0,06). Nếu viết về fast_break trong bài, chỉ mô tả hình dependence, không suy ra ngưỡng. Kiểm tra cấp đội K1 cho fast_break cũng không tái hiện (3.5a).
21. **Đặc trưng tương quan làm phần chia SHAP không ổn định về nghĩa.** Thứ hạng ổn định (Spearman giữa seed ≥ 0,9766; interventional so với path-dependent ≥ 0,9727), nhưng các đặc trưng cùng họ tương quan cao: `ball_path_length` với T, các biến `ball_speed_*`, các biến `offense_min_pair_distance_*`. SHAP so với gain chỉ đạt 0,80–0,88. Có thể làm: SHAP theo nhóm (cộng theo đầu vào luật trong `configs/labeling.yaml` mục `circularity`), để báo theo nhóm thay vì từng đặc trưng. Không dùng gain làm số chính trong bài.
22. **Chưa giải thích M6 (lstm).** Model chuỗi nhận quỹ đạo nên vẫn có thể tự tính lại luật, dù không có 14 đặc trưng circular. SHAP dạng cây không áp dụng được; nếu cần thì dùng integrated gradients hoặc occlusion theo cầu thủ/khung hình, với kế hoạch commit trước. Ngoài phạm vi v1.2.
23. **Đánh số trùng trong tài liệu này:** có hai mục "14" (phần 3.5c/3d-0). Không đánh số lại để không làm lệch các tham chiếu cũ; mục mới bắt đầu từ 16.
