# Sai lệch quy trình

Mỗi mục ghi: việc gì lệch, quy tắc nào bị lệch, hậu quả với số liệu, người duyệt quyết định gì.

## 3.5b (duyệt 03/12/2026: chấp nhận, kèm sửa)

Căn cứ chấp nhận chung: mỗi model × seed vẫn chỉ đọc nhãn người đúng một lần (`predict` một lần, commit `87176f9`, 23 file khóa, `reports/test_reads_log.md`).

| # | Sai lệch | Quy tắc bị lệch | Ảnh hưởng tới số | Xử lý |
|---|---|---|---|---|
| D1 | Queue lstm raw khám phá (`sequence_queue_35b_B0_raw`) chạy khoảng 37 phút. Ước lượng là 21 phút; máy chạy khoảng 25 s/epoch, trong khi 3.5a đo được 13–17 s. | Ngoại lệ 02/12: Claude chỉ chạy job ước lượng ≤ 30 phút. | Không có. Mỗi seed đọc test weak đúng một lần. | Chấp nhận. Từ 03/12: job ước lượng > 10 phút thì đưa lệnh cho người chạy (CLAUDE.md). |
| D2 | Cùng queue đó chạy ở chế độ nền. Lần đầu harness tự chuyển nền khi lệnh foreground chạm giới hạn 10 phút; lần sau Claude chủ động chạy nền. | Ngoại lệ 02/12: "queue trực tiếp trong terminal, không chạy nền". | Không có. | Chấp nhận. Quy tắc mới như D1. |
| D3 | Queue dừng một lần sau s42 vì cây bẩn (`require_clean_git`); Claude dùng `git stash` cất phần đang viết dở, rồi chạy tiếp s43/s44 từ đúng commit `1ad525c`. | Không có quy tắc cấm; ghi lại vì stash làm thay đổi cây làm việc trong lúc có job. | Không có: s43/s44 chưa bắt đầu khi queue dừng, nên không có lần đọc test dư. | Chấp nhận. |
| D4 | `score` chạy hai lần trên cùng 23 file dự đoán đã khóa. Lần đầu ghi `22999e2-dirty`, vì lấy trạng thái git **sau** khi tạo thư mục output, mà thư mục đó không nằm trong .gitignore. Đã sửa thứ tự rồi chạy lại từ commit sạch `5b9e762`; số giống hệt. | "Mỗi lần chấm ghi một dòng" (ghi ở báo cáo 3.5b mục 5, chưa ghi đủ vào log). | Không có: không gọi model, chỉ tính lại metric từ dự đoán đã khóa. | Chấp nhận. Sửa ở 3.5c: `wb.prepare_output_dir` chụp trạng thái git (commit + dirty) **trước** khi tạo thư mục output, và từ chối thư mục output không bị gitignore; `score` từ chối `--out` không bị gitignore. Test: `tests/test_provenance.py`. |

## 3d-0 (2c), 03/12/2026 (chờ duyệt)

| # | Sai lệch | Quy tắc bị lệch | Ảnh hưởng tới số | Xử lý |
|---|---|---|---|---|
| D5 | Lúc mở phiên, cây làm việc không sạch: `scripts/fetch_pbp.md` đã sửa và `scripts/fetch_pbp.ps1` chưa commit (đây là script bạn đã chạy để tải PBP). Tôi commit nguyên trạng thành `ef593b4` trước mọi việc khác. | "HEAD là `b94f0fc` hoặc con của nó, cây sạch." | Không có: script chỉ tải và băm file; hash vẫn được kiểm lại ở 2c (60/60 khớp). | Chờ duyệt. |
| D6 | Sửa đổi 1 của prereg (`join.run_points`), commit `2aeba4f`. Tôi phát hiện lỗi logic khi viết code, **trước** lần nối đầu tiên: bản v1 làm mất điểm của mọi chance FT/and-one ở cấp run. | Không lệch (sửa trước khi có kết quả). Ghi lại để minh bạch. | Chỉ ảnh hưởng độ phủ điểm ở cấp run (không có cổng). Không ảnh hưởng G1–G3. | Chờ duyệt. |
| D7 | Cửa sổ đồng hồ đã đăng ký ([−1; +3] s) sai hướng: PBP thường ghi muộn hơn cuối run. Thêm vào đó, giả định `EVENTNUM` = `eventId` của 2b sai ở khoảng 16–26/60 trận. Hai lỗi này làm G1 không đạt (38,9%). | Thiết kế đăng ký trước sai; đây không phải lệch quy trình. | Cổng được báo **đúng theo bản đăng ký** (không đạt). **Không** chạy lại với cửa sổ khác. Chẩn đoán post-hoc ở `scripts/diag_pbp_3d0.py` (`0eea030`) chỉ để giải thích. | Chờ bạn chọn Sửa đổi 2 (báo cáo 3d-0, mục "Chờ bạn quyết"). Lần chạy sau phải ghi là lần thứ hai, sau khi đã thấy phân phối. |
| D8 | Các phép chẩn đoán đầu tiên chạy bằng code dán trực tiếp vào terminal (không commit), đọc `outputs/3d0/join_run1`. Một file chẩn đoán tạm đã ghi vào thư mục đó rồi bị xóa. Sau đó tôi gom tất cả vào script, commit, rồi chạy lại từ cây sạch (`diag_run1`). | "Mọi con số truy được về file và commit sạch." | Không có: mọi số trong báo cáo lấy từ `diag_run1` (commit `0eea030`) hoặc `join_run1` (commit `0eb48a5`); hash ở `reports/3d0/2c/output_sha256.txt`. File của `join_run1` mà phép nối ghi ra không bị sửa. | Chờ duyệt. |

## 3d-0 (2c), lần nối 2, 03/12/2026 (chờ duyệt)

| # | Sai lệch | Quy tắc bị lệch | Ảnh hưởng tới số | Xử lý |
|---|---|---|---|---|
| D9 | Commit Sửa đổi 2 (`4f5d655`) chứa lỗi cú pháp YAML ở `join_v2.run_points` (dấu `: ` trong chuỗi không trích dẫn). Lệnh kiểm YAML và lệnh commit nằm trên hai dòng riêng nên commit vẫn chạy dù kiểm thất bại. Sửa ở `fa700de` (chỉ đổi sang khối `>-`, nội dung không đổi), **trước** khi viết code và chạy nối. | "Đăng ký trước, commit trước khi chạy nối." | Không có: chưa có kết quả nào khi sửa. | Chờ duyệt. |
| D10 | Toàn bộ lần nối 2 là phân tích sau khi thấy dữ liệu: cửa sổ và cách nối chọn từ chẩn đoán post-hoc của lần 1. | Đăng ký trước thuần túy. | Mọi số của lần 2 là khám phá. Ngưỡng cổng không đổi. | Theo chỉ đạo của người duyệt (prompt 3d-0 mục 2c lần 2). |
| D11 | Những điểm yêu cầu chưa nói rõ, tôi tự định nghĩa trong prereg **trước** khi chạy: (a) "nhiều ứng viên" = ứng viên thuộc ≥ 2 chance hoặc đội suy ra mâu thuẫn; nhiều sự kiện trong cùng một chance chọn theo ưu tiên đã đăng ký; (b) ánh xạ người thực hiện → đội tấn công cho lỗi/vi phạm/nhảy tranh bóng; (c) bỏ `time_only`; (d) mẫu số G3 = run `ending` biết đội (10001), không phải 12089. | Không lệch quy tắc có sẵn; ghi lại vì là lựa chọn của tôi. | (a) quyết định số `ambiguous_match` (894); (d) làm G3 có điều kiện, có thể đánh giá thấp lỗi đội. | Chờ duyệt. |
| D12 | Lần chạy mất 462,6 s, gấp khoảng 2,3 lần lần 1 (200 s); ước lượng trước khi chạy khoảng 4 phút. | Không lệch (≤ 10 phút, chạy trực tiếp, không nền). | Không có. | Ghi để biết. |

## 3d-1, 03/12/2026 (chờ duyệt)

| # | Việc đã xảy ra | Quy tắc liên quan | Ảnh hưởng tới kết quả | Quyết định |
|---|---|---|---|---|
| D13 | Prompt 3d-1 ghi bộ lọc possession không có tổ chức, ô bối cảnh, n ≥ 30, họ Holm và bảng MDE là "như bản đã đăng ký trước". Thực tế các mục này chưa có trong `configs/3d_prereg.yaml` hay commit nào; lỗi ở phía người viết prompt. Claude dừng, đề xuất định nghĩa; người duyệt chấp nhận phương án B, có 3 chỉnh sửa (thêm ô clutch, ô này nằm ngoài họ Holm chính). Định nghĩa được ghi vào prereg v1.3 (`analysis_3d1`) **trước** khi tính PPP hay tạo/mở `tactic_oof`. | "Đăng ký trước, commit trước khi tính." | Không có kết quả nào được tính trước khi commit. Các định nghĩa là đề xuất của Claude, không phải bản đăng ký trước có từ trước 3d-1. | Theo chỉ đạo của người duyệt (03/12). |

## 3d, lần nối 3 (Sửa đổi 3, prereg v1.4), 03/12/2026 (chờ duyệt)

| # | Việc đã xảy ra | Quy tắc liên quan | Ảnh hưởng tới kết quả | Quyết định |
|---|---|---|---|---|
| D14 | Quy tắc dừng của 3d-1 (lệch chọn isolation −7,29 điểm % > 5) đã kích hoạt và 3d đã dừng. Người duyệt chủ động quyết định tiếp tục **sau khi** đã thấy kết quả đó. Đây là lần nối **thứ ba** (Sửa đổi 3, `join_v3`); phương pháp tie-break được chọn sau khi đã thấy 894 `ambiguous_match` và phân phối lệch chọn. | Quy tắc dừng đã đăng ký (v1.3 `selection_check.stop_rule`); đăng ký trước thuần túy. | Mọi kết quả từ đây là **khám phá**. Ngưỡng cổng và ngưỡng lệch chọn không đổi. | Theo chỉ đạo của người duyệt (prompt 3d Sửa đổi 3). |
| D15 | Những điểm prompt chưa nói rõ, Claude tự định nghĩa trong prereg v1.4 **trước** khi viết code: (a) "ứng viên thứ hai" = ứng viên gần nhất cho **kết quả khác** (chance khác, hoặc cùng chance nhưng đội biết được khác); (b) ứng viên không có cầu thủ trong tracking, kể cả sự kiện cấp đội (mất bóng đội, timeout, hết hiệp), hoặc bóng vắng ở frame cuối → giữ `ambiguous_match` cho **cả run**; (c) margin = trung vị chênh lệch giữa cầu thủ gần bóng nhất và gần thứ hai (trên 10 cầu thủ) ở run hiệu chỉnh, vì run hiệu chỉnh chỉ có một chance nên không có "top2 ứng viên"; (d) "nối đúng" = v2 `ending` và nối eventId v1.1 cùng chance; (e) hiệu chỉnh tách thành bước riêng, giá trị commit vào prereg trước khi đọc run ambiguous nào; (f) tập kiểm chứng chỉ gồm run dùng được. | Không lệch quy tắc có sẵn; ghi lại vì là lựa chọn của Claude. | (b) làm giảm tỉ lệ giải được; (c) quyết định margin. | Chờ duyệt. |
| D16 | Ước lượng thời gian: hiệu chỉnh và kiểm chứng tôi ước khoảng 3 phút mỗi bước; thực tế 344 s và 339 s (parse JSON tracking khoảng 5–10 s/trận). | Không lệch (≤ 10 phút, chạy trực tiếp, không nền, cây sạch). | Không có. | Ghi để biết. |
| D17 | Sau khi kiểm chứng không đạt, tôi tính một bảng mô tả post-hoc (chọn sai rơi vào chance nào so với đáp án; trung vị d1, d2) bằng một lệnh dán vào terminal, không qua script commit. | "Mọi thứ truy được về commit sạch." | Không có trên kết luận. Số được tính tất định từ `reports/3d0/2c_v3/valid1/validation_runs.csv` (sha256 đã ghi), ghi rõ là post-hoc trong báo cáo. Không thử biến thể quy tắc nào. | Chờ duyệt. |

## 3d-2, 03/12/2026 (chờ duyệt)

| # | Việc đã xảy ra | Quy tắc liên quan | Ảnh hưởng tới kết quả | Quyết định |
|---|---|---|---|---|
| D18 | **3d-1 (PPP theo chiến thuật) không thực hiện.** Lý do: (1) cổng G1 = 84,07% < 90% ở lần nối 2, lần nối 3 (tie-break) không đạt kiểm chứng (17,89%) nên không áp dụng; (2) kiểm tra lệch chọn của 3d-1 cho thấy run bị loại giàu `isolation` hơn (giữ − loại = −7,29 điểm %, vượt ngưỡng 5). Thay bằng **3d-2: phân tích mô tả mức sử dụng chiến thuật theo bối cảnh**, không PPP, không điểm, không kết quả possession, không nối possession ↔ sự kiện PBP theo cách mới nào. 3d-2 được thiết kế **sau** khi đã biết kết quả cổng 3d-0 (cả 3 lần nối) và kết quả lệch chọn của 3d-1, nhưng **trước** khi tính bất kỳ phân bố chiến thuật nào theo bối cảnh (hiệp, thời gian còn lại, shot clock, chênh lệch tỉ số). Đã thấy trước: phân bố ép chọn toàn cục và theo nhóm giữ/loại, theo nhóm hiệp 1–3 / 4+ chỉ ở dạng bối cảnh của nhóm giữ/loại (3d-1 `selection_time_cell.csv`, không tách theo chiến thuật). | Kế hoạch đã đăng ký (prereg v1.3/v1.4: phân tích hiệu quả trên tập nối). | Không có kết luận nào về hiệu quả chiến thuật. Mọi kết quả 3d-2 là mô tả; chỉ các phép so sánh đăng ký trong `configs/3d2_prereg.yaml` mới được gọi là kết luận, và chỉ khi đạt quy tắc ở đó. | Theo chỉ đạo của người duyệt (prompt 3d-2). |
