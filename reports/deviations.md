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
