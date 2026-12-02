# Nhật ký đọc test / chấm trên nhãn tay

Mỗi lần gọi model để dự đoán trên possession có nhãn tay, hoặc đọc test, ghi một dòng. Lần chạy lại do lỗi kỹ thuật cũng ghi, kèm lý do và lần thứ mấy.

Các lần đọc test trên nhãn weak trước 3.5b (lstm raw s42 hai lần ở 3.5a; lần đọc thứ hai của bảng dạng bảng ở `runs/weak_baselines_35b_rerun`; s42 e40 trùng s42 e20) đã ghi ở `docs/stage3_progress.md` và `CLAUDE.md`, không chép lại ở đây.

| Ngày | Phase | Model / seed | Tập | Lần thứ | Lý do / ghi chú |
|---|---|---|---|---|---|
| 02/12/2026 | 3.5b-0 | (không có) | — | 0 | Phần A: chỉ nhập và kiểm định nhãn tay. Không nạp model, checkpoint hay `model.pkl`; không gọi evaluator. Chỉ đọc `fit_ids.json` của 15 run đã đăng ký để biết possession nào nằm trong train/val. |
