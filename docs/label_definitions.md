# Định nghĩa nhãn weak (Phase 3.4c)

**Trạng thái: GIẢ ĐỊNH BAN ĐẦU, nhóm phải duyệt.** Mọi ngưỡng nằm trong `configs/labeling.yaml`, được đặt trước khi chạy trên dữ liệu thật và không chỉnh theo phân bố lớp. Code: `src/smartcoach/labeling/weak.py`. Nhãn sinh ra là `label_source=weak`, không phải ground truth.

Quy ước hình học: quỹ đạo đã chuẩn hóa, đội tấn công (0-4) đánh về phía x tăng, rổ tại (88,75; 25) ft, nửa sân x = 47 ft, 5 fps. Luật chỉ đọc quỹ đạo; không đọc `meta`, không đọc nhãn Stage 1, và T không phải đầu vào trực tiếp.

## Người giữ bóng

Cầu thủ tấn công gần bóng nhất, trong 4 ft; xa hơn thì bóng đang tự do. Tiếp xúc dưới 0,6 s bị bỏ (hai người cùng gần bóng, không phải chuyền). Đoạn bóng tự do giữa hai lần tiếp xúc của cùng một người được lấp vì đó là dẫn bóng. Mỗi lần đổi người giữ bóng tính là một đường chuyền.

## Bốn luật

| Lớp | Điều kiện (phải thỏa tất cả) | Độ mạnh trong [0, 1] (trung bình các thành phần) |
|---|---|---|
| `fast_break` | Bóng bắt đầu ở sân nhà và vượt nửa sân trong ≤ 4 s; tại lúc vượt, ≥ 2 cầu thủ tấn công gần rổ hơn hậu vệ tương ứng (ghép cặp tấn công-phòng thủ theo tổng khoảng cách nhỏ nhất) | Vượt càng sớm càng mạnh; càng nhiều người ở phía trước càng mạnh (đến 5) |
| `pick_and_roll` | Có khoảng ≥ 0,6 s một cầu thủ không bóng đứng ≤ 6 ft từ người giữ bóng và ≤ 5 ft từ hậu vệ của người giữ bóng (hậu vệ gần nhất, trong 6 ft); trong 2 s sau đó người này tiến về rổ ≥ 4 ft | Chắn càng lâu (đến 2 s), tiến về rổ càng xa (đến 12 ft) càng mạnh |
| `isolation` | Một người giữ bóng liên tục ≥ 50% possession; trong đoạn đó ≥ 70% thời gian mọi đồng đội cách ≥ 12 ft; tốc độ trung bình của đồng đội < 5 ft/s; không có khoảng chắn nào | Giữ càng lâu, đồng đội càng xa, càng ít di chuyển càng mạnh |
| `motion_offense` | ≥ 3 đường chuyền; ≥ 3 cầu thủ có tốc độ trung bình khi không bóng ≥ 5 ft/s; không luật nào ở trên kích hoạt | Càng nhiều đường chuyền (đến 8), càng nhiều người di chuyển (đến 5) càng mạnh |

## Từ điểm sang nhãn

- Luật kích hoạt có điểm `0,5 + 0,5 × độ mạnh`; luật không kích hoạt có điểm 0.
- `margin` = điểm cao nhất trừ điểm nhì.
- Không luật nào kích hoạt, hòa điểm, hoặc `margin < 0,1` thì nhãn là `ambiguous`. Không có thứ tự ưu tiên giữa các lớp và không có lớp mặc định.

## Điểm nhóm cần quyết định

Số đo chi tiết ở `docs/stage3_progress.md`, mục 3.4c. Chưa phương án nào dưới đây được áp dụng, trừ phương án ghi "đang dùng".

| Câu hỏi | Phương án A | Phương án B |
|---|---|---|
| Pick-and-pop có tính là `pick_and_roll` không? | Chỉ khi tiến về rổ (đang dùng, theo câu chữ đề xuất). `pick_and_roll` 28,77%, `ambiguous` 44,99% | Chấp nhận thêm việc rời xa người giữ bóng ≥ 4 ft. `pick_and_roll` 37,24%, `ambiguous` 39,90% |
| `isolation` chỉ 2,86%, dưới mốc 3% | Giữ nguyên (đang dùng), dùng class weight, đánh giá lớp này trên tập gán tay | Đổi "cách xa" thành ≥ 10 ft nếu nhóm thấy hợp lý về hình học. `isolation` 3,94% |
| "Nhiều đường chuyền" đo thế nào? | Số lần (đang dùng, theo câu chữ đề xuất). Spearman với T 0,679 | Tần suất mỗi 10 s. Spearman với T 0,150; phân bố nhãn chưa đo |

Hạn chế đã biết của luật: không kiểm tra người chắn đứng yên, nên cắt người sát hậu vệ cũng có thể được tính là chắn; `isolation` đo từ lúc bắt đầu possession nên gồm cả đoạn đưa bóng qua sân; số đường chuyền tăng theo độ dài possession.
