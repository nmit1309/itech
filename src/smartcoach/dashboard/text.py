"""Mọi chuỗi cố định hiển thị trên dashboard. Test quét file này cùng app để tìm từ bị cấm."""

PAGE_TITLE = "SmartCoach: nhận diện chiến thuật"
TITLE = "Nhận diện chiến thuật tấn công (khám phá)"
SUBTITLE = (
    "Dashboard chỉ hiển thị chiến thuật mà model M4 nhận diện cho từng possession, kèm xác suất. "
    "Không có ước lượng nào về kết quả possession."
)

CAVEATS = [
    "M4 đạt macro-F1 0,49 trên nhãn người (tạm thời, chưa có kappa).",
    "Chiến thuật ép chọn về 4 lớp, nên phân bố là của model, không phải tần suất thật "
    "(ở nhóm giữ, isolation 11,8% so với 2,6% nhãn weak rõ).",
    "Model OOF học trên 3/5 số trận. Dữ liệu: 60 trận mùa 2015-16, SportVU.",
]

WEAK_NOTE = "Nhãn weak là nhãn luật, không phải nhãn người."
EXCLUDED_NOTE = (
    "Cờ `đã gán tay (loại khỏi fit)`: {n} possession đã gán tay bị loại khỏi fit ở mọi fold; "
    "dự đoán vẫn là ngoài fold."
)
FORCED_NOTE = (
    "`chiến thuật ép chọn` = lớp có xác suất lớn nhất trong 4 lớp p4_*; `độ tin cậy` = xác suất đó. "
    "p5_ambiguous là xác suất lớp ambiguous trước khi chuẩn hóa lại về 4 lớp."
)
DIST_NOTE = "Phân bố dưới đây là phân bố dự đoán của model sau khi ép chọn, không phải tần suất thật."
TRAJ_NOTE = (
    "Quỹ đạo từ tensor của pipeline (đã chuẩn hóa hướng: đội tấn công đánh sang phải). "
    "Xanh: tấn công, cam: phòng thủ, hồng: bóng; tròn = đầu, x = cuối."
)
