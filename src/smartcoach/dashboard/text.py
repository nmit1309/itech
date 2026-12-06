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


# ======================================================================== Giai đoạn 4B (multipage)
# Không viết chữ số trong các chuỗi dưới đây: mọi số đi qua {khóa} của configs/dashboard_numbers.yaml (fill) hoặc
# được định dạng từ artifact có sha256 trong manifest. Không dùng từ trong danh sách cấm (CLAUDE.md, Giai đoạn 4).

APP_TITLE = "SmartCoach: phân loại chiến thuật tấn công (khám phá)"

BANNER = (
    "**Khám phá.** Nhãn trên dashboard là nhãn do model phân loại (macro-F1 trên nhãn người: {r3_m4_macro_f1}, "
    "tạm thời, chưa có kappa), không khẳng định chiến thuật thật. Chỉ mô tả: không có dữ liệu kết quả pha bóng, "
    "không gợi ý chiến thuật."
)


def fill(template: str, get_number) -> str:
    """Replace every {key} by the printed registry number (KeyError for an unknown key)."""
    import string
    keys = [f for _, f, _, _ in string.Formatter().parse(template) if f]
    return template.format(**{k: get_number(k) for k in keys})


def banner(get_number) -> str:
    """Fixed warning strip shown at the top of every page."""
    return fill(BANNER, get_number)


# ---------------------------------------------------------------- Home (Tổng quan)
HOME_MESSAGES = [
    ("Model hơn luật weak trên nhãn người, nhờ các pha luật bỏ trống",
     "Trên nhãn người, M4 hơn luật weak {r3_m4_minus_m3} macro-F1. Trên các pha luật có quyết định, hai bên ngang "
     "nhau ({r4_m4_minus_m3_decided}); lợi thế nằm ở các pha luật bỏ trống."),
    ("Test trên nhãn weak xếp hạng model sai",
     "Thứ hạng trên test weak và trên nhãn người chỉ tương quan Spearman {r6_spearman_all}; bỏ M1 còn "
     "{r6_spearman_without_m1}. Vì vậy phải đánh giá trên nhãn người."),
    ("Circularity đo được hai lần, nhỏ đi nhưng vẫn còn",
     "Khoảng cách all21 − noncircular7 là {r5_gap_weak_test} trên test weak và {r5_gap_human} trên nhãn người."),
]
CARD_R3 = ("Kết quả chính trên nhãn người",
           "macro-F1 của M4 trên E-main: **{r3_m4_macro_f1} ± {r3_m4_macro_f1_sd}** (trung bình ± độ lệch chuẩn qua "
           "ba seed). M4 − M3 (luật weak): **{r3_m4_minus_m3}** [{r3_m4_minus_m3_ci_lo}; {r3_m4_minus_m3_ci_hi}].")
CARD_R4 = ("Lợi thế nằm ở đâu (khám phá)",
           "Luật weak (M3) trả ambiguous ở **{r4_m3_ambiguous_n}/{r4_emain_n}** pha. Trên các pha luật có quyết định: "
           "M4 − M3 = **{r4_m4_minus_m3_decided}** [{r4_m4_minus_m3_decided_ci_lo}; {r4_m4_minus_m3_decided_ci_hi}]. "
           "Ép M4 chọn một trong bốn lớp: macro-F1 **{r4_m4_forced4_macro_f1}**.")
CARD_R5 = ("Circularity",
           "all21 − noncircular7: **{r5_gap_weak_test}** trên test weak, **{r5_gap_human}** [{r5_gap_human_ci_lo}; "
           "{r5_gap_human_ci_hi}] trên nhãn người. Nhóm circular14 mang **{r5_shap_circular14_share}** |SHAP| "
           "(chia đều: {r5_shap_equal_split_share}).")
CARD_R6 = ("Test weak xếp hạng model sai",
           "Spearman giữa hạng trên test weak và hạng trên nhãn người: **{r6_spearman_all}**; bỏ M1: "
           "**{r6_spearman_without_m1}** [{r6_spearman_without_m1_ci_lo}; {r6_spearman_without_m1_ci_hi}].")
CARD_CONTEXT = ("Bối cảnh thời gian (3d-2, mô tả)",
                "Pha bắt đầu khi hiệp còn dưới hai phút so với còn trên sáu phút: tỉ lệ possession được model phân "
                "loại là isolation **{c1_isolation_diff_pp} điểm %** [{c1_isolation_ci_lo}; {c1_isolation_ci_hi}], "
                "là motion offense **{c1_motion_diff_pp} điểm %** [{c1_motion_ci_lo}; {c1_motion_ci_hi}] (CI Holm). "
                "Chỉ là hiệu giữa hai bối cảnh, không phải số đo thực tế về mức sử dụng.")
LIMITATIONS_TITLE = "Hạn chế"
LIMITATIONS = [
    "Nhãn người do hai người gán chia đôi rồi rà chéo; không có kappa, nên mọi kết quả trên nhãn người là tạm thời.",
    "Mẫu nhãn người chọn phân tầng theo nhãn gợi ý; phân bố lớp của mẫu không đại diện cho các trận.",
    "Mọi model học trên nhãn weak nên phần nào chép lại luật (circularity), kể cả khi đo trên nhãn người.",
    "Không có tỉ số, kết quả pha bóng hay play-by-play nối được: phần nối play-by-play đã đóng hẳn, nên dashboard "
    "không đánh giá chiến thuật nào tốt hơn.",
    "SHAP chỉ có cho các pha của test weak và E-main; có hai nguồn dự đoán (M4 B0 và OOF), nguồn luôn ghi cạnh nhãn.",
    "Shot clock của dữ liệu không đáng tin; ranh giới possession phụ thuộc gián tiếp vào shot clock.",
]

# ---------------------------------------------------------------- Possession
POSS_TITLE = "Xem possession"
POSS_LABEL = "Được model phân loại là **{cls}**"
POSS_SOURCE = "Nguồn dự đoán: {source}"
POSS_NOT_TRUTH = "Đây là nhãn model phân loại, không khẳng định đội thật sự chạy chiến thuật này."
POSS_FORCED = "Nếu ép chọn một trong bốn lớp chiến thuật: {cls}"
POSS_DIRECTION = "Hướng tấn công đã chuẩn hóa (đội tấn công luôn đánh sang phải)."
POSS_INTERP = "Tỉ lệ frame nội suy của pha này: {pct}"
POSS_HUMAN = "Nhãn người (tạm thời, chưa có kappa): **{cls}** — {verdict} với nhãn model phân loại."
FLAG_RULE_EMPTY = "Luật weak bỏ trống pha này (nhãn weak = ambiguous)."
FLAG_EXCLUDED = "Pha đã gửi gán tay, bị loại khỏi dữ liệu huấn luyện ở mọi fold."
SHAP_TITLE = "SHAP của lớp {cls} (log-odds, trung bình ba seed)"
SHAP_NOTE = "SHAP giải thích cách M4 bắt chước luật weak, không nhân quả, không phải chiến thuật thật."
SHAP_NONE = "Không có SHAP cho pha này."
SHAP_REST = "{n} đặc trưng khác"
LEGEND_NOTE = "Xanh: tấn công, cam: phòng thủ, hồng: bóng; vòng vàng: người cầm bóng (ước lượng từ quỹ đạo)."

# ---------------------------------------------------------------- Bối cảnh
CTX_TITLE = "Tra cứu bối cảnh (mô tả)"
CTX_INTRO = ("Chỉ hiện hiệu của các phép so sánh đã đăng ký trước ở 3d-2 (điểm %, CI Holm). Không hiện tỉ lệ "
             "tuyệt đối: tỉ lệ theo model không phải số đo thực tế về mức sử dụng.")
CTX_NO_COMPARISON = "Không có phép so sánh đã đăng ký cho ô này."
CTX_SIDE = "Ô này là {side} của phép {cid}: {x} so với {ref}."

# ---------------------------------------------------------------- Mô hình
MODEL_TITLE = "Về mô hình"
MODEL_CIRC = "Circularity: ba bằng chứng"
MODEL_RANK = "Test weak xếp hạng model sai"
MODEL_WEAK_CLASS = "Lớp yếu nhất: isolation"
MODEL_CONF = "Ma trận nhầm lẫn của M4 trên E-main trừ gói mù (ép chọn bốn lớp)"
MODEL_CONF_NOTE = ("Ma trận chỉ để minh họa. Hiệu chỉnh tỉ lệ bằng ma trận này cho CI rất rộng, không xác định "
                   "được, nên không dùng.")
MODEL_CONF_FIG = ("Hình của bài báo: E-main đủ {r4_emain_n} pha (chưa trừ gói mù), có thêm cột ambiguous; "
                  "bảng phía trên là phần đã trừ gói mù.")
MODEL_SHAP = "SHAP toàn cục (khám phá, không nhân quả)"

LLM_TITLE = "Giải thích bằng lời"
LLM_NOT_READY = "Chưa có giải thích bằng lời cho mục này."
