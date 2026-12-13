"""Mọi chuỗi cố định hiển thị trên dashboard. Test quét file này cùng app để tìm từ bị cấm."""

# ======================================================================== Giai đoạn 4B (multipage)
# Không viết chữ số trong các chuỗi dưới đây: mọi số đi qua {khóa} của configs/dashboard_numbers.yaml (fill) hoặc
# được định dạng từ artifact có sha256 trong manifest. Không dùng từ trong danh sách cấm (CLAUDE.md, Giai đoạn 4).

APP_TITLE = "SmartCoach: phân loại chiến thuật tấn công (khám phá)"

BANNER = (
    "**Khám phá.** Nhãn trên dashboard là nhãn do model phân loại (macro-F1 trên nhãn người: {r3_m4_macro_f1}, "
    "tạm thời, chưa có kappa), không khẳng định chiến thuật thật. Chỉ mô tả: không có dữ liệu kết quả pha bóng, "
    "không gợi ý chiến thuật."
)


# D50: a file the app reads while running differs from the sha256 written in the bundle manifest
STALE_RUNTIME = ("**File đã đổi sau khi dựng bundle:** {files}. Nội dung trang có thể không khớp bundle; "
                 "dựng lại bundle (scripts/build_dashboard_bundle.py) rồi chạy scripts/check_demo.py --fresh-clone.")
STALE_SECTION = "Phần này không hiển thị vì file nguồn đã đổi sau khi dựng bundle (xem dải cảnh báo ở đầu trang)."


def fill(template: str, get_number, extra=None) -> str:
    """Replace every {key} by the printed registry number (KeyError for an unknown key). `extra`: values that are not
    registry numbers but come from an artifact by code (D54: the LSTM rank example), used only by the page."""
    import string
    extra = extra or {}
    keys = [f for _, f, _, _ in string.Formatter().parse(template) if f]
    out = template.format(**{k: extra[k] if k in extra else get_number(k) for k in keys})
    return " ".join(out.split()) if extra else out   # an empty extra value leaves no double space


def banner(get_number) -> str:
    """Fixed warning strip shown at the top of every page."""
    return fill(BANNER, get_number)


# ---------------------------------------------------------------- Home (Tổng quan)
# D54: câu chữ hiển thị đã sửa (bỏ "nhờ", đổi "xếp hạng model sai"). Facts tổng quan gửi AI đọc bản đóng băng
# HOME_MESSAGES_FACTS_V1 / CARDS_FACTS_V1 bên dưới, không đọc các chuỗi này, để khóa cache của ô tổng quan không đổi.
HOME_MESSAGES = [
    ("Model hơn luật weak trên nhãn người, chủ yếu ở các pha luật bỏ trống",
     "Trên nhãn người, M4 hơn luật weak {r3_m4_minus_m3} macro-F1. Trên các pha luật có quyết định, hai bên ngang "
     "nhau ({r4_m4_minus_m3_decided}); lợi thế nằm ở các pha luật bỏ trống."),
    ("Thứ hạng trên nhãn weak không khớp với nhãn người",
     "Thứ hạng trên test weak và trên nhãn người chỉ tương quan Spearman {r6_spearman_all}; bỏ M1 còn "
     "{r6_spearman_without_m1}. {lstm_rank_example} Vì vậy phải đánh giá trên nhãn người."),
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
CARD_R6 = ("Thứ hạng trên nhãn weak không khớp với nhãn người",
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
# D51 (lý do D48): chỉ hiện ở hộp "Hạn chế" của Home, KHÔNG đưa vào facts tổng quan của AI (llm/facts.py đọc
# LIMITATIONS): thêm vào đó sẽ đổi khóa cache của ô tổng quan. Không có số, để numbers.json không đổi.
LIMITATIONS_HOME_ONLY = [
    "Phần lời giải thích do AI viết chỉ được kiểm tra tự động về số và hình thức, không kiểm nghĩa. Đã có câu qua "
    "bộ kiểm tra nhưng sai nghĩa; các câu đó đã được thay bằng câu mẫu, và độ đúng nghĩa được đánh giá riêng bằng "
    "người chấm.",
]

# D54: ví dụ LSTM của thông điệp thứ hai trên Home. Hạng lấy bằng code từ bảng hạng của 3.5c (view.RANK_FILE, file có
# sha256 trong manifest, đọc qua view.model_page_file), không gõ tay; không có trong numbers.json nên không qua fill.
HOME_RANK_EXAMPLE = ("Ba lượt chạy LSTM (M6) xếp hạng {weak} trên test weak, nhưng {human} trên nhãn người "
                     "(trong {n} lượt model × seed).")

# D54: BẢN ĐÓNG BĂNG của câu chữ tổng quan đã gửi cho AI khi sinh cache. llm/facts.py chỉ đọc hai hằng này.
# KHÔNG sửa: sửa một ký tự là đổi facts và khóa cache của ô tổng quan (Home sẽ hiện câu mẫu thay câu AI).
HOME_MESSAGES_FACTS_V1 = (
    ("Model hơn luật weak trên nhãn người, nhờ các pha luật bỏ trống",
     "Trên nhãn người, M4 hơn luật weak {r3_m4_minus_m3} macro-F1. Trên các pha luật có quyết định, hai bên ngang "
     "nhau ({r4_m4_minus_m3_decided}); lợi thế nằm ở các pha luật bỏ trống."),
    ("Test trên nhãn weak xếp hạng model sai",
     "Thứ hạng trên test weak và trên nhãn người chỉ tương quan Spearman {r6_spearman_all}; bỏ M1 còn "
     "{r6_spearman_without_m1}. Vì vậy phải đánh giá trên nhãn người."),
    ("Circularity đo được hai lần, nhỏ đi nhưng vẫn còn",
     "Khoảng cách all21 − noncircular7 là {r5_gap_weak_test} trên test weak và {r5_gap_human} trên nhãn người."),
)
CARDS_FACTS_V1 = (
    ("Kết quả chính trên nhãn người",
     "macro-F1 của M4 trên E-main: **{r3_m4_macro_f1} ± {r3_m4_macro_f1_sd}** (trung bình ± độ lệch chuẩn qua "
     "ba seed). M4 − M3 (luật weak): **{r3_m4_minus_m3}** [{r3_m4_minus_m3_ci_lo}; {r3_m4_minus_m3_ci_hi}]."),
    ("Lợi thế nằm ở đâu (khám phá)",
     "Luật weak (M3) trả ambiguous ở **{r4_m3_ambiguous_n}/{r4_emain_n}** pha. Trên các pha luật có quyết định: "
     "M4 − M3 = **{r4_m4_minus_m3_decided}** [{r4_m4_minus_m3_decided_ci_lo}; {r4_m4_minus_m3_decided_ci_hi}]. "
     "Ép M4 chọn một trong bốn lớp: macro-F1 **{r4_m4_forced4_macro_f1}**."),
    ("Circularity",
     "all21 − noncircular7: **{r5_gap_weak_test}** trên test weak, **{r5_gap_human}** [{r5_gap_human_ci_lo}; "
     "{r5_gap_human_ci_hi}] trên nhãn người. Nhóm circular14 mang **{r5_shap_circular14_share}** |SHAP| "
     "(chia đều: {r5_shap_equal_split_share})."),
    ("Test weak xếp hạng model sai",
     "Spearman giữa hạng trên test weak và hạng trên nhãn người: **{r6_spearman_all}**; bỏ M1: "
     "**{r6_spearman_without_m1}** [{r6_spearman_without_m1_ci_lo}; {r6_spearman_without_m1_ci_hi}]."),
)

# D54: tên hiển thị của đặc trưng (chỉ lớp hiển thị: nhãn SHAP, bảng đặc trưng). configs/feature_dictionary_vi.yaml
# giữ "hậu vệ": vi_name ở đó vào facts gửi AI và khóa cache (sửa yaml đổi khóa 15/43 mục pha bóng và sha256 runtime
# của bundle). Câu AI và câu mẫu đã lưu giữ nguyên chữ cũ; ô AI có ghi chú.
FEATURE_DISPLAY_NAME = {
    "nearest_defender_distance_mean": "Khoảng cách tới người phòng thủ gần nhất (trung bình)",
    "nearest_defender_distance_min": "Khoảng cách tới người phòng thủ gần nhất (nhỏ nhất)",
    "nearest_defender_distance_std": "Độ dao động khoảng cách tới người phòng thủ",
}


def feature_name(feature: str, vi_name: str) -> str:
    """Tên hiển thị của một đặc trưng: tên đã sửa nếu có, nếu không là vi_name của từ điển."""
    return FEATURE_DISPLAY_NAME.get(feature, vi_name)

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
LEGEND_NOTE = ("Chấm xanh đặc có số: tấn công; vòng rỗng xám, không số: phòng thủ; chấm cam viền trắng: bóng; "
               "vòng cam lớn quanh một người tấn công: người cầm bóng (ước lượng từ quỹ đạo); nét đứt: đường di chuyển.")

# ---------------------------------------------------------------- Bối cảnh
CTX_TITLE = "Tra cứu bối cảnh (mô tả)"
CTX_INTRO = ("Chỉ hiện hiệu của các phép so sánh đã đăng ký trước ở 3d-2 (điểm %, CI Holm). Không hiện tỉ lệ "
             "tuyệt đối: tỉ lệ theo model không phải số đo thực tế về mức sử dụng.")
CTX_NO_COMPARISON = "Không có phép so sánh đã đăng ký cho ô này."
CTX_SIDE = "Ô này là {side} của phép {cid}: {x} so với {ref}."

# ---------------------------------------------------------------- Mô hình
MODEL_TITLE = "Về mô hình"
MODEL_CIRC = "Circularity: ba bằng chứng"
MODEL_RANK = "Thứ hạng trên nhãn weak không khớp với nhãn người"   # D54 (trước: "… xếp hạng model sai")
MODEL_WEAK_CLASS = "Lớp yếu nhất: isolation"
MODEL_CONF = "Ma trận nhầm lẫn của M4 trên E-main trừ gói mù (ép chọn bốn lớp)"
MODEL_CONF_NOTE = ("Ma trận chỉ để minh họa. Hiệu chỉnh tỉ lệ bằng ma trận này cho CI rất rộng, không xác định "
                   "được, nên không dùng.")
MODEL_CONF_FIG = ("Hình của bài báo: E-main đủ {r4_emain_n} pha (chưa trừ gói mù), có thêm cột ambiguous; "
                  "bảng phía trên là phần đã trừ gói mù.")
MODEL_SHAP = "SHAP toàn cục (khám phá, không nhân quả)"

LLM_TITLE = "Giải thích bằng lời"
LLM_NOT_READY = "Chưa có giải thích bằng lời cho mục này."
LLM_SOURCE = "Nguồn: {source}"
LLM_NOTE = ("Văn bản sinh từ facts của bundle và đã qua bộ kiểm tra (số, từ cấm, độ dài, tên lớp). Tái lập dựa trên "
            "cache theo hash; sinh lại có thể ra câu khác. Khám phá, không khẳng định chiến thuật thật.")
LLM_TEMPLATE_NOTE = "Câu mẫu tất định: chưa có văn bản LLM trong cache cho mục này."
LLM_FIXED_TEMPLATE_NOTE = ("Câu mẫu tất định: ô bối cảnh không dùng AI, vì câu AI viết cho ô này từng sai dấu và "
                           "sai trạng thái so với số liệu.")
LLM_FALLBACK_NOTE = "Câu mẫu tự động: AI không trả lời được hoặc câu trả lời không qua kiểm tra."
LLM_BUTTON = "Sinh"
LLM_AI_NOTE = "Văn bản do AI viết từ số liệu ở trên, đã kiểm tra tự động"
LLM_FACTS_EXPANDER = "Xem dữ liệu đưa cho AI"
# D54: ghi chú cho chữ cũ còn trong facts và câu đã đóng băng
DEFENDER_TERM_OLD = "hậu vệ"
LLM_DEFENDER_NOTE_AI = "Trong câu AI, 'hậu vệ' nghĩa là người phòng thủ"
LLM_DEFENDER_NOTE = "Trong câu trên, 'hậu vệ' nghĩa là người phòng thủ"
OVERVIEW_FACTS_NOTE = ("Đây là dữ liệu đã gửi cho AI khi sinh cache. Câu chữ trên trang đã được sửa sau đó (D54), "
                       "nên có thể khác.")
# D54: câu AI tổng quan (đóng băng trong cache) diễn đạt quá mức nhẹ; ghi chú chỉ ở lớp hiển thị
OVERVIEW_AI_PHRASE = "không phản ánh đúng"
OVERVIEW_AI_NOTE = ("Ghi chú: 'không phản ánh đúng' nên hiểu là thứ hạng trên nhãn weak không khớp với nhãn người "
                    "(liên hệ yếu, khoảng tin cậy chứa giá trị không). Play-by-play nối được phần lớn possession, "
                    "nhưng phần còn thiếu bị lệch về isolation nên không dùng để đánh giá chiến thuật nào tốt hơn.")
LLM_STALE_CACHE = ("Cache giải thích có {n} mục viết với prompt hoặc model khác cấu hình hiện tại; các mục đó "
                   "không được dùng (hiện câu mẫu).")
LLM_COMPOSED_NOTE = ("Câu đầu (lớp, xác suất, luật gán nhãn) và câu cuối (Lưu ý) do hệ thống tạo từ số liệu; "
                     "AI chỉ viết phần đặc trưng ở giữa.")
LLM_ERROR = "Gọi LLM không thành công ({err}); hiện câu mẫu."
LEVEL_COLUMN = "mức"
LEVEL_HELP = "Mức so với các pha trong tập test weak: thấp, trung bình hoặc cao (chia theo tam phân vị)."
# AI chạy trên máy (Ollama, D45)
LOCAL_READY = "AI trên máy: sẵn sàng ({model})"
LOCAL_DOWN = "AI trên máy: không chạy"
# cache_only: true và không có Ollama (Streamlit Cloud, máy demo): câu giải thích vẫn đọc từ cache
LOCAL_CACHE_ONLY = "Câu giải thích AI: đã sinh sẵn (không gọi AI trực tiếp)"
# Chế độ AI trực tiếp (D53; bật bằng SMARTCOACH_LLM_LIVE=1, chỉ để trình diễn)
LLM_LIVE_BUTTON = "Sinh lại bằng AI"
LLM_LIVE_HELP = "chạy trên máy, tối đa {limit} giây"
LLM_LIVE_HELP_TIME = "chạy trên máy, khoảng {seconds} giây, tối đa {limit} giây"
LLM_LIVE_PROGRESS = "Đang sinh bằng AI trên máy: {elapsed} giây (tối đa {limit} giây)"
LLM_LIVE_PROGRESS_EST = "Đang sinh bằng AI trên máy: {elapsed} giây, ước tính khoảng {est} giây (tối đa {limit} giây)"
SOURCE_LIVE = "AI trực tiếp, chưa được người chấm"
LLM_LIVE_NOTE = ("Câu sinh trực tiếp lúc trình diễn: lưu riêng, không ghi đè cache đã đóng băng và không dùng trong "
                 "số liệu đánh giá.")
LLM_LIVE_ERROR = "Sinh trực tiếp không thành công ({err}); hiện văn bản của cache."
LLM_LIVE_TIMEOUT = "Quá {limit} giây chưa sinh xong; hiện văn bản của cache."
LLM_LIVE_UNAVAILABLE = "Không sinh lại được: {reason}. Đang dùng chế độ cache."
LIVE_MODE_ON = "Chế độ AI trực tiếp"
LIVE_MODE_ON_NOTE = "Câu sinh trực tiếp chưa được người chấm, không dùng trong số liệu đánh giá."
LIVE_MODE_OFF = "Chế độ AI trực tiếp không bật được: {reason}. Đang dùng chế độ cache."

# ---------------------------------------------------------------- 4B-UI (chỉ hình thức): nhãn khối mới
BRAND_SUB = "Phân loại pha tấn công"
LLM_TITLE_AI = "AI giải thích"
HOME_HERO_LABEL = "SmartCoach"
HOME_MORE = "Thông điệp chính"
HOME_STATS = "Số chính"
POSS_HERO_LABEL = "Được model phân loại là"
POSS_HERO_UNIT = "xác suất"
POSS_PROBS = "Xác suất theo lớp"
POSS_NOTES = "Lưu ý"
POSS_COURT = "Hoạt cảnh pha bóng"
POSS_SHAP = "Đặc trưng (SHAP)"
CTX_ALL = "Các phép so sánh đã đăng ký: hiệu (điểm %) và CI Holm, theo thứ tự đăng ký"
CTX_SELECTED = "Ô đang chọn"
CTX_DIM_LABEL = "Chiều"
CTX_CELL_LABEL = "Ô"
# Thẻ số của Home: (nhãn, số lớn, khoảng) dùng {khóa} của sổ số liệu; câu đầy đủ của thẻ hiện ngay dưới.
TILE_R3 = ("{r3_m4_macro_f1}", "± {r3_m4_macro_f1_sd}")
TILE_R4 = ("{r4_m4_minus_m3_decided}", "[{r4_m4_minus_m3_decided_ci_lo}; {r4_m4_minus_m3_decided_ci_hi}]")
TILE_R5 = ("{r5_gap_human}", "[{r5_gap_human_ci_lo}; {r5_gap_human_ci_hi}]")
TILE_R6 = ("{r6_spearman_all}", "")
TILE_CONTEXT = ("{c1_isolation_diff_pp}", "[{c1_isolation_ci_lo}; {c1_isolation_ci_hi}]")
