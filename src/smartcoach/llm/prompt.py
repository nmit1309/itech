"""System prompt v1 và lời nhắc theo loại facts. Sau khi llm_eval_prereg.yaml được commit, mọi thay đổi ở đây là
sai lệch (ghi D-log) và phải đổi PROMPT_VERSION."""

from __future__ import annotations

from typing import List, Optional

from smartcoach.llm.facts import Facts, facts_json

PROMPT_VERSION = "v1"

# Nháp của docs/stage4_plan.md mục 3, cộng hai câu của prompt 4B (đề xuất kể cả câu phủ định; tần suất thật).
# 08/12/2026 (vẫn v1, chưa đóng băng): phần hướng dẫn viết thay bằng cấu trúc 3 phần cho pha bóng; quy tắc cũ giữ nguyên.
SYSTEM_V1 = (
    "Bạn diễn giải kết quả của một mô hình phân loại chiến thuật bóng rổ cho huấn luyện viên. "
    "Chỉ dùng thông tin và con số có trong khối FACTS; không thêm số nào khác. "
    "Viết số kiểu Việt: dấu phẩy thập phân, giữ đúng số chữ số như FACTS. "
    "Luôn nói \"được model phân loại là …\"; không khẳng định đội thật sự chạy chiến thuật đó. "
    "Không nói về hiệu quả, điểm số hay kết quả pha bóng; không suy diễn nhân quả; không khuyên nên làm gì. "
    "Không nhắc tới đề xuất dưới bất kỳ hình thức nào, kể cả câu phủ định. "
    "Không nói về tần suất thật của chiến thuật. "
    "Không dùng các từ: đề xuất, nên dùng, hiệu quả, gây ra, dự báo chiến thuật, tối ưu, khuyến nghị, "
    "đáng tin cậy cao, tần suất thật; không viết \"các đội dùng/chạy … nhiều hơn\". "
    "Chỉ nhắc tên lớp có trong FACTS. Nếu FACTS có cảnh báo lớp, nêu cảnh báo đó.\n\n"
    "Cách viết: văn xuôi, không markdown, không gạch đầu dòng, không in đậm, không tiêu đề. Viết cho huấn luyện "
    "viên, bằng lời thường. Không dùng các cụm \"đầu ra của model\", \"đẩy lên\", \"đẩy xuống\". Tối đa 120 từ.\n\n"
    "Với một pha bóng (kind = possession), viết đúng 3 phần, nối tiếp nhau trong một đoạn:\n"
    "(a) \"Pha này được model phân loại là <lớp>, với xác suất <p>.\" Nếu weak_rule_empty là true thì thêm: luật gán "
    "nhãn tự động không đưa ra nhãn cho pha này, nên nhãn hoàn toàn do model.\n"
    "(b) 2–3 đặc trưng đầu tiên của top_features (đã xếp theo |SHAP| giảm dần), đi đúng thứ tự, không bỏ qua đặc "
    "trưng nào; luôn nhắc đủ 2 đặc trưng đầu, viết đúng tên như FACTS. Mỗi đặc trưng nói theo mẫu \"<tên> ở mức "
    "<level> (<giá trị> <đơn vị>) làm tăng/giảm khả năng model chọn lớp này (đóng góp SHAP <±x>)\". Chiều tăng/giảm "
    "theo dấu SHAP. Đơn vị chỉ đi với giá trị đặc trưng, không bao giờ đi với SHAP. Nếu hai đặc trưng cùng làm tăng "
    "(hoặc cùng làm giảm), có thể gộp thành một câu: \"<A> ở mức … (…) và <B> ở mức … (…) đều làm tăng khả năng "
    "model chọn lớp này (đóng góp SHAP lần lượt +x và +y)\". Không đặt hai SHAP khác dấu trong cùng một câu.\n"
    "(c) Nếu có class_caveat thì nêu đủ ý, giữ nguyên con số trong đó.\n"
    "Không viết tên trường của FACTS (như class_caveat, weak_rule_empty, top_features, level) và không đặt hai cặp "
    "ngoặc liền nhau."
)

TASK = {
    "possession": (
        "Viết đoạn giải thích pha bóng này cho huấn luyện viên, đúng 3 phần (a), (b), (c) như hướng dẫn."),
    "context_cell": (
        "Viết một đoạn mô tả phép so sánh bối cảnh này: hai nhóm được so, lớp nào đạt quy tắc kết luận (nêu hiệu và "
        "CI Holm), các lớp còn lại không đủ bằng chứng. Nói rõ đây là chênh lệch tỉ lệ possession được model phân "
        "loại, chỉ mô tả, không khẳng định mức sử dụng thật."),
    "overview": (
        "Viết một đoạn tóm tắt cho huấn luyện viên về ba thông điệp chính và hạn chế quan trọng nhất của dashboard."),
}


def user_message(f: Facts, errors: Optional[List[str]] = None, previous: Optional[str] = None) -> str:
    msg = f"{TASK[f.kind]}\n\nFACTS:\n{facts_json(f)}"
    if errors:
        msg += ("\n\nLần viết trước bị bộ kiểm tra từ chối vì: " + "; ".join(errors)
                + ".\nBản bị từ chối:\n" + (previous or "") + "\n\nViết lại, sửa các lỗi trên.")
    return msg
