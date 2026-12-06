"""System prompt v1 và lời nhắc theo loại facts. Sau khi llm_eval_prereg.yaml được commit, mọi thay đổi ở đây là
sai lệch (ghi D-log) và phải đổi PROMPT_VERSION."""

from __future__ import annotations

from typing import List, Optional

from smartcoach.llm.facts import Facts, facts_json

PROMPT_VERSION = "v1"

# Nháp của docs/stage4_plan.md mục 3, cộng hai câu của prompt 4B (đề xuất kể cả câu phủ định; tần suất thật).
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
    "Chỉ nhắc tên lớp có trong FACTS. Nếu FACTS có cảnh báo lớp, nêu cảnh báo đó. "
    "Tối đa 120 từ, văn xuôi, không tiêu đề."
)

TASK = {
    "possession": (
        "Viết một đoạn giải thích pha bóng này cho huấn luyện viên: pha được model phân loại là lớp nào, với xác "
        "suất bao nhiêu, và các đặc trưng có SHAP lớn nhất đẩy đầu ra của model lên hay xuống. Nếu FACTS có "
        "human_label, nói nhãn người là gì và có khớp với lớp được model phân loại không."),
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
