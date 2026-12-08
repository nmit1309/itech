"""Câu mẫu tất định (khi LLM trượt validator hai lần, hoặc khi chỉ dùng cache mà chưa có cache).
Chỉ ghép chuỗi của facts; test kiểm rằng câu mẫu luôn qua validator.
Loại (i) (D46): câu hiển thị = (a) + (b mẫu) + (c), ghép bằng llm/compose.py như câu của LLM; validator kiểm (b mẫu)."""

from __future__ import annotations

from smartcoach.llm.compose import compose
from smartcoach.llm.facts import ContextFacts, Facts, PossessionFacts
from smartcoach.llm.validator import MAX_WORDS_B

MAX_WORDS = 120


def part_b(f: PossessionFacts) -> str:
    """3 đặc trưng có |SHAP| lớn nhất, mỗi đặc trưng một câu theo mẫu của prompt; 2 nếu 3 làm (b) vượt MAX_WORDS_B
    từ hoặc làm câu ghép vượt MAX_WORDS từ."""
    for n in (3, 2):
        b = _part_b_n(f, n)
        if n == 2 or (len(b.split()) <= MAX_WORDS_B and len(compose(f, b).split()) <= MAX_WORDS):
            return b
    raise AssertionError


def _part_b_n(f: PossessionFacts, n: int) -> str:
    parts = []
    for x in f.top_features[:n]:
        value = f"{x.value} {x.unit}".strip()
        name = x.name[:1].upper() + x.name[1:]
        parts.append(f"{name} ở mức {x.level} ({value}) {x.direction} khả năng model chọn lớp này "
                     f"(đóng góp SHAP {x.shap}).")
    return " ".join(parts)


def _context(f: ContextFacts) -> str:
    passed = [r for r in f.rows if r.passed]
    s = f"Phép {f.comparison} so {f.cell_x} với {f.cell_ref} ({f.dimension}). "
    if passed:
        s += "Đạt quy tắc kết luận: " + "; ".join(
            f"{r.tactic} {r.diff_pp} điểm % [{r.holm_ci[0]}; {r.holm_ci[1]}]" for r in passed) + ". "
        s += "Các lớp còn lại chưa đạt quy tắc kết luận. "
    else:
        s += "Không lớp nào đạt quy tắc kết luận. "
    return s + ("Hiệu là chênh lệch tỉ lệ possession được model phân loại là từng lớp, chỉ mô tả, "
                "không phải số đo thực tế về mức sử dụng.")


def _overview(f) -> str:
    heads = "; ".join(m.split(":", 1)[0] for m in f.messages)
    return (f"Ba thông điệp chính: {heads}. Nhãn trên dashboard là nhãn do model phân loại, không khẳng định "
            "chiến thuật thật; dashboard chỉ mô tả.")


def template_part(f: Facts) -> str:
    """What the LLM would have written: (b) for a possession, the whole paragraph otherwise."""
    if isinstance(f, PossessionFacts):
        return part_b(f)
    if isinstance(f, ContextFacts):
        return _context(f)
    return _overview(f)


def template(f: Facts) -> str:
    """The text shown: composed for a possession."""
    t = template_part(f)
    return compose(f, t) if isinstance(f, PossessionFacts) else t
