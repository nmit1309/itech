"""Câu mẫu tất định (khi LLM trượt validator hai lần, hoặc khi chỉ dùng cache mà chưa có cache).
Chỉ ghép chuỗi của facts; test kiểm rằng câu mẫu luôn qua validator."""

from __future__ import annotations

from smartcoach.llm.facts import ContextFacts, Facts, OverviewFacts, PossessionFacts


RULE_EMPTY = "Luật gán nhãn tự động không đưa ra nhãn cho pha này, nên nhãn hoàn toàn do model."
MAX_WORDS = 120


def _possession(f: PossessionFacts) -> str:
    """Ba phần: (a) lớp và xác suất (+ câu về luật nếu weak_rule_empty); (b) 3 đặc trưng có |SHAP| lớn nhất, mỗi đặc
    trưng một câu theo mẫu của prompt, hoặc 2 nếu 3 làm câu vượt MAX_WORDS từ; (c) cảnh báo lớp nguyên văn nếu có."""
    s = _possession_n(f, 3)
    return s if len(s.split()) <= MAX_WORDS else _possession_n(f, 2)


def _possession_n(f: PossessionFacts, n: int) -> str:
    parts = [f"Pha này được model phân loại là {f.pred_class} (xác suất {f.prob[f.pred_class]})."]
    if f.weak_rule_empty:
        parts.append(RULE_EMPTY)
    for x in f.top_features[:n]:
        value = f"{x.value} {x.unit}".strip()
        name = x.name[:1].upper() + x.name[1:]
        parts.append(f"{name} ở mức {x.level} ({value}) {x.direction} khả năng model chọn {f.pred_class} "
                     f"(đóng góp SHAP {x.shap}).")
    if f.class_caveat:
        parts.append(f.class_caveat)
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


def _overview(f: OverviewFacts) -> str:
    heads = "; ".join(m.split(":", 1)[0] for m in f.messages)
    return (f"Ba thông điệp chính: {heads}. Nhãn trên dashboard là nhãn do model phân loại, không khẳng định "
            "chiến thuật thật; dashboard chỉ mô tả.")


def template(f: Facts) -> str:
    if isinstance(f, PossessionFacts):
        return _possession(f)
    if isinstance(f, ContextFacts):
        return _context(f)
    return _overview(f)
