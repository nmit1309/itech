"""Câu mẫu tất định (khi LLM trượt validator hai lần, hoặc khi chỉ dùng cache mà chưa có cache).
Chỉ ghép chuỗi của facts; test kiểm rằng câu mẫu luôn qua validator."""

from __future__ import annotations

from smartcoach.llm.facts import ContextFacts, Facts, OverviewFacts, PossessionFacts


def _possession(f: PossessionFacts) -> str:
    feats = "; ".join(f"{x.name} {x.value} {x.unit} (SHAP {x.shap}, {x.direction})" for x in f.top_features[:3])
    s = (f"Pha này được model phân loại là {f.pred_class} (xác suất {f.prob[f.pred_class]}). "
         f"Các đặc trưng đóng góp nhiều nhất vào đầu ra của model cho lớp này: {feats}. "
         "SHAP mô tả cách model bắt chước luật weak, không nhân quả.")
    if f.class_caveat:
        s += f" {f.class_caveat}"
    if f.human_label:
        verdict = "khớp" if f.human_label == f.pred_class else "không khớp"
        s += f" Nhãn người: {f.human_label} ({verdict} với lớp được model phân loại)."
    return s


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
