"""Ghép câu hiển thị cho một pha bóng (loại i, D46): (a) + (b) + (c).

(a) code viết: "Pha này được model phân loại là <lớp>, với xác suất <p>." và, khi weak_rule_empty, câu về luật.
(b) LLM viết (hoặc câu mẫu): phần đặc trưng.
(c) code viết: cảnh báo lớp nguyên văn với tiền tố "Lưu ý: "; không có cảnh báo thì không thêm gì.
Loại (ii) và (iii) không ghép: LLM viết cả đoạn.
"""

from __future__ import annotations

from smartcoach.llm.facts import PossessionFacts

RULE_EMPTY = "Luật gán nhãn tự động không đưa ra nhãn cho pha này, nên nhãn hoàn toàn do model."
CAVEAT_PREFIX = "Lưu ý: "


def part_a(f: PossessionFacts) -> str:
    s = f"Pha này được model phân loại là {f.pred_class}, với xác suất {f.prob[f.pred_class]}."
    return f"{s} {RULE_EMPTY}" if f.weak_rule_empty else s


def part_c(f: PossessionFacts) -> str:
    return CAVEAT_PREFIX + f.class_caveat if f.class_caveat else ""


def compose(f: PossessionFacts, b: str) -> str:
    return " ".join(x for x in (part_a(f), b.strip(), part_c(f)) if x)
