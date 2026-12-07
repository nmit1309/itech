"""Bộ kiểm tra văn bản LLM (code thuần, mục 4c của prompt 4B).

1. Số: trích bằng numbers.extract_tokens sau khi bỏ possession_id, game_id và đồng hồ m:ss. Mỗi số phải trùng một số
   in trong facts (cùng số chữ số thập phân, numbers.matches; so trị tuyệt đối, vì dấu thường được viết bằng chữ
   "tăng/giảm"). Miễn: chỉ 3 và 5 khi đứng cạnh "seed" hoặc "lớp".
2. Từ cấm (không phân biệt hoa thường, có và không dấu); câu phủ định vẫn tính là vi phạm.
3. Tối đa max_words từ.
4. Tên lớp: mọi tên lớp xuất hiện phải có trong facts.
5. Loại (i) phải chứa "model phân loại".
6. Không có thẻ <think> hay </think> (chế độ suy nghĩ của model mở phải tắt, D45).
7. Loại (i) có class_caveat: câu phải chứa mọi token trong caveat_required (vd. "0,383", "yếu nhất").
8. Loại (i) có weak_rule_empty true: câu phải chứa "luật".
9. Không markdown: **, __, # đầu dòng, gạch đầu dòng đầu dòng.
10. Loại (i): số bằng một giá trị SHAP mà theo ngay sau là đơn vị (ft, ft/s, ft², lần, s) thì trượt, trừ khi số đó
    cũng là giá trị in của một đặc trưng có đúng đơn vị ấy.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Set

from smartcoach import numbers as nb
from smartcoach.llm.facts import Facts, PossessionFacts

# mục 4c của prompt 4B
FORBIDDEN = ["đề xuất", "nên dùng", "nên chạy", "hiệu quả", "hiệu quả hơn", "gây ra", "dẫn đến",
             "dự báo chiến thuật", "tối ưu", "khuyến nghị", "đáng tin cậy cao", "tần suất thật"]
FORBIDDEN_RE = [r"đội\s+(dùng|sử dụng|chạy)"]
# thêm để khớp phép quét từ cấm của trang dashboard (tests/test_dashboard_pages.py): "điểm" chỉ trong "điểm %"
FORBIDDEN_EXTRA = ["ppp", "points", "recommend"]
FORBIDDEN_EXTRA_RE = [r"điểm(?!\s*%)"]

# tên lớp (Anh + Việt) -> lớp
CLASS_NAMES = {
    "pick_and_roll": ["pick-and-roll", "pick and roll", "pick_and_roll", "pnr"],
    "isolation": ["isolation", "đánh đơn"],
    "motion_offense": ["motion offense", "motion_offense", "motion-offense"],
    "fast_break": ["fast break", "fast_break", "fast-break", "phản công nhanh"],
    "ambiguous": ["ambiguous"],
}

_ID = re.compile(r"\b\d{10}_\d{4}\b|\b00\d{8}\b")
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}\b")
_THINK = re.compile(r"</?\s*think\s*>", re.I)
_EXEMPT = re.compile(r"(?:\b(?:seed|lớp)\s+([35])\b)|(?:\b([35])\s+(?:seed|lớp)\b)", re.I)


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def _word_re(w: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(w) + r"(?!\w)")


def forbidden_hits(text: str) -> List[str]:
    s = _norm(text)
    plain = strip_accents(s)
    hits = [w for w in FORBIDDEN + FORBIDDEN_EXTRA
            if _word_re(w).search(s) or _word_re(strip_accents(w)).search(plain)]
    for pat in FORBIDDEN_RE + FORBIDDEN_EXTRA_RE:
        if re.search(pat, s) or re.search(strip_accents(pat), plain):
            hits.append(pat)
    return hits


def _strings(obj) -> List[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [x for k, v in obj.items() for x in _strings(k) + _strings(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _strings(v)]
    return []


def _scrub(text: str) -> str:
    return _CLOCK.sub(" ", _ID.sub(" ", text))


def facts_numbers(f: Facts) -> List[nb.Token]:
    return [t for s in _strings(f.model_dump(exclude_none=True)) for t in nb.extract_tokens(_scrub(s))]


def classes_in(text: str) -> Set[str]:
    s = _norm(text)
    return {c for c, names in CLASS_NAMES.items() if any(_word_re(n).search(s) for n in names)}


def _number_ok(t: nb.Token, allowed: List[nb.Token]) -> bool:
    return any(a.decimals == t.decimals and nb.matches(abs(a.value), abs(t.value), a.decimals, 1.0) for a in allowed)


_MD_INLINE = ("**", "__")
_MD_LINE = re.compile(r"^\s*(#|[-*+•]\s)", re.M)
UNITS = ("ft/s", "ft²", "ft", "lần", "s")
_NUM_UNIT = re.compile(r"([+\-−]?)(\d+(?:,\d+)?)\s*(" + "|".join(re.escape(u) for u in UNITS) + r")(?!\w)")


def markdown_hits(text: str) -> List[str]:
    """**, __ anywhere; # or a bullet (-, *, +, •) at the start of a line."""
    hits = [m for m in _MD_INLINE if m in text]
    hits += sorted({m.group(1).strip() + " đầu dòng" for m in _MD_LINE.finditer(text)})
    return hits


def shap_with_unit(text: str, f: PossessionFacts) -> List[str]:
    """Numbers equal to a SHAP value of the facts and followed right away by a unit. A number that is also the
    printed value of a feature with that same unit is that feature's value, not a SHAP."""
    shaps = {x.shap.lstrip("+−-") for x in f.top_features}
    values = {(x.value, x.unit) for x in f.top_features}
    out = []
    for m in _NUM_UNIT.finditer(_scrub(text)):
        num, unit = m.group(2), m.group(3)
        if num in shaps and (num, unit) not in values:
            out.append(m.group(0))
    return out


@dataclass
class Result:
    ok: bool
    errors: List[str] = field(default_factory=list)
    unknown_numbers: List[str] = field(default_factory=list)

    def to_dict(self):
        return {"ok": self.ok, "errors": self.errors, "unknown_numbers": self.unknown_numbers}


def validate(text: str, f: Facts, max_words: int = 120) -> Result:
    errors: List[str] = []
    scrubbed = _scrub(text)
    scrubbed = _EXEMPT.sub(lambda m: re.sub(r"[35]", " ", m.group(0)), scrubbed)
    allowed = facts_numbers(f)
    unknown = [t.printed for t in nb.extract_tokens(scrubbed) if not _number_ok(t, allowed)]
    if unknown:
        errors.append("số không có trong FACTS (hoặc sai số chữ số thập phân): " + ", ".join(unknown))
    hits = forbidden_hits(text)
    if hits:
        errors.append("có từ cấm: " + ", ".join(hits))
    n_words = len(text.split())
    if n_words > max_words:
        errors.append(f"quá dài: {n_words} từ, tối đa {max_words}")
    in_facts = classes_in(json.dumps(f.model_dump(exclude_none=True), ensure_ascii=False))
    extra = classes_in(text) - in_facts
    if extra:
        errors.append("nhắc tên lớp không có trong FACTS: " + ", ".join(sorted(extra)))
    if f.kind == "possession" and "model phân loại" not in _norm(text):
        errors.append("thiếu cụm \"model phân loại\"")
    if _THINK.search(text):
        errors.append("có thẻ <think> (chế độ suy nghĩ phải tắt)")
    if isinstance(f, PossessionFacts):
        missing = [t for t in (f.caveat_required or []) if _norm(t) not in _norm(text)]
        if f.class_caveat and missing:
            errors.append("thiếu cảnh báo lớp: cần có " + ", ".join(f"\"{t}\"" for t in missing))
        if f.weak_rule_empty and "luật" not in _norm(text):
            errors.append("weak_rule_empty: phải nói luật gán nhãn không đưa ra nhãn (thiếu chữ \"luật\")")
        bad = shap_with_unit(text, f)
        if bad:
            errors.append("đơn vị gắn vào SHAP: " + ", ".join(bad))
    md = markdown_hits(text)
    if md:
        errors.append("có markdown: " + ", ".join(md))
    return Result(ok=not errors, errors=errors, unknown_numbers=unknown)
