"""Bộ kiểm tra văn bản LLM (code thuần, mục 4c của prompt 4B).

1. Số: trích bằng numbers.extract_tokens sau khi bỏ possession_id, game_id và đồng hồ m:ss. Mỗi số phải trùng một số
   in trong facts (cùng số chữ số thập phân, numbers.matches; so trị tuyệt đối, vì dấu thường được viết bằng chữ
   "tăng/giảm"). Miễn: chỉ 3 và 5 khi đứng cạnh "seed" hoặc "lớp".
2. Từ cấm (không phân biệt hoa thường, có và không dấu); câu phủ định vẫn tính là vi phạm.
3. Tối đa max_words từ.
4. Tên lớp: mọi tên lớp xuất hiện phải có trong facts.
5. (bỏ từ D46: "model phân loại" nằm trong câu (a) do code viết)
6. Không có thẻ <think> hay </think> (chế độ suy nghĩ của model mở phải tắt, D45).
7–8. (chuyển từ D46 thành test của code ghép câu, llm/compose.py: cảnh báo bắt buộc và chữ "luật")
9. Không markdown: **, __, # đầu dòng, gạch đầu dòng đầu dòng.
10. Loại (i): số bằng một giá trị SHAP mà theo ngay sau là đơn vị (ft, ft/s, ft², lần, s) thì trượt, trừ khi số đó
    cũng là giá trị in của một đặc trưng có đúng đơn vị ấy.
(Sửa lần cuối trước khi đóng băng, 08/12/2026, D46)
11. Loại (i), đúng đặc trưng: phải nhắc tên 2 đặc trưng đầu của top_features (xếp theo |SHAP|); nhắc đặc trưng hạng 4
    hoặc 5 thì phải nhắc cả hạng 3. Khớp tên đầy đủ, không phân biệt hoa thường.
12. Cấm tên trường của facts (không phân biệt hoa thường): FIELD_NAMES.
13. Loại (i), chiều theo câu (tách theo dấu chấm): một giá trị SHAP trong câu là số có dấu +/− hoặc số đứng sau chữ
    "SHAP", trùng trị tuyệt đối với một SHAP của facts. SHAP > 0 thì câu phải có "làm tăng" và không có "làm giảm";
    SHAP < 0 thì ngược lại; câu có hai SHAP khác dấu thì trượt.
14. Không có ngoặc lồng: chuỗi ") (".
Loại (i) từ D46: văn bản được kiểm là phần (b) (đặc trưng) do LLM viết; số so với phần facts gửi cho LLM (payload).
15. (b) nhắc tối đa MAX_FEATURES = 3 đặc trưng.
16. (b) không có các chữ B_BANNED ("cảnh báo", "lưu ý", "xác suất", "luật"): những ý đó thuộc (a) và (c).
17. (b) tối đa MAX_WORDS_B = 80 từ; câu ghép (a) + (b) + (c) tối đa max_words = 120 từ.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Set

from smartcoach import numbers as nb
from smartcoach.llm.compose import compose
from smartcoach.llm.facts import Facts, PossessionFacts, payload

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
    """Numbers printed in the part of the facts sent to the LLM (payload)."""
    return [t for s in _strings(payload(f)) for t in nb.extract_tokens(_scrub(s))]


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


# D46: (b) of a possession: at most 3 features, at most 80 words, and none of the words of (a) and (c)
MAX_FEATURES = 3
MAX_WORDS_B = 80
B_BANNED = ["cảnh báo", "lưu ý", "xác suất", "luật"]


def b_banned_hits(text: str) -> List[str]:
    s = _norm(text)
    return [w for w in B_BANNED if _word_re(w).search(s)]


FIELD_NAMES = ["class caveat", "class_caveat", "caveat", "weak_rule_empty", "shap_note", "top_features", "facts",
               "level", "pred_class"]
NESTED = ") ("
_SENT = re.compile(r"\.(?=\s|$)")
_SIGNED = re.compile(r"([+\-−])\s?(\d+,\d+)")
_AFTER_SHAP = re.compile(r"SHAP", re.I)
_PLAIN_NUM = re.compile(r"(?<![\d,])(\d+,\d+)")


def field_name_hits(text: str) -> List[str]:
    s = _norm(text)
    return [w for w in FIELD_NAMES if _word_re(w).search(s)]


def _mentions(text: str, name: str) -> bool:
    return _norm(name) in _norm(text)


def feature_order_errors(text: str, f: PossessionFacts) -> List[str]:
    names = [x.name for x in f.top_features]
    said = [_mentions(text, n) for n in names]
    errs = []
    missing = [n for n, s in zip(names[:2], said[:2]) if not s]
    if missing:
        errs.append("thiếu đặc trưng có |SHAP| lớn nhất: " + ", ".join(f"\"{n}\"" for n in missing))
    later = [n for n, s in zip(names[3:], said[3:]) if s]
    if later and len(names) > 2 and not said[2]:
        errs.append(f"nhắc đặc trưng hạng 4–5 ({', '.join(later)}) mà bỏ đặc trưng hạng 3 (\"{names[2]}\")")
    return errs


def _shap_signs(sentence: str, f: PossessionFacts) -> List[int]:
    """Signs (+1/−1) of the SHAP values a sentence carries: signed numbers, or numbers after the word SHAP, whose
    absolute value is the printed |SHAP| of a top feature. Sign from facts when that |SHAP| is unique there, else from
    the text."""
    by_abs: dict = {}
    for x in f.top_features:
        by_abs.setdefault(x.shap.lstrip("+−-"), set()).add(-1 if x.shap[:1] in "−-" else 1)
    found = []                      # (position, abs, text sign or None)
    for m in _SIGNED.finditer(sentence):
        found.append((m.start(2), m.group(2), -1 if m.group(1) in "−-" else 1))
    k = _AFTER_SHAP.search(sentence)
    if k:
        seen = {p for p, _, _ in found}
        found += [(m.start(1), m.group(1), None) for m in _PLAIN_NUM.finditer(sentence, k.end()) if m.start(1) not in seen]
    out = []
    for _, a, ts in found:
        if a not in by_abs:
            continue
        fs = by_abs[a]
        out.append(next(iter(fs)) if len(fs) == 1 else (ts if ts is not None else 1))
    return out


def direction_errors(text: str, f: PossessionFacts) -> List[str]:
    errs = []
    for sent in _SENT.split(_scrub(text)):
        signs = _shap_signs(sent, f)
        if not signs:
            continue
        s = _norm(sent)
        up, down = "làm tăng" in s, "làm giảm" in s
        short = sent.strip()[:60]
        if len(set(signs)) > 1:
            errs.append(f"một câu có hai SHAP khác dấu: \"{short}…\"")
        elif signs[0] > 0 and not (up and not down):
            errs.append(f"SHAP dương nhưng câu không nói \"làm tăng\" (hoặc có \"làm giảm\"): \"{short}…\"")
        elif signs[0] < 0 and not (down and not up):
            errs.append(f"SHAP âm nhưng câu không nói \"làm giảm\" (hoặc có \"làm tăng\"): \"{short}…\"")
    return errs


@dataclass
class Result:
    ok: bool
    errors: List[str] = field(default_factory=list)
    unknown_numbers: List[str] = field(default_factory=list)

    def to_dict(self):
        return {"ok": self.ok, "errors": self.errors, "unknown_numbers": self.unknown_numbers}


def validate(text: str, f: Facts, max_words: int = 120) -> Result:
    """Loại (i): `text` là phần (b) do LLM viết (D46); câu ghép (a) + (b) + (c) chỉ còn kiểm độ dài.
    Loại (ii), (iii): `text` là cả đoạn."""
    errors: List[str] = []
    poss = isinstance(f, PossessionFacts)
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
    if poss:
        if n_words > MAX_WORDS_B:
            errors.append(f"phần đặc trưng quá dài: {n_words} từ, tối đa {MAX_WORDS_B}")
        n_all = len(compose(f, text).split())
        if n_all > max_words:
            errors.append(f"câu ghép quá dài: {n_all} từ, tối đa {max_words}")
    elif n_words > max_words:
        errors.append(f"quá dài: {n_words} từ, tối đa {max_words}")
    in_facts = classes_in(json.dumps(payload(f), ensure_ascii=False))
    extra = classes_in(text) - in_facts
    if extra:
        errors.append("nhắc tên lớp không có trong FACTS: " + ", ".join(sorted(extra)))
    if _THINK.search(text):
        errors.append("có thẻ <think> (chế độ suy nghĩ phải tắt)")
    if poss:
        bad = shap_with_unit(text, f)
        if bad:
            errors.append("đơn vị gắn vào SHAP: " + ", ".join(bad))
        errors += feature_order_errors(text, f)
        errors += direction_errors(text, f)
        n_feat = sum(_mentions(text, x.name) for x in f.top_features)
        if n_feat > MAX_FEATURES:
            errors.append(f"nhắc {n_feat} đặc trưng, tối đa {MAX_FEATURES}")
        owned = b_banned_hits(text)
        if owned:
            errors.append("phần đặc trưng có chữ thuộc câu đầu/câu cuối do hệ thống viết: " + ", ".join(owned))
    md = markdown_hits(text)
    if md:
        errors.append("có markdown: " + ", ".join(md))
    fields = field_name_hits(text)
    if fields:
        errors.append("có tên trường của FACTS: " + ", ".join(fields))
    if NESTED in text:
        errors.append("có ngoặc lồng \") (\"")
    return Result(ok=not errors, errors=errors, unknown_numbers=unknown)
