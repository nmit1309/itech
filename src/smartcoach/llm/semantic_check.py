"""Kiểm nghĩa câu AI của ô bối cảnh (loại ii) so với facts (D48), để sinh reports/llm/d48_semantic_errors.json.

Validator của loại (ii) so số theo trị tuyệt đối và không kiểm trạng thái đạt quy tắc. Ở đây, với mỗi lớp được câu
nhắc tới, kiểm thêm hai điều máy kiểm được:
- dấu: số câu viết có cùng trị tuyệt đối với hiệu trong facts nhưng khác dấu;
- đạt: câu nói lớp đạt quy tắc kết luận (hoặc không đủ bằng chứng) trái với `passed` của facts.
Các lỗi khác (khung so sánh, thứ tự nhóm, đơn vị) không kiểm bằng máy; chúng được mô tả bằng lời trong báo cáo.
Câu nằm trong cache đã chốt; facts dựng lại từ bundle và phải trùng facts lưu trong mục cache.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from smartcoach import numbers as nb
from smartcoach.llm.facts import ContextFacts

CHECKS = ["dấu của hiệu (diff_pp) so với facts, khi câu viết đúng trị tuyệt đối",
          "trạng thái đạt quy tắc kết luận (passed) so với facts"]
_SENT = re.compile(r"(?<=[.!?])\s+")


def num(s: str) -> float:
    t = nb.parse_number(s.strip())
    if t is None:
        raise ValueError(f"not a number: {s!r}")
    return t.value


def _numbers(sentence: str) -> List[float]:
    return [t.value for t in nb.extract_tokens(sentence)]


def _says_passed(sentence: str) -> Optional[bool]:
    s = sentence.lower()
    if "không đạt" in s or "không đủ bằng chứng" in s:
        return False
    if "đạt" in s:
        return True
    return None


def _same_abs(xs: List[float], want: float) -> Optional[float]:
    hit = [x for x in xs if abs(abs(x) - abs(want)) < 1e-9]
    return hit[0] if hit else None


def check_context(text: str, f: ContextFacts) -> Dict:
    """Per tactic of the facts: what the AI sentence says (diff, CI, passed) and the errors found."""
    rows = {r.tactic: {"tactic": r.tactic, "facts_diff_pp": num(r.diff_pp), "facts_ci": [num(x) for x in r.holm_ci],
                       "facts_passed": bool(r.passed), "mentioned": False, "ai_diff_pp": None, "ai_ci": None,
                       "ai_says_passed": None, "errors": []} for r in f.rows}
    rest = []
    for sent in _SENT.split(text.strip()):
        named = [t for t in rows if t in sent]
        if len(named) == 1:
            r = rows[named[0]]
            xs = _numbers(sent)
            r["mentioned"] = True
            r["ai_diff_pp"] = _same_abs(xs, r["facts_diff_pp"])
            ci = [_same_abs(xs, c) for c in r["facts_ci"]]
            r["ai_ci"] = ci if all(c is not None for c in ci) else None
            r["ai_says_passed"] = _says_passed(sent)
        elif not named and "còn lại" in sent.lower():
            rest.append(_says_passed(sent))
    for r in rows.values():
        if not r["mentioned"] and rest:
            r["ai_says_passed"] = rest[-1]
        if r["ai_diff_pp"] is not None and (r["ai_diff_pp"] > 0) != (r["facts_diff_pp"] > 0):
            r["errors"].append("dấu")
        if r["ai_ci"] is not None and any((a > 0) != (b > 0) for a, b in zip(r["ai_ci"], r["facts_ci"]) if b != 0):
            r["errors"].append("dấu CI")
        if r["ai_says_passed"] is not None and r["ai_says_passed"] != r["facts_passed"]:
            r["errors"].append("đạt")
    out = list(rows.values())
    return {"comparison": f.comparison, "dimension": f.dimension, "cell_x": f.cell_x, "cell_ref": f.cell_ref,
            "ai_text": text, "rows": out,
            "errors": [{"tactic": r["tactic"], "check": e} for r in out for e in r["errors"]]}


def summarize(n_items: int, by_kind: Dict[str, int], cells: Dict[str, Dict], identity: Dict[str, str]) -> Dict:
    wrong = sorted(k for k, c in cells.items() if c["errors"])
    return {"generated_by": "scripts/d48_semantic_errors.py",
            "about": "Câu AI loại (ii) qua validator nhưng sai nghĩa so với facts (D48); chỉ các kiểm tra trong "
                     "'checks'. Loại (i) do A, B chấm; loại (iii) không kiểm bằng máy ở đây.",
            "cache_identity": identity, "items_total": n_items, "items_by_kind": by_kind,
            "checked_kind": "context_cell", "checks": CHECKS, "items_checked": len(cells),
            "semantic_errors": len(wrong), "items_with_errors": wrong, "cells": cells}
