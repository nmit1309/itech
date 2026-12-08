"""Kiểm nghĩa câu AI của ô bối cảnh (D48) và file nguồn reports/llm/d48_semantic_errors.json."""

from __future__ import annotations

import json
from pathlib import Path

from smartcoach.llm import semantic_check as sc
from smartcoach.llm.facts import ContextFacts, ContextRow

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports" / "llm" / "d48_semantic_errors.json"


def _row(tactic, diff, lo, hi, passed):
    return ContextRow(tactic=tactic, diff_pp=diff, holm_ci=[lo, hi], passed=passed, signs_agree=True,
                      status="Đạt quy tắc kết luận" if passed else "Không đủ bằng chứng")


def _facts():
    return ContextFacts(comparison="C1", dimension="Thời gian", cell_x="x", cell_ref="r", n_x="10", n_ref="20",
                        note="n", rows=[_row("fast break", "+1,80", "−0,06", "3,73", False),
                                        _row("isolation", "+4,85", "2,30", "7,38", True),
                                        _row("motion offense", "−7,68", "−11,26", "−4,16", True),
                                        _row("pick-and-roll", "+1,04", "−1,37", "3,59", False)])


def test_correct_sentence_has_no_error():
    text = ('Lớp "motion offense" đạt quy tắc kết luận với hiệu −7,68 (CI Holm: −11,26 đến −4,16). '
            'Lớp "isolation" cũng đạt với hiệu +4,85 (CI Holm: 2,30 đến 7,38). Hai lớp còn lại không đủ bằng chứng.')
    c = sc.check_context(text, _facts())
    assert c["errors"] == []
    assert {r["tactic"]: r["ai_says_passed"] for r in c["rows"]} == {
        "fast break": False, "isolation": True, "motion offense": True, "pick-and-roll": False}


def test_flipped_sign_is_found_even_though_absolute_values_match():
    text = 'Lớp "motion offense" đạt quy tắc kết luận với hiệu +7,68 (CI Holm: −11,26 đến −4,16).'
    c = sc.check_context(text, _facts())
    assert c["errors"] == [{"tactic": "motion offense", "check": "dấu"}]
    r = c["rows"][2]
    assert r["ai_diff_pp"] == 7.68 and r["facts_diff_pp"] == -7.68


def test_claimed_pass_against_facts_is_found():
    text = "Model phân loại là fast break (+1,80), đạt quy tắc kết luận. Các lớp còn lại không đủ bằng chứng."
    c = sc.check_context(text, _facts())
    assert {"tactic": "fast break", "check": "đạt"} in c["errors"]
    assert {"tactic": "isolation", "check": "đạt"} in c["errors"]   # "còn lại ... không đủ" but isolation passed


def test_summary_counts_cells_with_errors():
    cells = {"C1": {"errors": [{"tactic": "a", "check": "dấu"}]}, "C2": {"errors": []}}
    s = sc.summarize(43, {"possession": 40}, cells, {"model": "m"})
    assert s["items_total"] == 43 and s["items_checked"] == 2
    assert s["semantic_errors"] == 1 and s["items_with_errors"] == ["C1"]


def test_committed_source_file_shape():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    assert d["generated_by"] == "scripts/d48_semantic_errors.py"
    assert d["items_total"] == 43 and d["items_by_kind"] == {"possession": 40, "context_cell": 2, "overview": 1}
    assert d["semantic_errors"] == 2 and d["items_with_errors"] == ["C1", "C2"]
    c1 = {r["tactic"]: r for r in d["cells"]["C1"]["rows"]}
    c2 = {r["tactic"]: r for r in d["cells"]["C2"]["rows"]}
    assert (c1["motion offense"]["facts_diff_pp"], c1["motion offense"]["ai_diff_pp"]) == (-7.68, 7.68)
    assert c2["fast break"]["facts_passed"] is False and c2["fast break"]["ai_says_passed"] is True
    assert all(c["validator_ok"] for c in d["cells"].values())


def test_script_regenerates_the_committed_file(tmp_path, monkeypatch):
    import importlib.util

    import pytest

    from tests.test_llm import REAL
    if not REAL or not (ROOT / "outputs/llm/cache").is_dir():
        pytest.skip("bundle or demo cache not on this machine")
    spec = importlib.util.spec_from_file_location("d48s", ROOT / "scripts/d48_semantic_errors.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "OUT", tmp_path / "d48.json")
    monkeypatch.setattr(m, "ROOT", tmp_path)
    assert m.main() == 0
    assert (tmp_path / "d48.json").read_bytes() == SRC.read_bytes()
