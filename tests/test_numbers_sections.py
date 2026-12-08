"""Sổ số liệu: tài liệu con theo mục ("file.md#name"), locator num= trong chuỗi YAML, và forbidden_sources."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from smartcoach import numbers as nb

ROOT = Path(__file__).resolve().parents[1]
DOC = "r.md"
TEXT = """# Báo cáo
Bảng: 2 lần trượt, 43 mục.

## D48
Kết quả 2/43 câu sai nghĩa.

### C1
Còn dưới 2 phút, hiệu +7,68.

### C2
Hiệp 1 so với hiệp 4.

## Hạn chế
Một dòng 6.
"""
SPECS = {DOC: {"scope": "strict"},
         "r.md#d48": {"scope": "strict", "file": DOC, "section": "## D48"},
         "r.md#c1": {"scope": "strict", "file": DOC, "section": "### C1"},
         "r.md#c2": {"scope": "strict", "file": DOC, "section": "### C2"}}


@pytest.fixture
def root(tmp_path):
    (tmp_path / DOC).write_text(TEXT, encoding="utf-8")
    return tmp_path


def _printed(root, doc):
    return [t.printed for t in nb.extract_tokens(nb.doc_text(root, doc, SPECS))]


def test_sections_split_the_file_without_overlap(root):
    assert _printed(root, DOC) == ["2", "43", "6"]
    assert _printed(root, "r.md#d48") == ["2", "43"]
    assert _printed(root, "r.md#c1") == ["2", "+7,68"]
    assert _printed(root, "r.md#c2") == ["1", "4"]
    every = sorted(p for d in SPECS for p in _printed(root, d))
    assert every == sorted(t.printed for t in nb.extract_tokens(TEXT))   # each token in exactly one document


def test_line_numbers_are_those_of_the_file(root):
    t = nb.extract_tokens(nb.doc_text(root, "r.md#c1", SPECS))
    assert t[0].line == TEXT.splitlines().index("Còn dưới 2 phút, hiệu +7,68.") + 1


def test_section_heading_must_exist_once(root):
    with pytest.raises(ValueError):
        nb.doc_text(root, "r.md#x", {**SPECS, "r.md#x": {"file": DOC, "section": "## Không có"}})


def test_scan_docs_and_exists_use_the_file(root):
    assert nb.doc_exists(root, "r.md#c2", SPECS)
    assert {d: len(ts) for d, ts in nb.scan_docs(root, list(SPECS), SPECS).items()} == {
        DOC: 3, "r.md#d48": 2, "r.md#c1": 2, "r.md#c2": 2}


def test_num_locator_reads_a_number_inside_rule_text(tmp_path):
    p = tmp_path / "pre.yaml"
    p.write_text(yaml.safe_dump({"t": {"lt2": "game_clock_start < 120", "mid": "120 <= c <= 360"}}), encoding="utf-8")
    assert nb.resolve(p, "key=t.lt2;num=0") == 120.0
    assert nb.resolve(p, "key=t.mid;num=1") == 360.0
    with pytest.raises(KeyError):
        nb.resolve(p, "key=t.lt2;num=1")
    assert nb.matches(120.0, 2.0, 0, 1 / 60)   # 120 s printed as "2 phút"


def test_real_prereg_thresholds_resolve():
    p = ROOT / "configs" / "3d2_prereg.yaml"
    assert nb.resolve(p, "key=tier_a.time_left.lt2;num=0") == 120.0
    assert nb.resolve(p, "key=tier_a.time_left.gt6;num=0") == 360.0


def _check_mod():
    spec = importlib.util.spec_from_file_location("check_numbers_s", ROOT / "scripts" / "check_numbers.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_forbidden_source_is_reported():
    m = _check_mod()
    docs = {"r.md#d48": {"forbidden_sources": ["reports/llm/auto_metrics.json"]}}
    bad = {"id": "x-1", "doc": "r.md#d48", "printed": "2", "source_file": "reports/llm/auto_metrics.json"}
    ok = {**bad, "source_file": "reports/llm/d48_semantic_errors.json"}
    assert m.forbidden_sources([ok], docs) == []
    assert len(m.forbidden_sources([bad, ok], docs)) == 1
    assert m.forbidden_sources([{**bad, "doc": "r.md"}], docs) == []   # other documents may use it


def test_real_d48_sections_never_take_numbers_from_the_failure_counts():
    """Every number of the D48 section of the auto-metrics report has a registry row, none from auto_metrics.json."""
    scope = yaml.safe_load((ROOT / "configs" / "numbers_scope.yaml").read_text(encoding="utf-8"))["docs"]
    d48 = [d for d in scope if d.startswith("reports/4b_llm_auto_metrics.md#d48")]
    assert len(d48) == 3
    assert all("reports/llm/auto_metrics.json" in scope[d]["forbidden_sources"] for d in d48)
    reg = [r for r in nb.read_registry(ROOT / "reports" / "numbers_registry.csv") if r["doc"] in d48]
    assert reg and not [r for r in reg if r["source_file"] == "reports/llm/auto_metrics.json"]
    want = {("reports/4b_llm_auto_metrics.md#d48", p) for p in ("2", "43", "+7,68", "−7,68")}
    have = {(r["doc"], r["printed"]): r["source_file"] for r in reg}
    assert all(have.get(k) == "reports/llm/d48_semantic_errors.json" for k in want)
    c1 = {r["printed"]: r for r in reg if r["doc"].endswith("#d48-c1")}
    assert c1["2"]["source_file"] == c1["6"]["source_file"] == "configs/3d2_prereg.yaml"
