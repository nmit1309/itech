"""D55 (blinding of the LLM rating) and D54 (term in the rating sheets): amendments of configs/llm_eval_prereg.yaml.
The keys registered before the cache was generated stay as they were; the amendments only add."""
from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "configs/llm_eval_prereg.yaml"


def _load():
    return yaml.safe_load(PREREG.read_text(encoding="utf-8"))


def test_registered_keys_unchanged_since_the_prereg_commit():
    old = yaml.safe_load(subprocess.run(["git", "show", "88bde85:configs/llm_eval_prereg.yaml"], cwd=ROOT,
                                        capture_output=True, check=True).stdout.decode("utf-8"))
    now = _load()
    assert {k: v for k, v in now.items() if k != "amendments"} == old


def test_d55_self_declaration_and_report_column():
    am = {a["id"]: a for a in _load()["amendments"]}
    d55 = am["D55"]
    assert d55["self_declaration"]["da_xem_nguon"]["values"] == ["có", "không", "không rõ"]
    assert "key.csv" in d55["self_declaration"]["when"] and "TRƯỚC" in d55["self_declaration"]["when"]
    assert d55["self_declaration"]["file"].startswith("outputs/llm_eval/")          # gitignored folder
    assert any('"đã xem nguồn: có/không/không rõ"' in r for r in d55["report"])
    assert any("KHÔNG MÙ" in r for r in d55["report"])
    assert "4 mục câu mẫu" in d55["finding"]


def test_d54_note_does_not_name_the_source_of_rated_items():
    note = {a["id"]: a for a in _load()["amendments"]}["D54"]["note"]
    assert "hậu vệ" in note and "4 câu hiển thị" in note
    assert "câu AI" not in note and "câu mẫu" not in note       # blinding: no source of rated items


def test_meaning_errors_found_outside_the_rated_sample():
    am = {a["id"]: a for a in _load()["amendments"]}["D54-overview"]
    items = [x["item"] for x in am["loi_nghia_ngoai_mau_cham"]]
    assert any("D48" in i for i in items) and any("tổng quan" in i for i in items)
    assert "Lỗi nghĩa phát hiện ngoài mẫu chấm" in am["report"]
