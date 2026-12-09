"""check_demo's console summary prints only the number of template items, never their ids (blinding while A and B
rate the LLM sample, D55). The --json file keeps the list (gitignored, outputs/llm_eval/ rules)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _check_demo():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import check_demo
        return check_demo
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def test_summary_prints_count_not_ids():
    cd = _check_demo()
    ids = ["0021500999_0001", "0021500999_0002", "0021500998_0003"]
    r = {"checked": 40, "demo_possessions": 40, "sources": {"LLM": 37, "template": 3}, "template_items": ids,
         "context_cells_shown": 2, "seconds": 1.0}
    line = cd.summary_line(r)
    assert "số câu mẫu 3" in line
    assert not any(i in line for i in ids)
    assert not re.search(r"\d{10}_\d+", line)                 # no possession id of any form


def test_main_prints_template_list_only_through_summary_line():
    src = (ROOT / "scripts/check_demo.py").read_text(encoding="utf-8")
    main = src.split("def main(", 1)[1]
    assert "template_items" not in main and "summary_line(r)" in main
