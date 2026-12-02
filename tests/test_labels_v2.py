"""3.5c supplement 2b: validation of the filled review_v2 sheet (fake ids, no real label)."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("labels_v2", ROOT / "scripts" / "labels_v2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


KEY = pd.DataFrame({"review_id": ["RA", "RB", "RC"], "T": [20, 0, 15]})


def _sheet(labels):
    return pd.DataFrame({"id": ["RA", "RB", "RC"], "duration_s": [3.0, 5.0, 4.0], "label": labels, "notes": ""})


def test_valid_sheet_and_blank_only_without_trajectory():
    m = _mod()
    out = m.check_sheet(_sheet(["Isolation ", None, "unclear"]), KEY)
    assert out["label"].tolist() == ["isolation", "", "unclear"]


@pytest.mark.parametrize("labels", [["", "", "unclear"], ["iso", "", "unclear"], ["ambiguous", "", "unclear"]])
def test_invalid_sheet_refused(labels):
    with pytest.raises(SystemExit, match="NOT BUILT"):
        _mod().check_sheet(_sheet(labels), KEY)


def test_missing_id_refused():
    with pytest.raises(SystemExit, match="ids differ"):
        _mod().check_sheet(_sheet(["unclear", "", "unclear"]).iloc[:2], KEY)
