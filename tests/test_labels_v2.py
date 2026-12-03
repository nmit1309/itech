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


def test_build_requires_source():
    with pytest.raises(SystemExit):
        _mod().main(["build", "--filled", "x.csv"])
    with pytest.raises(SystemExit):
        _mod().main(["build", "--filled", "x.csv", "--source", "robot"])


def _report():
    spec = importlib.util.spec_from_file_location("review_v2_report", ROOT / "scripts" / "review_v2_report.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("label,notes,group", [
    ("isolation", "tranh bóng rồi tự dứt điểm", "co_chien_thuat"),
    ("", "Không dựng được quỹ đạo", "loi_du_lieu"),
    ("unclear", "Không thấy bóng; dữ liệu lỗi", "loi_du_lieu"),
    ("unclear", "Ném phạt", "nem_phat"),
    ("unclear", "Bóng chết / ném biên", "nem_bien_bong_chet"),
    ("unclear", "Ném biên cuối sân", "nem_bien_bong_chet"),
    ("unclear", "Tranh bóng dưới rổ / putback", "tranh_bong_bat_bang"),
    ("unclear", "Pha quá ngắn", "khac_chua_xep"),
    ("unclear", None, "khac_chua_xep"),
])
def test_code_note(label, notes, group):
    assert _report().code_note(label, notes) == group


def test_transitions_and_groups_fake():
    m = _report()
    log = pd.DataFrame({"label_v1": ["isolation", "unclear", "isolation", "unclear"],
                        "label_v2": ["unclear", "unclear", "isolation", ""],
                        "status": ["labeled", "labeled", "labeled", "missing"],
                        "matched_to_pipeline": [True, False, True, False], "half": ["B", "A", "B", "A"],
                        "notes_group": ["nem_phat", "khac_chua_xep", "co_chien_thuat", "loi_du_lieu"]})
    subs = m.subsets(log)
    assert subs["e_main_v1"].sum() == 2 and subs["e_main_v2"].sum() == 1
    tr = m.transitions(log, subs)
    allrows = tr[tr.subset == "all"].set_index("label_v1")
    assert allrows.at["isolation", "unclear"] == 1 and allrows.at["unclear", "missing"] == 1
    assert allrows["total"].sum() == 4
    g = m.groups_table(log, subs).set_index("subset")
    assert g.at["all", "not_organized_lo"] == 2 and g.at["all", "not_organized_hi"] == 3
