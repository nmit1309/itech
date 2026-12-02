"""Phase 3.5b-0: Stage 2 hand-label import, note tagger, blind pack selection and leak checks."""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smartcoach.labeling.stage2 import (
    HIDDEN_COLUMNS, STAGE2_LABELS, Stage2LabelError, bootstrap_kappa, clean_label, cohen_kappa, fold,
    leak_problems, random_ids, read_stage2_labels, select_blind, tag_note,
)

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/annotations/blind_pack_v1"
KEY = ROOT / "data/annotations/blind_key/blind_key_v1.csv"
AUDIT = ROOT / "data/annotations/audit_v1/stage2_audit_v1.parquet"


def _sheet(tmp_path, labels, notes=None):
    n = len(labels)
    df = pd.DataFrame({
        "possession_id": [f"0021500490_{i:04d}" for i in range(n)], "game_id": "21500490", "quarter": "1",
        "game_clock_start": "100.0", "duration_sec": "5.0", "suggested_tactic": "isolation", "top_score": "1",
        "margin": "0.5", "needs_manual_review": "FALSE", "final_label": labels, "note": notes or [""] * n,
    })
    path = tmp_path / "sheet.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def test_clean_label_strips_tabs_and_spaces():
    assert clean_label("  \tfast_break\t ") == "fast_break"
    assert clean_label(" motion_offense\t") == "motion_offense"


def test_import_strips_and_pads_game(tmp_path):
    labels, audit = read_stage2_labels(_sheet(tmp_path, ["\tisolation", "unclear ", "pick_and_roll"]))
    assert labels["final_label"].tolist() == ["isolation", "unclear", "pick_and_roll"]
    assert labels["game_id"].iloc[0] == "0021500490"
    assert audit["labels_with_extra_whitespace"] == 2
    assert labels["row_order"].tolist() == [1, 2, 3]


def test_import_refuses_unknown_label(tmp_path):
    with pytest.raises(Stage2LabelError, match="other"):
        read_stage2_labels(_sheet(tmp_path, ["isolation", "other"]))


def test_tagger_accent_insensitive():
    assert fold("Phòng thủ về đủ") == "phong thu ve du"
    assert "early_offense" in tag_note("phòng thủ về đủ từ giây 1")
    assert "early_offense" in tag_note("phong thu ve du tu giay 1")
    assert tag_note("[ném phạt] giây 0-3") == ["free_throw"]
    assert "screen_false_positive" in tag_note("n_screens_new=1 nghi báo nhầm")
    assert tag_note("") == []


def test_select_blind_is_stratified_and_deterministic():
    rng = np.random.default_rng(0)
    pool = pd.DataFrame({"final_label": rng.choice(STAGE2_LABELS, 120), "game_id": rng.choice(list("abcdef"), 120)})
    a, b = select_blind(pool, 30, 7), select_blind(pool, 30, 7)
    assert len(a) == 30 and a.index.is_unique and a.index.equals(b.index)
    share = pool["final_label"].value_counts(normalize=True) * 30
    got = a["final_label"].value_counts()
    assert all(abs(got.get(k, 0) - v) <= 1 for k, v in share.items())


def test_random_ids_hold_no_digits():
    ids = random_ids(200, np.random.default_rng(1))
    assert len(set(ids)) == 200 and not any(re.search(r"\d", i) for i in ids)


def test_leak_problems_catches_columns_and_values():
    sheet = pd.DataFrame({"id": ["QABCD"], "label": [""], "suggested_tactic": ["isolation"]})
    assert any("suggested_tactic" in p for p in leak_problems(sheet, []))
    sheet = pd.DataFrame({"id": ["0021500490_0001"], "label": [""]})
    assert leak_problems(sheet, ["0021500490_0001"])
    assert leak_problems(pd.DataFrame({"id": ["QABCD"], "label": [""], "notes": [""]}), ["0021500490"]) == []


def test_cohen_kappa_and_bootstrap():
    a = ["x", "y", "x", "y"]
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa(a, ["y", "x", "y", "x"]) == -1.0
    ci = bootstrap_kappa(a * 10, a * 10, None, 200, 0)
    assert ci["ci"] == [1.0, 1.0]
    ci = bootstrap_kappa(a * 10, a * 10, list("ab") * 20, 200, 0)
    assert ci["n_units"] == 2


@pytest.mark.skipif(not (PACK / "sheet.csv").exists(), reason="blind pack not exported on this machine")
def test_real_blind_pack_leaks_nothing():
    sheet = pd.read_csv(PACK / "sheet.csv", dtype=str, keep_default_na=False)
    assert list(sheet.columns) == ["id", "label", "notes"]
    assert not set(sheet.columns) & set(HIDDEN_COLUMNS)
    assert (sheet["label"] == "").all() and (sheet["notes"] == "").all()
    assert sheet["id"].tolist() == sorted(sheet["id"])  # order carries no information
    audit = pd.read_parquet(AUDIT)
    secrets = [*audit["possession_id"], *audit["game_id"], *audit["pipe_id"].dropna()]
    assert leak_problems(sheet, secrets) == []
    files = [p for p in PACK.rglob("*") if p.is_file()]
    assert {p.stem for p in files if p.suffix in (".png", ".gif")} <= set(sheet["id"])
    text = (PACK / "HUONG_DAN.md").read_text(encoding="utf-8")
    assert not re.search(r"\d{6,}", text) and not any(s in text for s in secrets)
    for p in files:  # the key never travels with the pack
        assert "key" not in p.name.lower()


@pytest.mark.skipif(not KEY.exists(), reason="blind key not on this machine")
def test_blind_key_matches_pack_and_is_balanced():
    key = pd.read_csv(KEY, dtype=str)
    sheet = pd.read_csv(PACK / "sheet.csv", dtype=str, keep_default_na=False)
    assert set(key["blind_id"]) == set(sheet["id"]) and len(key) == 60
    first = key["row_order"].astype(int) <= 150
    assert first.sum() == 30 and (~first).sum() == 30
    assert key["pipe_id"].notna().all()
