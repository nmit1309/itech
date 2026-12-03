"""kappa_blind.py and eval_review_v2.py with FAKE labels only (no hand label is read)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kb = _load("kappa_blind")


def fake(n=60, seed=0, p_agree=0.7):
    rng = np.random.default_rng(seed)
    labels = np.array(kb.STAGE2_LABELS, dtype=object)
    a = rng.choice(labels, n)
    other = np.array([rng.choice([l for l in labels if l != x]) for x in a], dtype=object)
    b = np.where(rng.random(n) < p_agree, a, other)
    return a, b


def test_metric_name_and_perfect_agreement():
    a, _ = fake()
    res = kb.kappa_tables(a, a.copy())
    assert res["five_class"]["metric"] == "kappa so với nhãn đồng thuận sau rà chéo"
    assert res["five_class"]["kappa"] == pytest.approx(1.0)
    cm = np.array(res["five_class"]["confusion_rows_consensus_cols_third"])
    assert cm.shape == (5, 5) and (cm == np.diag(np.diag(cm))).all() and cm.sum() == 60


def test_four_class_drops_unclear_pairs():
    a, b = fake(seed=1)
    res = kb.kappa_tables(a, b)
    four = res["four_class_unclear_dropped"]
    drop = int(((a == "unclear") | (b == "unclear")).sum())
    assert four["dropped_pairs_with_unclear"] == drop and four["n"] == 60 - drop
    assert np.array(four["confusion_rows_consensus_cols_third"]).shape == (4, 4)
    lo, hi = res["five_class"]["ci_possession"]["ci"]
    assert lo <= res["five_class"]["kappa"] <= hi


def test_kappa_matches_definition():
    a = np.array(["isolation", "isolation", "fast_break", "fast_break"], dtype=object)
    b = np.array(["isolation", "fast_break", "fast_break", "fast_break"], dtype=object)
    # po = 0.75, pe = 0.5*0.25 + 0.5*0.75 = 0.5 -> kappa 0.5
    assert kb.kappa_tables(a, b)["five_class"]["kappa"] == pytest.approx(0.5)


def test_read_filled_refusals(tmp_path):
    ids = ["Q1", "Q2", "Q3"]
    ok = tmp_path / "ok.csv"
    pd.DataFrame({"id": ids, "label": [" Isolation", "unclear", "fast_break\t"], "notes": ""}).to_csv(ok, index=False)
    s = kb.read_filled(ok, ids)
    assert s.to_dict() == {"Q1": "isolation", "Q2": "unclear", "Q3": "fast_break"}
    for labels, rows in ((["isolation", "", "fast_break"], ids), (["isolation", "zone", "fast_break"], ids),
                         (["isolation", "unclear"], ids[:2])):
        p = tmp_path / "bad.csv"
        pd.DataFrame({"id": rows, "label": labels, "notes": ""}).to_csv(p, index=False)
        with pytest.raises(SystemExit):
            kb.read_filled(p, ids)


def test_eval_review_v2_builds_then_scores(tmp_path):
    ev = _load("eval_review_v2")
    calls = []
    fake_lv2 = SimpleNamespace(V2=tmp_path / "missing.parquet",
                               main=lambda argv: calls.append(argv[0]) or 0)
    out = tmp_path / "out"
    out.mkdir()
    assert ev.run("sheet.csv", str(out), fake_lv2) == 0
    assert calls == ["build", "score"]
    assert "ĐỘ NHẠY" in (out / "SENSITIVITY.txt").read_text(encoding="utf-8")


def test_eval_review_v2_passes_source_and_flags_non_human(tmp_path):
    ev = _load("eval_review_v2")
    calls = []
    fake_lv2 = SimpleNamespace(V2=tmp_path / "missing.parquet", main=lambda argv: calls.append(argv) or 0)
    out = tmp_path / "out"
    out.mkdir()
    assert ev.run("sheet.csv", str(out), fake_lv2, source="ai_suggested") == 0
    assert calls[0][-2:] == ["--source", "ai_suggested"]
    text = (out / "SENSITIVITY.txt").read_text(encoding="utf-8")
    assert "ĐỘ NHẠY" in text and "KHÔNG PHẢI NGƯỜI" in text and "source=ai_suggested" in text


def test_eval_review_v2_stops_when_build_refuses(tmp_path):
    ev = _load("eval_review_v2")
    calls = []
    fake_lv2 = SimpleNamespace(V2=tmp_path / "missing.parquet", main=lambda argv: calls.append(argv[0]) or 2)
    assert ev.run("sheet.csv", str(tmp_path / "o"), fake_lv2) == 2
    assert calls == ["build"]


@pytest.mark.parametrize("pack", ["blind_pack_v1", "review_v2"])
def test_annotator_packs_hold_no_key_or_manifest(pack):
    """What the annotators receive: sheet.csv, HUONG_DAN.md, gifs/, images/ only (keys live in *_key/). Names only."""
    d = ROOT / "data" / "annotations" / pack
    if not d.exists():
        pytest.skip(f"{d} not on disk")
    top = {p.name for p in d.iterdir()}
    # returned/ (v1.1, D31): sheets sent back by the labelers, kept read-only next to the pack; csv only
    assert top <= {"sheet.csv", "HUONG_DAN.md", "gifs", "images", "returned"}, top
    if (d / "returned").exists():
        assert {p.suffix.lower() for p in (d / "returned").rglob("*") if p.is_file()} <= {".csv"}
    media = {p.suffix.lower() for sub in ("gifs", "images") if (d / sub).exists() for p in (d / sub).rglob("*") if p.is_file()}
    assert media <= {".gif", ".png"}, media
