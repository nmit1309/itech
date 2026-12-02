"""Phase 3.5b B1-B3: single-annotator evaluator helpers (no real hand label is read here)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

from smartcoach.evaluation import manual_eval as me

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("evaluate_stage2_single", ROOT / "scripts" / "evaluate_stage2_single.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evaluate_stage2_single"] = mod
    spec.loader.exec_module(mod)
    return mod


def _fake(n_games=9, per_game=12, seed=0):
    rng = np.random.default_rng(seed)
    true = np.array(rng.choice(me.TACTICS4, size=n_games * per_game), dtype=object)
    games = np.repeat([f"g{i}" for i in range(n_games)], per_game)
    return true, games


def test_paired_bootstrap_identical_models_is_zero():
    true, games = _fake()
    pred = true.copy()
    pred[::3] = "ambiguous"
    res = me.paired_bootstrap_macro_f1(true, [pred], [pred], games, 200, 1, 0.95)
    assert res["diff"] == 0 and res["ci_lo"] == 0 and res["ci_hi"] == 0 and res["n_units"] == 9


def test_paired_bootstrap_better_model_positive_and_seed_mean():
    true, games = _fake()
    good, bad = true.copy(), np.full(len(true), "ambiguous", dtype=object)
    res = me.paired_bootstrap_macro_f1(true, [good, good], [bad], games, 200, 1, 0.95)
    assert res["diff"] == 1.0 and res["ci_lo"] > 0.9
    # mean over seeds of metrics: one perfect seed and one all-wrong seed average to 0.5
    half = me.paired_bootstrap_macro_f1(true, [good, bad], [bad], games, 200, 1, 0.95)
    assert abs(half["diff"] - 0.5) < 1e-12


def test_paired_bootstrap_drops_other_rows():
    true, games = _fake()
    true[:5] = me.OTHER
    res = me.paired_bootstrap_macro_f1(true, [true], [true], games, 50, 1, 0.95)
    assert res["n"] == len(true) - 5


def test_balanced_accuracy_skips_absent_classes():
    r = {"recall_a": 1.0, "support_a": 3, "recall_b": 0.5, "support_b": 2, "recall_c": 0.0, "support_c": 0}
    assert me.balanced_accuracy(r, ["a", "b", "c"]) == 0.75


def test_script_refuses_without_single_annotator_flag(capsys):
    mod = _script()
    assert mod.main(["predict"]) == 2
    assert "--single-annotator" in capsys.readouterr().out


def test_ids_sha_matches_eval_sets_convention():
    mod = _script()
    import hashlib
    ids = ["b", "a"]
    assert mod.ids_sha(ids) == hashlib.sha256(b"a\nb").hexdigest()


def test_config_lists_registered_models_and_flags():
    from smartcoach.config import load_config
    cfg = load_config(ROOT / "configs" / "eval_manual_35b.yaml")
    assert cfg["single_annotator"] is True
    reg = [m["name"] for m in cfg["models"] if m["group"] == "registered"]
    assert [r.split("_")[0] for r in reg] == ["M1", "M2", "M3", "M4", "M5", "M6"]
    assert all("35b_rerun" not in m.get("run_dir", "") and "stage35b_convergence" not in m.get("run_dir", "")
               for m in cfg["models"]), "old M1-M6 checkpoints must not be scored on hand labels"
    assert cfg["bootstrap"] == {"n": 2000, "seed": 20261111, "level": 0.95}
