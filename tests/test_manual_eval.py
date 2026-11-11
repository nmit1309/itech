"""Phase 3.5b-prep: manual-label evaluator, tested on FAKE hand labels generated here (no real hand label exists)."""

import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

from smartcoach.evaluation import manual_eval as me
from smartcoach.training import stage35a_queue as q
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
LABELS5 = me.TACTICS4 + ["other"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_manual(tmp_path, n=60, fleiss=0.7, seed=0, label_override=None):
    """FAKE hand labels in the import_annotations.py format."""
    rng = np.random.default_rng(seed)
    games = [f"00215000{g:02d}" for g in rng.integers(1, 11, n)]
    labels = rng.choice(LABELS5, n) if label_override is None else label_override
    frame = pd.DataFrame({"possession_id": [f"{g}_{i:04d}" for i, g in enumerate(games)], "game_id": games,
                          "label": labels, "label_source": "manual", "n_annotators": 1,
                          "unanimous": [i % 7 != 0 for i in range(n)]})
    mpath, apath = tmp_path / "manual_labels.csv", tmp_path / "agreement.json"
    frame.to_csv(mpath, index=False)
    apath.write_text(json.dumps({"n_shared": 50, "cohen": {"A-B": 0.7, "A-C": 0.65, "B-C": 0.72}, "fleiss": fleiss}))
    return frame, mpath, apath


def _fake_run(run_dir, train_ids, exclude=True):
    wb.write_provenance(run_dir, {"train": train_ids, "val": []},
                        {"exclude_annotated": exclude, "class_names": me.TACTICS4 + ["ambiguous"],
                         "feature_names": ["T"]}, commit="abc")


# ---------------------------------------------------------------- refuses to run

def test_refuses_without_hand_labels(tmp_path):
    with pytest.raises(me.ManualLabelsMissing):
        me.load_manual_labels(tmp_path / "manual_labels.csv", tmp_path / "agreement.json", 0.6)


def test_script_exits_without_hand_labels_and_writes_nothing(tmp_path):
    mod = _load("evaluate_on_manual", ROOT / "scripts" / "evaluate_on_manual.py")
    cfg = (ROOT / "configs" / "eval_manual.yaml").read_text(encoding="utf-8")
    cfg = cfg.replace("data/real/annotation/manual_labels.csv", (tmp_path / "none.csv").as_posix())
    (tmp_path / "c.yaml").write_text(cfg, encoding="utf-8")
    out = tmp_path / "out"
    assert mod.main(["--config", str(tmp_path / "c.yaml"), "--out", str(out)]) == 2
    assert not out.exists()


def test_refuses_low_kappa_bad_labels_and_bad_source(tmp_path):
    _, m, a = _fake_manual(tmp_path, fleiss=0.55)
    with pytest.raises(me.ManualLabelsInvalid, match="kappa"):
        me.load_manual_labels(m, a, 0.6)
    _, m, a = _fake_manual(tmp_path, n=3, label_override=["isolation", "ambiguous", "other"])
    with pytest.raises(me.ManualLabelsInvalid, match="labels outside"):
        me.load_manual_labels(m, a, 0.6)
    frame, m, a = _fake_manual(tmp_path)
    frame.assign(label_source="weak").to_csv(m, index=False)
    with pytest.raises(me.ManualLabelsInvalid, match="label_source"):
        me.load_manual_labels(m, a, 0.6)
    frame, m, a = _fake_manual(tmp_path)
    got, agreement = me.load_manual_labels(m, a, 0.6)
    assert len(got) == len(frame) and got["unanimous"].dtype == bool and agreement["fleiss"] == 0.7


def test_refuses_model_trained_on_hand_labeled_possession(tmp_path):
    frame, _, _ = _fake_manual(tmp_path)
    ids = frame["possession_id"].tolist()
    clean = tmp_path / "clean"
    _fake_run(clean, ["0021599999_0001"])
    assert me.check_not_in_training(ids, clean)["exclude_annotated"] is True
    leak = tmp_path / "leak"
    _fake_run(leak, ["0021599999_0001", ids[3]])
    with pytest.raises(me.TrainingOverlap, match="1 hand-labeled"):
        me.check_not_in_training(ids, leak)
    val_leak = tmp_path / "val_leak"
    wb.write_provenance(val_leak, {"train": [], "val": [ids[0]]}, {"exclude_annotated": True}, commit="abc")
    with pytest.raises(me.TrainingOverlap):
        me.check_not_in_training(ids, val_leak)
    off = tmp_path / "off"
    _fake_run(off, [], exclude=False)
    with pytest.raises(me.TrainingOverlap, match="exclude_annotated"):
        me.check_not_in_training(ids, off)
    with pytest.raises(me.TrainingOverlap, match="provenance"):
        me.check_not_in_training(ids, tmp_path / "no_provenance")


def test_script_exits_on_overlap_before_loading_data(tmp_path):
    frame, m, a = _fake_manual(tmp_path)
    run = tmp_path / "runs" / "M_s{seed}"
    for s in (42, 43, 44):
        _fake_run(Path(str(run).format(seed=s)), [frame["possession_id"].iloc[0]] if s == 43 else [])
    cfg = {"source": "P1", "manual_labels": m.as_posix(), "agreement": a.as_posix(), "kappa_min": 0.6,
           "out_dir": tmp_path.as_posix(), "seeds": [42, 43, 44], "bootstrap": {"n": 10, "seed": 1, "level": 0.95},
           "weighting": {"key_csv": "none.csv", "cells": ["weak_label", "T_bin"]},
           "models": [{"name": "M", "kind": "tabular", "run_dir": run.as_posix()}]}
    import yaml
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    mod = _load("evaluate_on_manual2", ROOT / "scripts" / "evaluate_on_manual.py")
    assert mod.main(["--config", str(tmp_path / "c.yaml"), "--out", str(tmp_path / "out")]) == 3
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------- mapping

def test_other_ambiguous_mapping_follows_spec():
    true = np.array(["isolation", "other", "fast_break", "other"], dtype=object)
    pred = np.array(["isolation", "ambiguous", "ambiguous", "pick_and_roll"], dtype=object)
    # primary: hand "other" rows are dropped, predicted ambiguous on a tactic row is wrong
    assert me.scheme_rows(true, "4class").tolist() == [True, False, True, False]
    r4 = me.evaluate_predictions(true, pred, ["g1", "g1", "g2", "g2"], "4class", 20, 0, 0.95)
    assert r4["n"] == 2 and r4["accuracy"] == 0.5 and r4["n_pred_outside"] == 1
    assert r4["recall_fast_break"] == 0.0 and r4["f1_isolation"] == 1.0
    # secondary: other (hand) and ambiguous (pred) become one class; nothing else changes
    assert me.map_true(true, "5class").tolist() == ["isolation", me.OTHER_AMBIGUOUS, "fast_break", me.OTHER_AMBIGUOUS]
    assert me.map_pred(pred, "5class").tolist() == ["isolation", me.OTHER_AMBIGUOUS, me.OTHER_AMBIGUOUS, "pick_and_roll"]
    assert me.map_pred(["other"], "5class").tolist() == ["other"]       # "other" is never a model output
    assert me.map_true(["ambiguous"], "5class").tolist() == ["ambiguous"]  # and never a hand label
    r5 = me.evaluate_predictions(true, pred, ["g1", "g1", "g2", "g2"], "5class", 20, 0, 0.95)
    assert r5["n"] == 4 and r5["accuracy"] == 0.5 and r5["support_" + me.OTHER_AMBIGUOUS] == 2


def test_point_metrics_match_sklearn():
    rng = np.random.default_rng(5)
    true = rng.choice(LABELS5, 300)
    pred = rng.choice(me.TACTICS4 + ["ambiguous"], 300)
    games = rng.integers(0, 12, 300).astype(str)
    for scheme in ("4class", "5class"):
        keep = me.scheme_rows(true, scheme)
        t, p = me.map_true(true[keep], scheme), me.map_pred(pred[keep], scheme)
        r = me.evaluate_predictions(true, pred, games, scheme, 50, 0, 0.95)
        assert r["macro_f1"] == pytest.approx(f1_score(t, p, labels=me.SCHEMES[scheme], average="macro", zero_division=0))
        assert r["accuracy"] == pytest.approx(accuracy_score(t, p))
    w = rng.uniform(0.5, 3, 300)
    keep = me.scheme_rows(true, "4class")
    rw = me.evaluate_predictions(true, pred, games, "4class", 50, 0, 0.95, w)
    assert rw["macro_f1"] == pytest.approx(f1_score(true[keep], pred[keep], labels=me.TACTICS4, average="macro",
                                                    sample_weight=w[keep], zero_division=0))


# ---------------------------------------------------------------- bootstrap

def test_game_bootstrap_resamples_whole_games():
    # game A: all correct, game B: all wrong -> resampling games can only give accuracy 0, 0.5 or 1
    t = np.zeros(200, dtype=int)
    p = np.r_[np.zeros(100, dtype=int), np.ones(100, dtype=int)]
    games = np.array(["A"] * 100 + ["B"] * 100)
    by_game = me.bootstrap_stats(t, p, 4, games, 500, 3)["accuracy"]
    assert set(np.round(by_game, 6)) <= {0.0, 0.5, 1.0} and len(set(np.round(by_game, 6))) == 3
    by_poss = me.bootstrap_stats(t, p, 4, np.arange(200), 500, 3)["accuracy"]
    assert 0.35 < by_poss.min() and by_poss.max() < 0.65


def test_cluster_bootstrap_equals_explicit_resampling():
    rng = np.random.default_rng(11)
    n, k = 90, 5
    t = rng.integers(0, k, n)
    p = rng.integers(0, k + 1, n)
    games = rng.choice([f"g{i}" for i in range(9)], n)
    uniq, inv = np.unique(games, return_inverse=True)
    stats = me.bootstrap_stats(t, p, k, games, 40, 7)
    counts = me.bootstrap_counts(len(uniq), 40, np.random.default_rng(7))
    for b in range(40):
        idx = np.concatenate([np.repeat(np.where(inv == u)[0], c) for u, c in enumerate(counts[b])])
        ref = me.scores_from_confusion(me.confusion(t[idx], p[idx], k))
        assert stats["macro_f1"][b] == pytest.approx(ref["macro_f1"])
        assert stats["accuracy"][b] == pytest.approx(ref["accuracy"])
    assert counts.sum(axis=1).tolist() == [len(uniq)] * 40   # whole games drawn, as many as there are games


# ---------------------------------------------------------------- weights, end to end

def test_poststrat_weights():
    sample = pd.DataFrame({"possession_id": ["a", "b", "c"], "weak_label": ["x", "x", "y"], "T_bin": ["0", "0", "1"]})
    population = pd.DataFrame({"weak_label": ["x"] * 10 + ["y"] * 3 + ["z"] * 2, "T_bin": ["0"] * 10 + ["1"] * 3 + ["0"] * 2})
    w, info = me.poststrat_weights(sample, population, ["weak_label", "T_bin"])
    assert w.to_dict() == {"a": 5.0, "b": 5.0, "c": 3.0}
    assert info["population_share_uncovered"] == pytest.approx(2 / 15)


def test_evaluate_all_on_fake_labels(tmp_path):
    frame, m, a = _fake_manual(tmp_path, n=80, seed=2)
    manual, agreement = me.load_manual_labels(m, a, 0.6)
    split = {g: ("train" if int(g[-2:]) <= 6 else "val" if int(g[-2:]) <= 8 else "test") for g in manual["game_id"]}
    perfect = manual["label"].where(manual["label"] != "other", "ambiguous").tolist()
    preds = {("perfect", 42): perfect, ("all_ambiguous", None): ["ambiguous"] * len(manual)}
    weights = pd.Series(np.linspace(1, 2, len(manual)), index=manual["possession_id"])
    rows = me.evaluate_all(manual, preds, split, 100, 0, 0.95, weights)
    assert len(rows) == 2 * 3 * 2 * 2
    for r in rows:
        if r["model"] == "perfect":
            assert r["macro_f1"] == pytest.approx(1.0) and r["macro_f1_ci_game_lo"] <= 1.0
        if r["model"] == "all_ambiguous" and r["scheme"] == "4class":
            assert r["macro_f1"] == 0.0
    n = {(r["subset"], r["scheme"]): r["n"] for r in rows if r["model"] == "perfect" and r["weighting"] == "unweighted"}
    assert n[("all", "5class")] == 80 and n[("all", "4class")] == int((manual["label"] != "other").sum())
    assert n[("valtest_games", "5class")] == sum(split[g] != "train" for g in manual["game_id"])
    assert n[("unanimous", "5class")] == int(manual["unanimous"].sum())
    k = [r for r in rows if r["model"] == "perfect" and r["scheme"] == "5class" and r["weighting"] == "unweighted"]
    assert k[0]["kappa_model_human"] == pytest.approx(1.0)
    assert me.human_kappa(agreement)["cohen_mean"] == pytest.approx(np.mean([0.7, 0.65, 0.72]))
    summary = me.summarize_over_seeds(rows)
    assert set(summary["model"]) == {"perfect", "all_ambiguous"}


# ---------------------------------------------------------------- provenance of the models to be scored

def test_run_tabular_saves_model_before_test(tmp_path):
    rng = np.random.default_rng(0)
    X = {s: rng.normal(size=(40, 3)) for s in wb.SPLITS}
    y = {s: rng.integers(0, 5, 40) for s in wb.SPLITS}
    cfgs = {"xgboost": {"n_estimators": 10, "early_stopping_rounds": 5, "learning_rate": 0.3, "max_depth": 2,
                        "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "n_jobs": 1}}
    res = wb.run_tabular("xgboost", X, y, me.TACTICS4 + ["ambiguous"], 42, cfgs, tmp_path / "r", save_model=True)
    import pickle
    with open(tmp_path / "r" / wb.MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    from smartcoach.training.metrics import compute_metrics
    assert compute_metrics(y["test"], model.predict(X["test"]), me.TACTICS4 + ["ambiguous"])["macro_f1"] == res["test"]["macro_f1"]
    with pytest.raises(RuntimeError, match="already evaluated"):
        wb.run_tabular("xgboost", X, y, me.TACTICS4 + ["ambiguous"], 42, cfgs, tmp_path / "r", save_model=True)


def test_require_clean_tree(tmp_path):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "f.txt").write_text("x")
    subprocess.run(git + ["-C", str(tmp_path), "add", "f.txt"], check=True)
    subprocess.run(git + ["-C", str(tmp_path), "commit", "-q", "-m", "x"], check=True)
    commit = wb.require_clean_tree(tmp_path)
    assert len(commit) == 40 and not commit.endswith("-dirty")
    (tmp_path / "g.txt").write_text("y")
    assert wb.git_state(tmp_path).endswith("-dirty")
    with pytest.raises(RuntimeError, match="clean commit"):
        wb.require_clean_tree(tmp_path)


def test_compare_results_reports_identical_and_differences():
    rwb = _load("run_weak_baselines_cmp", ROOT / "scripts" / "run_weak_baselines.py")
    ref = [{"kind": "chance", "mode": "C5", "test_chance": 0.2},
           {"kind": "model", "mode": "C5", "model": "xgboost", "features": "all21", "seed": 42, "val_macro_f1": 0.5,
            "val_acc": 0.6, "test_macro_f1": 0.51, "test_acc": 0.6, "test_confusion": [[1]], "best_epoch": 9, "seconds": 3}]
    same = [ref[0], dict(ref[1], seconds=99)]          # run time of a model row is not compared
    assert rwb.compare_results(same, ref) == (2, [], [])
    changed = [ref[0], dict(ref[1], test_macro_f1=0.52)]
    n, missing, diffs = rwb.compare_results(changed, ref)
    assert n == 2 and diffs == [{"key": ("model", "C5", "xgboost", "all21", 42), "field": "test_macro_f1",
                                 "new": 0.52, "ref": 0.51}]


# ---------------------------------------------------------------- convergence queue (fixed, frozen plan)

def test_convergence_queue_fixed_plan_frozen_and_35a_untouched(tmp_path):
    from smartcoach.config import load_config

    c = load_config(ROOT / "configs" / "weak_baseline.yaml")
    qc = dict(c["sequence_queue_35b"])
    pp = tmp_path / "plan.json"
    plan = q.load_or_freeze_plan(pp, tmp_path / "no_timing.json", qc)
    assert plan["variants"] == {"resample32": {"hidden": 64, "epochs": 40}}
    ids = [j.job_id for j in q.build_jobs(qc, plan, "C5", c["seeds"])]
    assert ids == [f"C5_lstm_resample32_h64_e40_s{s}" for s in (42, 43, 44)]
    assert c["sequence"]["patience"] == 5 and c["exclude_annotated"] is True
    # a later config edit does not change the frozen plan
    qc["fixed_plan"] = {"resample32": {"hidden": 32, "epochs": 80}}
    assert q.load_or_freeze_plan(pp, tmp_path / "no_timing.json", qc)["variants"] == plan["variants"]
    # the 3.5a queue keeps its own plan file, output and 12 job ids
    a = c["sequence_queue"]
    assert {a["plan_file"], a["out"], a["progress_csv"]}.isdisjoint({qc["plan_file"], qc["out"], qc["progress_csv"]})
    plan35a = json.loads((ROOT / a["plan_file"]).read_text(encoding="utf-8")) if (ROOT / a["plan_file"]).exists() else None
    if plan35a is not None:
        assert len(q.build_jobs(a, plan35a, "C5", c["seeds"])) == 12


# ---------------------------------------------------------------- --force-low-agreement (preregistration, Sửa đổi 1)

def test_force_low_agreement_skips_only_the_threshold(tmp_path):
    _, m, a = _fake_manual(tmp_path, fleiss=0.55)
    with pytest.raises(me.ManualLabelsInvalid, match="kappa_min"):
        me.load_manual_labels(m, a, 0.6)
    got, agreement = me.load_manual_labels(m, a, 0.6, allow_low_agreement=True)
    assert len(got) == 60 and me.is_low_agreement(agreement, 0.6)
    assert "LOW AGREEMENT" in me.low_agreement_banner(agreement, 0.6) and "0.5500" in me.low_agreement_banner(agreement, 0.6)
    for bad in (None, "nan", float("nan"), "x"):
        a.write_text(json.dumps({"fleiss": bad}))
        with pytest.raises(me.ManualLabelsInvalid, match="missing or not finite"):
            me.load_manual_labels(m, a, 0.6, allow_low_agreement=True)
    _, m, a = _fake_manual(tmp_path, n=3, fleiss=0.3, label_override=["isolation", "ambiguous", "other"])
    with pytest.raises(me.ManualLabelsInvalid, match="labels outside"):
        me.load_manual_labels(m, a, 0.6, allow_low_agreement=True)
    _, m, a = _fake_manual(tmp_path, fleiss=0.7)
    assert not me.is_low_agreement(me.load_manual_labels(m, a, 0.6, allow_low_agreement=True)[1], 0.6)


def _overlap_config(tmp_path, fleiss):
    frame, m, a = _fake_manual(tmp_path, fleiss=fleiss)
    run = tmp_path / "runs" / "M_s{seed}"
    for s in (42, 43, 44):
        _fake_run(Path(str(run).format(seed=s)), [frame["possession_id"].iloc[0]] if s == 43 else [])
    cfg = {"source": "P1", "manual_labels": m.as_posix(), "agreement": a.as_posix(), "kappa_min": 0.6,
           "out_dir": tmp_path.as_posix(), "seeds": [42, 43, 44], "bootstrap": {"n": 10, "seed": 1, "level": 0.95},
           "weighting": {"key_csv": "none.csv", "cells": ["weak_label", "T_bin"]},
           "models": [{"name": "M", "kind": "tabular", "run_dir": run.as_posix()}]}
    import yaml
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path / "c.yaml"


def test_script_low_agreement_refused_by_default_and_flag_keeps_other_checks(tmp_path, capsys):
    c = _overlap_config(tmp_path, fleiss=0.55)
    mod = _load("evaluate_on_manual3", ROOT / "scripts" / "evaluate_on_manual.py")
    assert mod.main(["--config", str(c), "--out", str(tmp_path / "out")]) == 2
    printed = capsys.readouterr().out
    assert "NOT RUN" in printed and "kappa_min" in printed
    # with the flag the threshold is skipped, but the provenance check still refuses the leaking run
    assert mod.main(["--config", str(c), "--out", str(tmp_path / "out"), "--force-low-agreement"]) == 3
    printed = capsys.readouterr().out
    assert "LOW AGREEMENT" in printed and "1 hand-labeled" in printed
    assert not (tmp_path / "out").exists()


def _fake_results(tmp_path):
    frame, m, a = _fake_manual(tmp_path, n=40, seed=3, fleiss=0.5)
    manual, agreement = me.load_manual_labels(m, a, 0.6, allow_low_agreement=True)
    split = {g: "test" for g in manual["game_id"]}
    preds = {("M", 42): ["ambiguous"] * len(manual), ("M", 43): manual["label"].tolist()}
    results = me.evaluate_all(manual, preds, split, 20, 0, 0.95)
    pred_df = manual[["possession_id", "game_id", "label", "unanimous"]].assign(M_s42="ambiguous")
    info = {"source": "P1", "n_manual": len(manual), "other_share": 0.2, "human_kappa": me.human_kappa(agreement),
            "subset_n": {"all": len(manual)}}
    return results, pred_df, info, agreement


def test_low_agreement_marks_every_table_and_file(tmp_path, capsys):
    mod = _load("evaluate_on_manual4", ROOT / "scripts" / "evaluate_on_manual.py")
    results, pred_df, info, agreement = _fake_results(tmp_path)
    banner = me.low_agreement_banner(agreement, 0.6)
    out = tmp_path / "flagged"
    mod.write_outputs(out, results, pred_df, info, banner)
    assert (out / me.LOW_AGREEMENT_FILE).read_text(encoding="utf-8").startswith("LOW AGREEMENT")
    for name in ("metrics.csv", "summary.csv", "predictions.csv"):
        df = pd.read_csv(out / name, encoding="utf-8")
        assert df.columns[0] == "agreement_flag" and (df["agreement_flag"] == "LOW AGREEMENT").all() and len(df)
    assert all(c["agreement_flag"] == "LOW AGREEMENT" for c in json.loads((out / "confusion.json").read_text(encoding="utf-8")))
    saved = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert saved["agreement_flag"] == "LOW AGREEMENT" and "0.5000" in saved["agreement_banner"]
    capsys.readouterr()
    mod.print_tables(info, results, banner)
    printed = capsys.readouterr().out
    # two tables, each opened by the full banner and closed by the marker; the summary rows carry it too
    assert printed.count(f"### {banner}") == 2 and printed.count("### LOW AGREEMENT") == 4
    assert printed.count("LOW AGREEMENT") >= 4 + 2  # header markers + summary rows (model M: 3 subsets x 2 schemes)

    plain = tmp_path / "plain"
    mod.write_outputs(plain, results, pred_df, info, None)
    assert not (plain / me.LOW_AGREEMENT_FILE).exists()
    for f in plain.iterdir():
        assert "LOW AGREEMENT" not in f.read_text(encoding="utf-8")
    mod.print_tables(info, results, None)
    assert "LOW AGREEMENT" not in capsys.readouterr().out
