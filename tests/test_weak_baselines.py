"""Phase 3.5a: label-free baselines on weak labels (WEAK-LABEL ONLY)."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from smartcoach.data.dataset import split_by_game
from smartcoach.features.sequence import load_feature_config
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "src" / "smartcoach" / "training" / "weak_baselines.py"
SCRIPT = ROOT / "scripts" / "run_weak_baselines.py"
XGB_SMALL = {"xgboost": {"n_estimators": 40, "early_stopping_rounds": 10, "learning_rate": 0.2, "max_depth": 3,
                         "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "n_jobs": 2},
             "logreg": {"C": 1.0, "max_iter": 500}}


def _fake_sources(tmp_path):
    key = tmp_path / "key.csv"
    pd.DataFrame({"id": ["a", "b"], "possession_id": ["0021500001_0003", "0021500002_0010"],
                  "game_id": ["0021500001", "0021500002"], "weak_label": ["isolation", "fast_break"]}).to_csv(key, index=False)
    sheet = tmp_path / "sheet.csv"
    pd.DataFrame({"possession_id": ["0021500001_0100", "0021500001_0101", "0021500003_0005"],
                  "game_id": [21500001, 21500001, 21500003], "suggested_tactic": ["isolation"] * 3,
                  "final_label": ["SECRET"] * 3, "note": [""] * 3}).to_csv(sheet, index=False)
    matches = tmp_path / "matches.csv"
    pd.DataFrame({"game_id": ["0021500001", "0021500001"], "s1_id": ["0021500001_0100", "0021500001_0101"],
                  "iou": [0.8, 0.3], "pipe_id": ["0021500001_0007", "0021500001_0008"]}).to_csv(matches, index=False)
    return {"key_csv": "key.csv", "stage2_sheet": "sheet.csv", "stage2_matches": "matches.csv", "min_iou": 0.5}


def test_exclude_annotated_removes_exact_ids(tmp_path):
    sources = _fake_sources(tmp_path)
    excluded = wb.annotated_ids(sources, tmp_path)
    assert excluded["key_csv"] == {"0021500001_0003", "0021500002_0010"}
    # IoU 0.3 and the game with no match are not excluded
    assert excluded["stage2_sheet"] == {"0021500001_0007"}
    ids = ["0021500001_0003", "0021500001_0007", "0021500001_0008", "0021500002_0010", "0021500002_0011"]
    assert wb.exclusion_mask(ids, excluded, True).tolist() == [False, False, True, False, True]
    assert wb.exclusion_mask(ids, excluded, False).all()


def test_labeled_stage2_sheet_is_a_second_source(tmp_path, monkeypatch):
    """3.5b B0: the labeled table is excluded in addition to the 3.4d table (union), reading id columns only."""
    sources = _fake_sources(tmp_path)
    pd.DataFrame({"possession_id": ["0021500001_0101", "0021500001_0102"], "game_id": [21500001, 21500001],
                  "final_label": ["SECRET", "SECRET"]}).to_csv(tmp_path / "labeled.csv", index=False)
    matches = pd.read_csv(tmp_path / "matches.csv", dtype=str)
    extra = pd.DataFrame({"game_id": ["0021500001"], "s1_id": ["0021500001_0102"], "iou": ["0.9"],
                          "pipe_id": ["0021500001_0009"]})
    pd.concat([matches, extra]).to_csv(tmp_path / "matches.csv", index=False)
    sources["stage2_sheet_labeled"] = "labeled.csv"
    seen = []
    real = pd.read_csv

    def spy(path, *args, **kwargs):
        seen.append((Path(path).name, kwargs.get("usecols")))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    excluded = wb.annotated_ids(sources, tmp_path)
    assert excluded["stage2_sheet"] == {"0021500001_0007"}
    assert excluded["stage2_sheet_labeled"] == {"0021500001_0009"}   # 0101 has IoU 0.3
    ids = ["0021500001_0007", "0021500001_0008", "0021500001_0009"]
    assert wb.exclusion_mask(ids, excluded, True).tolist() == [False, True, False]
    assert all(set(u) <= {"possession_id", "game_id"} for n, u in seen if n == "labeled.csv")
    assert wb.missing_annotated_sources(sources, tmp_path) == []
    (tmp_path / "labeled.csv").unlink()
    assert wb.missing_annotated_sources(sources, tmp_path) == ["labeled.csv"]


def test_annotation_files_read_only_id_columns(tmp_path, monkeypatch):
    sources = _fake_sources(tmp_path)
    seen = []
    real = pd.read_csv

    def spy(path, *args, **kwargs):
        seen.append((Path(path).name, kwargs.get("usecols"), kwargs.get("nrows")))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    wb.annotated_ids(sources, tmp_path)
    wb.stage2_sheet_report(tmp_path / "sheet.csv", tmp_path / "matches.csv")
    for name, usecols, nrows in seen:
        if name in ("key.csv", "sheet.csv"):
            assert nrows == 0 or (usecols is not None and set(usecols) <= {"possession_id", "game_id"}), (name, usecols)


def test_stage2_report_flags_visible_hints(tmp_path):
    _fake_sources(tmp_path)
    report = wb.stage2_sheet_report(tmp_path / "sheet.csv", tmp_path / "matches.csv", 0.5)
    assert report["rows"] == 3 and report["rows_matched_iou_ge_min"] == 1
    assert report["suggestion_columns_visible"] == ["suggested_tactic"]
    assert report["game_id_visible"] and report["possession_id_reveals_game"]


def test_t_only_has_exactly_one_column():
    X = wb.t_only_matrix([10, 58, 150])
    assert X.shape == (3, 1)
    assert X[:, 0].tolist() == [10.0, 58.0, 150.0]


def test_encode_labels_modes():
    labels = ["pick_and_roll", "ambiguous", "fast_break"]
    assert wb.encode_labels(labels, ["pick_and_roll", "isolation", "motion_offense", "fast_break"]).tolist() == [0, -1, 3]
    assert wb.encode_labels(labels, ["pick_and_roll", "isolation", "motion_offense", "fast_break", "ambiguous"]).tolist() == [0, 4, 3]


def test_split_games_matches_split_by_game():
    games = [f"g{i:02d}" for i in range(20) for _ in range(3)]
    parts = wb.split_games(games, [0.7, 0.15, 0.15], 42)
    from types import SimpleNamespace
    ref = split_by_game([SimpleNamespace(game_id=g) for g in games], (0.7, 0.15, 0.15), 42)
    assert [parts[s] for s in wb.SPLITS] == [{p.game_id for p in r} for r in ref]


def test_feature_sets_partition():
    names = load_feature_config()["possession_features"]
    from smartcoach.config import load_config
    circular = load_config(ROOT / "configs" / "weak_baseline.yaml")["circular14"]
    sets = wb.feature_sets(names, circular)
    assert len(sets["circular14"]) == 14 and len(sets["noncircular7"]) == 7 and len(sets["all21"]) == 21
    assert not set(sets["circular14"]) & set(sets["noncircular7"])


def _synthetic(n, k, seed, signal=True):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    X = rng.normal(size=(n, 6))
    if signal:
        X[:, 0] += 2.0 * y
    return X, y


def _splits(k, signal=True):
    X, y = {}, {}
    for i, (s, n) in enumerate((("train", 3000), ("val", 800), ("test", 800))):
        X[s], y[s] = _synthetic(n, k, i, signal)
    return X, y


def test_same_seed_same_result_tabular(tmp_path):
    X, y = _splits(5)
    names = [f"c{i}" for i in range(5)]
    a = wb.run_tabular("xgboost", X, y, names, 42, XGB_SMALL, tmp_path / "a")
    b = wb.run_tabular("xgboost", X, y, names, 42, XGB_SMALL, tmp_path / "b")
    assert a["test"]["confusion_matrix"] == b["test"]["confusion_matrix"]
    assert a["val"]["macro_f1"] == b["val"]["macro_f1"]


def test_shuffled_label_control_near_chance(tmp_path):
    k = 5
    X, y = _splits(k)
    names = [f"c{i}" for i in range(k)]
    real = wb.run_tabular("xgboost", X, y, names, 42, XGB_SMALL, tmp_path / "real")
    ctrl = wb.run_tabular("xgboost", X, y, names, 42, XGB_SMALL, tmp_path / "ctrl", permute_train_seed=7)
    prior = np.bincount(y["train"], minlength=k) / len(y["train"])
    chance = wb.chance_macro_f1(y["test"], k, prior, 200, 0)["chance"]
    assert real["test"]["macro_f1"] > chance + 0.3
    assert ctrl["test"]["macro_f1"] <= chance + 0.05


def test_test_split_scored_once(tmp_path):
    y = np.array([0, 1, 0])
    out = wb.evaluate_test_once(tmp_path, y, lambda: y, ["a", "b"])
    assert out["data_label"] == wb.WEAK_ONLY_BANNER
    assert json.loads((tmp_path / wb.TEST_METRICS_FILE).read_text(encoding="utf-8"))["macro_f1"] == 1.0
    with pytest.raises(RuntimeError):
        wb.evaluate_test_once(tmp_path, y, lambda: y, ["a", "b"])


def test_resample_fixed_length_and_permutation_equivariant():
    rng = np.random.default_rng(0)
    traj = rng.uniform(0, 50, size=(37, 11, 2))
    out = wb.resample_trajectory(traj, 32)
    assert out.shape == (32, 11, 2)
    assert np.allclose(out[0], traj[0]) and np.allclose(out[-1], traj[-1])
    perm = np.r_[rng.permutation(5), 5 + rng.permutation(5), 10]
    assert np.allclose(wb.resample_trajectory(traj[:, perm], 32), out[:, perm])
    assert wb.resample_trajectory(traj[:1], 32).shape == (32, 11, 2)
    for t in (10, 58, 150):
        ds = wb.WeakSequenceDataset([rng.uniform(0, 50, size=(t, 11, 2))], [0], resample_steps=32)
        assert ds[0][0].shape == (32, 11, 2) and ds[0][2] == 32


def test_sequence_trainer_same_seed_same_history(tmp_path):
    rng = np.random.default_rng(1)
    trajs = [rng.uniform(0, 50, size=(int(rng.integers(10, 30)), 11, 2)) for _ in range(40)]
    labels = rng.integers(0, 5, 40)
    names = ["pick_and_roll", "isolation", "motion_offense", "fast_break", "ambiguous"]
    from smartcoach.config import load_config

    train_cfg = load_config(ROOT / "configs" / "train.yaml")
    mc = {"hidden_size": 8, "num_layers": 1, "dropout": 0.0, "bidirectional": False}
    histories = []
    for run in ("a", "b"):
        ds = {"train": wb.WeakSequenceDataset(trajs[:30], labels[:30]),
              "val": wb.WeakSequenceDataset(trajs[30:], labels[30:]), "test": None}
        tr = wb.build_trainer("lstm", mc, load_feature_config(), train_cfg, names, ds, 42, 2, 5, 8, tmp_path / run)
        histories.append(tr.fit())
    assert histories[0] == histories[1]
    assert tr.class_weights.shape == (5,)


def _attribute_names(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    subs = {n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)}
    return attrs, subs


def test_meta_is_never_read():
    for path in (MODULE, SCRIPT):
        attrs, subs = _attribute_names(path)
        assert "meta" not in attrs and "meta" not in subs, path
        assert "attack_direction" not in subs


def test_manual_label_modules_not_imported():
    for path in (MODULE, SCRIPT):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
                imported |= {f"{node.module}.{a.name}" for a in node.names}
        manual = ("smartcoach.labeling.annotation", "smartcoach.labeling.report", "import_annotations")
        assert not any(m.startswith(manual) or m.endswith(manual) for m in imported), imported
    code = ("import sys, runpy; import smartcoach.training.weak_baselines; "
            "sys.argv=['x','--help']\n"
            "try:\n runpy.run_path(r'%s', run_name='__main__')\nexcept SystemExit: pass\n"
            "bad=[m for m in sys.modules if m.startswith(('smartcoach.labeling.annotation',"
            "'smartcoach.labeling.report','import_annotations'))]\n"
            "print(bad); sys.exit(1 if bad else 0)") % SCRIPT
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _fake_game_json(tmp_path, gid, home, visitor):
    head = ('{"gameid":"%s","gamedate":"2015-10-27","events":[{"eventId":"1","visitor":{"name":"V","teamid":%d,'
            '"abbreviation":"%s","players":[{"lastname":"x"}]},"home":{"name":"H","teamid":%d,"abbreviation":"%s",'
            '"players":[]},"moments":[]}]}') % (gid, visitor[0], visitor[1], home[0], home[1])
    (tmp_path / f"{gid}.json").write_text(head, encoding="utf-8")


def test_team_id_mapping_offense_and_defense(tmp_path):
    from smartcoach.evaluation import team_profile as tp

    _fake_game_json(tmp_path, "0021500001", (1610612737, "ATL"), (1610612765, "DET"))
    _fake_game_json(tmp_path, "0021500002", (1610612744, "GSW"), (1610612737, "ATL"))
    teams = tp.team_table(tmp_path, ["0021500001", "0021500002"])
    pos = pd.DataFrame({"game_id": ["0021500001", "0021500001", "0021500002"],
                        "offense_team": [1610612765, 1610612737, 1610612737], "label": ["a", "b", "c"]})
    out = tp.attach_teams(pos, teams)
    assert out["team"].tolist() == ["DET", "ATL", "ATL"]
    assert out["opp_team"].tolist() == ["ATL", "DET", "GSW"]
    bad = pos.assign(offense_team=[1610612744, 1610612737, 1610612737])  # GSW did not play game 1
    with pytest.raises(ValueError):
        tp.attach_teams(bad, teams)


def test_pair_concordance_and_spearman():
    from smartcoach.evaluation import team_profile as tp

    teams = ["A", "B", "C", "D"]
    exp = {"A": 1, "D": -1}
    obs = {"A": 0.9, "B": 0.5, "C": 0.4, "D": 0.1}
    assert tp.pair_concordance(exp, obs) == (1, 1)
    assert tp.spearman(exp, obs, teams) > 0.7
