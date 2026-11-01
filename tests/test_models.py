"""
Tests for the model registry, the models, augmentation and compare_models.
All results here are SYNTHETIC - không dùng cho báo cáo.
"""
import json
import pickle
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from smartcoach.config import load_config
from smartcoach.data.augment import build_augmenter, flip_court_batch
from smartcoach.data.dataset import PossessionDataset, collate_fn, compute_class_weights, split_by_game
from smartcoach.data.synthetic import generate_dataset
from smartcoach.evaluation.shuffle import evaluate_shuffle
from smartcoach.features.handcrafted import possession_labels, possession_matrix
from smartcoach.features.sequence import load_feature_config
from smartcoach.models.baselines import LogRegModel, MajorityModel
from smartcoach.models.cnn_lstm import CNNLSTMClassifier
from smartcoach.models.dummy import DummyMLP
from smartcoach.models.lstm import LSTMClassifier
from smartcoach.models.registry import (
    MAX_TORCH_PARAMETERS,
    build_model,
    count_parameters,
    get_builder,
    is_tabular,
    list_models,
)
from smartcoach.training import experiment, tabular
from smartcoach.training.experiment import SYNTHETIC_LABEL, run_experiment
from smartcoach.training.tabular import evaluate_test_once
from smartcoach.training.trainer import Trainer, set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
TORCH_MODELS = ["dummy", "lstm", "cnnlstm"]
TABULAR_MODELS = ["majority", "logreg", "xgboost"]
DATA_CONFIG = {
    "train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15, "seed": 42,
    "normalize_mode": "-1_1", "num_workers": 0, "pin_memory": False,
}
SMALL_XGBOOST = {
    "n_estimators": 12, "early_stopping_rounds": 4, "learning_rate": 0.3, "max_depth": 2,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "n_jobs": 2,
}
TABULAR_RUN_FILES = {
    "config_snapshot.yaml", "metrics_history.csv", "model.pkl", "test_metrics.json",
    "confusion_matrix.csv", "git_commit.txt",
}


def _train_config(save_dir, **overrides):
    config = {
        "batch_size": 16, "lr": 0.01, "epochs": 2, "patience": 50, "min_delta": 0.0,
        "selection_metric": "val_macro_f1_shuffled", "shuffle_seed": 2024,
        "optimizer": "adam", "weight_decay": 1.0e-4, "grad_clip": 1.0,
        "scheduler": {"enabled": False}, "device": "cpu", "seed": 42, "save_dir": str(save_dir),
    }
    config.update(overrides)
    return config


def _repo_model_config(name):
    return load_config(CONFIGS / f"model_{name}.yaml")


def _build_eval(name):
    torch.manual_seed(0)
    return build_model(name, _repo_model_config(name)).eval()


def _batch(lengths, extra_padding=0, pad_value=0.0):
    """Random batch of normalized trajectories with a known padding."""
    generator = torch.Generator().manual_seed(0)
    longest = max(lengths) + extra_padding
    x = torch.full((len(lengths), longest, 11, 2), pad_value)
    mask = torch.zeros(len(lengths), longest, dtype=torch.bool)
    for i, length in enumerate(lengths):
        x[i, :length] = torch.rand(length, 11, 2, generator=generator) * 2 - 1
        mask[i, :length] = True
    return x, mask


@pytest.fixture(scope="module")
def possessions():
    return generate_dataset(n_games=10, poss_per_game=12, seed=42)


@pytest.fixture(scope="module")
def data_path(possessions, tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "possessions.pkl"
    with open(path, "wb") as f:
        pickle.dump(possessions, f)
    return path


# --- registry ---

def test_registry_lists_all_models():
    assert set(list_models()) == set(TORCH_MODELS + TABULAR_MODELS)
    assert [name for name in list_models() if is_tabular(name)] == TABULAR_MODELS


@pytest.mark.parametrize("name,expected", [
    ("dummy", DummyMLP), ("lstm", LSTMClassifier), ("cnnlstm", CNNLSTMClassifier),
    ("majority", MajorityModel), ("logreg", LogRegModel),
])
def test_registry_returns_the_right_builder(name, expected):
    model = get_builder(name)(_repo_model_config(name), load_feature_config(), "-1_1", 42)
    assert isinstance(model, expected)
    assert isinstance(build_model(name, _repo_model_config(name)), expected)


def test_registry_builds_xgboost_with_seed_and_n_jobs_from_config():
    from smartcoach.models.baseline_xgb import XGBoostModel

    config = _repo_model_config("xgboost")
    model = build_model("xgboost", config, seed=7)
    assert isinstance(model, XGBoostModel)
    assert model.params["seed"] == 7
    assert model.params["nthread"] == config["n_jobs"]


@pytest.mark.parametrize("function", [get_builder, is_tabular])
def test_registry_rejects_unknown_name(function):
    with pytest.raises(ValueError, match="Unknown model: nope"):
        function("nope")


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("nope", {})


def test_run_experiment_rejects_unknown_name(data_path, tmp_path):
    with pytest.raises(ValueError, match="Unknown model"):
        run_experiment("nope", _train_config(tmp_path), {}, DATA_CONFIG, data_path)


# --- forward, padding, parameter ceiling ---

@pytest.mark.parametrize("name", TORCH_MODELS)
def test_torch_model_forward_shape(name):
    x, mask = _batch([5, 12, 9])
    assert _build_eval(name)(x, mask).shape == (3, 4)


@pytest.mark.parametrize("name", TORCH_MODELS)
def test_padding_does_not_change_output(name):
    model = _build_eval(name)
    x, mask = _batch([5, 12, 9])
    padded_x, padded_mask = _batch([5, 12, 9], extra_padding=25, pad_value=999.0)
    with torch.no_grad():
        assert torch.allclose(model(x, mask), model(padded_x, padded_mask), atol=1e-6)


@pytest.mark.parametrize("name", ["lstm", "cnnlstm"])
def test_short_sequence_in_batch_matches_it_alone(name):
    """The padding a neighbour forces on a short possession must not reach its logits."""
    model = _build_eval(name)
    x, mask = _batch([5, 30])
    alone_x, alone_mask = x[:1, :5], mask[:1, :5]
    with torch.no_grad():
        assert torch.allclose(model(x, mask)[0], model(alone_x, alone_mask)[0], atol=1e-5)


@pytest.mark.parametrize("name", ["lstm", "cnnlstm"])
def test_mask_is_what_protects_the_output(name):
    """Control: with the garbage frames marked valid the output does change."""
    model = _build_eval(name)
    x, mask = _batch([5, 9], extra_padding=10, pad_value=999.0)
    with torch.no_grad():
        assert not torch.allclose(model(x, mask), model(x, torch.ones_like(mask)))


@pytest.mark.parametrize("name", ["lstm", "cnnlstm"])
def test_sequence_models_are_order_invariant_by_construction(name):
    model = _build_eval(name)
    x, mask = _batch([20, 20])
    order = [2, 0, 4, 1, 3, 8, 9, 5, 6, 7, 10]
    with torch.no_grad():
        assert torch.allclose(model(x, mask), model(x[:, :, order], mask), atol=1e-6)


def test_dummy_control_depends_on_order():
    model = _build_eval("dummy")
    x, mask = _batch([20, 20])
    with torch.no_grad():
        assert not torch.allclose(model(x, mask), model(x[:, :, [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10]], mask))


@pytest.mark.parametrize("name", TORCH_MODELS)
def test_parameter_count_below_ceiling(name):
    assert 0 < count_parameters(build_model(name, _repo_model_config(name))) <= MAX_TORCH_PARAMETERS


def test_sequence_config_gives_expected_layers():
    assert 1 <= _repo_model_config("lstm")["num_layers"] <= 2
    assert isinstance(_build_eval("cnnlstm").convs[0], torch.nn.Conv1d)


@pytest.mark.parametrize("name", TABULAR_MODELS)
def test_tabular_predict_shape(name, possessions):
    train, val, _ = split_by_game(possessions, seed=42)
    features = load_feature_config()
    X = possession_matrix(train, features)
    y = np.array([i % 4 for i in range(len(train))])
    X_val = possession_matrix(val, features)
    y_val = np.array([i % 4 for i in range(len(val))])
    config = SMALL_XGBOOST if name == "xgboost" else _repo_model_config(name)
    model = build_model(name, config)
    model.fit(X, y, np.ones(len(y)), X_val=X_val, y_val=y_val, X_val_shuffled=X_val)
    assert model.predict(X_val).shape == (len(val),)
    assert model.predict_proba(X_val).shape == (len(val), 4)


def test_majority_predicts_most_frequent_train_class_despite_weights():
    X = np.zeros((6, 2))
    y = np.array([2, 2, 2, 0, 1, 3])
    weights = np.array([0.1, 0.1, 0.1, 5.0, 5.0, 5.0])
    assert MajorityModel().fit(X, y, weights).predict(np.zeros((3, 2))).tolist() == [2, 2, 2]


# --- augmentation ---

def _make_trainer(possessions, run_dir, augmentation):
    set_seed(42)
    config = _train_config(run_dir, model={"augmentation": augmentation}, data={"normalize_mode": "-1_1"})
    train, val, test = split_by_game(possessions, seed=42)
    loader = lambda items, shuffle: DataLoader(
        PossessionDataset(items), batch_size=16, shuffle=shuffle, num_workers=0, collate_fn=collate_fn
    )
    model = DummyMLP(hidden_size=8, num_classes=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    return Trainer(model, optimizer, loader(train, True), loader(val, False), loader(test, False),
                   torch.device("cpu"), config, run_dir)


def test_augmentation_runs_only_on_train_batches(possessions, tmp_path):
    trainer = _make_trainer(possessions, tmp_path, {"permute_players": True, "flip_court_prob": 0.5})
    calls = []
    original = trainer.augmenter
    trainer.augmenter = lambda x: (calls.append(x.shape), original(x))[1]
    trainer.fit()
    n_train_batches = len(trainer.train_loader)
    assert len(calls) == 2 * n_train_batches  # 2 epochs of train, nothing from validation
    trainer.test()
    assert len(calls) == 2 * n_train_batches  # nothing from test either


def test_evaluation_ignores_the_augmenter(possessions, tmp_path):
    """Same weights, with and without augmentation configured: evaluation gives the same result."""
    trainer = _make_trainer(possessions, tmp_path, {"permute_players": True, "flip_court_prob": 0.5})
    plain = trainer.evaluate(trainer.val_loader)
    trainer.augmenter = None
    assert trainer.evaluate(trainer.val_loader) == plain


def test_augmentation_is_off_unless_configured(possessions, tmp_path):
    assert _make_trainer(possessions, tmp_path, {"permute_players": False, "flip_court_prob": 0.0}).augmenter is None
    assert build_augmenter(None, "-1_1") is None


def test_permute_augmentation_changes_players_only():
    x, _ = _batch([10, 10, 10, 10])
    torch.manual_seed(0)
    out = build_augmenter({"permute_players": True}, "-1_1")(x)
    assert not torch.equal(out, x)
    assert torch.equal(out[:, :, 10], x[:, :, 10])


def test_flip_augmentation_mirrors_x_and_twice_is_identity():
    x, _ = _batch([10, 10])
    flipped = flip_court_batch(x, 1.0, "-1_1")
    assert torch.equal(flipped[..., 0], -x[..., 0])
    assert torch.equal(flipped[..., 1], x[..., 1])
    assert torch.equal(flip_court_batch(flipped, 1.0, "-1_1"), x)
    assert torch.equal(flip_court_batch(x, 0.0, "-1_1"), x)
    unit = (x + 1) / 2
    assert torch.allclose(flip_court_batch(unit, 1.0, "0_1")[..., 0], 1 - unit[..., 0])


@pytest.mark.parametrize("name", ["lstm", "cnnlstm"])
def test_torch_model_trains_with_augmentation(name, data_path, tmp_path):
    config = {**_repo_model_config(name), "augmentation": {"permute_players": True, "flip_court_prob": 0.5}}
    summary = run_experiment(name, _train_config(tmp_path, epochs=1), config, DATA_CONFIG, data_path)
    assert (summary["run_dir"] / "best.pt").exists()


# --- shuffled selection ---

def test_shuffled_selection_drives_early_stopping(data_path, tmp_path):
    summary = run_experiment("dummy", _train_config(tmp_path), {"hidden_size": 8}, DATA_CONFIG, data_path)
    history = pd.read_csv(summary["run_dir"] / "metrics_history.csv", comment="#")
    best_row = history.loc[history["val_macro_f1_shuffled"].idxmax()]
    stored = json.loads((summary["run_dir"] / "test_metrics.json").read_text(encoding="utf-8"))
    assert stored["selection_metric"] == "val_macro_f1_shuffled"
    assert stored["best_val_macro_f1"] == pytest.approx(best_row["val_macro_f1_shuffled"])
    assert stored["best_epoch"] == best_row["epoch"]


def test_unknown_selection_metric_is_refused(data_path, tmp_path):
    with pytest.raises(ValueError, match="selection_metric"):
        run_experiment("dummy", _train_config(tmp_path, selection_metric="test_macro_f1"), {"hidden_size": 8},
                       DATA_CONFIG, data_path)


def test_eval_shuffle_keeps_labels_on_torch_and_tabular(possessions, data_path, tmp_path):
    """Original val metrics and per-class support are those of the untouched labels."""
    torch_run = run_experiment("lstm", _train_config(tmp_path), _repo_model_config("lstm"), DATA_CONFIG, data_path)
    tabular_run = run_experiment("logreg", _train_config(tmp_path), _repo_model_config("logreg"), DATA_CONFIG, data_path)
    for run in (torch_run, tabular_run):
        val = evaluate_shuffle(run["run_dir"], "val")
        assert val["shuffled_macro_f1"] == pytest.approx(val["macro_f1"], abs=1e-9)  # invariant models
        test = evaluate_shuffle(run["run_dir"], "test")
        assert test["macro_f1"] == run["test_macro_f1"]


# --- xgboost and the other tabular models end to end ---

def test_xgboost_smoke_end_to_end(data_path, tmp_path):
    summary = run_experiment("xgboost", _train_config(tmp_path), SMALL_XGBOOST, DATA_CONFIG, data_path, seed=3)
    run_dir = summary["run_dir"]
    assert run_dir.name.endswith("_xgboost")
    assert {p.name for p in run_dir.iterdir()} == TABULAR_RUN_FILES

    stored = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert stored["data_label"] == SYNTHETIC_LABEL and stored["seed"] == 3
    assert stored["selection_metric"] == "val_macro_f1_shuffled"
    assert {"accuracy", "macro_f1", "per_class", "shuffled_macro_f1", "confusion_matrix"} <= stored.keys()
    for name in ("metrics_history.csv", "confusion_matrix.csv"):
        assert (run_dir / name).read_text(encoding="utf-8").splitlines()[0] == f"# {SYNTHETIC_LABEL}"

    history = pd.read_csv(run_dir / "metrics_history.csv", comment="#")
    assert 1 <= len(history) <= SMALL_XGBOOST["n_estimators"]
    assert stored["best_epoch"] == history["val_macro_f1_shuffled"].idxmax() + 1
    assert yaml.safe_load((run_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))["model_name"] == "xgboost"
    assert (run_dir / "git_commit.txt").read_text(encoding="utf-8").strip() != ""
    assert summary["test_shuffled_macro_f1"] == pytest.approx(summary["test_macro_f1"], abs=1e-9)


def test_xgboost_same_seed_reproduces_and_stops_early(data_path, tmp_path):
    config = {**SMALL_XGBOOST, "n_estimators": 200, "early_stopping_rounds": 2}
    a = run_experiment("xgboost", _train_config(tmp_path / "a"), config, DATA_CONFIG, data_path, seed=1)
    b = run_experiment("xgboost", _train_config(tmp_path / "b"), config, DATA_CONFIG, data_path, seed=1)
    assert a["early_stopped"] and a["epochs_run"] < 200
    assert (a["run_dir"] / "metrics_history.csv").read_bytes() == (b["run_dir"] / "metrics_history.csv").read_bytes()


def test_tabular_features_of_test_are_computed_only_after_fit(possessions, data_path, tmp_path, monkeypatch):
    """Test possessions enter the feature code only in evaluate_test_once, after the model is fit."""
    _, _, test = split_by_game(possessions, ratios=(0.7, 0.15, 0.15), seed=42)
    test_ids = {p.possession_id for p in test}
    events = []
    original_matrix = tabular.possession_matrix
    original_once = tabular.evaluate_test_once

    def spy_matrix(items, features, shuffle_seed=None):
        events.append("test" if {p.possession_id for p in items} == test_ids else "other")
        return original_matrix(items, features, shuffle_seed=shuffle_seed)

    def spy_once(*args, **kwargs):
        events.append("evaluate_test_once")
        return original_once(*args, **kwargs)

    monkeypatch.setattr(tabular, "possession_matrix", spy_matrix)
    monkeypatch.setattr(tabular, "evaluate_test_once", spy_once)
    run_experiment("xgboost", _train_config(tmp_path), SMALL_XGBOOST, DATA_CONFIG, data_path)
    assert events == ["other", "other", "other", "evaluate_test_once", "test", "test"]


def test_tabular_second_test_evaluation_is_refused(data_path, tmp_path, possessions):
    summary = run_experiment("logreg", _train_config(tmp_path), _repo_model_config("logreg"), DATA_CONFIG, data_path)
    before = (summary["run_dir"] / "test_metrics.json").read_bytes()
    with pytest.raises(RuntimeError, match="already evaluated"):
        evaluate_test_once(summary["run_dir"], None, [], {}, {})
    assert (summary["run_dir"] / "test_metrics.json").read_bytes() == before


def test_runs_started_in_the_same_second_get_separate_directories(tmp_path, monkeypatch):
    frozen = datetime(2026, 1, 1, 12, 0, 0)
    monkeypatch.setattr(experiment, "datetime", SimpleNamespace(now=lambda: frozen))
    first = experiment._create_run_dir(tmp_path, "majority")
    second = experiment._create_run_dir(tmp_path, "majority")
    assert first != second
    assert first.name == "20260101_120000_majority"
    assert second.name == "20260101_120000_2_majority"


def test_tabular_cannot_be_resumed(data_path, tmp_path):
    with pytest.raises(ValueError, match="cannot be resumed"):
        run_experiment("logreg", _train_config(tmp_path), _repo_model_config("logreg"), DATA_CONFIG, data_path,
                       resume=tmp_path)


def test_class_weights_of_tabular_come_from_train_only(possessions, data_path, tmp_path, monkeypatch):
    seen = {}
    original = MajorityModel.fit

    def spy(self, X, y, sample_weight, **kwargs):
        seen["y"], seen["weights"] = y, sample_weight
        return original(self, X, y, sample_weight, **kwargs)

    monkeypatch.setattr(MajorityModel, "fit", spy)
    run_experiment("majority", _train_config(tmp_path), {}, DATA_CONFIG, data_path)
    train, _, _ = split_by_game(possessions, ratios=(0.7, 0.15, 0.15), seed=42)
    y_train = possession_labels(train)
    assert np.array_equal(seen["y"], y_train)
    assert np.array_equal(seen["weights"], compute_class_weights(y_train.tolist()).numpy()[y_train])
    whole = compute_class_weights(possession_labels(possessions).tolist()).numpy()[y_train]
    assert not np.allclose(seen["weights"], whole, atol=1e-6)


# --- compare_models and the train CLI ---

def _write_small_configs(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    with open(config_dir / "train.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(_train_config(tmp_path / "runs", epochs=1), f)
    for name in TORCH_MODELS + TABULAR_MODELS:
        config = SMALL_XGBOOST if name == "xgboost" else _repo_model_config(name)
        with open(config_dir / f"model_{name}.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f)
    return config_dir / "train.yaml"


def test_compare_models_smoke(data_path, tmp_path):
    config_path = _write_small_configs(tmp_path)
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "compare_models.py"), "--config", str(config_path),
         "--data", str(data_path), "--seeds", "1,2"],
        capture_output=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert SYNTHETIC_LABEL in result.stdout

    runs = tmp_path / "runs"
    out_dir = next(runs.glob("compare_*"))
    summary = pd.read_csv(out_dir / "comparison.csv", comment="#")
    assert (out_dir / "comparison.csv").read_text(encoding="utf-8").splitlines()[0] == f"# {SYNTHETIC_LABEL}"
    assert set(summary["model"]) == {"majority", "logreg", "dummy", "xgboost", "lstm", "cnnlstm"}
    for column in ("test_acc", "test_macro_f1", "test_macro_f1_shuffled", "gap_points", "n_params", "train_seconds"):
        assert column in summary.columns
    assert summary["test_macro_f1"].str.contains("±").all()
    # The selected model comes from the candidates, by validation
    selected = summary[summary["selected_by_val"] == "x"]
    assert len(selected) == 1 and selected.iloc[0]["role"] == "ứng viên"

    per_seed = pd.read_csv(out_dir / "comparison_per_seed.csv", comment="#")
    assert len(per_seed) == 6 * 2
    assert per_seed["seed"].isin([1, 2]).all()
    run_dirs = [p for p in runs.iterdir() if not p.name.startswith("compare_")]
    assert len(run_dirs) == 12
    assert all((p / "test_metrics.json").exists() for p in run_dirs)


def test_compare_warns_when_gap_is_large():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import compare_models
    finally:
        sys.path.pop(0)

    def row(model, gap):
        return {
            "model": model, "seed": 1, "test_acc": 0.9, "test_macro_f1": 0.9, "test_macro_f1_shuffled": 0.9 - gap / 100,
            "gap_points": gap, "val_macro_f1_shuffled": 0.5, "n_params": 10, "train_seconds": 1.0,
        }

    summary = {r["model"]: r for r in compare_models.summarize({"lstm": [row("lstm", 2.9)], "cnnlstm": [row("cnnlstm", 3.1)]})}
    assert summary["lstm"]["warning"] == ""
    assert "dựa vào thứ tự" in summary["cnnlstm"]["warning"]


def test_compare_selection_ignores_test_scores():
    """The model with the better test score but worse validation score is not selected."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import compare_models
    finally:
        sys.path.pop(0)

    def row(model, test, val):
        return {
            "model": model, "seed": 1, "test_acc": test, "test_macro_f1": test, "test_macro_f1_shuffled": test,
            "gap_points": 0.0, "val_macro_f1_shuffled": val, "n_params": 10, "train_seconds": 1.0,
        }

    summary = compare_models.summarize({
        "lstm": [row("lstm", test=0.99, val=0.50)],
        "cnnlstm": [row("cnnlstm", test=0.10, val=0.60)],
        "dummy": [row("dummy", test=1.00, val=0.99)],  # reference, never selected
    })
    assert [r["model"] for r in summary if r["selected_by_val"]] == ["cnnlstm"]
