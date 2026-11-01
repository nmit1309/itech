"""
Tests for the training framework (Phase 3.2).
All results here are SYNTHETIC - không dùng cho báo cáo.
"""
import copy
import json
import os
import pickle
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from smartcoach.config import load_config
from smartcoach.data.dataset import PossessionDataset, collate_fn, compute_class_weights, split_by_game
from smartcoach.data.synthetic import generate_dataset
from smartcoach.models.dummy import DummyMLP
from smartcoach.schema import TACTIC_CLASSES
from smartcoach.training.callbacks import (
    EarlyStopping,
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from smartcoach.training.experiment import SYNTHETIC_LABEL, run_experiment
from smartcoach.training.metrics import compute_metrics
from smartcoach.training.trainer import Trainer, resolve_device, set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_CONFIG = {
    "train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15, "seed": 42,
    "normalize_mode": "-1_1", "num_workers": 0, "pin_memory": False,
}
MODEL_CONFIG = {"hidden_size": 8}
OUTPUT_FILES = {
    "config_snapshot.yaml", "metrics_history.csv", "best.pt", "last.pt",
    "test_metrics.json", "confusion_matrix.csv", "git_commit.txt",
}


def _train_config(save_dir, **overrides):
    config = {
        "batch_size": 16, "lr": 0.01, "epochs": 4, "patience": 50, "min_delta": 0.0,
        "optimizer": "adam", "weight_decay": 1.0e-4, "grad_clip": 1.0,
        "scheduler": {"enabled": True, "factor": 0.5, "patience": 1, "min_lr": 1.0e-5},
        "device": "cpu", "seed": 42, "save_dir": str(save_dir),
    }
    config.update(overrides)
    return config


def _read_history(run_dir):
    return pd.read_csv(Path(run_dir) / "metrics_history.csv", comment="#")


@pytest.fixture(scope="session")
def possessions():
    return generate_dataset(n_games=10, poss_per_game=12, seed=42)


@pytest.fixture(scope="session")
def data_path(possessions, tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "possessions.pkl"
    with open(path, "wb") as f:
        pickle.dump(possessions, f)
    return path


def _make_trainer(possessions, run_dir, seed=42, **overrides):
    """Build a Trainer directly, without going through run_experiment."""
    set_seed(seed)
    config = _train_config(run_dir, seed=seed, **overrides)
    train, val, test = split_by_game(possessions, seed=42)
    loader = lambda items, shuffle: DataLoader(
        PossessionDataset(items), batch_size=16, shuffle=shuffle, num_workers=0, collate_fn=collate_fn
    )
    model = DummyMLP(hidden_size=8, num_classes=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    return Trainer(model, optimizer, loader(train, True), loader(val, False), loader(test, False),
                   torch.device("cpu"), config, run_dir)


def _run_cli(args, cwd=REPO_ROOT):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), *map(str, args)],
        cwd=cwd, capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": ""},
    )


def _write_cli_config(tmp_path, save_dir, **overrides):
    config_dir = tmp_path / "configs"
    config_dir.mkdir(exist_ok=True)
    with open(config_dir / "train.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(_train_config(save_dir, **overrides), f)
    with open(config_dir / "model_dummy.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(MODEL_CONFIG, f)
    return config_dir / "train.yaml"


class _Interrupt(Exception):
    """Stands in for a crash during training."""


# --- metrics ---

def test_metrics_match_hand_computation():
    """Checked by hand: class 0 P=2/3 R=1, class 1 P=1 R=1/2, classes 2-3 have one sample each."""
    y_true = [0, 0, 1, 1, 2, 3]
    y_pred = [0, 0, 1, 0, 2, 2]
    result = compute_metrics(y_true, y_pred)
    assert result["accuracy"] == pytest.approx(4 / 6)
    per_class = result["per_class"]
    assert per_class["pick_and_roll"]["precision"] == pytest.approx(2 / 3)
    assert per_class["pick_and_roll"]["recall"] == pytest.approx(1.0)
    assert per_class["pick_and_roll"]["f1"] == pytest.approx(0.8)
    assert per_class["isolation"]["precision"] == pytest.approx(1.0)
    assert per_class["isolation"]["recall"] == pytest.approx(0.5)
    assert per_class["isolation"]["f1"] == pytest.approx(2 / 3)
    assert per_class["motion_offense"]["precision"] == pytest.approx(0.5)
    assert per_class["motion_offense"]["recall"] == pytest.approx(1.0)
    assert per_class["motion_offense"]["f1"] == pytest.approx(2 / 3)
    assert per_class["fast_break"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1}
    assert result["macro_f1"] == pytest.approx((0.8 + 2 / 3 + 2 / 3 + 0.0) / 4)
    assert result["macro_precision"] == pytest.approx((2 / 3 + 1.0 + 0.5 + 0.0) / 4)
    assert result["macro_recall"] == pytest.approx((1.0 + 0.5 + 1.0 + 0.0) / 4)
    assert result["confusion_matrix"] == [[2, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]]


def test_metrics_absent_class_keeps_fixed_labels():
    """A class absent from both y_true and y_pred still appears and counts as 0 in macro."""
    result = compute_metrics([0, 1], [0, 1])
    assert result["class_names"] == TACTIC_CLASSES
    assert np.array(result["confusion_matrix"]).shape == (4, 4)
    assert result["per_class"]["fast_break"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    assert result["macro_f1"] == pytest.approx(0.5)
    assert result["accuracy"] == 1.0


def test_metrics_are_json_serializable_and_reject_empty():
    json.dumps(compute_metrics(np.array([0, 1]), np.array([1, 1])))
    with pytest.raises(ValueError):
        compute_metrics([], [])


# --- early stopping ---

def test_early_stopping_stops_after_patience_and_tracks_best():
    stopper = EarlyStopping(patience=2, min_delta=0.01)
    assert stopper.step(0.5, 1) is True
    assert stopper.step(0.7, 2) is True
    assert stopper.step(0.705, 3) is False  # below min_delta, not an improvement
    assert not stopper.should_stop
    assert stopper.step(0.6, 4) is False
    assert stopper.should_stop
    assert stopper.best == 0.7 and stopper.best_epoch == 2


def _script_validation(trainer, scores, snapshots):
    """Replace validation with scripted macro-F1 values and record the weights of each epoch."""
    sequence = iter(scores)

    def validate():
        snapshots.append(copy.deepcopy(trainer.model.state_dict()))
        score = next(sequence)
        return {"loss": 1.0 - score, "metrics": {"accuracy": score, "macro_f1": score}}

    trainer.validate = validate


def test_trainer_early_stops_and_saves_best_epoch(possessions, tmp_path):
    """Scores peak at epoch 2 with patience 2, so training stops at epoch 4 and best.pt holds epoch 2."""
    trainer = _make_trainer(possessions, tmp_path, epochs=10, patience=2, min_delta=0.0)
    snapshots = []
    _script_validation(trainer, [0.5, 0.8, 0.7, 0.6, 0.99], snapshots)
    trainer.fit()
    assert trainer.epoch == 4
    best, last = load_checkpoint(tmp_path / "best.pt"), load_checkpoint(tmp_path / "last.pt")
    assert best["epoch"] == 2 and best["best_metric"] == 0.8
    assert last["epoch"] == 4 and last["best_metric"] == 0.8
    for name, value in best["model_state"].items():
        assert torch.equal(value, snapshots[1][name])
    assert any(not torch.equal(v, best["model_state"][k]) for k, v in last["model_state"].items())


def test_scheduler_reduces_lr_on_plateau_and_can_be_disabled(possessions, tmp_path):
    trainer = _make_trainer(possessions, tmp_path / "on", epochs=4)
    _script_validation(trainer, [0.5, 0.5, 0.5, 0.5], [])
    trainer.fit()
    assert trainer.optimizer.param_groups[0]["lr"] < 0.01

    off = {"enabled": False, "factor": 0.5, "patience": 1, "min_lr": 1.0e-5}
    trainer = _make_trainer(possessions, tmp_path / "off", epochs=4, scheduler=off)
    _script_validation(trainer, [0.5, 0.5, 0.5, 0.5], [])
    trainer.fit()
    assert trainer.scheduler is None
    assert trainer.optimizer.param_groups[0]["lr"] == 0.01


def test_gradient_clipping_follows_config(possessions, tmp_path, monkeypatch):
    calls = []
    original = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_",
                        lambda params, max_norm: (calls.append(max_norm), original(params, max_norm))[1])
    _make_trainer(possessions, tmp_path / "on", grad_clip=0.25).train_epoch()
    assert calls and set(calls) == {0.25}
    calls.clear()
    _make_trainer(possessions, tmp_path / "off", grad_clip=0).train_epoch()
    assert calls == []


# --- checkpoint ---

def test_checkpoint_roundtrip(possessions, tmp_path):
    """Save then load into a fresh trainer: model, optimizer and RNG all come back."""
    trainer = _make_trainer(possessions, tmp_path / "a", epochs=2)
    trainer.fit()
    checkpoint = load_checkpoint(tmp_path / "a" / "last.pt")
    for key in ("model_state", "optimizer_state", "scheduler_state", "epoch", "config", "seed",
                "best_metric", "rng_state", "history", "early_stopping_state"):
        assert key in checkpoint
    assert checkpoint["rng_state"]["torch"].equal(torch.get_rng_state())

    other = _make_trainer(possessions, tmp_path / "b", seed=7)
    other.resume(checkpoint)
    for name, value in trainer.model.state_dict().items():
        assert torch.allclose(value, other.model.state_dict()[name])
    assert other.epoch == 2
    assert other.optimizer.state_dict()["state"].keys() == trainer.optimizer.state_dict()["state"].keys()
    for key, state in trainer.optimizer.state_dict()["state"].items():
        assert torch.allclose(state["exp_avg"], other.optimizer.state_dict()["state"][key]["exp_avg"])
    assert other.scheduler.state_dict() == trainer.scheduler.state_dict()
    assert other.early_stopping.state_dict() == trainer.early_stopping.state_dict()


def test_rng_state_roundtrip_covers_all_generators():
    set_seed(1)
    np.random.normal()  # leaves a cached gaussian in the numpy state
    state = capture_rng_state()
    first = (torch.rand(3), np.random.rand(3), random.random())
    set_seed(999)
    restore_rng_state(state)
    second = (torch.rand(3), np.random.rand(3), random.random())
    assert torch.equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert first[2] == second[2]


# --- resume ---

def test_resume_2_plus_2_matches_4_straight(possessions, tmp_path):
    """Bit-exact on CPU: same history and identical weights, starting from a disturbed RNG."""
    straight = _make_trainer(possessions, tmp_path / "straight", epochs=4)
    straight.fit()

    first = _make_trainer(possessions, tmp_path / "split", epochs=2)
    first.fit()
    checkpoint = load_checkpoint(tmp_path / "split" / "last.pt")

    second = _make_trainer(possessions, tmp_path / "split", seed=123, epochs=4)
    random.seed(5)
    np.random.seed(5)
    torch.manual_seed(5)
    second.resume(checkpoint)
    second.fit()

    assert second.history == straight.history
    for name, value in straight.model.state_dict().items():
        assert torch.equal(value, second.model.state_dict()[name])


def test_resume_after_crash_via_cli_matches_uninterrupted_run(possessions, data_path, tmp_path, monkeypatch):
    """Crash in epoch 3, resume in a new process: history and test metrics match a straight run."""
    straight = run_experiment("dummy", _train_config(tmp_path / "straight"), MODEL_CONFIG, DATA_CONFIG, data_path)

    original = Trainer.train_epoch

    def crash_at_third_epoch(self):
        if self.epoch == 2:
            raise _Interrupt()
        return original(self)

    monkeypatch.setattr(Trainer, "train_epoch", crash_at_third_epoch)
    with pytest.raises(_Interrupt):
        run_experiment("dummy", _train_config(tmp_path / "crashed"), MODEL_CONFIG, DATA_CONFIG, data_path)
    monkeypatch.undo()
    run_dir = next((tmp_path / "crashed").iterdir())
    assert not (run_dir / "test_metrics.json").exists()

    config_path = _write_cli_config(tmp_path, tmp_path / "crashed")
    result = _run_cli(["--model", "dummy", "--config", config_path, "--data", data_path, "--resume", run_dir])
    assert result.returncode == 0, result.stderr

    assert _read_history(run_dir).equals(_read_history(straight["run_dir"]))
    resumed_test = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    straight_test = json.loads((straight["run_dir"] / "test_metrics.json").read_text(encoding="utf-8"))
    assert resumed_test == straight_test
    assert "resumed at epoch 2" in (run_dir / "git_commit.txt").read_text(encoding="utf-8")


def test_resume_refuses_changed_settings(data_path, tmp_path, possessions, monkeypatch):
    """Resuming with another seed, learning rate or dataset would silently mix two experiments."""
    monkeypatch.setattr(Trainer, "test", lambda self: (_ for _ in ()).throw(_Interrupt()))
    with pytest.raises(_Interrupt):
        run_experiment("dummy", _train_config(tmp_path / "r", epochs=1), MODEL_CONFIG, DATA_CONFIG, data_path)
    monkeypatch.undo()
    run_dir = next((tmp_path / "r").iterdir())

    with pytest.raises(ValueError, match="seed"):
        run_experiment("dummy", _train_config(tmp_path / "r", epochs=1), MODEL_CONFIG, DATA_CONFIG, data_path,
                       seed=7, resume=run_dir)
    with pytest.raises(ValueError, match="lr"):
        run_experiment("dummy", _train_config(tmp_path / "r", epochs=1, lr=0.5), MODEL_CONFIG, DATA_CONFIG,
                       data_path, resume=run_dir)
    other_data = tmp_path / "other.pkl"
    with open(other_data, "wb") as f:
        pickle.dump(possessions[:60], f)
    with pytest.raises(ValueError, match="sha256"):
        run_experiment("dummy", _train_config(tmp_path / "r", epochs=1), MODEL_CONFIG, DATA_CONFIG, other_data,
                       resume=run_dir)


# --- reproducibility ---

def test_same_seed_gives_same_history(data_path, tmp_path):
    """Two runs with the same seed give byte-identical outputs, whatever the RNG state before them."""
    a = run_experiment("dummy", _train_config(tmp_path / "a"), MODEL_CONFIG, DATA_CONFIG, data_path, seed=11)
    torch.manual_seed(999)
    np.random.seed(999)
    random.seed(999)
    b = run_experiment("dummy", _train_config(tmp_path / "b"), MODEL_CONFIG, DATA_CONFIG, data_path, seed=11)
    for name in ("metrics_history.csv", "test_metrics.json"):
        assert (a["run_dir"] / name).read_bytes() == (b["run_dir"] / name).read_bytes()


def test_different_seed_changes_history_but_not_the_split(data_path, tmp_path):
    a = run_experiment("dummy", _train_config(tmp_path / "a", epochs=2), MODEL_CONFIG, DATA_CONFIG, data_path, seed=1)
    b = run_experiment("dummy", _train_config(tmp_path / "b", epochs=2), MODEL_CONFIG, DATA_CONFIG, data_path, seed=2)
    assert not _read_history(a["run_dir"]).equals(_read_history(b["run_dir"]))
    support = lambda run: json.loads((run["run_dir"] / "test_metrics.json").read_text(encoding="utf-8"))["per_class"]
    assert {k: v["support"] for k, v in support(a).items()} == {k: v["support"] for k, v in support(b).items()}


# --- class weights ---

def test_class_weights_use_only_train_data(possessions, tmp_path):
    """Weights equal those of the train labels and differ from those of the whole dataset."""
    trainer = _make_trainer(possessions, tmp_path)
    train, _, _ = split_by_game(possessions, seed=42)
    index = {name: i for i, name in enumerate(TACTIC_CLASSES)}
    expected = compute_class_weights([index[p.label] for p in train])
    assert torch.equal(trainer.class_weights, expected)
    all_labels = compute_class_weights([index[p.label] for p in possessions])
    assert not torch.allclose(trainer.class_weights, all_labels, atol=1e-6)


def test_building_trainer_reads_neither_val_nor_test(possessions, tmp_path, monkeypatch):
    reads = Counter()
    original = PossessionDataset.__getitem__
    monkeypatch.setattr(PossessionDataset, "__getitem__", lambda self, i: (
        reads.update([self.possessions[i].possession_id]), original(self, i))[1])
    _make_trainer(possessions, tmp_path)
    train, _, _ = split_by_game(possessions, seed=42)
    assert set(reads) == {p.possession_id for p in train}


# --- mask ---

def _batch(lengths, seed=0, extra_padding=0, pad_value=0.0):
    generator = torch.Generator().manual_seed(seed)
    longest = max(lengths) + extra_padding
    x = torch.full((len(lengths), longest, 11, 2), pad_value)
    mask = torch.zeros(len(lengths), longest, dtype=torch.bool)
    for i, length in enumerate(lengths):
        x[i, :length] = torch.rand(length, 11, 2, generator=generator)
        mask[i, :length] = True
    return x, mask


def test_padding_does_not_change_model_output():
    """Extra frames with garbage values behind the mask give exactly the same logits."""
    torch.manual_seed(0)
    model = DummyMLP(hidden_size=8, num_classes=4).eval()
    x, mask = _batch([5, 9])
    padded_x, padded_mask = _batch([5, 9], extra_padding=30, pad_value=999.0)
    with torch.no_grad():
        assert torch.equal(model(x, mask), model(padded_x, padded_mask))


def test_mask_is_what_protects_the_output():
    """Control for the test above: without the mask the same garbage does change the output."""
    torch.manual_seed(0)
    model = DummyMLP(hidden_size=8, num_classes=4).eval()
    x, mask = _batch([5, 9])
    padded_x, padded_mask = _batch([5, 9], extra_padding=30, pad_value=999.0)
    with torch.no_grad():
        assert not torch.allclose(model(x, mask), model(padded_x, torch.ones_like(padded_mask)))


def test_padding_does_not_change_trainer_evaluation(possessions, tmp_path):
    """Evaluating through the Trainer with a longer padded batch gives the same loss and metrics."""
    trainer = _make_trainer(possessions, tmp_path)
    dataset = trainer.val_loader.dataset

    def padded_collate(batch):
        x, y, lengths, mask, context = collate_fn(batch)
        extra = torch.full((x.shape[0], 40, 11, 2), 999.0)
        x = torch.where(mask[:, :, None, None], x, torch.tensor(999.0))
        return (torch.cat([x, extra], dim=1), y, lengths,
                torch.cat([mask, torch.zeros(x.shape[0], 40, dtype=torch.bool)], dim=1), context)

    plain = trainer.evaluate(DataLoader(dataset, batch_size=8, collate_fn=collate_fn))
    padded = trainer.evaluate(DataLoader(dataset, batch_size=8, collate_fn=padded_collate))
    assert plain == padded


# --- test set evaluated once ---

def test_test_set_is_read_exactly_once_by_a_full_run(possessions, data_path, tmp_path, monkeypatch):
    """Counts dataset reads: each test possession once, after training; val once per epoch."""
    reads = Counter()
    trainer_events = []
    original_getitem = PossessionDataset.__getitem__
    original_test = Trainer.test
    monkeypatch.setattr(PossessionDataset, "__getitem__", lambda self, i: (
        reads.update([self.possessions[i].possession_id]), original_getitem(self, i))[1])

    def spy_test(self):
        trainer_events.append(("test", self.epoch, sum(reads[p.possession_id] for p in test)))
        return original_test(self)

    monkeypatch.setattr(Trainer, "test", spy_test)
    train, val, test = split_by_game(possessions, ratios=(0.7, 0.15, 0.15), seed=42)
    run_experiment("dummy", _train_config(tmp_path, epochs=3), MODEL_CONFIG, DATA_CONFIG, data_path)

    assert trainer_events == [("test", 3, 0)]  # called once, with no test read before it
    assert all(reads[p.possession_id] == 1 for p in test)
    assert all(reads[p.possession_id] == 3 for p in val)
    assert all(reads[p.possession_id] == 4 for p in train)  # 3 epochs + class weights


def test_second_test_call_is_refused(possessions, tmp_path):
    trainer = _make_trainer(possessions, tmp_path, epochs=1)
    trainer.fit()
    trainer.test()
    calls = []
    trainer.evaluate = lambda loader: calls.append(loader)
    with pytest.raises(RuntimeError):
        trainer.test()
    assert calls == []


def test_finished_run_cannot_be_resumed(data_path, tmp_path):
    """Resuming a finished run would evaluate test a second time, so it is refused before any read."""
    summary = run_experiment("dummy", _train_config(tmp_path, epochs=1), MODEL_CONFIG, DATA_CONFIG, data_path)
    files = ("test_metrics.json", "metrics_history.csv", "last.pt")
    before = [(summary["run_dir"] / name).read_bytes() for name in files]
    with pytest.raises(RuntimeError, match="start a new run"):
        run_experiment("dummy", _train_config(tmp_path, epochs=2), MODEL_CONFIG, DATA_CONFIG, data_path,
                       resume=summary["run_dir"])
    assert [(summary["run_dir"] / name).read_bytes() for name in files] == before


def test_test_uses_best_checkpoint_not_last(possessions, tmp_path):
    trainer = _make_trainer(possessions, tmp_path, epochs=3)
    snapshots = []
    _script_validation(trainer, [0.9, 0.5, 0.4], snapshots)
    trainer.fit()
    payload = trainer.test()
    assert payload["best_epoch"] == 1
    for name, value in trainer.model.state_dict().items():
        assert torch.equal(value, snapshots[0][name])


# --- smoke + config ---

def test_smoke_dummy_three_epochs_via_cli(data_path, tmp_path):
    """End to end through the CLI: loss falls, all output files exist, synthetic label is everywhere."""
    config_path = _write_cli_config(tmp_path, tmp_path / "runs", epochs=3)
    result = _run_cli(["--model", "dummy", "--config", config_path, "--data", data_path, "--seed", 42])
    assert result.returncode == 0, result.stderr
    assert SYNTHETIC_LABEL in result.stdout

    run_dir = next((tmp_path / "runs").iterdir())
    assert run_dir.name.endswith("_dummy")
    assert {p.name for p in run_dir.iterdir()} == OUTPUT_FILES

    history = _read_history(run_dir)
    assert list(history.columns) == ["epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1"]
    assert len(history) == 3
    assert history["train_loss"].iloc[-1] < history["train_loss"].iloc[0]

    test_metrics = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert test_metrics["data_label"] == SYNTHETIC_LABEL
    for name in ("metrics_history.csv", "confusion_matrix.csv"):
        first_line = (run_dir / name).read_text(encoding="utf-8").splitlines()[0]
        assert first_line == f"# {SYNTHETIC_LABEL}"
    matrix = pd.read_csv(run_dir / "confusion_matrix.csv", comment="#", index_col=0)
    assert list(matrix.columns) == TACTIC_CLASSES and list(matrix.index) == TACTIC_CLASSES
    assert matrix.values.sum() == sum(v["support"] for v in test_metrics["per_class"].values())

    snapshot = yaml.safe_load((run_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot["seed"] == 42 and snapshot["epochs"] == 3
    assert (run_dir / "git_commit.txt").read_text(encoding="utf-8").strip() != ""


def test_repo_train_config_has_numeric_values():
    """PyYAML reads 1e-4 as a string; this catches such values before training does."""
    config = load_config(REPO_ROOT / "configs" / "train.yaml")
    for key in ("lr", "weight_decay", "min_delta", "grad_clip"):
        assert isinstance(config[key], (int, float)), key
    for key in ("epochs", "batch_size", "patience", "seed"):
        assert isinstance(config[key], int), key
    assert isinstance(config["scheduler"]["min_lr"], float)
    assert config["device"] == "auto"
    assert load_config(REPO_ROOT / "configs" / "data.yaml")["num_workers"] == 0


def test_resolve_device():
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device("auto").type == expected
    assert resolve_device("cpu").type == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(ValueError):
            resolve_device("cuda")
