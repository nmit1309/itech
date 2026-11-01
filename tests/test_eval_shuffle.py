"""
Tests for the player-order shuffle and scripts/eval_shuffle.py.
All results here are SYNTHETIC - không dùng cho báo cáo.
"""
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from smartcoach.data.augment import permute_players
from smartcoach.data.dataset import PossessionDataset
from smartcoach.data.synthetic import OFFENSE, generate_dataset, generate_possession, load_synthetic_config
from smartcoach.evaluation.shuffle import evaluate_shuffle
from smartcoach.training.experiment import run_experiment

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_CONFIG = {
    "train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15, "seed": 42,
    "normalize_mode": "-1_1", "num_workers": 0, "pin_memory": False,
}


def _sorted_rows(team: torch.Tensor) -> torch.Tensor:
    """Sort a team's players by their whole trajectory, to compare them as a set."""
    return torch.stack(sorted(team.unbind(0), key=lambda row: row.flatten().tolist()))


def test_permute_keeps_ball_and_teams_and_shape():
    x = torch.rand(6, 9, 11, 2)
    shuffled = permute_players(x, torch.Generator().manual_seed(0))
    assert shuffled.shape == x.shape
    assert torch.equal(shuffled[:, :, 10], x[:, :, 10])
    assert not torch.equal(shuffled, x)
    for i in range(x.shape[0]):
        for team in (slice(0, 5), slice(5, 10)):
            before = _sorted_rows(x[i, :, team].transpose(0, 1))
            after = _sorted_rows(shuffled[i, :, team].transpose(0, 1))
            assert torch.equal(before, after)


def test_permute_is_constant_over_time_and_seeded():
    """One permutation per possession: a player's whole trajectory moves together."""
    x = torch.arange(10.0)[None, None, :, None].repeat(1, 4, 1, 2)
    x = torch.cat([x, torch.full((1, 4, 1, 2), 99.0)], dim=2)
    shuffled = permute_players(x, torch.Generator().manual_seed(3))
    assert all(torch.equal(shuffled[0, t], shuffled[0, 0]) for t in range(4))
    assert torch.equal(shuffled, permute_players(x, torch.Generator().manual_seed(3)))


def test_permute_private_generator_leaves_global_rng_alone():
    torch.manual_seed(0)
    state = torch.get_rng_state()
    permute_players(torch.ones(2, 3, 11, 2), torch.Generator().manual_seed(1))
    assert torch.equal(torch.get_rng_state(), state)


def test_team_convention_matches_the_generator():
    """Without noise the ball sits on index 0, and each defender 5+i stays near attacker i."""
    assert list(OFFENSE) == [0, 1, 2, 3, 4]
    config = {**load_synthetic_config(), "position_noise_std": 0.0, "mixed_label_prob": 0.0}
    possession = generate_possession("isolation", np.random.default_rng(0), "g", "p", config)
    trajectory = possession.trajectory
    assert np.allclose(trajectory[:, 10], trajectory[:, 0])
    gaps = np.linalg.norm(trajectory[:, None, 5:10] - trajectory[:, 0:5, None], axis=-1).mean(axis=0)
    assert (gaps.argmin(axis=1) == np.arange(5)).sum() >= 4


@pytest.fixture(scope="module")
def dummy_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("shuffle")
    data_path = tmp / "possessions.pkl"
    with open(data_path, "wb") as f:
        pickle.dump(generate_dataset(n_games=10, poss_per_game=12, seed=42), f)
    train_config = {
        "batch_size": 16, "lr": 0.01, "epochs": 2, "patience": 50, "min_delta": 0.0,
        "optimizer": "adam", "weight_decay": 1.0e-4, "grad_clip": 1.0,
        "scheduler": {"enabled": False}, "device": "cpu", "seed": 42, "save_dir": str(tmp / "runs"),
    }
    return run_experiment("dummy", train_config, {"hidden_size": 8}, DATA_CONFIG, data_path)["run_dir"]


def test_eval_shuffle_rejects_train_split(dummy_run):
    with pytest.raises(ValueError, match="split"):
        evaluate_shuffle(dummy_run, "train")


def test_eval_shuffle_val_original_matches_training_history(dummy_run):
    result = evaluate_shuffle(dummy_run, "val")
    assert result["split"] == "val"
    assert 0.0 <= result["shuffled_macro_f1"] <= 1.0
    assert evaluate_shuffle(dummy_run, "val") == result
    test_metrics = json.loads((dummy_run / "test_metrics.json").read_text(encoding="utf-8"))
    assert result["macro_f1"] == pytest.approx(test_metrics["best_val_macro_f1"])


def test_eval_shuffle_test_never_reads_the_test_set(dummy_run, monkeypatch):
    def forbidden(self, index):
        raise AssertionError("test split must not be read again")

    monkeypatch.setattr(PossessionDataset, "__getitem__", forbidden)
    stored = json.loads((dummy_run / "test_metrics.json").read_text(encoding="utf-8"))
    result = evaluate_shuffle(dummy_run, "test")
    assert result["accuracy"] == stored["accuracy"]
    assert result["shuffled_macro_f1"] == stored["shuffled_macro_f1"]


def test_eval_shuffle_refuses_runs_without_stored_shuffle(dummy_run, tmp_path):
    (tmp_path / "test_metrics.json").write_text(json.dumps({"accuracy": 1.0}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="second time"):
        evaluate_shuffle(tmp_path, "test")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="never reads"):
        evaluate_shuffle(empty, "test")


def test_eval_shuffle_cli_prints_both(dummy_run):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "eval_shuffle.py"), str(dummy_run), "--split", "val"],
        capture_output=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert "SYNTHETIC" in result.stdout
    assert "original:" in result.stdout and "shuffled:" in result.stdout
