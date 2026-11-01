"""
Tests for the permutation-invariant features.
All results here are SYNTHETIC - không dùng cho báo cáo.
"""
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from smartcoach.config import load_config
from smartcoach.data.synthetic import generate_dataset
from smartcoach.features.handcrafted import (
    _hull_area,
    possession_features,
    possession_labels,
    possession_matrix,
)
from smartcoach.features.sequence import FRAME_FEATURE_SIZE, frame_features, load_feature_config, to_feet
from smartcoach.schema import TACTIC_CLASSES

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES = load_feature_config()
NAMES = FEATURES["possession_features"]


def _swap_within_teams(array):
    """A fixed non-identity permutation inside each team; the ball stays."""
    order = [3, 0, 4, 1, 2, 9, 7, 5, 8, 6, 10]
    return array[..., order, :]


@pytest.fixture(scope="module")
def trajectories():
    return [p.trajectory for p in generate_dataset(n_games=2, poss_per_game=10, seed=1)]


# --- invariance ---

def test_frame_features_shape_and_exact_invariance(trajectories):
    for trajectory in trajectories:
        x = torch.from_numpy(trajectory)
        features = frame_features(x)
        assert features.shape == (x.shape[0], FRAME_FEATURE_SIZE)
        assert torch.equal(features, frame_features(_swap_within_teams(x)))


def test_frame_features_control_mixing_teams_changes_output(trajectories):
    """Control for the invariance test: swapping across teams is not a symmetry."""
    x = torch.from_numpy(trajectories[0])
    across = x[:, [5, 1, 2, 3, 4, 0, 6, 7, 8, 9, 10]]
    assert not torch.allclose(frame_features(x), frame_features(across))


def test_frame_features_ball_is_not_shuffled_away(trajectories):
    """Moving the ball changes the features, so it really is an input."""
    x = torch.from_numpy(trajectories[0]).clone()
    moved = x.clone()
    moved[:, 10] += 5.0
    assert not torch.allclose(frame_features(x), frame_features(moved))


def test_frame_features_sorted_nearest_first():
    x = torch.zeros(1, 11, 2)
    x[0, 10] = torch.tensor([50.0, 25.0])
    x[0, :5] = x[0, 10] + torch.tensor([[5.0, 0.0], [1.0, 0.0], [4.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    x[0, 5:10] = x[0, 10] + torch.tensor([[9.0, 0.0], [7.0, 0.0], [8.0, 0.0], [6.0, 0.0], [10.0, 0.0]])
    features = frame_features(x, position_scale_ft=1.0, speed_scale_ft_s=1.0)[0]
    # Layout: ball x, y, vx, vy; then per team relative x, y * 5; velocity * 5; distance * 5
    assert features[4:14:2].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert features[24:29].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert features[29:39:2].tolist() == [6.0, 7.0, 8.0, 9.0, 10.0]


def test_ties_do_not_depend_on_player_order():
    """Equal distance to the ball: sorting by index here would break the invariance."""
    x = torch.zeros(3, 11, 2)
    x[:, 10] = torch.tensor([50.0, 25.0])
    x[:, 0] = torch.tensor([53.0, 25.0])  # both offense players at distance 3, on opposite sides
    x[:, 1] = torch.tensor([47.0, 25.0])
    x[:, 2:5] = torch.tensor([20.0, 10.0])
    x[:, 5:10] = torch.tensor([60.0, 40.0])
    x[1:, 0] += 1.0  # same distance class at frame 0 only, different velocity afterwards
    assert torch.equal(frame_features(x), frame_features(_swap_within_teams(x)))
    array = x.numpy()
    assert np.array_equal(possession_features(array, NAMES), possession_features(_swap_within_teams(array), NAMES))


def test_possession_features_invariant(trajectories):
    for trajectory in trajectories:
        assert np.allclose(
            possession_features(trajectory, NAMES), possession_features(_swap_within_teams(trajectory), NAMES),
            rtol=1e-12, atol=1e-12,
        )


def test_possession_matrix_with_shuffle_matches_plain():
    possessions = generate_dataset(n_games=1, poss_per_game=8, seed=2)
    assert np.allclose(possession_matrix(possessions, FEATURES),
                       possession_matrix(possessions, FEATURES, shuffle_seed=5), rtol=1e-12, atol=1e-12)


# --- padding and mask ---

def test_frame_features_padding_does_not_change_result(trajectories):
    x = torch.from_numpy(trajectories[0])
    length = x.shape[0]
    padded = torch.cat([x, torch.full((7, 11, 2), 999.0)])
    mask = torch.cat([torch.ones(length, dtype=torch.bool), torch.zeros(7, dtype=torch.bool)])
    features = frame_features(padded, mask)
    assert torch.equal(features[:length], frame_features(x))
    assert torch.equal(features[length:], torch.zeros(7, FRAME_FEATURE_SIZE))


def test_frame_features_batch_matches_single(trajectories):
    a, b = torch.from_numpy(trajectories[0]), torch.from_numpy(trajectories[1])
    longest = max(a.shape[0], b.shape[0])
    batch = torch.zeros(2, longest, 11, 2)
    mask = torch.zeros(2, longest, dtype=torch.bool)
    for i, item in enumerate((a, b)):
        batch[i, :item.shape[0]] = item
        mask[i, :item.shape[0]] = True
    features = frame_features(batch, mask)
    assert torch.equal(features[0, :a.shape[0]], frame_features(a))
    assert torch.equal(features[1, :b.shape[0]], frame_features(b))


def test_possession_features_padding_does_not_change_result(trajectories):
    trajectory = trajectories[0]
    padded = np.concatenate([trajectory, np.full((7, 11, 2), 999.0, dtype=trajectory.dtype)])
    mask = np.array([True] * len(trajectory) + [False] * 7)
    assert np.array_equal(possession_features(padded, NAMES, mask=mask), possession_features(trajectory, NAMES))


# --- never reads meta, never uses T ---

class _NoMeta(SimpleNamespace):
    @property
    def meta(self):
        raise AssertionError("features must not read meta")


def test_possession_matrix_does_not_read_meta():
    source = generate_dataset(n_games=1, poss_per_game=4, seed=3)
    guarded = [_NoMeta(trajectory=p.trajectory, label=p.label) for p in source]
    with pytest.raises(AssertionError, match="meta"):
        guarded[0].meta  # control: the guard really fires
    matrix = possession_matrix(guarded, FEATURES)
    assert np.array_equal(matrix, possession_matrix(source, FEATURES))
    assert np.allclose(matrix, possession_matrix(guarded, FEATURES, shuffle_seed=1), rtol=1e-12, atol=1e-12)
    assert possession_labels(guarded).tolist() == [TACTIC_CLASSES.index(p.label) for p in source]


@pytest.mark.parametrize("function", [frame_features, possession_features])
def test_feature_functions_take_no_meta(function):
    assert not {"meta", "possession", "attack_direction"} & set(inspect.signature(function).parameters)


def test_feature_list_has_no_length_feature():
    assert not [name for name in NAMES if name.lower() in {"t", "length", "n_frames", "duration"}]


def test_repeating_a_static_frame_keeps_magnitudes_but_not_t():
    """A possession at rest gives the same features at any length, so T itself is not visible."""
    frame = generate_dataset(n_games=1, poss_per_game=1, seed=4)[0].trajectory[:1]
    short = possession_features(np.repeat(frame, 10, axis=0), NAMES)
    long = possession_features(np.repeat(frame, 80, axis=0), NAMES)
    assert np.allclose(short, long)
    assert torch.allclose(
        frame_features(torch.from_numpy(np.repeat(frame, 10, axis=0)))[0],
        frame_features(torch.from_numpy(np.repeat(frame, 80, axis=0)))[0],
    )


# --- values and config ---

def test_possession_feature_values_by_hand():
    """Ball moves 10 ft along x per frame at 5 fps: speed 50 ft/s, path 30 ft, displacement 30 ft."""
    trajectory = np.zeros((4, 11, 2))
    trajectory[:, 10, 0] = [0.0, 10.0, 20.0, 30.0]
    # Offense on a 10 x 10 square plus one centre point, defense far away
    trajectory[:, :5] = [[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]]
    trajectory[:, 5:10] = [[80, 40]] * 5
    names = ["ball_speed_mean", "ball_speed_max", "ball_speed_std", "ball_path_length",
             "ball_longitudinal_displacement", "offense_hull_area_mean", "offense_min_pair_distance_min"]
    values = possession_features(trajectory, names, fps=5.0)
    assert values == pytest.approx([50.0, 50.0, 0.0, 30.0, 30.0, 100.0, np.sqrt(50.0)])


def test_longitudinal_displacement_ignores_attack_direction():
    trajectory = np.zeros((3, 11, 2))
    trajectory[:, 10, 0] = [10.0, 20.0, 40.0]
    mirrored = trajectory.copy()
    mirrored[:, :, 0] = 94.0 - mirrored[:, :, 0]
    names = ["ball_longitudinal_displacement"]
    assert possession_features(trajectory, names) == possession_features(mirrored, names)


def test_nearest_player_switches_and_speed():
    trajectory = np.zeros((3, 11, 2))
    trajectory[:, 5:10] = [90.0, 45.0]
    trajectory[:, 2:5] = [50.0, 45.0]
    trajectory[:, 10] = [[0.0, 0.0], [10.0, 0.0], [0.0, 0.0]]  # ball goes to player 1 and back
    trajectory[:, 0] = [0.0, 0.0]
    trajectory[:, 1] = [10.0, 0.0]
    values = possession_features(trajectory, ["nearest_player_switches", "nearest_player_speed_max"])
    assert values.tolist() == [2.0, 0.0]


def test_hull_area_ignores_inner_and_collinear_points():
    square = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [2.0, 2.0]])
    assert _hull_area(square) == pytest.approx(16.0)
    assert _hull_area(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])) == 0.0


def test_one_frame_possession_gives_finite_features():
    frame = generate_dataset(n_games=1, poss_per_game=1, seed=5)[0].trajectory[:1]
    assert np.isfinite(possession_features(frame, NAMES)).all()
    assert torch.isfinite(frame_features(torch.from_numpy(frame))).all()


def test_config_lists_exactly_computable_features():
    config = load_config(REPO_ROOT / "configs" / "features.yaml")
    assert len(config["possession_features"]) == len(set(config["possession_features"]))
    trajectory = generate_dataset(n_games=1, poss_per_game=1, seed=6)[0].trajectory
    assert possession_features(trajectory, config["possession_features"]).shape == (len(NAMES),)
    with pytest.raises(ValueError, match="Unknown possession features"):
        possession_features(trajectory, ["no_such_feature"])


def test_to_feet_inverts_dataset_normalization():
    x = torch.tensor([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
    assert to_feet(x, "-1_1").tolist() == [[0.0, 0.0], [47.0, 25.0], [94.0, 50.0]]
    assert to_feet((x + 1) / 2, "0_1").tolist() == [[0.0, 0.0], [47.0, 25.0], [94.0, 50.0]]
    with pytest.raises(ValueError):
        to_feet(x, "other")
