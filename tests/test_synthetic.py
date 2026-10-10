'''
Tests for synthetic data generation and dataset utilities.
'''
import numpy as np
import torch
from smartcoach.data.synthetic import generate_possession, generate_dataset
from smartcoach.data.dataset import PossessionDataset, collate_fn, split_by_game, flip_court
from smartcoach.schema import Possession, LabelSource, Context
import yaml
import os


def test_generate_possession():
    """Test that generate_possession returns a valid Possession object."""
    rng = np.random.default_rng(42)
    possession = generate_possession(
        label="fast_break",
        rng=rng,
        game_id="game_001",
        possession_id="game_001_poss_001"
    )
    assert isinstance(possession, Possession)
    assert possession.label == "fast_break"
    assert possession.label_source == LabelSource.synthetic
    assert possession.trajectory.ndim == 3
    assert possession.trajectory.shape[1] == 11  # 10 players + 1 ball
    assert possession.trajectory.shape[2] == 2  # x, y
    assert not np.isnan(possession.trajectory).any()
    assert possession.context is not None
    assert isinstance(possession.meta, dict)
    # Check meta contains expected keys
    assert 'ball_handler_idx' in possession.meta
    assert 'screener_idx' in possession.meta
    assert 'attack_direction' in possession.meta
    assert possession.meta['attack_direction'] in [-1, 1]


def test_generate_dataset():
    """Test generate_dataset returns correct number of possessions."""
    n_games = 5
    poss_per_game = 10
    seed = 123
    possessions = generate_dataset(n_games=n_games, poss_per_game=poss_per_game, seed=seed)
    expected = n_games * poss_per_game
    assert len(possessions) == expected
    # Check that all possessions have the correct game_id and possession_id format
    for i, p in enumerate(possessions):
        expected_game_id = f"game_{i // poss_per_game:03d}"
        expected_poss_id = f"{expected_game_id}_poss_{i % poss_per_game:03d}"
        assert p.game_id == expected_game_id
        assert p.possession_id == expected_poss_id
    # Check reproducibility
    possessions2 = generate_dataset(n_games=n_games, poss_per_game=poss_per_game, seed=seed)
    assert len(possessions) == len(possessions2)
    for p1, p2 in zip(possessions, possessions2):
        assert np.array_equal(p1.trajectory, p2.trajectory)
        assert p1.label == p2.label
        assert p1.game_id == p2.game_id
        assert p1.possession_id == p2.possession_id


def test_split_by_game():
    """Test that split_by_game splits by game_id and no game appears in multiple splits."""
    # Create a small dataset with known game_ids
    rng = np.random.default_rng(42)
    possessions = []
    for game_id in ["game_A", "game_B", "game_C", "game_D"]:
        for i in range(5):  # 5 possessions per game
            p = generate_possession(
                label="motion_offense",
                rng=rng,
                game_id=game_id,
                possession_id=f"{game_id}_poss_{i:03d}"
            )
            possessions.append(p)
    # Split with ratios 0.5, 0.25, 0.25
    train, val, test = split_by_game(possessions, ratios=(0.5, 0.25, 0.25), seed=42)
    # Collect game_ids in each split
    train_games = {p.game_id for p in train}
    val_games = {p.game_id for p in val}
    test_games = {p.game_id for p in test}
    # Check no overlap
    assert len(train_games & val_games) == 0
    assert len(train_games & test_games) == 0
    assert len(val_games & test_games) == 0
    # Check that all games are accounted for
    all_games = train_games | val_games | test_games
    assert all_games == {"game_A", "game_B", "game_C", "game_D"}
    # Check approximate sizes (allow for rounding)
    assert len(train) >= 10  # at least 2 games * 5
    assert len(val) >= 5     # at least 1 game * 5
    assert len(test) >= 5    # at least 1 game * 5


def test_possession_dataset():
    """Test PossessionDataset returns correct types and shapes."""
    rng = np.random.default_rng(42)
    possessions = []
    for i in range(10):
        p = generate_possession(
            label="isolation",
            rng=rng,
            game_id=f"game_{i:03d}",
            possession_id=f"game_{i:03d}_poss_000"
        )
        possessions.append(p)
    dataset = PossessionDataset(possessions, flip_court_flag=True, normalize_mode="-1_1")
    assert len(dataset) == 10
    traj, label, length, mask, context = dataset[0]
    # Check types
    assert isinstance(traj, torch.Tensor)
    assert isinstance(label, int)
    assert isinstance(length, int)
    assert isinstance(mask, torch.Tensor)
    assert isinstance(context, torch.Tensor)
    # Check shapes
    assert traj.ndim == 3  # [T, 11, 2]
    assert traj.shape[1] == 11
    assert traj.shape[2] == 2
    assert mask.ndim == 1  # [T]
    assert context.ndim == 1  # [3]
    # Check normalization
    assert traj.min() >= -1.0 and traj.max() <= 1.0
    # Check label is valid
    assert 0 <= label <= 3
    # Check length matches trajectory length
    assert length == traj.shape[0]
    # Check mask: True for first `length` elements, False after (if any padding, but dataset doesn't pad)
    # Since we didn't pad in dataset, mask should be all True
    assert mask[:length].all()
    # If there were padding, we would have to check, but dataset doesn't pad.


def test_collate_fn():
    """Test collate_fn pads correctly and creates mask."""
    rng = np.random.default_rng(42)
    possessions = []
    for i in range(4):
        p = generate_possession(
            label="pick_and_roll",
            rng=rng,
            game_id=f"game_{i:03d}",
            possession_id=f"game_{i:03d}_poss_000"
        )
        possessions.append(p)
    dataset = PossessionDataset(possessions, flip_court_flag=False, normalize_mode="0_1")
    # Get three items with different lengths by slicing trajectories (to simulate variable length)
    # We'll manually create items with different lengths for testing
    # Instead, we can just use the dataset as is; lengths may vary due to random generation.
    # We'll take the first three items.
    batch = [dataset[i] for i in range(3)]
    trajectories, labels, lengths, masks, context_vectors = collate_fn(batch)
    # Check that trajectories are padded to max length in batch
    max_len = max(lengths)
    assert trajectories.shape == (3, max_len, 11, 2)
    assert labels.shape == (3,)
    assert lengths.shape == (3,)
    assert masks.shape == (3, max_len)
    assert context_vectors.shape == (3, 3)
    # Check that mask is True for valid positions and False for padding
    for i in range(3):
        assert masks[i, :lengths[i]].all()
        assert not masks[i, lengths[i]:].any()
    # Check that padding value is 0.0 (as per pad_sequence)
    for i in range(3):
        if lengths[i] < max_len:
            assert torch.allclose(trajectories[i, lengths[i]:, :, :], torch.zeros_like(trajectories[i, lengths[i]:, :, :]), atol=1e-6)


def test_flip_court():
    """Test flip_court function."""
    # Load config for court dimensions
    config = yaml.safe_load(open("configs/data.yaml"))
    court_length = config['court_length_ft']
    # Create a simple trajectory: a point at x=10, y=20 for all frames
    T = 5
    trajectory = np.zeros((T, 11, 2))
    trajectory[:, :, 0] = 10.0  # x = 10
    trajectory[:, :, 1] = 20.0  # y = 20
    # Test with attack_direction = 1 (right) -> should not flip
    flipped = flip_court(trajectory, attack_direction=1)
    assert np.array_equal(flipped, trajectory)
    # Test with attack_direction = -1 (left) -> should flip
    flipped = flip_court(trajectory, attack_direction=-1)
    expected_x = court_length - 10.0
    assert np.allclose(flipped[:, :, 0], expected_x)
    assert np.allclose(flipped[:, :, 1], 20.0)  # y unchanged
    # Test flipping twice returns original
    flipped_back = flip_court(flipped, attack_direction=-1)
    assert np.array_equal(flipped_back, trajectory)


def test_synthetic_label_source():
    """Test that synthetic possessions have label_source synthetic."""
    rng = np.random.default_rng(42)
    possession = generate_possession(
        label="motion_offense",
        rng=rng,
        game_id="game_001",
        possession_id="game_001_poss_001"
    )
    assert possession.label_source == LabelSource.synthetic


if __name__ == "__main__":
    test_generate_possession()
    test_generate_dataset()
    test_split_by_game()
    test_possession_dataset()
    test_collate_fn()
    test_flip_court()
    test_synthetic_label_source()
    print("All tests passed.")