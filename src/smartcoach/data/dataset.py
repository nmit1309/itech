"""
Dataset and DataLoader utilities for SmartCoach AI.
"""

import pickle
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, Subset
from typing import List, Tuple, Dict, Optional
from smartcoach.config import load_config
from smartcoach.schema import COURT_LENGTH_FT, LabelSource, Possession, TACTIC_CLASSES
from pathlib import Path

DEFAULT_DATA_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "data.yaml"
DEFAULT_REAL_POSSESSIONS_PATH = Path(__file__).resolve().parents[3] / "data" / "real" / "possessions_unlabeled.pkl"
UNLABELED = -1
AMBIGUOUS = -2
STATUS_CLEAR = "clear"
STATUS_AMBIGUOUS = "ambiguous"
STATUS_UNLABELED = "unlabeled"
TRAIN_POLICY_CLEAR_ONLY = "clear_only"
TRAIN_POLICY_ALL = "all"


def load_data_config(config_path: str | Path = DEFAULT_DATA_CONFIG_PATH) -> dict:
    """Load data configuration."""
    return load_config(config_path)


def flip_court(trajectory: np.ndarray, attack_direction: int, court_length_ft: float = COURT_LENGTH_FT) -> np.ndarray:
    """
    Flip court horizontally so that offense always attacks towards increasing x.
    Parameters:
        trajectory: np.ndarray of shape [T, 11, 2] in feet, origin at corner (0,0).
        attack_direction: 1 for attacking right (increasing x), -1 for attacking left (decreasing x).
        court_length_ft: court length used for the mirror.
    Returns:
        Flipped trajectory if attack_direction == -1, else original trajectory.
    """
    if attack_direction == -1:
        # Flip x coordinates: x' = court_length - x
        flipped = trajectory.copy()
        flipped[:, :, 0] = court_length_ft - flipped[:, :, 0]
        return flipped
    return trajectory


class PossessionDataset(Dataset):
    """
    Dataset for basketball possessions.
    Each item returns a tuple:
        (trajectory_tensor, label, length, mask, context_vector)
    where:
        - trajectory_tensor: torch.Tensor of shape [T, 11, 2] (normalized coordinates)
        - label: int (tactic class index)
        - length: int (original sequence length before padding)
        - mask: torch.BoolTensor of shape [T] (True for valid positions, False for padding)
        - context_vector: torch.Tensor of shape [3] (shot_clock_normalized, score_diff_normalized, quarter_normalized)
    """

    def __init__(
        self,
        possessions: List[Possession],
        flip_court_flag: bool = True,
        normalize_mode: str = "-1_1",  # or "0_1"
        allow_unlabeled: bool = False,
    ):
        """
        Args:
            possessions: list of Possession objects.
            flip_court_flag: if True, flip court so offense attacks towards increasing x.
            normalize_mode: "-1_1" to normalize to [-1, 1], "0_1" to normalize to [0, 1].
            allow_unlabeled: if True, a possession without label returns UNLABELED instead of raising.
        """
        self.possessions = possessions
        self.flip_court_flag = flip_court_flag
        self.normalize_mode = normalize_mode
        self.allow_unlabeled = allow_unlabeled
        self.label_to_idx = {label: idx for idx, label in enumerate(TACTIC_CLASSES)}
        self.config = load_data_config()
        self.court_length_ft = self.config['court_length_ft']
        self.court_width_ft = self.config['court_width_ft']

    def __len__(self) -> int:
        return len(self.possessions)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int, torch.BoolTensor, torch.Tensor]:
        possession = self.possessions[idx]
        trajectory = possession.trajectory.copy()  # [T, 11, 2] in feet

        # Flip court if needed
        if self.flip_court_flag:
            attack_direction = possession.meta.get('attack_direction', 1)
            trajectory = flip_court(trajectory, attack_direction, self.court_length_ft)

        # Normalize coordinates
        if self.normalize_mode == "-1_1":
            # Normalize to [-1, 1]
            # x: [0, court_length_ft] -> [-1, 1]
            # y: [0, court_width_ft] -> [-1, 1]
            trajectory[:, :, 0] = (trajectory[:, :, 0] / self.court_length_ft) * 2 - 1
            trajectory[:, :, 1] = (trajectory[:, :, 1] / self.court_width_ft) * 2 - 1
        elif self.normalize_mode == "0_1":
            # Normalize to [0, 1]
            trajectory[:, :, 0] = trajectory[:, :, 0] / self.court_length_ft
            trajectory[:, :, 1] = trajectory[:, :, 1] / self.court_width_ft
        else:
            raise ValueError(f"Unknown normalize_mode: {self.normalize_mode}")

        # Clip to valid range to avoid overflow due to noise
        if self.normalize_mode == "-1_1":
            trajectory = np.clip(trajectory, -1.0, 1.0)
        elif self.normalize_mode == "0_1":
            trajectory = np.clip(trajectory, 0.0, 1.0)

        # Convert to tensor
        trajectory_tensor = torch.from_numpy(trajectory).float()  # [T, 11, 2]

        # Label to index
        label_str = possession.label
        if label_str is not None:
            label_idx = self.label_to_idx[label_str]
        elif self.allow_unlabeled:
            label_idx = UNLABELED
        else:
            raise ValueError(f"Possession {possession.possession_id} has no label")

        # Length (number of frames)
        length = trajectory.shape[0]

        # Mask (all True for now, padding will be handled in collate_fn)
        mask = torch.ones(length, dtype=torch.bool)

        # Context vector: normalize shot_clock, score_diff, quarter
        context = possession.context
        if context is None:
            # Unknown stays NaN: the JSON has no score, and 0 would read as a tied game
            return trajectory_tensor, label_idx, length, mask, torch.full((3,), float("nan"))
        # shot_clock: [0, 24] -> normalize to [0, 1] by dividing by 24
        shot_clock_norm = context.shot_clock / 24.0
        # score_diff: we don't know the range, but we can clip and normalize by a typical value, say 20
        # Alternatively, we can normalize by the maximum possible score difference? We'll use tanh to squash.
        # For simplicity, we'll normalize by 20 and clip to [-1, 1]
        score_diff_norm = np.clip(context.score_diff / 20.0, -1.0, 1.0)
        # quarter: [1, 4] -> normalize to [0, 1] by (quarter-1)/3
        quarter_norm = (context.quarter - 1) / 3.0
        context_vector = torch.tensor([shot_clock_norm, score_diff_norm, quarter_norm], dtype=torch.float32)

        return trajectory_tensor, label_idx, length, mask, context_vector


def apply_labels(possessions: List[Possession], labels: pd.DataFrame) -> List[Possession]:
    """
    Copies of possessions with label and label_source from a table (possession_id, label,
    label_source), as written by the weak labeler or the annotation import. A value outside the
    4 classes ("ambiguous", "other") gives label None with the table's source. Possessions
    missing from the table stay as they are.
    """
    by_id = labels.set_index("possession_id")[["label", "label_source"]].to_dict("index")
    out = []
    for possession in possessions:
        row = by_id.get(possession.possession_id)
        if row is None:
            out.append(possession)
            continue
        label = row["label"] if row["label"] in TACTIC_CLASSES else None
        out.append(possession.model_copy(update={"label": label, "label_source": LabelSource(row["label_source"])}))
    return out


class RealPossessionDataset(PossessionDataset):
    """
    Possessions built by data/possession.py. Trajectories are already normalized
    to attack towards increasing x, so the court is never flipped and meta is not read.
    A possession without a class comes back flagged: label AMBIGUOUS when a labeler looked at
    it and gave no class, UNLABELED when none did. Filter them with training_subset.
    """

    def __init__(self, possessions: List[Possession], normalize_mode: str = "-1_1"):
        super().__init__(possessions, flip_court_flag=False, normalize_mode=normalize_mode, allow_unlabeled=True)

    @classmethod
    def from_pickle(
        cls,
        path: str | Path = DEFAULT_REAL_POSSESSIONS_PATH,
        normalize_mode: str = "-1_1",
        labels_path: Optional[str | Path] = None,
    ) -> "RealPossessionDataset":
        """Load data/real/possessions_unlabeled.pkl, a local file written by scripts/build_real_possessions.py."""
        with Path(path).open("rb") as f:
            possessions = pickle.load(f)
        if labels_path is not None:
            possessions = apply_labels(possessions, pd.read_csv(labels_path, dtype={"game_id": str}, encoding="utf-8"))
        return cls(possessions, normalize_mode=normalize_mode)

    def label_status(self, idx: int) -> str:
        """STATUS_CLEAR, STATUS_AMBIGUOUS or STATUS_UNLABELED."""
        possession = self.possessions[idx]
        if possession.label is not None:
            return STATUS_CLEAR
        if possession.label_source in (LabelSource.weak, LabelSource.manual):
            return STATUS_AMBIGUOUS
        return STATUS_UNLABELED

    def __getitem__(self, idx: int):
        trajectory, label, length, mask, context = super().__getitem__(idx)
        if self.label_status(idx) == STATUS_AMBIGUOUS:
            label = AMBIGUOUS
        return trajectory, label, length, mask, context

    def indices_for_policy(self, policy: str = TRAIN_POLICY_CLEAR_ONLY) -> List[int]:
        """Indices a trainer may use: clear_only keeps the 4 classes, all keeps everything."""
        if policy == TRAIN_POLICY_ALL:
            return list(range(len(self)))
        if policy != TRAIN_POLICY_CLEAR_ONLY:
            raise ValueError(f"Unknown train label policy: {policy}")
        return [i for i in range(len(self)) if self.label_status(i) == STATUS_CLEAR]

    def training_subset(self, policy: str = TRAIN_POLICY_CLEAR_ONLY) -> Subset:
        return Subset(self, self.indices_for_policy(policy))


def check_game_split(train: List[Possession], val: List[Possession], test: List[Possession]) -> Dict[str, Dict[str, int]]:
    """
    Class counts per split. Raises ValueError when a game is in two splits or a split lacks one
    of the 4 classes.
    """
    parts = {"train": train, "val": val, "test": test}
    games = {name: {p.game_id for p in part} for name, part in parts.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = games[a] & games[b]
        if shared:
            raise ValueError(f"Games in both {a} and {b}: {sorted(shared)}")
    counts = {
        name: {label: sum(p.label == label for p in part) for label in TACTIC_CLASSES}
        for name, part in parts.items()
    }
    missing = {name: [label for label, n in c.items() if n == 0] for name, c in counts.items()}
    missing = {name: labels for name, labels in missing.items() if labels}
    if missing:
        raise ValueError(f"Splits lacking a class: {missing}")
    return counts


def collate_fn(batch):
    """
    Collate function for DataLoader.
    Pads trajectories to the maximum length in the batch and creates a mask.
    Returns:
        trajectories: torch.Tensor of shape [B, T_max, 11, 2]
        labels: torch.Tensor of shape [B]
        lengths: torch.Tensor of shape [B] (original lengths)
        masks: torch.BoolTensor of shape [B, T_max] (True for valid positions)
        context_vectors: torch.Tensor of shape [B, 3]
    """
    trajectories, labels, lengths, masks, context_vectors = zip(*batch)
    lengths = torch.tensor(lengths, dtype=torch.long)
    # Pad trajectories
    padded_trajectories = torch.nn.utils.rnn.pad_sequence(trajectories, batch_first=True, padding_value=0.0)
    # Pad masks (False for padding)
    padded_masks = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=False)
    # Stack labels and context vectors
    labels = torch.tensor(labels, dtype=torch.long)
    context_vectors = torch.stack(context_vectors, dim=0)
    return padded_trajectories, labels, lengths, padded_masks, context_vectors


def split_by_game(
    possessions: List[Possession],
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: Optional[int] = None
) -> Tuple[List[Possession], List[Possession], List[Possession]]:
    """
    Split possessions by game_id to prevent leakage.
    Args:
        possessions: list of Possession objects.
        ratios: (train_ratio, val_ratio, test_ratio) - must sum to 1.0.
        seed: random seed for reproducibility.
    Returns:
        train_possessions, val_possessions, test_possessions
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, "Ratios must sum to 1.0"
    # Group by game_id
    game_to_possessions: Dict[str, List[Possession]] = {}
    for p in possessions:
        game_to_possessions.setdefault(p.game_id, []).append(p)
    # Sort first so the split does not depend on input order
    game_ids = sorted(game_to_possessions.keys())
    # Shuffle game_ids
    rng = np.random.default_rng(seed)
    rng.shuffle(game_ids)
    # Compute split indices
    n_games = len(game_ids)
    if n_games < 3:
        raise ValueError(f"Need at least 3 games to split (got {n_games})")
    # Every split gets at least one game
    n_val = max(1, int(np.floor(n_games * ratios[1])))
    n_train = min(max(1, int(np.floor(n_games * ratios[0]))), n_games - n_val - 1)
    # Split
    train_game_ids = game_ids[:n_train]
    val_game_ids = game_ids[n_train:n_train + n_val]
    test_game_ids = game_ids[n_train + n_val:]
    # Collect possessions
    train_possessions = [p for gid in train_game_ids for p in game_to_possessions[gid]]
    val_possessions = [p for gid in val_game_ids for p in game_to_possessions[gid]]
    test_possessions = [p for gid in test_game_ids for p in game_to_possessions[gid]]
    return train_possessions, val_possessions, test_possessions


def compute_class_weights(labels: List[int], num_classes: int = len(TACTIC_CLASSES)) -> torch.Tensor:
    """
    Compute class weights for loss function (inverse frequency).
    Args:
        labels: list of integer class labels.
        num_classes: total number of classes; a class absent from labels gets weight 0.
    Returns:
        torch.Tensor of shape [num_classes] with weights.
    """
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    weights = np.zeros(num_classes)
    for cls, count in zip(unique, counts):
        weights[cls] = total / (len(unique) * count)
    # Normalize so that the average weight is 1
    weights = weights * (num_classes / weights.sum())
    return torch.from_numpy(weights).float()