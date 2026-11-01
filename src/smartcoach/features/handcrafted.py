"""Đặc trưng theo possession, bất biến khi hoán vị cầu thủ trong đội, cho model dạng bảng."""

from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from smartcoach.data.augment import permute_players
from smartcoach.schema import TACTIC_CLASSES

BALL = 10
OFFENSE = slice(0, 5)
DEFENSE = slice(5, 10)
PAIRS = np.array(list(combinations(range(5), 2)))


def _hull_area(points: np.ndarray) -> float:
    """Diện tích bao lồi (monotone chain); điểm được sắp theo giá trị nên không phụ thuộc thứ tự."""
    ordered = sorted(map(tuple, points.tolist()))

    def half(sequence):
        chain = []
        for p in sequence:
            while len(chain) >= 2 and (
                (chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1])
                - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0])
            ) <= 0:
                chain.pop()
            chain.append(p)
        return chain[:-1]

    hull = half(ordered) + half(reversed(ordered))
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(hull, hull[1:] + hull[:1]))
    return abs(area) / 2.0


def _add_stats(out: Dict[str, float], name: str, values: np.ndarray) -> None:
    """Thống kê theo thời gian; chuỗi rỗng (possession 1 frame) cho 0."""
    empty = values.size == 0
    out[f"{name}_mean"] = 0.0 if empty else float(values.mean())
    out[f"{name}_max"] = 0.0 if empty else float(values.max())
    out[f"{name}_min"] = 0.0 if empty else float(values.min())
    out[f"{name}_std"] = 0.0 if empty else float(values.std())


def _all_features(xy: np.ndarray, fps: float) -> Dict[str, float]:
    ball = xy[:, BALL]
    offense = xy[:, OFFENSE]
    defense = xy[:, DEFENSE]
    out: Dict[str, float] = {}

    ball_speed = np.linalg.norm(np.diff(ball, axis=0), axis=-1) * fps
    _add_stats(out, "ball_speed", ball_speed)
    out["ball_path_length"] = float(ball_speed.sum() / fps)
    # Absolute value: does not need the attack direction, which only meta knows
    out["ball_longitudinal_displacement"] = float(abs(ball[-1, 0] - ball[0, 0]))

    frames = np.arange(xy.shape[0])
    distance = np.linalg.norm(offense - ball[:, None], axis=-1)
    speed = np.zeros_like(distance)
    speed[1:] = np.linalg.norm(np.diff(offense, axis=0), axis=-1) * fps
    # Ties are broken by value, not by index, so the choice does not depend on player order
    nearest = np.lexsort((speed, offense[..., 1], offense[..., 0], distance), axis=-1)[:, 0]
    _add_stats(out, "nearest_player_speed", speed[frames, nearest][1:])
    out["nearest_player_switches"] = float((nearest[1:] != nearest[:-1]).sum())

    pair_gaps = np.linalg.norm(offense[:, PAIRS[:, 0]] - offense[:, PAIRS[:, 1]], axis=-1)
    _add_stats(out, "offense_min_pair_distance", pair_gaps.min(axis=1))

    holder = offense[frames, nearest]
    _add_stats(out, "nearest_defender_distance", np.linalg.norm(defense - holder[:, None], axis=-1).min(axis=1))

    _add_stats(out, "offense_hull_area", np.array([_hull_area(frame) for frame in offense]))
    centroid = offense.mean(axis=1, keepdims=True)
    _add_stats(out, "offense_spread", np.linalg.norm(offense - centroid, axis=-1).mean(axis=1))
    return out


def possession_features(
    trajectory: np.ndarray,
    feature_names: Sequence[str],
    mask: Optional[np.ndarray] = None,
    fps: float = 5.0,
) -> np.ndarray:
    """
    Tính vector đặc trưng của một possession từ quỹ đạo.

    Không nhận meta và không có đặc trưng T. Lưu ý: một số đặc trưng dạng tổng (quãng đường bóng,
    số lần đổi người) vẫn tăng theo độ dài possession.

    Args:
        trajectory: [T, 11, 2], đơn vị feet.
        feature_names: tên đặc trưng theo thứ tự cột, lấy từ configs/features.yaml.
        mask: [T], True ở frame hợp lệ; None là mọi frame đều hợp lệ.
        fps: số frame mỗi giây.

    Returns:
        Mảng [len(feature_names)].
    """
    xy = np.asarray(trajectory, dtype=np.float64)
    if mask is not None:
        xy = xy[np.asarray(mask, dtype=bool)]
    values = _all_features(xy, fps)
    unknown = [name for name in feature_names if name not in values]
    if unknown:
        raise ValueError(f"Unknown possession features: {unknown}")
    return np.array([values[name] for name in feature_names], dtype=np.float64)


def possession_matrix(
    possessions: Sequence[Any],
    features_config: Dict[str, Any],
    shuffle_seed: Optional[int] = None,
) -> np.ndarray:
    """
    Dựng ma trận đặc trưng [N, F]; chỉ đọc possession.trajectory, không đọc meta.

    Args:
        possessions: danh sách Possession.
        features_config: nội dung configs/features.yaml.
        shuffle_seed: nếu có, xáo thứ tự cầu thủ trong đội trước khi tính.
    """
    names = features_config["possession_features"]
    generator = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    rows: List[np.ndarray] = []
    for possession in possessions:
        trajectory = possession.trajectory
        if generator is not None:
            trajectory = permute_players(torch.from_numpy(trajectory)[None], generator)[0].numpy()
        rows.append(possession_features(trajectory, names, fps=features_config["fps"]))
    return np.stack(rows)


def possession_labels(possessions: Sequence[Any]) -> np.ndarray:
    """Chỉ số lớp của từng possession."""
    index = {name: i for i, name in enumerate(TACTIC_CLASSES)}
    return np.array([index[possession.label] for possession in possessions], dtype=int)
