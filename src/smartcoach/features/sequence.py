"""Đặc trưng theo frame, bất biến khi hoán vị cầu thủ trong đội, cho model chuỗi."""

from pathlib import Path
from typing import Any, Dict, Optional

import torch

from smartcoach.config import load_config
from smartcoach.schema import COURT_LENGTH_FT, COURT_WIDTH_FT

DEFAULT_FEATURES_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "features.yaml"
BALL = 10
TEAMS = (slice(0, 5), slice(5, 10))
PLAYERS_PER_TEAM = 5
PER_PLAYER_SIZE = 5  # relative x, y; velocity x, y; distance to the ball
FRAME_FEATURE_SIZE = 4 + 2 * PLAYERS_PER_TEAM * PER_PLAYER_SIZE  # ball x, y, vx, vy + all players


def load_feature_config(path: str | Path = DEFAULT_FEATURES_CONFIG_PATH) -> Dict[str, Any]:
    """Đọc configs/features.yaml."""
    return load_config(path)


def to_feet(x: torch.Tensor, normalize_mode: str) -> torch.Tensor:
    """Đổi tọa độ đã chuẩn hóa của PossessionDataset về feet."""
    size = x.new_tensor([COURT_LENGTH_FT, COURT_WIDTH_FT])
    if normalize_mode == "-1_1":
        return (x + 1.0) / 2.0 * size
    if normalize_mode == "0_1":
        return x * size
    raise ValueError(f"Unknown normalize_mode: {normalize_mode}")


def _team_order(distance: torch.Tensor, relative: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    """
    Thứ tự cầu thủ theo khoảng cách tới bóng, shape [..., 5].

    Tie-break theo giá trị (vị trí, rồi vận tốc), không theo chỉ số: nếu theo chỉ số thì
    kết quả sẽ phụ thuộc thứ tự đầu vào. Cầu thủ trùng mọi khóa có đặc trưng giống hệt nhau.
    """
    keys = (velocity[..., 1], velocity[..., 0], relative[..., 1], relative[..., 0], distance)
    order = torch.arange(distance.shape[-1], device=distance.device).expand(distance.shape)
    for key in keys:  # successive stable sorts, least significant key first
        order = order.gather(-1, key.gather(-1, order).argsort(dim=-1, stable=True))
    return order


def frame_features(
    trajectory: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    fps: float = 5.0,
    position_scale_ft: float = 47.0,
    speed_scale_ft_s: float = 30.0,
) -> torch.Tensor:
    """
    Tính đặc trưng theo frame từ quỹ đạo.

    Không nhận meta và không dùng T làm đặc trưng. Frame ngoài mask không ảnh hưởng kết quả
    và cho ra toàn số 0.

    Args:
        trajectory: [T, 11, 2] hoặc [B, T, 11, 2], đơn vị feet.
        mask: [T] hoặc [B, T], True ở frame hợp lệ; None là mọi frame đều hợp lệ.
        fps: số frame mỗi giây.
        position_scale_ft: hệ số chia cho vị trí và khoảng cách.
        speed_scale_ft_s: hệ số chia cho vận tốc.

    Returns:
        Tensor [T, F] hoặc [B, T, F] với F = FRAME_FEATURE_SIZE.
    """
    single = trajectory.dim() == 3
    x = trajectory[None] if single else trajectory
    if mask is None:
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    else:
        valid = mask[None] if single else mask
    x = x.masked_fill(~valid[:, :, None, None], 0.0)

    # Velocity exists only between two valid frames; the first frame has none
    velocity = torch.zeros_like(x)
    velocity[:, 1:] = (x[:, 1:] - x[:, :-1]) * fps
    both_valid = torch.zeros_like(valid)
    both_valid[:, 1:] = valid[:, 1:] & valid[:, :-1]
    velocity = velocity.masked_fill(~both_valid[:, :, None, None], 0.0)

    ball = x[:, :, BALL]
    center = x.new_tensor([COURT_LENGTH_FT / 2, COURT_WIDTH_FT / 2])
    blocks = [(ball - center) / position_scale_ft, velocity[:, :, BALL] / speed_scale_ft_s]
    for team in TEAMS:
        relative = x[:, :, team] - ball[:, :, None]
        team_velocity = velocity[:, :, team]
        distance = relative.norm(dim=-1)
        order = _team_order(distance, relative, team_velocity)
        index = order[..., None].expand(-1, -1, -1, 2)
        blocks.append(relative.gather(2, index).flatten(start_dim=2) / position_scale_ft)
        blocks.append(team_velocity.gather(2, index).flatten(start_dim=2) / speed_scale_ft_s)
        blocks.append(distance.gather(2, order) / position_scale_ft)

    features = torch.cat(blocks, dim=-1) * valid[:, :, None].to(x.dtype)
    return features[0] if single else features
