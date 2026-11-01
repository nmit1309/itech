"""Hoán vị thứ tự cầu thủ trong mỗi đội; dùng chung cho đo độ bền và augmentation."""

from typing import Any, Dict, Optional

import torch

# Entity convention of [T, 11, 2], see data/synthetic.py: 0-4 offense, 5-9 defense, 10 ball
OFFENSE = slice(0, 5)
DEFENSE = slice(5, 10)
BALL = 10
TEAM_SIZE = 5


def permute_players(x: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    Xáo thứ tự cầu thủ trong mỗi đội, mỗi possession một hoán vị, giữ nguyên qua mọi frame.

    Bóng giữ nguyên chỉ số và cầu thủ không đổi đội.

    Args:
        x: tensor [B, T, 11, 2].
        generator: nguồn ngẫu nhiên riêng; None thì dùng RNG chung của torch.

    Returns:
        Tensor mới cùng shape với x.
    """
    batch = x.shape[0]
    offense = torch.rand(batch, TEAM_SIZE, generator=generator).argsort(dim=1)
    defense = torch.rand(batch, TEAM_SIZE, generator=generator).argsort(dim=1) + TEAM_SIZE
    ball = torch.full((batch, 1), BALL, dtype=torch.long)
    order = torch.cat([offense, defense, ball], dim=1).to(x.device)
    index = order[:, None, :, None].expand(-1, x.shape[1], -1, x.shape[3])
    return x.gather(2, index)


def flip_court_batch(x: torch.Tensor, probability: float, normalize_mode: str) -> torch.Tensor:
    """Lật trục x của từng possession với xác suất cho trước, trên tọa độ đã chuẩn hóa."""
    if normalize_mode not in ("-1_1", "0_1"):
        raise ValueError(f"Unknown normalize_mode: {normalize_mode}")
    flipped = x.clone()
    chosen = torch.rand(x.shape[0]) < probability
    mirror = 0.0 if normalize_mode == "-1_1" else 1.0
    flipped[chosen, :, :, 0] = mirror - flipped[chosen, :, :, 0]
    return flipped


class TrainAugmenter:
    """Augmentation theo batch; chỉ Trainer.train_epoch gọi, đánh giá không bao giờ đi qua đây."""

    def __init__(self, permute: bool, flip_court_prob: float, normalize_mode: str):
        self.permute = permute
        self.flip_court_prob = flip_court_prob
        self.normalize_mode = normalize_mode

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.permute:
            x = permute_players(x)
        if self.flip_court_prob > 0:
            x = flip_court_batch(x, self.flip_court_prob, self.normalize_mode)
        return x


def build_augmenter(options: Optional[Dict[str, Any]], normalize_mode: str) -> Optional[TrainAugmenter]:
    """Tạo augmenter từ mục augmentation trong config model; tắt hết thì trả về None."""
    options = options or {}
    permute = options.get("permute_players", False)
    flip_court_prob = options.get("flip_court_prob", 0.0)
    if not permute and flip_court_prob <= 0:
        return None
    return TrainAugmenter(permute, flip_court_prob, normalize_mode)
