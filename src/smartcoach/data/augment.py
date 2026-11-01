"""Hoán vị thứ tự cầu thủ trong mỗi đội; dùng chung cho đo độ bền và augmentation."""

from typing import Optional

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
