"""Model dummy chỉ để kiểm thử training framework, không dùng cho kết quả khoa học."""

import torch
from torch import nn

from smartcoach.schema import N_ENTITIES

COORDS_PER_FRAME = N_ENTITIES * 2


class DummyMLP(nn.Module):
    """MLP trên trung bình và độ lệch chuẩn theo thời gian, chỉ tính trên các frame hợp lệ."""

    def __init__(self, hidden_size: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(COORDS_PER_FRAME * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor [B, T, 11, 2].
            mask: BoolTensor [B, T], True ở frame hợp lệ.

        Returns:
            Logits [B, num_classes].
        """
        frames = x.flatten(start_dim=2)
        weights = mask.unsqueeze(-1).to(frames.dtype)
        counts = weights.sum(dim=1).clamp(min=1.0)
        mean = (frames * weights).sum(dim=1) / counts
        variance = (((frames - mean.unsqueeze(1)) ** 2) * weights).sum(dim=1) / counts
        std = (variance + 1e-8).sqrt()
        return self.net(torch.cat([mean, std], dim=1))
