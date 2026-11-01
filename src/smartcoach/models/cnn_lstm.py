"""Conv1d theo thời gian rồi LSTM, trên đặc trưng theo frame."""

from typing import Any, Dict, Sequence

import torch
from torch import nn

from smartcoach.features.sequence import FRAME_FEATURE_SIZE
from smartcoach.models.lstm import FrameFeatures, encode_last_state


class CNNLSTMClassifier(nn.Module):
    """Không giảm mẫu theo thời gian, nên độ dài và mask giữ nguyên qua các lớp Conv1d."""

    def __init__(
        self,
        features_config: Dict[str, Any],
        normalize_mode: str,
        conv_channels: Sequence[int],
        kernel_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        num_classes: int,
    ):
        super().__init__()
        self.features = FrameFeatures(features_config, normalize_mode)
        sizes = [FRAME_FEATURE_SIZE, *conv_channels]
        self.convs = nn.ModuleList(
            nn.Conv1d(a, b, kernel_size, padding=kernel_size // 2) for a, b in zip(sizes, sizes[1:])
        )
        self.lstm = nn.LSTM(
            sizes[-1],
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor [B, T, 11, 2].
            mask: BoolTensor [B, T], True ở frame hợp lệ.

        Returns:
            Logits [B, num_classes].
        """
        out = self.features(x, mask).transpose(1, 2)
        valid = mask[:, None, :].to(out.dtype)
        for conv in self.convs:
            # A convolution leaks into padded frames; zeroing them keeps the next layer unaffected
            out = self.dropout(torch.relu(conv(out))) * valid
        return self.head(self.dropout(encode_last_state(self.lstm, out.transpose(1, 2), mask)))
