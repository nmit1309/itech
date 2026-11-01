"""LSTM trên đặc trưng theo frame, bất biến khi hoán vị cầu thủ trong đội."""

from typing import Any, Dict

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from smartcoach.features.sequence import FRAME_FEATURE_SIZE, frame_features, to_feet


class FrameFeatures(nn.Module):
    """Đổi batch quỹ đạo đã chuẩn hóa [B, T, 11, 2] thành đặc trưng [B, T, F]; không có tham số học."""

    def __init__(self, features_config: Dict[str, Any], normalize_mode: str):
        super().__init__()
        self.normalize_mode = normalize_mode
        self.fps = features_config["fps"]
        self.position_scale_ft = features_config["position_scale_ft"]
        self.speed_scale_ft_s = features_config["speed_scale_ft_s"]

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return frame_features(
            to_feet(x, self.normalize_mode), mask, self.fps, self.position_scale_ft, self.speed_scale_ft_s
        )


def encode_last_state(lstm: nn.LSTM, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Chạy LSTM trên các frame hợp lệ (pack theo độ dài), trả về hidden cuối của lớp trên cùng."""
    lengths = mask.sum(dim=1).clamp(min=1).cpu()
    packed = pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False)
    _, (hidden, _) = lstm(packed)
    if lstm.bidirectional:
        return torch.cat([hidden[-2], hidden[-1]], dim=1)
    return hidden[-1]


class LSTMClassifier(nn.Module):
    """LSTM 1-2 lớp; giao diện forward(x, mask) giống mọi model torch khác."""

    def __init__(
        self,
        features_config: Dict[str, Any],
        normalize_mode: str,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        bidirectional: bool,
        num_classes: int,
    ):
        super().__init__()
        self.features = FrameFeatures(features_config, normalize_mode)
        self.lstm = nn.LSTM(
            FRAME_FEATURE_SIZE,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size * (2 if bidirectional else 1), num_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor [B, T, 11, 2].
            mask: BoolTensor [B, T], True ở frame hợp lệ.

        Returns:
            Logits [B, num_classes].
        """
        return self.head(self.dropout(encode_last_state(self.lstm, self.features(x, mask), mask)))
