"""Early stopping và checkpoint (lưu, nạp, tiếp tục huấn luyện) cho SmartCoach AI."""

import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch


class EarlyStopping:
    """
    Dừng sớm theo một chỉ số càng lớn càng tốt (ở đây là val macro-F1).

    Một epoch chỉ được coi là cải thiện khi metric > best + min_delta.
    Sau patience epoch liên tiếp không cải thiện thì should_stop = True.
    """

    def __init__(self, patience: int, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best: Optional[float] = None
        self.best_epoch: Optional[int] = None
        self.counter = 0
        self.should_stop = False

    def step(self, metric: float, epoch: int) -> bool:
        """Cập nhật theo metric của epoch; trả về True nếu đây là epoch tốt nhất mới."""
        if self.best is None or metric > self.best + self.min_delta:
            self.best = metric
            self.best_epoch = epoch
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def state_dict(self) -> Dict[str, Any]:
        """Trạng thái cần lưu vào checkpoint."""
        return {
            "best": self.best,
            "best_epoch": self.best_epoch,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Khôi phục trạng thái từ checkpoint."""
        self.best = state["best"]
        self.best_epoch = state["best_epoch"]
        self.counter = state["counter"]
        self.should_stop = state["should_stop"]


def capture_rng_state() -> Dict[str, Any]:
    """Chụp trạng thái RNG của torch, numpy, random dưới dạng nạp được với weights_only=True."""
    name, key, pos, has_gauss, cached_gaussian = np.random.get_state(legacy=True)
    return {
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": (name, key.tolist(), int(pos), int(has_gauss), float(cached_gaussian)),
        "random": random.getstate(),
    }


def restore_rng_state(state: Dict[str, Any]) -> None:
    """Khôi phục trạng thái RNG đã chụp bằng capture_rng_state."""
    torch.set_rng_state(state["torch"])
    if state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    name, key, pos, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((name, np.array(key, dtype=np.uint32), pos, has_gauss, cached_gaussian))
    random.setstate(state["random"])


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    early_stopping: EarlyStopping,
    epoch: int,
    config: Dict[str, Any],
    seed: int,
    history: List[Dict[str, float]],
) -> None:
    """
    Lưu toàn bộ trạng thái huấn luyện vào path.

    Ghi ra file tạm rồi đổi tên, để lỗi giữa chừng không làm hỏng checkpoint cũ.
    """
    path = Path(path)
    temp_path = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": None if scheduler is None else scheduler.state_dict(),
            "early_stopping_state": early_stopping.state_dict(),
            "epoch": epoch,
            "config": config,
            "seed": seed,
            "best_metric": early_stopping.best,
            "history": history,
            "rng_state": capture_rng_state(),
        },
        temp_path,
    )
    os.replace(temp_path, path)


def load_checkpoint(path: str | Path) -> Dict[str, Any]:
    """Nạp checkpoint lên CPU (RNG của torch bắt buộc ở CPU; model và optimizer tự chuyển device khi nạp)."""
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def resume_from_checkpoint(
    checkpoint: Dict[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    early_stopping: EarlyStopping,
) -> int:
    """
    Khôi phục trạng thái huấn luyện từ checkpoint đã nạp; trả về số epoch đã hoàn thành.

    RNG được khôi phục sau cùng để không bước nào phía trước làm lệch nó.
    """
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    early_stopping.load_state_dict(checkpoint["early_stopping_state"])
    restore_rng_state(checkpoint["rng_state"])
    return checkpoint["epoch"]
