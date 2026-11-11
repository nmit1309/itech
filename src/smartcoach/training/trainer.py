"""Vòng huấn luyện theo epoch cho SmartCoach AI."""

import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from smartcoach.data.augment import build_augmenter, permute_players
from smartcoach.data.dataset import compute_class_weights
from smartcoach.schema import TACTIC_CLASSES
from smartcoach.training.callbacks import (
    EarlyStopping,
    load_checkpoint,
    resume_from_checkpoint,
    save_checkpoint,
)
from smartcoach.training.metrics import compute_metrics

BEST_CHECKPOINT = "best.pt"
LAST_CHECKPOINT = "last.pt"
HISTORY_FILE = "metrics_history.csv"
TEST_METRICS_FILE = "test_metrics.json"
CONFUSION_MATRIX_FILE = "confusion_matrix.csv"
HISTORY_COLUMNS = ["epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1"]
SHUFFLED_HISTORY_COLUMNS = ["val_acc_shuffled", "val_macro_f1_shuffled"]
DEFAULT_SHUFFLE_SEED = 2024
SELECTION_ORIGINAL = "val_macro_f1"
SELECTION_SHUFFLED = "val_macro_f1_shuffled"


def open_run_csv(run_dir: Path, filename: str, data_label: Optional[str]):
    """Mở file CSV để ghi; dữ liệu synthetic có dòng nhãn cảnh báo ở đầu file."""
    handle = open(run_dir / filename, "w", encoding="utf-8", newline="")
    if data_label:
        handle.write(f"# {data_label}\n")
    return handle


def write_confusion_matrix(run_dir: Path, metrics: Dict[str, Any], data_label: Optional[str]) -> None:
    """Ghi confusion_matrix.csv (hàng = thật, cột = dự đoán)."""
    with open_run_csv(run_dir, CONFUSION_MATRIX_FILE, data_label) as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *metrics["class_names"]])
        for name, row in zip(metrics["class_names"], metrics["confusion_matrix"]):
            writer.writerow([name, *row])


def set_seed(seed: int) -> None:
    """Đặt seed cho random, numpy và torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    """Đổi tên device trong config thành torch.device; "auto" dùng CUDA nếu có, nếu không dùng CPU."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"Config requests device '{name}' but CUDA is not available")
    return device


def class_weights_from_train(dataset: Any, num_classes: int = len(TACTIC_CLASSES)) -> torch.Tensor:
    """Tính class weights từ dataset truyền vào; Trainer chỉ gọi hàm này với dataset train."""
    return compute_class_weights([dataset[i][1] for i in range(len(dataset))], num_classes)


class Trainer:
    """
    Huấn luyện model nhận (x, mask) theo epoch, ghi kết quả vào run_dir.

    Config cần các khóa: epochs, grad_clip, patience, min_delta, seed, scheduler.
    Tập test không được đụng tới trong fit; chỉ test() mới đọc, và chỉ đúng một lần.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        device: torch.device,
        config: Dict[str, Any],
        run_dir: str | Path,
    ):
        self.device = device
        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.run_dir = Path(run_dir)
        self.seed = config["seed"]
        self.data_label = config.get("data_label")
        # Optional: Phase 3.5a trains on 5 classes (4 + ambiguous); default stays the 4 tactics
        self.class_names = list(config.get("class_names", TACTIC_CLASSES))
        self.class_weights = class_weights_from_train(train_loader.dataset, len(self.class_names)).to(device)
        self.early_stopping = EarlyStopping(config["patience"], config["min_delta"])
        self.scheduler = self._build_scheduler()
        self.selection_metric = config.get("selection_metric", SELECTION_ORIGINAL)
        if self.selection_metric not in (SELECTION_ORIGINAL, SELECTION_SHUFFLED):
            raise ValueError(f"Unknown selection_metric: {self.selection_metric}")
        self.shuffle_seed = config.get("shuffle_seed", DEFAULT_SHUFFLE_SEED)
        self.augmenter = build_augmenter(
            config.get("model", {}).get("augmentation"), config.get("data", {}).get("normalize_mode", "-1_1")
        )
        self.epoch = 0
        self.history: List[Dict[str, float]] = []

    def _build_scheduler(self) -> Optional[torch.optim.lr_scheduler.ReduceLROnPlateau]:
        """Tạo ReduceLROnPlateau theo val macro-F1 nếu config bật."""
        options = self.config["scheduler"]
        if not options["enabled"]:
            return None
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=options["factor"],
            patience=options["patience"],
            min_lr=options["min_lr"],
        )

    def train_epoch(self) -> float:
        """Huấn luyện một epoch; trả về loss trung bình có trọng số trên toàn tập train."""
        self.model.train()
        total_loss = 0.0
        total_weight = 0.0
        for x, y, _lengths, mask, _context in self.train_loader:
            x, y, mask = x.to(self.device), y.to(self.device), mask.to(self.device)
            if self.augmenter is not None:
                x = self.augmenter(x)
            self.optimizer.zero_grad()
            loss = F.cross_entropy(self.model(x, mask), y, weight=self.class_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {self.epoch + 1}")
            loss.backward()
            if self.config["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["grad_clip"])
            self.optimizer.step()
            batch_weight = self.class_weights[y].sum().item()
            total_loss += loss.item() * batch_weight
            total_weight += batch_weight
        return total_loss / total_weight

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, shuffle_seed: Optional[int] = None) -> Dict[str, Any]:
        """
        Đánh giá trên loader; trả về dict gồm loss (cùng công thức với train) và metrics.

        Nếu có shuffle_seed, thêm shuffled_metrics: chỉ số trên chính các batch đó sau khi xáo
        thứ tự cầu thủ, trong cùng một lượt đọc loader. Generator riêng nên RNG huấn luyện không đổi.
        """
        self.model.eval()
        total_loss = 0.0
        total_weight = 0.0
        y_true: List[int] = []
        y_pred: List[int] = []
        y_shuffled: List[int] = []
        generator = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
        for x, y, _lengths, mask, _context in loader:
            x, y, mask = x.to(self.device), y.to(self.device), mask.to(self.device)
            logits = self.model(x, mask)
            # Summed here because a batch holding only classes absent from train has zero weight
            total_loss += F.cross_entropy(logits, y, weight=self.class_weights, reduction="sum").item()
            total_weight += self.class_weights[y].sum().item()
            y_true.extend(y.tolist())
            y_pred.extend(logits.argmax(dim=1).tolist())
            if generator is not None:
                y_shuffled.extend(self.model(permute_players(x, generator), mask).argmax(dim=1).tolist())
        loss = total_loss / total_weight if total_weight > 0 else math.nan
        result = {"loss": loss, "metrics": compute_metrics(y_true, y_pred, self.class_names)}
        if generator is not None:
            result["shuffled_metrics"] = compute_metrics(y_true, y_shuffled, self.class_names)
        return result

    def validate(self) -> Dict[str, Any]:
        """Đánh giá trên tập validation; đo thêm bản xáo khi chỉ số chọn model cần đến nó."""
        if self.selection_metric == SELECTION_SHUFFLED:
            return self.evaluate(self.val_loader, shuffle_seed=self.shuffle_seed)
        return self.evaluate(self.val_loader)

    def fit(self) -> List[Dict[str, float]]:
        """Huấn luyện đến khi đủ số epoch trong config hoặc dừng sớm; trả về lịch sử."""
        while self.epoch < self.config["epochs"] and not self.early_stopping.should_stop:
            train_loss = self.train_epoch()
            val = self.validate()
            self.epoch += 1
            row = {
                "epoch": self.epoch,
                "train_loss": train_loss,
                "val_loss": val["loss"],
                "val_acc": val["metrics"]["accuracy"],
                "val_macro_f1": val["metrics"]["macro_f1"],
            }
            if self.selection_metric == SELECTION_SHUFFLED:
                row["val_acc_shuffled"] = val["shuffled_metrics"]["accuracy"]
                row["val_macro_f1_shuffled"] = val["shuffled_metrics"]["macro_f1"]
            score = row[self.selection_metric]
            if self.scheduler is not None:
                self.scheduler.step(score)
            improved = self.early_stopping.step(score, self.epoch)
            self.history.append(row)
            self._write_history()
            if improved:
                self._save(BEST_CHECKPOINT)
            self._save(LAST_CHECKPOINT)
        return self.history

    def _save(self, filename: str) -> None:
        save_checkpoint(
            self.run_dir / filename,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            early_stopping=self.early_stopping,
            epoch=self.epoch,
            config=self.config,
            seed=self.seed,
            history=self.history,
        )

    def _write_history(self) -> None:
        columns = HISTORY_COLUMNS
        if self.selection_metric == SELECTION_SHUFFLED:
            columns = HISTORY_COLUMNS + SHUFFLED_HISTORY_COLUMNS
        with open_run_csv(self.run_dir, HISTORY_FILE, self.data_label) as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.history)

    def resume(self, checkpoint: Dict[str, Any]) -> None:
        """Tiếp tục từ checkpoint đã nạp; lịch sử được ghi lại khớp đúng với checkpoint."""
        self.epoch = resume_from_checkpoint(
            checkpoint, self.model, self.optimizer, self.scheduler, self.early_stopping
        )
        self.history = checkpoint["history"]
        self._write_history()

    def test(self) -> Dict[str, Any]:
        """
        Đánh giá tập test đúng một lần bằng best checkpoint, ghi test_metrics.json và confusion_matrix.csv.

        Lần gọi thứ hai, kể cả từ tiến trình khác trên cùng run_dir, sẽ báo lỗi.
        """
        test_path = self.run_dir / TEST_METRICS_FILE
        if test_path.exists():
            raise RuntimeError(f"Test set was already evaluated for this run: {test_path}")

        best = load_checkpoint(self.run_dir / BEST_CHECKPOINT)
        self.model.load_state_dict(best["model_state"])
        result = self.evaluate(self.test_loader, shuffle_seed=self.shuffle_seed)

        metrics = result["metrics"]
        payload = {
            "data_label": self.data_label,
            "seed": self.seed,
            "best_epoch": best["epoch"],
            "selection_metric": self.selection_metric,
            "best_val_macro_f1": best["best_metric"],
            "test_loss": result["loss"],
            "shuffle_seed": self.shuffle_seed,
            "shuffled_accuracy": result["shuffled_metrics"]["accuracy"],
            "shuffled_macro_f1": result["shuffled_metrics"]["macro_f1"],
            **metrics,
        }
        write_confusion_matrix(self.run_dir, metrics, self.data_label)
        # Temp file then rename, so an interruption never leaves a half-written test_metrics.json
        temp_path = test_path.with_name(test_path.name + ".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(temp_path, test_path)
        return payload
