"""Đo độ nhạy của một run với thứ tự cầu thủ trong mỗi đội."""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml
from torch.utils.data import DataLoader

from smartcoach.data.augment import permute_players
from smartcoach.data.dataset import PossessionDataset, collate_fn, split_by_game
from smartcoach.features.handcrafted import possession_labels, possession_matrix
from smartcoach.models.registry import build_model, is_tabular
from smartcoach.training.callbacks import load_checkpoint
from smartcoach.training.experiment import CONFIG_SNAPSHOT_FILE, _file_sha256, _load_possessions
from smartcoach.training.metrics import compute_metrics
from smartcoach.training.tabular import MODEL_FILE
from smartcoach.training.trainer import BEST_CHECKPOINT, DEFAULT_SHUFFLE_SEED, TEST_METRICS_FILE

ALLOWED_SPLITS = ("val", "test")


def _result(split: str, label: Any, seed: int, original: Dict[str, float], shuffled: Dict[str, float]) -> Dict[str, Any]:
    return {
        "split": split,
        "data_label": label,
        "shuffle_seed": seed,
        "accuracy": original["accuracy"],
        "macro_f1": original["macro_f1"],
        "shuffled_accuracy": shuffled["accuracy"],
        "shuffled_macro_f1": shuffled["macro_f1"],
    }


def _stored_test_result(run_dir: Path) -> Dict[str, Any]:
    """Tập test chỉ được đọc một lần trong Trainer.test(), nên ở đây chỉ đọc lại số đã lưu."""
    path = run_dir / TEST_METRICS_FILE
    if not path.exists():
        raise RuntimeError(f"Run has no test evaluation yet, and this tool never reads the test set: {run_dir}")
    stored = json.loads(path.read_text(encoding="utf-8"))
    if "shuffled_macro_f1" not in stored:
        raise RuntimeError(
            f"{path} has no shuffled metrics (run predates them); measuring now would read test a second time"
        )
    shuffled = {"accuracy": stored["shuffled_accuracy"], "macro_f1": stored["shuffled_macro_f1"]}
    return _result("test", stored["data_label"], stored["shuffle_seed"], stored, shuffled)


@torch.no_grad()
def _val_result(run_dir: Path, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    data_path = Path(snapshot["data_path"])
    if _file_sha256(data_path) != snapshot["data"]["sha256"]:
        raise ValueError(f"Data file changed since this run was trained: {data_path}")
    _, val_set, _ = split_by_game(
        _load_possessions(data_path), ratios=tuple(snapshot["data"]["ratios"]), seed=snapshot["data"]["split_seed"]
    )
    seed = snapshot.get("shuffle_seed", DEFAULT_SHUFFLE_SEED)
    if is_tabular(snapshot["model_name"]):
        with open(run_dir / MODEL_FILE, "rb") as f:
            model = pickle.load(f)
        y_val = possession_labels(val_set)
        original = compute_metrics(y_val, model.predict(possession_matrix(val_set, snapshot["features"])))
        shuffled = compute_metrics(
            y_val, model.predict(possession_matrix(val_set, snapshot["features"], shuffle_seed=seed))
        )
        return _result("val", snapshot["data_label"], seed, original, shuffled)

    loader = DataLoader(
        PossessionDataset(val_set, normalize_mode=snapshot["data"]["normalize_mode"]),
        batch_size=snapshot["batch_size"],
        collate_fn=collate_fn,
    )
    model = build_model(
        snapshot["model_name"], snapshot["model"], snapshot.get("features"), snapshot["data"]["normalize_mode"]
    )
    model.load_state_dict(load_checkpoint(run_dir / BEST_CHECKPOINT)["model_state"])
    model.eval()

    generator = torch.Generator().manual_seed(seed)
    y_true: List[int] = []
    y_pred: List[int] = []
    y_shuffled: List[int] = []
    for x, y, _lengths, mask, _context in loader:
        y_true.extend(y.tolist())
        y_pred.extend(model(x, mask).argmax(dim=1).tolist())
        y_shuffled.extend(model(permute_players(x, generator), mask).argmax(dim=1).tolist())
    return _result("val", snapshot["data_label"], seed, compute_metrics(y_true, y_pred),
                   compute_metrics(y_true, y_shuffled))


def evaluate_shuffle(run_dir: str | Path, split: str) -> Dict[str, Any]:
    """
    Trả về accuracy/macro-F1 gốc và sau khi xáo thứ tự cầu thủ trong mỗi đội (bóng giữ nguyên).

    Args:
        run_dir: thư mục run trong runs/.
        split: "val" (tính lại từ best checkpoint) hoặc "test" (đọc từ test_metrics.json).
    """
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"split must be one of {ALLOWED_SPLITS}, got {split!r}")
    run_dir = Path(run_dir)
    if split == "test":
        return _stored_test_result(run_dir)
    with open(run_dir / CONFIG_SNAPSHOT_FILE, encoding="utf-8") as f:
        return _val_result(run_dir, yaml.safe_load(f))
