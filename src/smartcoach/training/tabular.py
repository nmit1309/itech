"""Đường huấn luyện cho model dạng bảng; ghi runs/ cùng định dạng với Trainer của torch."""

import csv
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import log_loss

from smartcoach.data.dataset import compute_class_weights, split_by_game
from smartcoach.features.handcrafted import possession_labels, possession_matrix
from smartcoach.models.registry import build_model, count_parameters
from smartcoach.schema import TACTIC_CLASSES
from smartcoach.training.experiment import _load_possessions, build_run_config, start_run_dir
from smartcoach.training.metrics import compute_metrics
from smartcoach.training.trainer import (
    DEFAULT_SHUFFLE_SEED,
    HISTORY_COLUMNS,
    HISTORY_FILE,
    SELECTION_SHUFFLED,
    SHUFFLED_HISTORY_COLUMNS,
    TEST_METRICS_FILE,
    open_run_csv,
    set_seed,
    write_confusion_matrix,
)

MODEL_FILE = "model.pkl"
ALL_LABELS = list(range(len(TACTIC_CLASSES)))


def _single_fit_history(
    model: Any, X: np.ndarray, y: np.ndarray, weights: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray, X_val_shuffled: np.ndarray,
) -> List[Dict[str, float]]:
    """Lịch sử một dòng cho model không huấn luyện theo vòng."""
    val = compute_metrics(y_val, model.predict(X_val))
    shuffled = compute_metrics(y_val, model.predict(X_val_shuffled))
    return [{
        "epoch": 1,
        "train_loss": log_loss(y, model.predict_proba(X), labels=ALL_LABELS, sample_weight=weights),
        "val_loss": log_loss(y_val, model.predict_proba(X_val), labels=ALL_LABELS),
        "val_acc": val["accuracy"],
        "val_macro_f1": val["macro_f1"],
        "val_acc_shuffled": shuffled["accuracy"],
        "val_macro_f1_shuffled": shuffled["macro_f1"],
    }]


def evaluate_test_once(
    run_dir: Path, model: Any, test_set: List[Any], config: Dict[str, Any], best: Dict[str, float]
) -> Dict[str, Any]:
    """Đánh giá test đúng một lần, cả gốc và sau xáo; lần gọi thứ hai trên cùng run_dir báo lỗi."""
    test_path = run_dir / TEST_METRICS_FILE
    if test_path.exists():
        raise RuntimeError(f"Test set was already evaluated for this run: {test_path}")

    shuffle_seed = config.get("shuffle_seed", DEFAULT_SHUFFLE_SEED)
    y_test = possession_labels(test_set)
    X_test = possession_matrix(test_set, config["features"])
    X_shuffled = possession_matrix(test_set, config["features"], shuffle_seed=shuffle_seed)
    metrics = compute_metrics(y_test, model.predict(X_test))
    shuffled = compute_metrics(y_test, model.predict(X_shuffled))
    payload = {
        "data_label": config["data_label"],
        "seed": config["seed"],
        "best_epoch": best["epoch"],
        "selection_metric": SELECTION_SHUFFLED,
        "best_val_macro_f1": best[SELECTION_SHUFFLED],
        "test_loss": log_loss(y_test, model.predict_proba(X_test), labels=ALL_LABELS),
        "shuffle_seed": shuffle_seed,
        "shuffled_accuracy": shuffled["accuracy"],
        "shuffled_macro_f1": shuffled["macro_f1"],
        **metrics,
    }
    write_confusion_matrix(run_dir, metrics, config["data_label"])
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def run_tabular_experiment(
    model_name: str,
    train_config: Dict[str, Any],
    model_config: Dict[str, Any],
    data_config: Dict[str, Any],
    data_path: str | Path,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Huấn luyện model dạng bảng rồi đánh giá test một lần; dict trả về giống run_experiment.

    Class weights chỉ tính từ train; early stopping chỉ nhìn val. Tập test chỉ được
    tính đặc trưng sau khi model đã huấn luyện xong.
    """
    data_path = Path(data_path)
    possessions = _load_possessions(data_path)
    config = build_run_config(model_name, train_config, model_config, data_config, data_path, possessions, seed)
    set_seed(config["seed"])
    train_set, val_set, test_set = split_by_game(
        possessions, ratios=tuple(config["data"]["ratios"]), seed=config["data"]["split_seed"]
    )
    run_dir = start_run_dir(config)
    model = build_model(model_name, model_config, config["features"], config["data"]["normalize_mode"], config["seed"])

    started = time.perf_counter()
    features = config["features"]
    X, y = possession_matrix(train_set, features), possession_labels(train_set)
    X_val, y_val = possession_matrix(val_set, features), possession_labels(val_set)
    X_val_shuffled = possession_matrix(
        val_set, features, shuffle_seed=config.get("shuffle_seed", DEFAULT_SHUFFLE_SEED)
    )
    weights = compute_class_weights(y.tolist()).numpy()[y]
    model.fit(X, y, weights, X_val=X_val, y_val=y_val, X_val_shuffled=X_val_shuffled)
    train_seconds = time.perf_counter() - started

    history = model.history or _single_fit_history(model, X, y, weights, X_val, y_val, X_val_shuffled)
    with open_run_csv(run_dir, HISTORY_FILE, config["data_label"]) as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS + SHUFFLED_HISTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(history)
    with open(run_dir / MODEL_FILE, "wb") as f:
        pickle.dump(model, f)

    best = history[model.best_epoch - 1]
    test_metrics = evaluate_test_once(run_dir, model, test_set, config, best)
    return {
        "run_dir": run_dir,
        "device": "cpu",
        "epochs_run": len(history),
        "early_stopped": model.early_stopped,
        "best_epoch": model.best_epoch,
        "best_val_macro_f1": test_metrics["best_val_macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_shuffled_accuracy": test_metrics["shuffled_accuracy"],
        "test_shuffled_macro_f1": test_metrics["shuffled_macro_f1"],
        "num_parameters": count_parameters(model),
        "train_seconds": train_seconds,
        "data_label": config["data_label"],
    }
