"""Chạy trọn một lần huấn luyện: dữ liệu, model, thư mục runs/, train, rồi test một lần."""

import hashlib
import pickle
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml
from torch.utils.data import DataLoader

from smartcoach.data.dataset import PossessionDataset, collate_fn, split_by_game
from smartcoach.features.sequence import load_feature_config
from smartcoach.models.registry import build_model, count_parameters, is_tabular
from smartcoach.schema import LabelSource, Possession
from smartcoach.training.callbacks import load_checkpoint
from smartcoach.training.trainer import (
    LAST_CHECKPOINT,
    TEST_METRICS_FILE,
    Trainer,
    resolve_device,
    set_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SYNTHETIC_LABEL = "SYNTHETIC - không dùng cho báo cáo"
CONFIG_SNAPSHOT_FILE = "config_snapshot.yaml"
GIT_COMMIT_FILE = "git_commit.txt"
# epochs says how far an interrupted run should go; the data itself is compared by hash
RESUMABLE_KEYS = {"epochs", "data_path"}


def _load_possessions(data_path: Path) -> List[Possession]:
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path} (run scripts/make_synthetic.py)")
    with open(data_path, "rb") as f:
        return pickle.load(f)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_description() -> str:
    """Trả về commit hiện tại, kèm "-dirty" nếu có thay đổi chưa commit."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if status else commit


def _write_snapshot(run_dir: Path, config: Dict[str, Any]) -> None:
    with open(run_dir / CONFIG_SNAPSHOT_FILE, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)


def _create_run_dir(save_dir: str | Path, model_name: str) -> Path:
    """Tên theo giây; hai run nhanh trong cùng một giây được thêm số thứ tự trước tên model."""
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = REPO_ROOT / save_dir / f"{stamp}_{model_name}"
    attempt = 1
    while True:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            attempt += 1
            run_dir = REPO_ROOT / save_dir / f"{stamp}_{attempt}_{model_name}"


def _check_resume_compatible(saved: Dict[str, Any], requested: Dict[str, Any]) -> None:
    """Từ chối resume nếu config, model, seed hoặc dữ liệu khác với lần chạy gốc."""
    differences = [
        key for key in sorted(saved.keys() | requested.keys())
        if key not in RESUMABLE_KEYS and saved.get(key) != requested.get(key)
    ]
    if differences:
        details = "; ".join(f"{k}: {saved.get(k)!r} != {requested.get(k)!r}" for k in differences)
        raise ValueError(f"Cannot resume, settings differ from the checkpoint: {details}")


def build_run_config(
    model_name: str,
    train_config: Dict[str, Any],
    model_config: Dict[str, Any],
    data_config: Dict[str, Any],
    data_path: Path,
    possessions: List[Possession],
    seed: Optional[int],
) -> Dict[str, Any]:
    """Gộp mọi thiết lập của một run; đây là nội dung của config_snapshot.yaml."""
    is_synthetic = any(p.label_source == LabelSource.synthetic for p in possessions)
    return {
        **train_config,
        "seed": train_config["seed"] if seed is None else seed,
        "model_name": model_name,
        "model": model_config,
        "features": load_feature_config(),
        "data_label": SYNTHETIC_LABEL if is_synthetic else None,
        "data_path": str(data_path),
        "data": {
            "sha256": _file_sha256(data_path),
            "ratios": [data_config["train_ratio"], data_config["val_ratio"], data_config["test_ratio"]],
            "split_seed": data_config["seed"],
            "normalize_mode": data_config["normalize_mode"],
            "num_workers": data_config["num_workers"],
            "pin_memory": data_config["pin_memory"],
        },
    }


def start_run_dir(config: Dict[str, Any]) -> Path:
    """Tạo thư mục run mới, ghi commit hiện tại và config_snapshot.yaml."""
    run_dir = _create_run_dir(config["save_dir"], config["model_name"])
    (run_dir / GIT_COMMIT_FILE).write_text(_git_description() + "\n", encoding="utf-8")
    _write_snapshot(run_dir, config)
    return run_dir


def _make_loader(possessions: List[Possession], config: Dict[str, Any], shuffle: bool) -> DataLoader:
    data = config["data"]
    return DataLoader(
        PossessionDataset(possessions, normalize_mode=data["normalize_mode"]),
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=data["num_workers"],
        pin_memory=data["pin_memory"],
        collate_fn=collate_fn,
    )


def run_experiment(
    model_name: str,
    train_config: Dict[str, Any],
    model_config: Dict[str, Any],
    data_config: Dict[str, Any],
    data_path: str | Path,
    seed: Optional[int] = None,
    resume: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Huấn luyện rồi đánh giá test một lần, ghi đủ file vào runs/<YYYYmmdd_HHMMSS>_<model>/.

    Cách chia train/val/test lấy seed từ data_config, không từ seed huấn luyện,
    để đổi seed huấn luyện không làm đổi tập test.

    Args:
        model_name: tên model.
        train_config: nội dung configs/train.yaml.
        model_config: nội dung configs/model_<model>.yaml.
        data_config: nội dung configs/data.yaml.
        data_path: file pickle chứa danh sách Possession.
        seed: seed huấn luyện; None thì lấy từ train_config.
        resume: last.pt/best.pt hoặc thư mục run. Chỉ tiếp tục được run chưa đánh giá test.

    Returns:
        Dict tóm tắt gồm run_dir, device, số epoch, dừng sớm, epoch tốt nhất, chỉ số test
        (gốc và sau xáo), số tham số, thời gian train.
    """
    if is_tabular(model_name):
        if resume is not None:
            raise ValueError(f"Model {model_name} trains in one go and cannot be resumed")
        from smartcoach.training.tabular import run_tabular_experiment  # tabular.py imports this module

        return run_tabular_experiment(model_name, train_config, model_config, data_config, data_path, seed)

    data_path = Path(data_path)
    possessions = _load_possessions(data_path)
    config = build_run_config(model_name, train_config, model_config, data_config, data_path, possessions, seed)

    checkpoint = None
    if resume is not None:
        resume_path = Path(resume)
        if resume_path.is_dir():
            resume_path = resume_path / LAST_CHECKPOINT
        run_dir = resume_path.parent
        if (run_dir / TEST_METRICS_FILE).exists():
            raise RuntimeError(f"Run already evaluated on test, start a new run instead: {run_dir}")
        checkpoint = load_checkpoint(resume_path)
        _check_resume_compatible(checkpoint["config"], config)

    set_seed(config["seed"])
    train_set, val_set, test_set = split_by_game(
        possessions, ratios=tuple(config["data"]["ratios"]), seed=config["data"]["split_seed"]
    )
    device = resolve_device(config["device"])
    model = build_model(model_name, model_config, config["features"], config["data"]["normalize_mode"], config["seed"])
    if config["optimizer"] != "adam":
        raise ValueError(f"Unsupported optimizer: {config['optimizer']}")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])

    if checkpoint is None:
        run_dir = start_run_dir(config)
    else:
        with open(run_dir / GIT_COMMIT_FILE, "a", encoding="utf-8") as f:
            f.write(f"resumed at epoch {checkpoint['epoch']}: {_git_description()}\n")
        _write_snapshot(run_dir, config)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=_make_loader(train_set, config, shuffle=True),
        val_loader=_make_loader(val_set, config, shuffle=False),
        test_loader=_make_loader(test_set, config, shuffle=False),
        device=device,
        config=config,
        run_dir=run_dir,
    )
    if checkpoint is not None:
        trainer.resume(checkpoint)

    started = time.perf_counter()
    trainer.fit()
    train_seconds = time.perf_counter() - started
    test_metrics = trainer.test()
    return {
        "run_dir": run_dir,
        "device": str(trainer.device),
        "epochs_run": trainer.epoch,
        "early_stopped": trainer.early_stopping.should_stop,
        "best_epoch": test_metrics["best_epoch"],
        "best_val_macro_f1": test_metrics["best_val_macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_shuffled_accuracy": test_metrics["shuffled_accuracy"],
        "test_shuffled_macro_f1": test_metrics["shuffled_macro_f1"],
        "num_parameters": count_parameters(model),
        "train_seconds": train_seconds,
        "data_label": config["data_label"],
    }
