"""So sánh các model qua nhiều seed huấn luyện; split giữ nguyên. Mỗi run đọc test đúng một lần.

Ví dụ: python scripts/compare_models.py --seeds 42,43,44

Model được chọn chỉ theo val macro-F1 trên bản xáo thứ tự; số test chỉ để báo cáo.
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from smartcoach.config import load_config
from smartcoach.data.dataset import load_data_config
from smartcoach.models.registry import MAX_TORCH_PARAMETERS, is_tabular, list_models
from smartcoach.training.experiment import run_experiment

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ["majority", "logreg", "dummy", "xgboost", "lstm", "cnnlstm"]
REFERENCE_MODELS = {"majority", "logreg", "dummy"}
GAP_WARNING_POINTS = 3.0
TIME_BUDGET_SECONDS = 300.0
SUMMARY_COLUMNS = [
    "model", "role", "test_acc", "test_macro_f1", "test_macro_f1_shuffled", "gap_points",
    "val_macro_f1_shuffled", "n_params", "train_seconds", "selected_by_val", "warning",
]
PER_SEED_COLUMNS = [
    "model", "seed", "test_acc", "test_macro_f1", "test_acc_shuffled", "test_macro_f1_shuffled", "gap_points",
    "val_macro_f1_shuffled", "best_epoch", "epochs_run", "n_params", "train_seconds", "run_dir",
]


def _mean_std(values: List[float], digits: int = 4) -> str:
    """Trung bình ± độ lệch chuẩn mẫu."""
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return f"{float(np.mean(values)):.{digits}f}±{std:.{digits}f}"


def _run_model(model: str, seeds: List[int], train_config: Dict[str, Any], config_dir: Path,
               data_config: Dict[str, Any], data_path: Path) -> List[Dict[str, Any]]:
    rows = []
    model_config = load_config(config_dir / f"model_{model}.yaml")
    for seed in seeds:
        summary = run_experiment(model, train_config, model_config, data_config, data_path, seed=seed)
        rows.append({
            "model": model,
            "seed": seed,
            "test_acc": summary["test_accuracy"],
            "test_macro_f1": summary["test_macro_f1"],
            "test_acc_shuffled": summary["test_shuffled_accuracy"],
            "test_macro_f1_shuffled": summary["test_shuffled_macro_f1"],
            "gap_points": (summary["test_macro_f1"] - summary["test_shuffled_macro_f1"]) * 100,
            "val_macro_f1_shuffled": summary["best_val_macro_f1"],
            "best_epoch": summary["best_epoch"],
            "epochs_run": summary["epochs_run"],
            "n_params": summary["num_parameters"],
            "train_seconds": summary["train_seconds"],
            "run_dir": summary["run_dir"].name,
            "data_label": summary["data_label"],
        })
        print(f"{model} seed={seed}: {rows[-1]['train_seconds']:.1f}s -> {summary['run_dir'].name}", flush=True)
    return rows


def _warnings(model: str, rows: List[Dict[str, Any]]) -> str:
    gaps = [row["gap_points"] for row in rows]
    messages = []
    if max(gaps) > GAP_WARNING_POINTS:
        messages.append(f"CẢNH BÁO: gốc - xáo > {GAP_WARNING_POINTS:g} điểm % (tối đa {max(gaps):.1f}): "
                        "model đang dựa vào thứ tự")
    if max(row["train_seconds"] for row in rows) > TIME_BUDGET_SECONDS:
        messages.append(f"CẢNH BÁO: vượt {TIME_BUDGET_SECONDS:g}s/seed")
    n_params = rows[0]["n_params"]
    if not is_tabular(model) and n_params > MAX_TORCH_PARAMETERS:
        messages.append(f"CẢNH BÁO: vượt trần {MAX_TORCH_PARAMETERS} tham số")
    return "; ".join(messages)


def summarize(results: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Một dòng mỗi model; dấu selected chỉ dựa vào val, xét trong các model không phải mốc tham chiếu."""
    candidates = [model for model in results if model not in REFERENCE_MODELS]
    val_score = lambda model: float(np.mean([row["val_macro_f1_shuffled"] for row in results[model]]))
    selected = max(candidates, key=val_score) if candidates else None
    summary = []
    for model, rows in results.items():
        n_params = rows[0]["n_params"]
        summary.append({
            "model": model,
            "role": "mốc" if model in REFERENCE_MODELS else "ứng viên",
            "test_acc": _mean_std([row["test_acc"] for row in rows]),
            "test_macro_f1": _mean_std([row["test_macro_f1"] for row in rows]),
            "test_macro_f1_shuffled": _mean_std([row["test_macro_f1_shuffled"] for row in rows]),
            "gap_points": _mean_std([row["gap_points"] for row in rows], digits=2),
            "val_macro_f1_shuffled": _mean_std([row["val_macro_f1_shuffled"] for row in rows]),
            "n_params": "n/a" if n_params is None else n_params,
            "train_seconds": _mean_std([row["train_seconds"] for row in rows], digits=1),
            "selected_by_val": "x" if model == selected else "",
            "warning": _warnings(model, rows),
        })
    return summary


def _write_csv(path: Path, columns: List[str], rows: List[Dict[str, Any]], label: Any) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        if label:
            f.write(f"# {label}\n")
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _print_table(rows: List[Dict[str, Any]]) -> None:
    widths = {c: max(len(c), *(len(str(row[c])) for row in rows)) for c in SUMMARY_COLUMNS}
    print(" | ".join(c.ljust(widths[c]) for c in SUMMARY_COLUMNS))
    print("-+-".join("-" * widths[c] for c in SUMMARY_COLUMNS))
    for row in rows:
        print(" | ".join(str(row[c]).ljust(widths[c]) for c in SUMMARY_COLUMNS))


def main() -> None:
    """Chạy mọi model qua mọi seed, ghi CSV và in bảng."""
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Compare SmartCoach models across training seeds")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "train.yaml",
                        help="Training configuration; model_<name>.yaml are read from the same folder")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "synthetic" / "possessions.pkl",
                        help="Pickle file holding a list of Possession")
    parser.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated training seeds")
    parser.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS), help="Comma-separated model names")
    args = parser.parse_args()

    models = args.models.split(",")
    unknown = [model for model in models if model not in list_models()]
    if unknown:
        parser.error(f"Unknown models: {unknown}")
    seeds = [int(seed) for seed in args.seeds.split(",")]
    train_config = load_config(args.config)
    data_config = load_data_config()

    results = {
        model: _run_model(model, seeds, train_config, args.config.parent, data_config, args.data)
        for model in models
    }
    summary = summarize(results)
    label = next(iter(results.values()))[0]["data_label"]

    out_dir = REPO_ROOT / train_config["save_dir"] / f"compare_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(out_dir / "comparison.csv", SUMMARY_COLUMNS, summary, label)
    per_seed = [row for rows in results.values() for row in rows]
    _write_csv(out_dir / "comparison_per_seed.csv", PER_SEED_COLUMNS, per_seed, label)

    print()
    if label:
        print(label)
    print(f"seeds: {seeds}; n_params xgboost = n/a; gap_points = (test macro-F1 gốc - sau xáo) x 100")
    _print_table(summary)
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
