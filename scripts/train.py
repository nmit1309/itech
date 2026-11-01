"""Huấn luyện model SmartCoach và in tóm tắt cuối.

Ví dụ: python scripts/train.py --model dummy --config configs/train.yaml --data data/synthetic/possessions.pkl --seed 42
Tiếp tục run bị ngắt: thêm --resume runs/<run>/last.pt
"""

import argparse
import sys
from pathlib import Path

from smartcoach.config import load_config
from smartcoach.data.dataset import load_data_config
from smartcoach.models.registry import list_models
from smartcoach.training.experiment import run_experiment

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Đọc tham số dòng lệnh, chạy huấn luyện, in tóm tắt."""
    # The summary contains Vietnamese text; Windows consoles may default to a legacy codepage
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Train SmartCoach models")
    parser.add_argument("--model", type=str, required=True, choices=list_models(), help="Model type to train")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "train.yaml",
                        help="Training configuration file")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "synthetic" / "possessions.pkl",
                        help="Pickle file holding a list of Possession")
    parser.add_argument("--seed", type=int, default=None, help="Training seed (default: seed in the config)")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Checkpoint or run directory of an interrupted run")
    args = parser.parse_args()

    summary = run_experiment(
        model_name=args.model,
        train_config=load_config(args.config),
        model_config=load_config(args.config.parent / f"model_{args.model}.yaml"),
        data_config=load_data_config(),
        data_path=args.data,
        seed=args.seed,
        resume=args.resume,
    )

    print("=== Training summary ===")
    if summary["data_label"]:
        print(summary["data_label"])
    for key, value in summary.items():
        if key != "data_label":
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
