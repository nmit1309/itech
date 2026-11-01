"""In accuracy/macro-F1 của một run, gốc và sau khi xáo thứ tự cầu thủ trong mỗi đội (bóng giữ nguyên).

Ví dụ: python scripts/eval_shuffle.py runs/<run> --split val

--split test chỉ đọc số đã lưu trong test_metrics.json, không đọc lại tập test.
"""

import argparse
import sys
from pathlib import Path

from smartcoach.evaluation.shuffle import ALLOWED_SPLITS, evaluate_shuffle


def main() -> None:
    """Đọc tham số dòng lệnh, đo rồi in kết quả."""
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Measure sensitivity to player order within each team")
    parser.add_argument("run_dir", type=Path, help="Run directory under runs/")
    parser.add_argument("--split", choices=ALLOWED_SPLITS, required=True, help="Split to report")
    args = parser.parse_args()

    result = evaluate_shuffle(args.run_dir, args.split)
    if result["data_label"]:
        print(result["data_label"])
    print(f"split: {result['split']} (shuffle_seed={result['shuffle_seed']})")
    print(f"original: accuracy={result['accuracy']:.4f} macro_f1={result['macro_f1']:.4f}")
    print(f"shuffled: accuracy={result['shuffled_accuracy']:.4f} macro_f1={result['shuffled_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
