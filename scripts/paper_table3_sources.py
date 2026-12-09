"""Nguồn của cột "Weak test" ở Bảng 3 bản thảo: trung bình và độ lệch chuẩn mẫu (ddof = 1) macro-F1 trên test weak
qua 3 seed, theo model. Đọc reports/3.5c/run1/1c_points.csv (đã commit; mỗi dòng một model × seed), ghi
reports/paper_table3/weak_test_summary.json với độ chính xác đầy đủ, để sổ số liệu làm tròn một lần từ giá trị gốc
(bản thảo có ô làm tròn hai lần; docs/paper_table3_sources.md). Không đọc test, không gọi model.

Chạy: python scripts/paper_table3_sources.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports/3.5c/run1/1c_points.csv"
OUT = ROOT / "reports/paper_table3/weak_test_summary.json"


def main() -> int:
    by = defaultdict(list)
    with SRC.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            by[r["model"]].append(float(r["weak_test_macro_f1"]))
    out = {"source": SRC.relative_to(ROOT).as_posix(), "statistic": "mean and sample sd (ddof=1) over seeds",
           "models": {m: {"n_seeds": len(v), "weak_test_macro_f1_mean": statistics.mean(v),
                          "weak_test_macro_f1_sd": statistics.stdev(v) if len(v) > 1 else 0.0}
                      for m, v in sorted(by.items())}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"ghi {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
