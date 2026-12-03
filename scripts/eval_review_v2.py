"""
review_v2 (36 possessions re-labeled by A and B together): metric v2 from the LOCKED 3.5b predictions.
SENSITIVITY ONLY (độ nhạy làm sạch nhãn); v1 (E-main, 217) stays the main result. No model is loaded.

One entry point over scripts/labels_v2.py (3.5c, tested in tests/test_labels_v2.py):
  1. build: check the returned sheet against data/annotations/review_v2_key/ (same 36 ids, valid labels, blank only
     for possessions without a trajectory) and write data/annotations/stage2_labels_v2.parquet (refuses to overwrite);
  2. score: macro-F1 / F1 isolation / CI by game on E-main-v2, E-annA-v2, E-annB-v2 (v1 side by side) from the 23
     locked prediction files, and the paired bootstrap M4 - M3. Asserts that v1 reproduces the locked M4 E-main.

  python scripts/eval_review_v2.py --filled <returned review_v2 sheet.csv> --source <human|ai_suggested|unknown> \
      --out outputs/3.5b_v2/<run>
  source != human: the run is a sensitivity check of a NON-HUMAN labeling (extra line in SENSITIVITY.txt).

Clean commit required (score snapshots git before --out exists). New numbers go into the registry as v1.1
(reports/numbers_manual.csv + scripts/build_numbers_registry.py), then tag v1.1-results.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNER = "ĐỘ NHẠY (review_v2, nhãn làm sạch): không thay kết quả chính v1"
NON_HUMAN = "NGUỒN NHÃN KHÔNG PHẢI NGƯỜI: chỉ là độ nhạy, không thay nhãn chính"


def _labels_v2():
    spec = importlib.util.spec_from_file_location("labels_v2", ROOT / "scripts" / "labels_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(filled: str, out: str, lv2=None, source: str = "human") -> int:
    lv2 = lv2 or _labels_v2()
    print(f"[{BANNER}]")
    if source != "human":
        print(f"[{NON_HUMAN}]")
    if not lv2.V2.exists():
        rc = lv2.main(["build", "--filled", filled, "--source", source])
        if rc != 0:
            return rc
    else:
        print(f"{lv2.V2} exists: built earlier, not rebuilt (labels_v2_summary.json has the sheet sha256)")
    rc = lv2.main(["score", "--out", out])
    if rc == 0:
        text = BANNER + "\n" + (f"{NON_HUMAN} (source={source})\n" if source != "human" else "")
        (Path(out) / "SENSITIVITY.txt").write_text(text, encoding="utf-8")
    return rc


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filled", required=True)
    ap.add_argument("--source", required=True, choices=("human", "ai_suggested", "unknown"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = a.out if Path(a.out).is_absolute() else str(ROOT / a.out)
    return run(a.filled, out, source=a.source)


if __name__ == "__main__":
    raise SystemExit(main())
