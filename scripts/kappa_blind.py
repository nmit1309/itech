"""
Blind pack (60 possessions): agreement of the third annotator (outside A and B) with the CONSENSUS label after
cross-review (Amendment 3: the 300-row table was split A rows 1-150 / B rows 151-300, then cross-reviewed).

Metric name, everywhere: "kappa so với nhãn đồng thuận sau rà chéo" (kappa vs the consensus label after
cross-review). It is NOT an inter-annotator kappa of two independent first-pass labels.

  python scripts/kappa_blind.py overlap --out outputs/blind/<run>
      ids only (no label read): blind pack vs E-main and vs the 300-row tables; columns shown on the two sheets
      and how many label cells are already filled (count only).
  python scripts/kappa_blind.py kappa --filled <returned sheet.csv> --out outputs/blind/<run>
      once the sheet is back: Cohen's kappa 5 classes and 4 classes (unclear dropped: pairs where either label is
      unclear), percentile 95% bootstrap CI by possession (2000, seed 20261204), confusion matrix (rows consensus,
      columns third annotator), agreement. Reads final_label of the key here and only here.

Output dirs must be gitignored (outputs/); the git state is snapshot before the dir exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd

from smartcoach.labeling.stage2 import STAGE2_LABELS, UNCLEAR, bootstrap_kappa, clean_label, cohen_kappa
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
KEY = ROOT / "data/annotations/blind_key/blind_key_v1.csv"
SHEET = ROOT / "data/annotations/blind_pack_v1/sheet.csv"
METRIC = "kappa so với nhãn đồng thuận sau rà chéo"
N_BOOT, SEED = 2000, 20261204
FOUR = [c for c in STAGE2_LABELS if c != UNCLEAR]


def read_filled(path: Path, blind_ids: Sequence[str]) -> pd.Series:
    """Third annotator's labels by blind id; refuses unknown/missing ids, empty or out-of-set labels."""
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if not {"id", "label"} <= set(sheet.columns):
        raise SystemExit(f"refused: {path} needs columns id, label")
    labels = sheet.set_index("id")["label"].map(clean_label).str.lower()
    problems = []
    if labels.index.duplicated().any():
        problems.append(f"duplicate ids {sorted(labels.index[labels.index.duplicated()])}")
    if set(labels.index) != set(blind_ids):
        problems.append(f"ids differ from the key: missing {sorted(set(blind_ids) - set(labels.index))}, "
                        f"unknown {sorted(set(labels.index) - set(blind_ids))}")
    bad = labels[~labels.isin(STAGE2_LABELS)]
    if len(bad):
        problems.append(f"{len(bad)} labels empty or outside {STAGE2_LABELS} (ids {sorted(bad.index)})")
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    return labels


def agreement(consensus: Sequence[str], third: Sequence[str], classes: Sequence[str], seed: int) -> Dict[str, object]:
    a, b = np.asarray(consensus, dtype=object), np.asarray(third, dtype=object)
    cm = pd.crosstab(pd.Categorical(a, categories=classes), pd.Categorical(b, categories=classes), dropna=False)
    return {"metric": METRIC, "classes": list(classes), "n": int(len(a)),
            "observed_agreement": float(np.mean(a == b)) if len(a) else float("nan"),
            "kappa": cohen_kappa(a, b) if len(a) else float("nan"),
            "ci_possession": bootstrap_kappa(a, b, None, N_BOOT, seed) if len(a) else None,
            "confusion_rows_consensus_cols_third": cm.to_numpy().astype(int).tolist()}


def kappa_tables(consensus: Sequence[str], third: Sequence[str]) -> Dict[str, Dict[str, object]]:
    a, b = np.asarray(consensus, dtype=object), np.asarray(third, dtype=object)
    keep = (a != UNCLEAR) & (b != UNCLEAR)
    return {"five_class": agreement(a, b, STAGE2_LABELS, SEED),
            "four_class_unclear_dropped": {**agreement(a[keep], b[keep], FOUR, SEED + 1),
                                           "dropped_pairs_with_unclear": int((~keep).sum())}}


def overlap() -> Dict[str, object]:
    """Id-only overlaps; no label column is read."""
    key = pd.read_csv(KEY, dtype=str, usecols=["blind_id", "possession_id", "pipe_id"])
    emain = pd.read_parquet(ROOT / "outputs/3.5b/private/joined_predictions_labels.parquet",
                            columns=["stage1_id", "in_E-main"])
    emain_ids = set(emain.loc[emain["in_E-main"], "stage1_id"])
    labeled300 = set(pd.read_csv(ROOT / "data/annotations/raw/labeling_sheet_clean_v2-1.csv", dtype=str,
                                 usecols=["possession_id"], encoding="utf-8-sig")["possession_id"])
    old300_p = ROOT / "runs/stage12_rerun/stage2_work/stage2_output/labeling_sheet.csv"
    old300 = set(pd.read_csv(old300_p, dtype=str, usecols=["possession_id"], encoding="utf-8-sig")["possession_id"])
    b = set(key["possession_id"])
    sheets = {}
    for name, path in (("blind_pack_v1", SHEET), ("review_v2", ROOT / "data/annotations/review_v2/sheet.csv")):
        sh = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
        sheets[name] = {"path": str(path.relative_to(ROOT).as_posix()), "rows": int(len(sh)),
                        "columns_shown": list(sh.columns),
                        "label_cells_filled": int((sh["label"].str.strip() != "").sum()),
                        "hidden_columns_present": sorted(set(sh.columns) & {"suggested_tactic", "final_label",
                                                                              "label_v1", "note", "possession_id"})}
    return {"sheets": sheets, "n_blind": len(b), "n_e_main": len(emain_ids), "blind_in_e_main": len(b & emain_ids),
            "n_labeled_300": len(labeled300), "blind_in_labeled_300": len(b & labeled300),
            "n_stage2_34d_300": len(old300), "blind_in_stage2_34d_300": len(b & old300)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["overlap", "kappa"])
    ap.add_argument("--filled")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if args.mode == "kappa" and not args.filled:
        raise SystemExit("kappa needs --filled <sheet returned by the third annotator>")
    snap = wb.prepare_output_dir(out)
    if args.mode == "overlap":
        res = {"commit": snap["commit"], **overlap()}
    else:
        key = pd.read_csv(KEY, dtype=str, keep_default_na=False, usecols=["blind_id", "final_label"])
        third = read_filled(Path(args.filled), key["blind_id"].tolist())
        consensus = key["final_label"].map(clean_label).to_numpy(object)
        res = {"commit": snap["commit"], "filled_sheet": str(args.filled), "n_boot": N_BOOT, "seed": SEED,
               **kappa_tables(consensus, third.loc[key["blind_id"]].to_numpy(object))}
    text = json.dumps(res, ensure_ascii=False, indent=2, default=float)
    (out / f"{args.mode}.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
