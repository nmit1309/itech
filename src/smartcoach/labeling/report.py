"""Measures for weak labels: association with labels, and agreement with hand labels."""

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from smartcoach.labeling.annotation import OTHER
from smartcoach.labeling.weak import AMBIGUOUS
from smartcoach.schema import TACTIC_CLASSES


def eta_squared(values: Sequence[float], groups: Sequence[str]) -> float:
    """Between-group share of the total sum of squares; rows with NaN are skipped."""
    frame = pd.DataFrame({"value": np.asarray(values, dtype=float), "group": np.asarray(groups)}).dropna()
    total = ((frame["value"] - frame["value"].mean()) ** 2).sum()
    if total == 0:
        return 0.0
    means = frame.groupby("group")["value"].agg(["mean", "size"])
    return float((means["size"] * (means["mean"] - frame["value"].mean()) ** 2).sum() / total)


def compare_weak_to_manual(weak: Sequence[str], manual: Sequence[str]) -> Dict:
    """
    Score weak labels against hand labels, for the rule baseline of Phase 3.5.
    A weak "ambiguous" counts as wrong in accuracy; coverage and accuracy_answered separate
    abstaining from being wrong. Macro-F1 is over the 4 classes only.
    Confusion rows are manual labels (4 classes + other), columns weak labels (4 classes + ambiguous).
    """
    weak, manual = np.asarray(weak), np.asarray(manual)
    if len(weak) != len(manual) or len(weak) == 0:
        raise ValueError(f"need two equal non-empty lists, got {len(weak)} and {len(manual)}")
    answered = weak != AMBIGUOUS
    all_labels = [*TACTIC_CLASSES, OTHER, AMBIGUOUS]
    matrix = confusion_matrix(manual, weak, labels=all_labels)
    return {
        "n": int(len(weak)),
        "accuracy": float((weak == manual).mean()),
        "coverage": float(answered.mean()),
        "accuracy_answered": float((weak[answered] == manual[answered]).mean()) if answered.any() else float("nan"),
        "macro_f1": float(f1_score(manual, weak, labels=TACTIC_CLASSES, average="macro", zero_division=0)),
        "confusion_rows": [*TACTIC_CLASSES, OTHER],
        "confusion_columns": [*TACTIC_CLASSES, AMBIGUOUS],
        "confusion": matrix[:5][:, [0, 1, 2, 3, 5]].tolist(),
    }
