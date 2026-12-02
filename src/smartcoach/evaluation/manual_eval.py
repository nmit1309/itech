"""
Phase 3.5b: score models on the hand-labeled possessions (docs/eval_preregistration.md).

This module never creates hand labels. It reads manual_labels.csv / agreement.json written by
scripts/import_annotations.py, refuses to run without them or below the kappa threshold, refuses a
model whose train/val possessions include a hand-labeled one, and computes the pre-registered
metrics with bootstrap CIs by possession and by game (cluster).

Label spaces:
- primary ("4class"): rows whose hand label is one of the 4 tactics; a prediction outside them
  (ambiguous) counts as wrong. Macro-F1 over the 4 tactics.
- secondary ("5class"): hand "other" and predicted "ambiguous" are merged into one class OTHER_AMBIGUOUS.
  They are NOT the same concept: ambiguous = no weak rule fired; other = the annotator saw none of the 4.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from smartcoach.labeling.annotation import AMBIGUOUS_LABEL, OTHER, VALID_MANUAL_LABELS, cohen_kappa
from smartcoach.schema import TACTIC_CLASSES

TACTICS4 = list(TACTIC_CLASSES)
OTHER_AMBIGUOUS = "other|ambiguous"
CLASSES5 = TACTICS4 + [OTHER_AMBIGUOUS]
SCHEMES = {"4class": TACTICS4, "5class": CLASSES5}
OUTSIDE = "(outside)"                 # a prediction outside the scored classes (ambiguous in 4class)
MANUAL_COLUMNS = ["possession_id", "game_id", "label", "label_source", "n_annotators", "unanimous"]
FIT_IDS_FILE = "fit_ids.json"
RUN_INFO_FILE = "run_info.json"
LOW_AGREEMENT = "LOW AGREEMENT"
LOW_AGREEMENT_FILE = "LOW_AGREEMENT.txt"


class ManualLabelsMissing(FileNotFoundError):
    """No hand-label file: nothing is evaluated."""


class ManualLabelsInvalid(ValueError):
    """The hand-label file or its agreement report breaks the rules (format, kappa)."""


class TrainingOverlap(RuntimeError):
    """A hand-labeled possession was used to fit or select the model, or provenance is missing."""


# ---------------------------------------------------------------- inputs

def is_low_agreement(agreement: Dict[str, Any], kappa_min: float) -> bool:
    """Fleiss below kappa_min (Fleiss itself must be present and finite; load_manual_labels checks that)."""
    return float(agreement["fleiss"]) < float(kappa_min)


def low_agreement_banner(agreement: Dict[str, Any], kappa_min: float) -> str:
    """Marker for every table of a --force-low-agreement run (docs/eval_preregistration.md, Sửa đổi 1)."""
    return (f"{LOW_AGREEMENT}: Fleiss kappa {float(agreement['fleiss']):.4f} < kappa_min {float(kappa_min)}; "
            "exploratory only, not a main result (docs/eval_preregistration.md, Sửa đổi 1)")


def load_manual_labels(manual_path: str | Path, agreement_path: str | Path, kappa_min: float,
                       allow_low_agreement: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    manual_labels.csv and agreement.json as written by import_annotations.py, checked.
    allow_low_agreement (--force-low-agreement) skips only the Fleiss >= kappa_min check; a missing or
    non-finite Fleiss is still refused, and so is every format problem.
    """
    manual_path, agreement_path = Path(manual_path), Path(agreement_path)
    if not manual_path.exists():
        raise ManualLabelsMissing(f"No hand labels at {manual_path}; run scripts/import_annotations.py first.")
    frame = pd.read_csv(manual_path, dtype=str, keep_default_na=False, encoding="utf-8")
    problems = []
    missing_cols = [c for c in MANUAL_COLUMNS if c not in frame.columns]
    if missing_cols:
        raise ManualLabelsInvalid(f"{manual_path}: missing columns {missing_cols}")
    if frame.empty:
        problems.append("no rows")
    if (frame["label_source"] != "manual").any():
        problems.append(f"label_source other than manual: {sorted(set(frame['label_source']) - {'manual'})}")
    bad = sorted(set(frame["label"]) - set(VALID_MANUAL_LABELS))
    if bad:
        problems.append(f"labels outside {VALID_MANUAL_LABELS}: {bad}")
    dup = sorted(frame["possession_id"][frame["possession_id"].duplicated()].unique())
    if dup:
        problems.append(f"duplicate possession_id {dup}")
    if not frame["unanimous"].isin(["True", "False"]).all():
        problems.append("unanimous must be True/False")
    if not agreement_path.exists():
        problems.append(f"no agreement report {agreement_path}")
    if problems:
        raise ManualLabelsInvalid(f"{manual_path}: " + "; ".join(problems))
    agreement = json.loads(agreement_path.read_text(encoding="utf-8"))
    fleiss = agreement.get("fleiss")
    try:
        finite = fleiss is not None and bool(np.isfinite(float(fleiss)))
    except (TypeError, ValueError):
        finite = False
    if not finite:
        raise ManualLabelsInvalid(f"Fleiss kappa missing or not finite ({fleiss!r}) in {agreement_path}: hand "
                                  "labels may not be used, with or without --force-low-agreement.")
    if float(fleiss) < float(kappa_min) and not allow_low_agreement:
        raise ManualLabelsInvalid(f"Fleiss kappa {fleiss} < kappa_min {kappa_min}: hand labels may not be used "
                                  "(docs/eval_preregistration.md); --force-low-agreement runs an exploratory "
                                  "evaluation marked LOW AGREEMENT.")
    frame = frame.assign(unanimous=frame["unanimous"] == "True", n_annotators=frame["n_annotators"].astype(int))
    return frame.reset_index(drop=True), agreement


def check_not_in_training(manual_ids: Iterable[str], run_dir: str | Path) -> Dict[str, Any]:
    """Raise unless run_info says exclude_annotated and no hand-labeled id is in fit_ids (train or val)."""
    run_dir = Path(run_dir)
    info_path, ids_path = run_dir / RUN_INFO_FILE, run_dir / FIT_IDS_FILE
    if not info_path.exists() or not ids_path.exists():
        raise TrainingOverlap(f"{run_dir}: no {RUN_INFO_FILE}/{FIT_IDS_FILE}; cannot prove the hand-labeled "
                              "possessions were left out. Rerun the model with provenance.")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("exclude_annotated") is not True:
        raise TrainingOverlap(f"{run_dir}: exclude_annotated is {info.get('exclude_annotated')!r}, must be true")
    fit = json.loads(ids_path.read_text(encoding="utf-8"))
    used = set(fit.get("train", [])) | set(fit.get("val", []))
    overlap = sorted(set(manual_ids) & used)
    if overlap:
        raise TrainingOverlap(f"{run_dir}: {len(overlap)} hand-labeled possession(s) in train/val, e.g. {overlap[:5]}")
    return info


# ---------------------------------------------------------------- label mapping

def map_true(labels: Sequence[str], scheme: str) -> np.ndarray:
    labels = np.asarray(labels, dtype=object)
    if scheme == "5class":
        return np.where(labels == OTHER, OTHER_AMBIGUOUS, labels)
    if scheme == "4class":
        return labels
    raise ValueError(scheme)


def map_pred(labels: Sequence[str], scheme: str) -> np.ndarray:
    labels = np.asarray(labels, dtype=object)
    if scheme == "5class":
        return np.where(labels == AMBIGUOUS_LABEL, OTHER_AMBIGUOUS, labels)
    if scheme == "4class":
        return labels
    raise ValueError(scheme)


def scheme_rows(true_labels: Sequence[str], scheme: str) -> np.ndarray:
    """Rows scored by a scheme: 4class keeps hand labels among the 4 tactics; 5class keeps all."""
    true_labels = np.asarray(true_labels, dtype=object)
    if scheme == "4class":
        return np.isin(true_labels, TACTICS4)
    return np.ones(len(true_labels), dtype=bool)


def encode(labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    """Index in classes; len(classes) for anything else (scored as a wrong prediction)."""
    index = {c: i for i, c in enumerate(classes)}
    return np.array([index.get(x, len(classes)) for x in labels], dtype=int)


# ---------------------------------------------------------------- metrics (fast, weighted)

def confusion(t: np.ndarray, p: np.ndarray, k: int, w: Optional[np.ndarray] = None) -> np.ndarray:
    """[k, k+1]: rows = true class (< k), last column = prediction outside the k classes."""
    if (np.asarray(t) >= k).any():
        raise ValueError("true labels must be inside the scored classes")
    return np.bincount(np.asarray(t) * (k + 1) + np.asarray(p), weights=w,
                       minlength=k * (k + 1)).reshape(k, k + 1).astype(float)


def scores_from_confusion(cm: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Per-class precision/recall/F1 and accuracy from [..., k, k+1] confusion (leading axes = bootstrap reps).
    zero_division = 0 and absent classes count in the macro mean, as in training/metrics.py.
    """
    k = cm.shape[-2]
    tp = np.diagonal(cm[..., :k], axis1=-2, axis2=-1)
    support = cm.sum(axis=-1)
    predicted = cm[..., :k].sum(axis=-2)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    total = support.sum(axis=-1)
    accuracy = np.divide(tp.sum(axis=-1), total, out=np.full_like(total, np.nan), where=total > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support,
            "macro_f1": f1.mean(axis=-1), "accuracy": accuracy, "n_absent_classes": (support == 0).sum(axis=-1)}


def bootstrap_counts(n_units: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """[n_boot, n_units]: how many times each unit is drawn when n_units units are drawn with replacement."""
    return rng.multinomial(n_units, np.full(n_units, 1.0 / n_units), size=n_boot)


def bootstrap_stats(t: np.ndarray, p: np.ndarray, k: int, units: Sequence[Any], n_boot: int, seed: int,
                    w: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """
    Bootstrap by unit: each unit (a possession, or a game for the cluster bootstrap) is drawn with
    replacement and brings ALL its rows. The confusion of a replicate is the count-weighted sum of
    the per-unit confusions, which equals the confusion of the concatenated resampled rows.
    """
    units = np.asarray(units)
    uniq, inverse = np.unique(units, return_inverse=True)
    w = np.ones(len(t)) if w is None else np.asarray(w, dtype=float)
    cell = np.asarray(t) * (k + 1) + np.asarray(p)
    per_unit = np.zeros((len(uniq), k * (k + 1)))
    np.add.at(per_unit, (inverse, cell), w)
    counts = bootstrap_counts(len(uniq), n_boot, np.random.default_rng(seed))
    cms = (counts @ per_unit).reshape(n_boot, k, k + 1)
    return scores_from_confusion(cms)


def percentile_ci(values: np.ndarray, level: float) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    a = (1.0 - level) / 2.0
    return float(np.quantile(values, a)), float(np.quantile(values, 1.0 - a))


# ---------------------------------------------------------------- sampling weights

def poststrat_weights(sample: pd.DataFrame, population: pd.DataFrame, cells: Sequence[str]
                      ) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Post-stratification weight per sampled possession: population count of its cell / sample count of
    its cell. sample needs possession_id and the cell columns; population needs the cell columns.
    Also returns the share of the population in cells with no sampled possession.
    """
    cells = list(cells)
    pop = population.groupby(cells).size()
    smp = sample.groupby(cells).size()
    key = pd.MultiIndex.from_frame(sample[cells]) if len(cells) > 1 else sample[cells[0]]
    weights = pd.Series(pop.reindex(key).to_numpy() / smp.reindex(key).to_numpy(),
                        index=sample["possession_id"].to_numpy())
    uncovered = pop[~pop.index.isin(smp.index)]
    info = {"cells": cells, "n_cells_population": int(len(pop)), "n_cells_sample": int(len(smp)),
            "population_share_uncovered": float(uncovered.sum() / pop.sum()) if pop.sum() else float("nan"),
            "uncovered_cells": [str(c) for c in uncovered.index]}
    if weights.isna().any():
        raise ValueError("a sampled possession falls in a cell absent from the population")
    return weights, info


# ---------------------------------------------------------------- evaluation of one prediction set

def evaluate_predictions(
    true_labels: Sequence[str], pred_labels: Sequence[str], games: Sequence[str], scheme: str,
    n_boot: int, seed: int, level: float, weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Point metrics, per class, confusion, and bootstrap CIs by possession and by game for one scheme."""
    classes = SCHEMES[scheme]
    keep = scheme_rows(true_labels, scheme)
    t_lab = map_true(np.asarray(true_labels, dtype=object)[keep], scheme)
    p_lab = map_pred(np.asarray(pred_labels, dtype=object)[keep], scheme)
    g = np.asarray(games)[keep]
    w = None if weights is None else np.asarray(weights, dtype=float)[keep]
    k = len(classes)
    t, p = encode(t_lab, classes), encode(p_lab, classes)
    out: Dict[str, Any] = {"scheme": scheme, "n": int(keep.sum()), "n_games": int(len(np.unique(g)))}
    if out["n"] == 0:
        return out
    point = scores_from_confusion(confusion(t, p, k, w))
    out.update({"accuracy": float(point["accuracy"]), "macro_f1": float(point["macro_f1"]),
                "n_pred_outside": int((p == k).sum())})
    for i, c in enumerate(classes):
        out.update({f"precision_{c}": float(point["precision"][i]), f"recall_{c}": float(point["recall"][i]),
                    f"f1_{c}": float(point["f1"][i]), f"support_{c}": float(point["support"][i])})
    cm = confusion(t, p, k, w)
    out["confusion"] = {"rows": classes, "cols": classes + [OUTSIDE], "matrix": cm.tolist()}
    for name, units in (("possession", np.arange(len(t))), ("game", g)):
        b = bootstrap_stats(t, p, k, units, n_boot, seed, w)
        for metric in ("macro_f1", "accuracy"):
            lo, hi = percentile_ci(b[metric], level)
            out[f"{metric}_ci_{name}_lo"], out[f"{metric}_ci_{name}_hi"] = lo, hi
        out[f"boot_{name}_reps_missing_class"] = int((b["n_absent_classes"] > 0).sum())
    if w is None and scheme == "5class":
        out["kappa_model_human"] = cohen_kappa(list(t_lab), list(p_lab))
    return out


def human_kappa(agreement: Dict[str, Any]) -> Dict[str, Any]:
    pairs = agreement.get("cohen", {}) or {}
    vals = [v for v in pairs.values() if v is not None and np.isfinite(v)]
    return {"fleiss": agreement.get("fleiss"), "cohen_pairs": pairs,
            "cohen_mean": float(np.mean(vals)) if vals else float("nan"), "n_shared": agreement.get("n_shared")}


def subsets(manual: pd.DataFrame, split_of_game: Dict[str, str]) -> Dict[str, np.ndarray]:
    """all; only games in val/test; only possessions without annotator disagreement."""
    split = manual["game_id"].map(split_of_game)
    if split.isna().any():
        raise ManualLabelsInvalid(f"hand-labeled games not in the split: {sorted(manual.loc[split.isna(), 'game_id'].unique())}")
    return {"all": np.ones(len(manual), dtype=bool),
            "valtest_games": split.isin(["val", "test"]).to_numpy(),
            "unanimous": manual["unanimous"].to_numpy(dtype=bool)}


def evaluate_all(manual: pd.DataFrame, predictions: Dict[Tuple[str, Optional[int]], Sequence[str]],
                 split_of_game: Dict[str, str], n_boot: int, seed: int, level: float,
                 weights: Optional[pd.Series] = None) -> List[Dict[str, Any]]:
    """
    One row per (model, seed, subset, scheme, weighting). predictions maps (model, seed) to labels aligned
    with manual rows. weights (indexed by possession_id) adds weighted rows; None gives unweighted only.
    """
    rows: List[Dict[str, Any]] = []
    masks = subsets(manual, split_of_game)
    true = manual["label"].to_numpy(dtype=object)
    games = manual["game_id"].to_numpy()
    w_all = None if weights is None else weights.reindex(manual["possession_id"]).to_numpy(dtype=float)
    if w_all is not None and np.isnan(w_all).any():
        raise ValueError("a hand-labeled possession has no sampling weight")
    for (model, s), pred in predictions.items():
        pred = np.asarray(pred, dtype=object)
        if len(pred) != len(manual):
            raise ValueError(f"{model} seed {s}: {len(pred)} predictions for {len(manual)} hand labels")
        for subset, m in masks.items():
            for scheme in SCHEMES:
                for weighting, w in (("unweighted", None), ("poststrat", w_all)):
                    if weighting == "poststrat" and w is None:
                        continue
                    r = evaluate_predictions(true[m], pred[m], games[m], scheme, n_boot, seed, level,
                                             None if w is None else w[m])
                    rows.append({"model": model, "seed": s, "subset": subset, "weighting": weighting, **r})
    return rows


def summarize_over_seeds(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """Mean and sample std (ddof=1) of the point metrics over seeds, per model/subset/scheme/weighting."""
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "confusion"} for r in rows])
    keys = ["model", "subset", "scheme", "weighting"]
    agg = []
    for k, g in df.groupby(keys, sort=False):
        row = dict(zip(keys, k))
        row["n"] = int(g["n"].iloc[0])
        row["n_seeds"] = int(g["seed"].notna().sum()) or 1
        for metric in ("macro_f1", "accuracy", "kappa_model_human"):
            if metric in g and g[metric].notna().any():
                row[f"{metric}_mean"] = float(g[metric].mean())
                row[f"{metric}_std"] = float(g[metric].std(ddof=1)) if g[metric].notna().sum() > 1 else float("nan")
        agg.append(row)
    return pd.DataFrame(agg)


# ---------------------------------------------------------------- 3.5b, one annotator (Sửa đổi 2)

SINGLE_ANNOTATOR = "single_annotator=true"
SINGLE_ANNOTATOR_BANNER = ("single_annotator=true | TẠM THỜI: một người gán, chưa có kappa của gói mù "
                           "(docs/eval_preregistration.md, Sửa đổi 2)")


def balanced_accuracy(result: Dict[str, Any], classes: Sequence[str]) -> float:
    """Mean recall over classes with support > 0 (from an evaluate_predictions row)."""
    recalls = [result[f"recall_{c}"] for c in classes if result.get(f"support_{c}", 0) > 0]
    return float(np.mean(recalls)) if recalls else float("nan")


def per_unit_confusions(t: np.ndarray, p: np.ndarray, k: int, units: Sequence[Any]) -> Tuple[np.ndarray, np.ndarray]:
    """(unique units, [n_units, k*(k+1)] confusion counts per unit)."""
    uniq, inverse = np.unique(np.asarray(units), return_inverse=True)
    per_unit = np.zeros((len(uniq), k * (k + 1)))
    np.add.at(per_unit, (inverse, np.asarray(t) * (k + 1) + np.asarray(p)), 1.0)
    return uniq, per_unit


def paired_bootstrap_macro_f1(true_labels: Sequence[str], preds_a: Sequence[Sequence[str]],
                              preds_b: Sequence[Sequence[str]], units: Sequence[Any], n_boot: int, seed: int,
                              level: float) -> Dict[str, Any]:
    """
    Paired bootstrap of mean-over-seeds macro-F1(A) - mean-over-seeds macro-F1(B), 4 classes.
    preds_a / preds_b hold one prediction list per seed (a single list for a model without seeds). Every
    replicate draws the same units for all seeds of both models. Seeds are averaged as metrics, never
    pooled into one prediction (Sửa đổi 2 point 6).
    """
    keep = scheme_rows(true_labels, "4class")
    t = encode(np.asarray(true_labels, dtype=object)[keep], TACTICS4)
    u = np.asarray(units)[keep]
    k = len(TACTICS4)
    counts = None

    def reps(preds):
        nonlocal counts
        out = []
        for pr in preds:
            p = encode(np.asarray(pr, dtype=object)[keep], TACTICS4)
            uniq, per_unit = per_unit_confusions(t, p, k, u)
            if counts is None:
                counts = bootstrap_counts(len(uniq), n_boot, np.random.default_rng(seed))
            out.append(scores_from_confusion((counts @ per_unit).reshape(n_boot, k, k + 1))["macro_f1"])
            out[-1] = (out[-1], scores_from_confusion(per_unit.sum(axis=0).reshape(k, k + 1))["macro_f1"])
        return np.mean([r[0] for r in out], axis=0), float(np.mean([r[1] for r in out]))

    ra, pa = reps(preds_a)
    rb, pb = reps(preds_b)
    diff = ra - rb
    lo, hi = percentile_ci(diff, level)
    return {"diff": pa - pb, "ci_lo": lo, "ci_hi": hi, "p_le_0": float((diff <= 0).mean()),
            "n": int(keep.sum()), "n_units": int(len(np.unique(u)))}
