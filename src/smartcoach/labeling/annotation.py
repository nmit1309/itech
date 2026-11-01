"""
Annotation pack and import of hand labels.

The sheet given to annotators holds random ids only. The link from an id to its possession,
game and weak label lives in key.csv, which annotators must not receive.
"""

from itertools import combinations
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from smartcoach.schema import LabelSource, TACTIC_CLASSES

AMBIGUOUS_LABEL = "ambiguous"
OTHER = "other"
VALID_MANUAL_LABELS = [*TACTIC_CLASSES, OTHER]
STRATIFIED = "stratified"
REBALANCED = "rebalanced"


class AnnotationError(ValueError):
    """An annotation file breaks the rules; the message lists every problem found."""


def _allocate(counts: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Split n in proportion to counts by largest remainder, never above counts; ties are random."""
    if counts.sum() <= n:
        return counts.copy()
    exact = counts * n / counts.sum()
    out = np.floor(exact).astype(int)
    order = np.lexsort((rng.random(len(counts)), -(exact - out)))
    for i in order[:n - out.sum()]:
        out[i] += 1
    return out


def _rebalance(sample: pd.DataFrame, pool: pd.DataFrame, cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """
    Swap possessions, inside one game and in the same T bin when possible, until the floor on
    ambiguous, the floor per class and the cap per weak label hold. Only these limits read the
    weak label; swapped rows are marked so an estimate can tell them from the stratified draw.
    """
    n = len(sample)
    floors = {name: cfg["min_per_class"] for name in TACTIC_CLASSES}
    floors[AMBIGUOUS_LABEL] = int(np.ceil(cfg["min_ambiguous_share"] * n))
    cap = int(np.floor(cfg["max_label_share"] * n))
    labels = [*TACTIC_CLASSES, AMBIGUOUS_LABEL]

    for _ in range(n * 4):
        counts = sample["label"].value_counts().reindex(labels, fill_value=0)
        available = pool["label"].value_counts().reindex(labels, fill_value=0)
        lacking = [name for name in labels if counts[name] < floors[name] and available[name] > 0]
        over = [name for name in labels if counts[name] > cap]
        if not lacking and not over:
            break
        spare = [name for name in labels if counts[name] > floors[name]]
        receivers = lacking or [name for name in labels if available[name] > 0 and counts[name] < cap and name not in over]
        givers = over or spare
        if not receivers or not givers:
            break
        receiver = min(receivers, key=lambda name: (counts[name] / max(floors[name], 1), name))
        giver = max(givers, key=lambda name: (counts[name], name))
        wanted = pool[pool["label"] == receiver]
        leaving = sample[sample["label"] == giver]
        leaving = leaving[leaving["game_id"].isin(wanted["game_id"])]
        if leaving.empty:
            break
        out_row = leaving.iloc[int(rng.integers(len(leaving)))]
        same_game = wanted[wanted["game_id"] == out_row["game_id"]]
        same_bin = same_game[same_game["T_bin"] == out_row["T_bin"]]
        candidates = same_bin if len(same_bin) else same_game
        in_row = candidates.iloc[int(rng.integers(len(candidates)))].copy()
        in_row["selection_reason"] = REBALANCED
        sample = pd.concat([sample[sample["possession_id"] != out_row["possession_id"]], in_row.to_frame().T])
        pool = pd.concat([pool[pool["possession_id"] != in_row["possession_id"]], out_row.to_frame().T.assign(selection_reason=STRATIFIED)])
    return sample


def select_sample(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Pick cfg["n_total"] possessions stratified by game, then by T bin inside each game.
    table needs possession_id, game_id, T and label. The draw does not depend on row order.
    """
    rng = np.random.default_rng(cfg["seed"])
    data = table[["possession_id", "game_id", "T", "label"]].sort_values("possession_id").reset_index(drop=True)
    data["T_bin"] = np.digitize(data["T"], cfg["t_bin_edges"]) - 1
    data["selection_reason"] = STRATIFIED
    if len(data) < cfg["n_total"]:
        raise ValueError(f"only {len(data)} possessions for a sample of {cfg['n_total']}")

    games = np.array(sorted(data["game_id"].unique()))
    quota = np.full(len(games), cfg["n_total"] // len(games))
    extra = rng.permutation(len(games))[:cfg["n_total"] - quota.sum()]
    quota[extra] += 1

    picked = []
    for game, n_game in zip(games, quota):
        rows = data[data["game_id"] == game]
        bins = np.array(sorted(rows["T_bin"].unique()))
        counts = rows["T_bin"].value_counts().reindex(bins).to_numpy()
        for t_bin, n_bin in zip(bins, _allocate(counts, min(n_game, len(rows)), rng)):
            cell = rows.index[rows["T_bin"] == t_bin].to_numpy()
            picked.extend(rng.choice(cell, size=n_bin, replace=False).tolist())
    sample = data.loc[picked]
    pool = data.drop(index=picked)
    return _rebalance(sample, pool, cfg, rng).reset_index(drop=True)


def assign_ids_and_annotators(sample: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Give each possession a random id and its annotators: n_shared go to everyone, the rest are
    dealt evenly. Ids come from the generator alone, so they carry nothing about the possession.
    """
    rng = np.random.default_rng(cfg["seed"] + 1)
    annotators = list(cfg["annotators"])
    out = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    ids: List[str] = []
    while len(ids) < len(out):
        candidate = f"{int(rng.integers(0, 2 ** 40)):010x}"
        if candidate not in ids:
            ids.append(candidate)
    out.insert(0, "id", ids)
    private = [annotators[i % len(annotators)] for i in range(len(out) - cfg["n_shared"])]
    out["assigned_to"] = [",".join(annotators)] * cfg["n_shared"] + private
    return out


def annotation_sheet(assigned: pd.DataFrame, annotators: Sequence[str]) -> pd.DataFrame:
    """The sheet for everyone: id, one empty column per annotator, notes. Sorted by id to hide draw order."""
    sheet = pd.DataFrame({"id": sorted(assigned["id"])})
    for name in annotators:
        sheet[f"label_annotator_{name}"] = ""
    sheet["notes"] = ""
    return sheet


def annotator_sheet(assigned: pd.DataFrame, name: str) -> pd.DataFrame:
    """The rows one annotator must fill; shared and private rows look alike."""
    ids = [i for i, who in zip(assigned["id"], assigned["assigned_to"]) if name in who.split(",")]
    return pd.DataFrame({"id": sorted(ids), f"label_annotator_{name}": "", "notes": ""})


def key_table(assigned: pd.DataFrame) -> pd.DataFrame:
    """id -> possession, game, weak label; kept apart from anything annotators see."""
    key = assigned[["id", "possession_id", "game_id", "label", "T", "T_bin", "assigned_to", "selection_reason"]]
    return key.rename(columns={"label": "weak_label"}).sort_values("id").reset_index(drop=True)


# Agreement


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa of two raters; NaN when chance agreement is 1 (both used one same label)."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"need two equal non-empty lists, got {len(a)} and {len(b)}")
    observed = (a == b).mean()
    chance = sum((a == label).mean() * (b == label).mean() for label in np.union1d(a, b))
    return float("nan") if chance == 1 else float((observed - chance) / (1 - chance))


def fleiss_kappa(ratings: np.ndarray) -> float:
    """Fleiss' kappa from labels shaped [items, raters]; NaN when chance agreement is 1."""
    ratings = np.asarray(ratings)
    n_items, n_raters = ratings.shape
    labels = np.unique(ratings)
    counts = np.stack([(ratings == label).sum(axis=1) for label in labels], axis=1)
    per_item = ((counts ** 2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    shares = counts.sum(axis=0) / (n_items * n_raters)
    chance = (shares ** 2).sum()
    return float("nan") if chance == 1 else float((per_item.mean() - chance) / (1 - chance))


# Import


def read_annotator_file(path: str | Path, name: str, key: pd.DataFrame) -> pd.Series:
    """Read and check one annotator's file; returns id -> label. Raises AnnotationError listing all problems."""
    column = f"label_annotator_{name}"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if "id" not in frame.columns or column not in frame.columns:
        raise AnnotationError(f"{path}: needs columns id and {column}, found {list(frame.columns)}")
    problems = []
    expected = {i for i, who in zip(key["id"], key["assigned_to"]) if name in who.split(",")}
    ids = set(frame["id"])
    duplicates = sorted(frame["id"][frame["id"].duplicated()].unique())
    if duplicates:
        problems.append(f"duplicate ids {duplicates}")
    if ids - expected:
        problems.append(f"ids not assigned to {name}: {sorted(ids - expected)}")
    if expected - ids:
        problems.append(f"missing ids: {sorted(expected - ids)}")
    invalid = frame[~frame[column].isin(VALID_MANUAL_LABELS)]
    if len(invalid):
        problems.append(f"invalid or empty labels (allowed {VALID_MANUAL_LABELS}): "
                        f"{dict(zip(invalid['id'], invalid[column]))}")
    if problems:
        raise AnnotationError(f"{path}: " + "; ".join(problems))
    return frame.set_index("id")[column]


def agreement_report(labels: Dict[str, pd.Series], shared_ids: Sequence[str]) -> Dict:
    """Cohen's kappa for each pair and Fleiss' kappa on the possessions everyone labeled."""
    names = sorted(labels)
    table = pd.DataFrame({name: labels[name].reindex(shared_ids) for name in names})
    pairs = {f"{a}-{b}": cohen_kappa(table[a], table[b]) for a, b in combinations(names, 2)}
    return {"n_shared": len(table), "cohen": pairs, "fleiss": fleiss_kappa(table[names].to_numpy())}


def build_manual_set(labels: Dict[str, pd.Series], key: pd.DataFrame) -> tuple:
    """
    Merge annotators into the hand set, label_source=manual. A possession seen by everyone takes
    the majority; no majority leaves it out. Every non-unanimous one is returned for discussion.
    Returns (manual, disagreements).
    """
    manual_rows, disagreements = [], []
    for row in key.itertuples():
        who = row.assigned_to.split(",")
        votes = {name: labels[name][row.id] for name in who}
        values, counts = np.unique(list(votes.values()), return_counts=True)
        majority = values[counts.argmax()] if counts.max() * 2 > len(who) else None
        if counts.max() != len(who):
            disagreements.append({"id": row.id, "possession_id": row.possession_id, **{f"label_{n}": v for n, v in votes.items()},
                                  "majority": majority or ""})
        if majority is not None:
            manual_rows.append({"possession_id": row.possession_id, "game_id": row.game_id, "label": majority,
                                "label_source": LabelSource.manual.value, "n_annotators": len(who),
                                "unanimous": bool(counts.max() == len(who))})
    return pd.DataFrame(manual_rows), pd.DataFrame(disagreements)
