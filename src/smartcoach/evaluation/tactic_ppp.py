"""
3d-1 (exploratory): out-of-fold tactic predictions and PPP statistics.

Plan: configs/3d_prereg.yaml, section analysis_3d1 (v1.3, committed before any PPP or tactic_oof).
Nothing here reads hand labels. Everything is exploratory, on a selected subset of runs.
"""

from __future__ import annotations

from itertools import combinations
from math import erf, sqrt
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

TACTICS = ("pick_and_roll", "isolation", "motion_offense", "fast_break")
N_FOLDS = 5


# ---------------------------------------------------------------- cross-fitting

def game_folds(games: Sequence[str], n_folds: int = N_FOLDS) -> Dict[str, int]:
    """Fold of each game from GroupKFold on the rows as given (deterministic, no seed)."""
    from sklearn.model_selection import GroupKFold

    games = np.asarray(games)
    out: Dict[str, int] = {}
    for k, (_, test) in enumerate(GroupKFold(n_splits=n_folds).split(np.zeros(len(games)), groups=games)):
        for g in np.unique(games[test]):
            out[str(g)] = k
    return out


def fold_indices(fold_of_row: np.ndarray, k: int, keep: np.ndarray, labeled: np.ndarray,
                 n_folds: int = N_FOLDS) -> Dict[str, np.ndarray]:
    """
    Outer fold k: predict = every row of fold k; val = fold (k+1) mod n; train = the other folds.
    train and val drop excluded rows (keep False) and rows without a usable label.
    """
    usable = keep & labeled
    val_fold = (k + 1) % n_folds
    return {
        "predict": np.where(fold_of_row == k)[0],
        "val": np.where((fold_of_row == val_fold) & usable)[0],
        "train": np.where((fold_of_row != k) & (fold_of_row != val_fold) & usable)[0],
    }


def check_fold(idx: Dict[str, np.ndarray], ids: np.ndarray, games: np.ndarray, excluded: Set[str]) -> None:
    """Test 1: no excluded id in train or val. Test 2: no game both in train/val and in the predicted fold."""
    fit = np.concatenate([idx["train"], idx["val"]])
    leaked = set(ids[fit]) & excluded
    if leaked:
        raise AssertionError(f"{len(leaked)} excluded ids in train/val")
    shared = set(games[fit]) & set(games[idx["predict"]])
    if shared:
        raise AssertionError(f"games in both fit and predict: {sorted(shared)[:5]}")
    if set(games[idx["train"]]) & set(games[idx["val"]]):
        raise AssertionError("a game is in both train and val")


def forced_tactic(proba: np.ndarray, class_names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Argmax over the 4 tactics (ambiguous ignored) and the max of the renormalised tactic probabilities."""
    cols = [list(class_names).index(t) for t in TACTICS]
    p = proba[:, cols]
    p = p / p.sum(axis=1, keepdims=True)
    arg = p.argmax(axis=1)
    return np.array(TACTICS)[arg], p.max(axis=1), p


# ---------------------------------------------------------------- statistics

def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def game_draws(all_games: Sequence[str], n_draws: int, seed: int) -> np.ndarray:
    """[n_draws, n_games] game ids resampled with replacement; drawn once and shared by every level / analysis."""
    uniq = np.unique(np.asarray(all_games))
    rng = np.random.default_rng(seed)
    return uniq[rng.integers(0, len(uniq), size=(n_draws, len(uniq)))]


def ppp_by_group(points: np.ndarray, groups: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """Mean points per label (nan when empty)."""
    out = np.full(len(labels), np.nan)
    for i, lab in enumerate(labels):
        m = groups == lab
        if m.any():
            out[i] = points[m].mean()
    return out


def level_stats(df: pd.DataFrame, tactic_col: str, game_draws: np.ndarray, min_n: int,
                mde_factor: float = 2.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    PPP per tactic and the 6 pairwise differences in one level, game bootstrap.
    game_draws: [n_draws, n_games_total] array of resampled game ids (shared across levels and analyses).
    """
    points = df["points"].to_numpy(float)
    tac = df[tactic_col].to_numpy()
    n = {t: int((tac == t).sum()) for t in TACTICS}
    est = ppp_by_group(points, tac, TACTICS)
    # bootstrap: per draw, sum and count of points per tactic from the game-level sums
    games = df["game_id"].to_numpy()
    uniq = np.unique(games)
    g_index = {g: i for i, g in enumerate(uniq)}
    sums = np.zeros((len(uniq), len(TACTICS)))
    cnts = np.zeros((len(uniq), len(TACTICS)))
    gi = np.array([g_index[g] for g in games])
    for j, t in enumerate(TACTICS):
        m = tac == t
        np.add.at(sums[:, j], gi[m], points[m])
        np.add.at(cnts[:, j], gi[m], 1)
    # map the shared draws (game ids) onto this level's games; games absent here contribute 0
    lookup = np.array([g_index.get(g, -1) for g in game_draws.ravel()]).reshape(game_draws.shape)
    s_pad = np.vstack([sums, np.zeros((1, len(TACTICS)))])
    c_pad = np.vstack([cnts, np.zeros((1, len(TACTICS)))])
    S = s_pad[lookup].sum(axis=1)
    C = c_pad[lookup].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = S / C
    tac_rows = []
    for j, t in enumerate(TACTICS):
        b = boot[:, j]
        b = b[np.isfinite(b)]
        lo, hi = (np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan))
        tac_rows.append({"tactic": t, "n": n[t], "ppp": est[j], "ci_low": lo, "ci_high": hi})
    pair_rows = []
    for a, b_ in combinations(range(len(TACTICS)), 2):
        ta, tb = TACTICS[a], TACTICS[b_]
        tested = n[ta] >= min_n and n[tb] >= min_n
        row = {"tactic_a": ta, "tactic_b": tb, "n_a": n[ta], "n_b": n[tb], "tested": tested,
               "diff": est[a] - est[b_] if n[ta] and n[tb] else np.nan}
        d = boot[:, a] - boot[:, b_]
        d = d[np.isfinite(d)]
        if tested and len(d) > 1:
            se = float(np.std(d, ddof=1))
            lo, hi = np.percentile(d, [2.5, 97.5])
            z = row["diff"] / se if se > 0 else np.inf
            p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
            row.update(se=se, ci_low=lo, ci_high=hi, p=p, mde=mde_factor * se, ci_excludes_0=bool(lo > 0 or hi < 0))
        else:
            row.update(se=np.nan, ci_low=np.nan, ci_high=np.nan, p=1.0, mde=np.nan, ci_excludes_0=False)
        pair_rows.append(row)
    return pd.DataFrame(tac_rows), pd.DataFrame(pair_rows)


def ols_cluster(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and CR1 cluster-robust standard errors (Stata small-sample factor)."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    uniq = np.unique(clusters)
    meat = np.zeros((k, k))
    for c in uniq:
        m = clusters == c
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    g = len(uniq)
    factor = g / (g - 1) * (n - 1) / (n - k)
    V = factor * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.clip(np.diag(V), 0, None))


def design(df: pd.DataFrame, spec: Sequence[Tuple[str, str, Optional[str]]]) -> Tuple[np.ndarray, List[str]]:
    """
    Intercept + columns. spec items: (column, 'cat', reference) for treatment-coded categoricals, (column, 'num', None).
    """
    cols = [np.ones(len(df))]
    names = ["intercept"]
    for col, kind, ref in spec:
        if kind == "num":
            cols.append(df[col].to_numpy(float))
            names.append(col)
            continue
        values = df[col].astype(str).to_numpy()
        levels = sorted(set(values))
        ref = ref if ref is not None else levels[0]
        for lev in levels:
            if lev == ref:
                continue
            cols.append((values == lev).astype(float))
            names.append(f"{col}[{lev}]")
    return np.column_stack(cols), names
