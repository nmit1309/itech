"""
3d-2 supplement (reviewer questions, after the 3d-2 results). DESCRIPTIVE / EXPLORATORY.

Pure helpers for scripts/context_usage_3d2_supp.py. Nothing here reads hand labels: the confusion matrix comes as
the locked 4x4 counts of reports/3d2/summary.json. The 8 registered comparisons of 3d-2 are not recomputed.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from smartcoach.evaluation.context_usage import TACTICS, invert_correction


# ---------------------------------------------------------------- 1a feature loop
def overlap_class(context: str, features: Sequence[str], deterministic: Dict[str, Sequence[str]]) -> str:
    """'feature' if the context variable is one of the features, 'transform' if it is listed as a deterministic
    transform of one, else 'none'."""
    if context in features:
        return "feature"
    if any(f in features for f in deterministic.get(context, [])):
        return "transform"
    return "none"


def spearman_table(ctx: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Spearman rho of every context column with every feature column (rows aligned)."""
    rows = []
    for c in ctx.columns:
        for f in feats.columns:
            x, y = ctx[c].to_numpy(float), feats[f].to_numpy(float)
            ok = ~(np.isnan(x) | np.isnan(y))
            rho = spearmanr(x[ok], y[ok]).statistic if ok.sum() > 2 else np.nan
            rows.append({"context": c, "feature": f, "n": int(ok.sum()), "spearman": float(rho)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 1b correction
def row_normalise(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, float)
    return counts / counts.sum(axis=1, keepdims=True)


def condition_numbers(counts: np.ndarray) -> Dict[str, float]:
    """2-norm condition number of the row-normalised matrix (the one inverted) and of the raw counts."""
    m = row_normalise(counts)
    return {"cond_row_normalised": float(np.linalg.cond(m)), "cond_counts": float(np.linalg.cond(np.asarray(counts, float)))}


def resample_confusion(counts: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    """(n_draws, k, k) row-wise multinomial resamples of the counts (each human-label row keeps its size)."""
    counts = np.asarray(counts, float)
    rng = np.random.default_rng(seed)
    k = counts.shape[0]
    out = np.zeros((n_draws, k, k))
    for i in range(k):
        n = int(counts[i].sum())
        out[:, i, :] = rng.multinomial(n, counts[i] / n, size=n_draws)
    return out


def corrected_draws(conf_draws: np.ndarray, q_draws: np.ndarray) -> np.ndarray:
    """(n_draws, k) corrected shares; nan for a draw whose matrix has an empty row or is singular."""
    out = np.full(q_draws.shape, np.nan)
    for b in range(q_draws.shape[0]):
        c = conf_draws[b]
        if (c.sum(axis=1) == 0).any():
            continue
        try:
            out[b] = invert_correction(c, q_draws[b])
        except np.linalg.LinAlgError:
            continue
    return out


def correction_summary(counts: np.ndarray, q: np.ndarray, conf_draws: np.ndarray, q_draws: np.ndarray,
                       classes: Sequence[str] = TACTICS) -> pd.DataFrame:
    """Point estimate and percentile 95% intervals: both sources resampled, q only (game bootstrap), M only."""
    point = invert_correction(np.asarray(counts, float), q)
    fixed_m = np.repeat(np.asarray(counts, float)[None], q_draws.shape[0], axis=0)
    fixed_q = np.repeat(q[None], conf_draws.shape[0], axis=0)
    both = corrected_draws(conf_draws, q_draws)
    q_only = corrected_draws(fixed_m, q_draws)
    m_only = corrected_draws(conf_draws, fixed_q)
    rows = []
    for k, t in enumerate(classes):
        r = {"tactic": t, "observed": float(q[k]), "corrected": float(point[k]), "negative_point": bool(point[k] < 0)}
        for name, d in (("both", both), ("q_only", q_only), ("m_only", m_only)):
            v = d[:, k][~np.isnan(d[:, k])]
            r[f"ci_{name}_lo"] = float(np.quantile(v, 0.025))
            r[f"ci_{name}_hi"] = float(np.quantile(v, 0.975))
            r[f"share_negative_{name}"] = float((v < 0).mean())
            r[f"n_valid_{name}"] = int(len(v))
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 1c team check
def team_game_sums(teams: Sequence[str], games_idx: np.ndarray, team_of_row: np.ndarray, values: np.ndarray,
                   n_games: int):
    """Per (game, team) sums of values (rows, k) and row counts: arrays (n_games, n_teams, k) and (n_games, n_teams)."""
    t_idx = {t: i for i, t in enumerate(teams)}
    keep = np.array([t in t_idx for t in team_of_row])
    ti = np.array([t_idx[t] for t in team_of_row[keep]])
    gi = games_idx[keep]
    v = values[keep]
    s = np.zeros((n_games, len(teams), v.shape[1]))
    c = np.zeros((n_games, len(teams)))
    np.add.at(s, (gi, ti), v)
    np.add.at(c, (gi, ti), 1)
    return s, c


def team_spearman_boot(expected: Dict[str, int], teams: Sequence[str], s: np.ndarray, c: np.ndarray, k: int,
                       w: np.ndarray) -> np.ndarray:
    """Spearman (expectation code, team share of class k) over the teams, for each game-bootstrap draw."""
    e = np.array([expected.get(t, 0) for t in teams], float)
    num = np.einsum("bg,gt->bt", w, s[:, :, k])
    den = np.einsum("bg,gt->bt", w, c)
    out = np.full(w.shape[0], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = num / den
    for b in range(w.shape[0]):
        o = share[b]
        if np.isnan(o).any() or len(set(o)) < 2:
            continue
        out[b] = spearmanr(e, o).statistic
    return out


# ---------------------------------------------------------------- 1e buzzer filter
def cut_by_period_end(game_clock_end: pd.Series, max_s: float = 1.0) -> pd.Series:
    """Runs whose tracking game clock at the end is <= max_s (cut by the end of the period)."""
    return game_clock_end <= max_s


def interpret_n(n_teams: int, min_teams: int = 5) -> Optional[str]:
    return "không đủ để diễn giải" if n_teams < min_teams else None


def holm_level(rank: int, m: int, alpha: float = 0.05) -> float:
    return 1 - alpha / (m - rank + 1)


def global_share_table(forced: np.ndarray, soft: np.ndarray, weak: np.ndarray, human_counts: np.ndarray,
                       pred_on_human_counts: np.ndarray, classes: Sequence[str] = TACTICS) -> pd.DataFrame:
    """One row per tactic: OOF forced share, OOF soft share, weak share (4-class weak runs), human E-main share and
    model forced share on the same E-main possessions (from the locked confusion margins)."""
    return pd.DataFrame({
        "tactic": list(classes),
        "oof_forced": forced, "oof_soft": soft, "weak_4class": weak,
        "human_e_main": human_counts / human_counts.sum(),
        "model_on_e_main": pred_on_human_counts / pred_on_human_counts.sum(),
    })


def weak_by_forced(weak_label: Sequence[str], forced: Sequence[str], classes: Sequence[str] = TACTICS) -> pd.DataFrame:
    """Crosstab weak label (rows, incl. ambiguous) x forced OOF tactic (cols), counts."""
    rows = list(classes) + ["ambiguous"]
    t = pd.crosstab(pd.Categorical(weak_label, categories=rows), pd.Categorical(forced, categories=list(classes)),
                    dropna=False)
    t.index.name, t.columns.name = "weak", "forced"
    return t
