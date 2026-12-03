"""
3d-2: tactic usage by game context. DESCRIPTIVE (mô tả). Plan: configs/3d2_prereg.yaml.

No points, no PPP, no possession outcome. The score margin (tier B) is read from the PBP score timeline at the run's
start time; no PBP event is assigned to a run.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TACTICS = ["pick_and_roll", "isolation", "motion_offense", "fast_break"]
REGULAR_S = 720.0
OT_S = 300.0


# ---------------------------------------------------------------- tier A cells
def quarter_cell(q: pd.Series) -> pd.Series:
    return q.map(lambda x: "ot" if x >= 5 else f"q{int(x)}")


def time_left_cell(clock: pd.Series) -> pd.Series:
    return pd.Series(np.where(clock > 360, "gt6", np.where(clock < 120, "lt2", "m2_6")), index=clock.index)


def half_cell(q: pd.Series) -> pd.Series:
    return pd.Series(np.where(q <= 2, "first", "second"), index=q.index)


def shot_clock_cell(sc: pd.Series) -> pd.Series:
    out = pd.Series(np.where(sc >= 20, "ge20", "lt20"), index=sc.index, dtype=object)
    out[sc.isna()] = None
    return out


# ---------------------------------------------------------------- tier B: score timeline
def score_timeline(pbp: pd.DataFrame) -> pd.DataFrame:
    """Scoring rows in file order: period, clock (s), visitor, home (cumulative, from SCORE 'visitor - home')."""
    s = pbp[pbp["SCORE"].notna()].copy()
    vh = s["SCORE"].astype(str).str.split("-", expand=True)
    return pd.DataFrame({"period": s["PERIOD"].astype(int).to_numpy(), "clock": s["clock"].astype(float).to_numpy(),
                         "visitor": vh[0].str.strip().astype(int).to_numpy(),
                         "home": vh[1].str.strip().astype(int).to_numpy()})


def lookup_clock(clock: float) -> float:
    """Tracking clock rounded UP to a whole second (rounded to 1 ms first against float noise)."""
    return float(math.ceil(round(float(clock), 3)))


def score_at(tl: pd.DataFrame, quarter: int, clock: float) -> Tuple[int, int]:
    """(visitor, home) after every scoring row of an earlier period, or of the same period with PBP clock >= ceil(clock)."""
    c = lookup_clock(clock)
    m = (tl["period"].to_numpy() < quarter) | ((tl["period"].to_numpy() == quarter) & (tl["clock"].to_numpy() >= c))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return 0, 0
    last = idx[-1]
    return int(tl["visitor"].iat[last]), int(tl["home"].iat[last])


def period_length(quarter: int) -> float:
    return REGULAR_S if quarter <= 4 else OT_S


def margin_cell(m) -> Optional[str]:
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return None
    if m <= -6:
        return "trail_gt5"
    if m >= 6:
        return "lead_gt5"
    return "within5"


def margins(tl: pd.DataFrame, quarters: Sequence[int], clocks: Sequence[float], offense_is_home: Sequence[bool],
            shift: float = 0.0) -> np.ndarray:
    """Offense - defense score at clock + shift (clipped to [0, period length])."""
    out = np.empty(len(quarters), dtype=float)
    for k, (q, c, home) in enumerate(zip(quarters, clocks, offense_is_home)):
        cc = min(max(float(c) + shift, 0.0), period_length(int(q)))
        v, h = score_at(tl, int(q), cc)
        out[k] = (h - v) if home else (v - h)
    return out


def clutch(quarter: pd.Series, clock: pd.Series, margin: pd.Series) -> pd.Series:
    return (quarter >= 4) & (clock <= 300) & (margin >= -5) & (margin <= 5)


# ---------------------------------------------------------------- bootstrap by game
def game_weights(n_games: int, n_draws: int, seed: int) -> np.ndarray:
    """(n_draws, n_games) multiplicity of each game in each resample (games drawn with replacement)."""
    rng = np.random.default_rng(seed)
    w = np.zeros((n_draws, n_games), dtype=np.int32)
    for b in range(n_draws):
        w[b] = np.bincount(rng.integers(0, n_games, n_games), minlength=n_games)
    return w


def per_game_sums(game_idx: np.ndarray, mask: np.ndarray, values: np.ndarray, n_games: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-game sum of values (n_rows, k) and count of rows, restricted to mask."""
    g = game_idx[mask]
    v = values[mask]
    s = np.zeros((n_games, v.shape[1]))
    np.add.at(s, g, v)
    n = np.bincount(g, minlength=n_games).astype(float)
    return s, n


def boot_shares(s: np.ndarray, n: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(n_draws, k) share in each resample; nan where the resample has no row."""
    num = w @ s
    den = w @ n
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den[:, None]


def pct_ci(d: np.ndarray, level: float = 0.95) -> Tuple[float, float]:
    d = d[~np.isnan(d)]
    a = (1 - level) / 2
    return float(np.quantile(d, a)), float(np.quantile(d, 1 - a))


def boot_p(d: np.ndarray) -> float:
    d = d[~np.isnan(d)]
    b = len(d)
    return float(min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (b + 1)))


def holm_ci(p: Sequence[float], draws: Sequence[Optional[np.ndarray]], alpha: float = 0.05) -> List[dict]:
    """
    Holm step-down with bootstrap percentile intervals. Rank r (ascending p) gets the interval at level
    1 - alpha / (m - r + 1); holm_excludes_0 holds if that interval excludes 0 and every smaller rank also holds.
    Untested comparisons (draws None) have p = 1 and never hold.
    """
    m = len(p)
    order = np.argsort(np.asarray(p, dtype=float), kind="stable")
    out: List[dict] = [dict() for _ in range(m)]
    still = True
    for r, i in enumerate(order, start=1):
        level = 1 - alpha / (m - r + 1)
        if draws[i] is None:
            out[i] = {"rank": r, "holm_level": level, "holm_ci": None, "holm_excludes_0": False}
            still = False
            continue
        lo, hi = pct_ci(draws[i], level)
        ok = still and (lo > 0 or hi < 0)
        if not ok:
            still = False
        out[i] = {"rank": r, "holm_level": level, "holm_ci": [lo, hi], "holm_excludes_0": bool(ok)}
    return out


def sign(x: Optional[float]) -> Optional[int]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return int(np.sign(x))


# ---------------------------------------------------------------- misclassification correction
def confusion_forced(true: Sequence[str], pred: Sequence[str], classes: Sequence[str] = TACTICS) -> np.ndarray:
    k = {c: i for i, c in enumerate(classes)}
    m = np.zeros((len(classes), len(classes)))
    for t, p in zip(true, pred):
        m[k[t], k[p]] += 1
    return m


def invert_correction(conf_counts: np.ndarray, observed_share: np.ndarray) -> np.ndarray:
    """pi such that M^T pi = q, M = row-normalised confusion (P(pred | true)). Negative values are kept."""
    m = conf_counts / conf_counts.sum(axis=1, keepdims=True)
    return np.linalg.solve(m.T, observed_share)
