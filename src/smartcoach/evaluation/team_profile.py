"""
Phase 3.5a, step 3: team-level construct check of the weak labels (not accuracy).

WEAK-LABEL ONLY: đo khả năng học lại luật weak 3.4c, KHÔNG phải độ chính xác nhận diện chiến thuật.
Team ids are only used to group possessions here; they never enter a model or a feature.
Method fixed beforehand in docs/team_expectations.md.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

TOP8 = ["GSW", "SAS", "OKC", "LAC", "CLE", "TOR", "MIA", "ATL"]
LABELS = ["pick_and_roll", "isolation", "motion_offense", "fast_break", "ambiguous"]
_TEAM_RE = re.compile(r'"(visitor|home)":\{"name":"([^"]+)","teamid":(\d+),"abbreviation":"([A-Z]+)"')


def parse_game_teams(head: str) -> Dict[str, Tuple[int, str]]:
    """{'home': (team_id, abbr), 'visitor': (...)} from the start of a SportVU JSON (first event)."""
    found: Dict[str, Tuple[int, str]] = {}
    for side, _name, team_id, abbr in _TEAM_RE.findall(head):
        found.setdefault(side, (int(team_id), abbr))
    if set(found) != {"home", "visitor"}:
        raise ValueError("home/visitor team not found in JSON head")
    return found


def read_game_teams(json_path: str | Path, head_bytes: int = 50_000) -> Dict[str, Tuple[int, str]]:
    """Only the first head_bytes are read: the teams come with the first event."""
    with open(json_path, "r", encoding="utf-8", errors="ignore") as f:
        return parse_game_teams(f.read(head_bytes))


def team_table(raw_dir: str | Path, game_ids: Iterable[str]) -> pd.DataFrame:
    """One row per (game, team): game_id, team_id, team, opp_team_id, opp_team."""
    rows = []
    for gid in sorted(set(game_ids)):
        t = read_game_teams(Path(raw_dir) / f"{gid}.json")
        (h_id, h), (v_id, v) = t["home"], t["visitor"]
        rows.append({"game_id": gid, "team_id": h_id, "team": h, "opp_team_id": v_id, "opp_team": v})
        rows.append({"game_id": gid, "team_id": v_id, "team": v, "opp_team_id": h_id, "opp_team": h})
    return pd.DataFrame(rows)


def attach_teams(possessions: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """possessions needs game_id and offense_team (team id); adds team (offense) and opp_team (defense)."""
    df = possessions.copy()
    df["offense_team"] = df["offense_team"].astype(np.int64)
    merged = df.merge(teams, left_on=["game_id", "offense_team"], right_on=["game_id", "team_id"], how="left",
                      validate="many_to_one")
    if merged["team"].isna().any():
        raise ValueError(f"{int(merged['team'].isna().sum())} possessions with an offense team not in their game")
    return merged.drop(columns=["team_id"])


def _stat(sub: pd.DataFrame, what: str) -> float:
    if what == "median_s":
        return float(sub["seconds"].median())
    return float((sub["label"] == what).mean())


def bootstrap_by_game(sub: pd.DataFrame, what: str, n_boot: int, seed: int) -> Tuple[float, float]:
    """95% percentile CI, resampling the team's games with replacement."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in sub.groupby("game_id")]
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        stats.append(_stat(pd.concat([groups[i] for i in pick]), what))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def profile(df: pd.DataFrame, team_col: str, teams: Sequence[str], measures: Sequence[str],
            n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    rows = []
    for team in teams:
        sub = df[df[team_col] == team]
        row = {"team": team, "games": int(sub["game_id"].nunique()), "n": int(len(sub))}
        for m in measures:
            lo, hi = bootstrap_by_game(sub, m, n_boot, seed)
            row[m] = _stat(sub, m)
            row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def spearman(expected: Dict[str, int], observed: Dict[str, float], teams: Sequence[str]) -> float:
    from scipy.stats import spearmanr

    e = [expected.get(t, 0) for t in teams]
    o = [observed[t] for t in teams]
    if len(set(e)) < 2:
        return float("nan")
    return float(spearmanr(e, o).statistic)


def pair_concordance(expected: Dict[str, int], observed: Dict[str, float]) -> Tuple[int, int]:
    """(pairs ordered as expected, total pairs) over every (+1 team, -1 team) pair."""
    hi = [t for t, v in expected.items() if v > 0]
    lo = [t for t, v in expected.items() if v < 0]
    total = len(hi) * len(lo)
    good = sum(observed[h] > observed[l] for h in hi for l in lo)
    return good, total
