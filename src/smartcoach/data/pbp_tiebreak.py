"""
3d, third join (prereg v1.4, join_v3): tie-break of join_v2 ambiguous_match runs by the distance from each candidate
event's PLAYER1 to the ball at the run-end frame. EXPLORATORY (D14). Reads no hand label.

The candidate set is exactly the join_v2 one (pbp.find_ending_v2 filter). Only ambiguous_match runs are changed.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import pandas as pd

from smartcoach.data import pbp as P


def candidates_v2(events: pd.DataFrame, run, window, types=P.JOIN_PRIORITY) -> tuple[int, pd.DataFrame]:
    """
    join_v2 candidates of a run (same filter as pbp.find_ending_v2): number before the chance filter, and the
    candidates inside a chance sorted in v2 order (type priority, |clock diff|, file row).
    """
    if pd.isna(run.game_clock_end):
        return 0, events.iloc[:0]
    d = events.clock - run.game_clock_end
    cand = events[(events.PERIOD == run.quarter) & events.EVENTMSGTYPE.isin(types) & (events.ft_kind != "tech")
                  & (d >= window[0]) & (d <= window[1])]
    n_all = len(cand)
    cand = cand[cand.chance >= 0]
    rank = {t: k for k, t in enumerate(types)}
    cand = cand.assign(_r=cand.EVENTMSGTYPE.map(rank), _d=(cand.clock - run.game_clock_end).abs())
    return n_all, cand.sort_values(["_r", "_d", "row"]).drop(columns=["_r", "_d"])


def frame_distances(player_ids: np.ndarray, player_xy: np.ndarray, ball: np.ndarray) -> Dict[int, float]:
    """2D distance (ft) of every tracked player of one frame to the ball; empty when the ball is absent."""
    if ball is None or not np.all(np.isfinite(ball[:2])):
        return {}
    out = {}
    for pid, xy in zip(player_ids, player_xy):
        if int(pid) >= 0 and np.all(np.isfinite(xy)):
            out[int(pid)] = float(np.hypot(xy[0] - ball[0], xy[1] - ball[1]))
    return out


def actor_distance(ev, dist: Dict[int, float]) -> float:
    """Distance of the event's PLAYER1 (nan when not tracked at that frame, e.g. a team id or 0)."""
    pid = ev.PLAYER1_ID
    if pd.isna(pid):
        return math.nan
    return dist.get(int(pid), math.nan)


def top_gap(dist: Dict[int, float]) -> float:
    """2nd smallest minus smallest player distance (nan with < 2 players)."""
    v = sorted(dist.values())
    return v[1] - v[0] if len(v) >= 2 else math.nan


def tiebreak_v3(cand: pd.DataFrame, d_max: float, margin: float) -> dict:
    """
    join_v3.rule. cand: v2 candidates in v2 order, with columns chance and dist (nan = missing) and the PBP columns
    offense_from_actor reads. Returns resolved, reason, chance, event, offense, d1, d2.
    """
    res = {"resolved": False, "reason": None, "chance": None, "event": None, "offense": None,
           "d1": math.nan, "d2": math.nan}
    if cand.empty:
        res["reason"] = "no_candidates"
        return res
    if cand["dist"].isna().any():
        res["reason"] = "player_missing"
        return res
    teams = [P.offense_from_actor(e) for e in cand.itertuples()]
    dist = cand["dist"].to_numpy(float)
    chance = cand["chance"].to_numpy()
    i1 = int(np.lexsort((np.arange(len(cand)), dist))[0])   # smallest distance, ties by v2 order
    d1, ch1, t1 = float(dist[i1]), chance[i1], teams[i1]
    res["d1"] = d1
    if d1 > d_max:
        res["reason"] = "too_far"
        return res
    comp = np.array([chance[i] != ch1 or (t1 is not None and teams[i] is not None and teams[i] != t1)
                     for i in range(len(cand))])
    d2 = float(dist[comp].min()) if comp.any() else math.inf
    res["d2"] = d2
    if d2 - d1 < margin:
        res["reason"] = "margin"
        return res
    keep = np.flatnonzero(~comp)   # same chance, not a competitor; v2 order preserved
    if t1 is not None:
        off = t1
    else:
        known = [teams[i] for i in keep if teams[i] is not None]
        if len(set(known)) > 1:
            res["reason"] = "team_unresolved"
            return res
        off = known[0] if known else None
    res.update(resolved=True, reason="resolved", chance=int(ch1), event=cand.iloc[keep[0]], offense=off)
    return res


def resolved_fields(run, res: dict, df: pd.DataFrame, ch_by_num: pd.DataFrame) -> dict:
    """Column updates for a resolved run, built as join_v2 builds an ending match (scripts/join_pbp_3d0_v2.join_game)."""
    ev = res["event"]
    ch = ch_by_num.loc[res["chance"]]
    off = res["offense"]
    upd = {"match": "ending", "tiebreak": True, "end_eventnum": int(ev.EVENTNUM), "end_type": int(ev.EVENTMSGTYPE),
           "end_clock_diff": float(ev.clock - run.game_clock_end), "outcome": P.run_outcome(ev),
           "chance": res["chance"], "chance_side": ch.side, "pbp_possession": int(ch.pbp_possession),
           "chance_start_type": ch.start_type, "chance_outcome": ch.outcome, "and_one": bool(ch.and_one),
           "offense_pbp": off}
    if off in ("home", "visitor"):
        margin = ch.score_margin_start
        upd["score_margin_start"] = (margin if off == ch.side
                                     else (-margin if ch.side in ("home", "visitor") else np.nan))
        if not pd.isna(run.game_clock_start):
            fouls, pn = P.team_fouls_before(df, int(run.quarter), P.other(off), float(run.game_clock_start))
            limit = 4 if run.quarter <= 4 else 3
            upd.update(defense_team_fouls=fouls, defense_in_bonus=bool(fouls >= limit or pn))
    return upd


def apply_resolutions(runs: pd.DataFrame, updates: Dict[str, dict]) -> pd.DataFrame:
    """
    Copy of runs with the updates applied, keyed by possession_id. Refuses any id whose match is not ambiguous_match,
    so ending / unmatched runs are never changed. Adds match_v2 (the join_run2 class) and tiebreak.
    """
    out = runs.copy()
    if "match_v2" not in out:
        out["match_v2"] = out["match"]
    if "tiebreak" not in out:
        out["tiebreak"] = False
    pos = {pid: i for i, pid in enumerate(out["possession_id"])}
    for pid, upd in updates.items():
        i = pos[pid]
        if out.at[out.index[i], "match_v2"] != "ambiguous_match":
            raise ValueError(f"{pid}: only ambiguous_match runs can be resolved")
        for k, v in upd.items():
            if k not in out.columns:
                out[k] = pd.Series([None] * len(out), index=out.index, dtype=object)
            elif out[k].dtype != object:
                out[k] = out[k].astype(object)
            out.at[out.index[i], k] = v
    return out


def recompute_points(j: pd.DataFrame, ch_by_num: pd.DataFrame) -> pd.DataFrame:
    """join_v2.run_points, first_run_of_chance and start_type for ONE game (any match set)."""
    j = j.sort_values("frame_start").reset_index(drop=True)
    j["points"] = 0
    j["first_run_of_chance"] = False
    has = j.match == "ending"
    for c, g in j[has].groupby("chance"):
        j.loc[g.index[-1], "points"] = int(ch_by_num.loc[c, "points"])
        j.loc[g.index[0], "first_run_of_chance"] = True
    j["start_type"] = np.where(~has, None, np.where(j.first_run_of_chance, j.chance_start_type, "within_chance_dead_ball"))
    return j


def round_up(x: float, step: float = 0.1) -> float:
    return float(math.ceil(round(x / step, 9)) * step)


def round_near(x: float, step: float = 0.1) -> float:
    return float(round(round(x / step) * step, 10))


def calibrate(actor_d: np.ndarray, gaps: np.ndarray) -> dict:
    """join_v3.parameters: d_max = p90 of actor distances rounded up; margin = median player top1-top2 gap rounded."""
    actor_d = np.asarray(actor_d, float)
    gaps = np.asarray(gaps, float)
    p90 = float(np.percentile(actor_d, 90))
    med = float(np.median(gaps))
    return {"p90_actor_distance": p90, "median_top_gap": med, "d_max_ft": round(round_up(p90), 1),
            "margin_ft": round_near(med)}


def accuracy_table(df: pd.DataFrame) -> dict:
    """Validation summary: df has resolved (bool), reason, chance_v3, answer."""
    n = len(df)
    res = df[df.resolved]
    correct = int((res.chance_v3 == res.answer).sum())
    return {"n": n, "resolved": len(res), "resolved_share": len(res) / n if n else None, "correct": correct,
            "accuracy": correct / len(res) if len(res) else None,
            "by_reason": df.reason.value_counts().to_dict()}


def condition(summary: dict, min_n: int = 100, min_acc: float = 0.90) -> Optional[str]:
    """None if the apply condition holds, else the reason (n_too_small first)."""
    if summary["n"] < min_n:
        return "n_too_small"
    if summary["accuracy"] is None or summary["accuracy"] < min_acc:
        return "accuracy_below"
    return None
