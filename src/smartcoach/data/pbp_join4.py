"""
3d-0, FOURTH AND LAST join (prereg v1.5, amendment 4: join_v4). Applied only to runs that join_run2 did not match.

(i)  ambiguous_match runs: among the join_v2 candidates, the chance whose CLOSING event (the chance's own ending
     event, chances.end_eventnum) comes first in time wins: largest PBP clock, then smallest file row.
(ii) unmatched runs: the join_v2 window shifted by s(game, period) = median run-2 clock offset of that game x period
     minus the join_v2 centre. Exactly one candidate chance -> join_v2 match logic (team conflict inside that chance
     -> rule (i)). Zero or several chances -> stays unmatched. No widening, no other tie-break.

No parameter: the shift comes from the locked join_run2 table. Text of the rule: configs/3d_prereg.yaml join_v4.
"""

from __future__ import annotations

import pandas as pd

from smartcoach.data import pbp as P

CENTRE_V2 = -0.7375   # join_v2.window_choice centre (median of the E-game medians), recomputed in join_run2


def candidates(events: pd.DataFrame, run, window, types) -> tuple[pd.DataFrame, int]:
    """join_v2 candidate set (same period, type, no technical FT, clock diff in window), and n before the chance filter."""
    d = events.clock - run.game_clock_end
    cand = events[(events.PERIOD == run.quarter) & events.EVENTMSGTYPE.isin(types) & (events.ft_kind != "tech")
                  & (d >= window[0]) & (d <= window[1])]
    return cand[cand.chance >= 0], len(cand)


def v2_order(cand: pd.DataFrame, run, types) -> pd.DataFrame:
    """join_v2 order: type priority, then |pbp clock - game_clock_end|, then file row."""
    rank = {t: k for k, t in enumerate(types)}
    return cand.assign(_r=cand.EVENTMSGTYPE.map(rank), _d=(cand.clock - run.game_clock_end).abs()).sort_values(["_r", "_d", "row"])


def earliest_closing(cand: pd.DataFrame, end_eventnum: dict):
    """Closing candidate (EVENTNUM == end_eventnum of its chance) earliest in time: largest clock, then smallest row."""
    close = cand[[end_eventnum.get(int(c)) == int(n) for c, n in zip(cand.chance, cand.EVENTNUM)]]
    if close.empty:
        return None
    return close.sort_values(["clock", "row"], ascending=[False, True]).iloc[0]


def offense_for(event, cand: pd.DataFrame, run, types) -> str | None:
    """Actor team of the picked event; if unknown, the single known actor team of the other candidates of its chance
    (join_v2 order); none or two -> None (offense_unknown)."""
    side = P.offense_from_actor(event)
    if side is not None:
        return side
    same = v2_order(cand[cand.chance == event.chance], run, types)
    known = {t for t in (P.offense_from_actor(e) for e in same.itertuples()) if t is not None}
    return known.pop() if len(known) == 1 else None


def resolve(cand: pd.DataFrame, run, types, end_eventnum: dict) -> dict:
    """
    One candidate chance with agreeing actor teams -> join_v2 pick (rule: unchanged). Otherwise (several chances, or a
    team conflict inside one chance) -> rule (i), earliest closing event. No closing candidate -> not resolved.
    """
    res = {"resolved": False, "event": None, "chance": None, "offense": None, "rule": None}
    chs = sorted(set(cand.chance))
    if not chs:
        return res
    if len(chs) == 1:
        o = v2_order(cand, run, types)
        teams = [P.offense_from_actor(e) for e in o.itertuples()]
        known = {t for t in teams if t is not None}
        if len(known) <= 1:
            res.update(resolved=True, event=o.iloc[0], chance=int(chs[0]),
                       offense=next((t for t in teams if t is not None), None), rule="v2_single_chance")
            return res
    e = earliest_closing(cand, end_eventnum)
    if e is None:
        return res
    res.update(resolved=True, event=e, chance=int(e.chance), offense=offense_for(e, cand, run, types),
               rule="earliest_closing")
    return res


def period_shift(run2_usable: pd.DataFrame, centre: float = CENTRE_V2) -> tuple[dict, dict]:
    """Shift per (game, period) and per game: median end_clock_diff of run-2 usable ending runs minus the v2 centre."""
    e = run2_usable[run2_usable.match == "ending"]
    gp = (e.groupby(["game_id", "quarter"]).end_clock_diff.median() - centre).to_dict()
    g = (e.groupby("game_id").end_clock_diff.median() - centre).to_dict()
    return gp, g


def join4_run(events: pd.DataFrame, run, match_run2: str, window, types, end_eventnum: dict, shift: float) -> dict:
    """
    Apply join_v4 to one run that join_run2 did not match. Returns match (ending / ambiguous_match / unmatched),
    rule, event, chance, offense, n_candidates, n_chances, window used.
    """
    out = {"match": match_run2, "rule": None, "event": None, "chance": None, "offense": None}
    if match_run2 == "ambiguous_match":
        cand, n_all = candidates(events, run, window, types)
        out.update(n_candidates=n_all, n_chances=len(set(cand.chance)), window=tuple(window))
        r = resolve(cand, run, types, end_eventnum)
        if r["resolved"]:
            out.update(match="ending", rule="i_" + r["rule"], event=r["event"], chance=r["chance"], offense=r["offense"])
        return out
    if match_run2 == "unmatched":
        w = (window[0] + shift, window[1] + shift)
        cand, n_all = candidates(events, run, w, types)
        chs = set(cand.chance)
        out.update(n_candidates=n_all, n_chances=len(chs), window=w)
        if len(chs) == 1:
            r = resolve(cand, run, types, end_eventnum)
            if r["resolved"]:
                out.update(match="ending", rule="ii_recentred_" + r["rule"], event=r["event"], chance=r["chance"],
                           offense=r["offense"])
        return out
    raise ValueError(f"join_v4 applies only to run-2 ambiguous_match / unmatched runs, got {match_run2}")


def is_fga_or_shooting(event) -> bool:
    """G4a: FGA (made / missed FG) or a shooting foul / FT trip (run_outcome 'fouled')."""
    return int(event.EVENTMSGTYPE) in (P.MADE, P.MISS) or P.run_outcome(event) == "fouled"


__all__ = ["CENTRE_V2", "candidates", "v2_order", "earliest_closing", "offense_for", "resolve", "period_shift",
           "join4_run", "is_fga_or_shooting"]
