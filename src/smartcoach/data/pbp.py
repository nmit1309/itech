"""
Play-by-play (stats.nba.com playbyplayv2 layout) for stage 3d-0: parse one game, cut it into chances, and join
pipeline runs to it. Every rule here is the text of configs/3d_prereg.yaml (possession_rules, join); change the
two together, and only through an amendment.

A chance is a stretch of PBP events in which one team has the ball. It ends at a made FG (after any and-one),
a missed FG, a last FT, a turnover, a change of control by foul or jump ball, or a period end. An offensive
rebound starts a new chance of the same team; consecutive chances of one team form a pbp_possession.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# EVENTMSGTYPE
MADE, MISS, FT, REB, TOV, FOUL, VIOL, SUB, TIMEOUT, JUMP, EJECT, START, END, REPLAY = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 18
NEUTRAL_TYPES = {SUB, TIMEOUT, EJECT, REPLAY, FOUL, VIOL}
LAST_FT_ACTIONS = {10, 12, 15}
TECH_FT_ACTIONS = {16, 21, 22}
FLAGRANT_FT_ACTIONS = {18, 19, 20, 25, 26, 27, 28, 29}
SHOOTING_FOUL_ACTIONS = {2, 29}
HOME_PERSON, VISITOR_PERSON = {2, 4}, {3, 5}
FOUL_MARK = re.compile(r"\(P\d+\.(?:T(\d+)|(PN))\)")

START_TYPES = ["after_defensive_rebound", "after_turnover", "after_made_basket", "after_offensive_rebound",
               "after_free_throw", "start_of_period", "other"]


def clock_seconds(text: str) -> float:
    minutes, seconds = str(text).split(":")
    return int(minutes) * 60 + float(seconds)


def _side(person_type, home_desc: str, visitor_desc: str) -> str | None:
    if person_type in HOME_PERSON:
        return "home"
    if person_type in VISITOR_PERSON:
        return "visitor"
    if home_desc and not visitor_desc:
        return "home"
    if visitor_desc and not home_desc:
        return "visitor"
    return None


def _jump_side(row) -> str | None:
    pt = row.PERSON3TYPE
    if pt in HOME_PERSON:
        return "home"
    if pt in VISITOR_PERSON:
        return "visitor"
    return None


def load_game(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """
    Read one PBP CSV. Adds: clock (s), side (home/visitor/None), team_id, desc (side's description),
    points (FG/FT points scored by the event, 0 otherwise), made, ft_kind (normal/tech/flagrant), ft_last,
    foul_t (team foul number from "(Px.Tn)"), foul_pn (".PN"), jump_side.
    Returns the frame and the game info (home/visitor team ids, final score from SCORE "visitor - home").
    """
    df = pd.read_csv(path, dtype={"GAME_ID": str}, encoding="utf-8")
    df = df.reset_index(drop=True)
    for col in ["HOMEDESCRIPTION", "VISITORDESCRIPTION", "NEUTRALDESCRIPTION"]:
        df[col] = df[col].fillna("").astype(str)
    df["row"] = np.arange(len(df))
    df["clock"] = df["PCTIMESTRING"].map(clock_seconds)
    df["side"] = [_side(pt, h, v) for pt, h, v in zip(df.PERSON1TYPE, df.HOMEDESCRIPTION, df.VISITORDESCRIPTION)]
    df["desc"] = np.where(df["side"] == "home", df.HOMEDESCRIPTION,
                          np.where(df["side"] == "visitor", df.VISITORDESCRIPTION,
                                   df.HOMEDESCRIPTION + " " + df.VISITORDESCRIPTION))
    t = df.EVENTMSGTYPE
    a = df.EVENTMSGACTIONTYPE
    is_tech = (t == FT) & (a.isin(TECH_FT_ACTIONS) | df.desc.str.contains("Technical", case=False))
    is_flag = (t == FT) & ~is_tech & (a.isin(FLAGRANT_FT_ACTIONS) | df.desc.str.contains("Flagrant|Clear Path", case=False))
    df["ft_kind"] = np.where(t != FT, "", np.where(is_tech, "tech", np.where(is_flag, "flagrant", "normal")))
    df["ft_last"] = (t == FT) & a.isin(LAST_FT_ACTIONS)
    df["made"] = (t == MADE) | ((t == FT) & ~df.desc.str.contains("MISS"))
    three = df.desc.str.contains("3PT")
    df["is3"] = three & t.isin([MADE, MISS])
    df["points"] = np.where(t == MADE, np.where(three, 3, 2), np.where((t == FT) & df["made"], 1, 0))
    marks = df.desc.str.extract(FOUL_MARK)
    df["foul_t"] = np.where(t == FOUL, pd.to_numeric(marks[0], errors="coerce"), np.nan)
    df["foul_pn"] = (t == FOUL) & marks[1].notna()
    df["jump_side"] = [(_jump_side(r) if r.EVENTMSGTYPE == JUMP else None) for r in df.itertuples()]

    home_ids = df.loc[df.PERSON1TYPE == 4, "PLAYER1_TEAM_ID"].dropna()
    vis_ids = df.loc[df.PERSON1TYPE == 5, "PLAYER1_TEAM_ID"].dropna()
    home_abbr = df.loc[df.PERSON1TYPE == 4, "PLAYER1_TEAM_ABBREVIATION"].dropna()
    vis_abbr = df.loc[df.PERSON1TYPE == 5, "PLAYER1_TEAM_ABBREVIATION"].dropna()
    info = {
        "game_id": str(df.GAME_ID.iloc[0]).zfill(10),
        "home_id": int(home_ids.mode().iloc[0]), "visitor_id": int(vis_ids.mode().iloc[0]),
        "home_abbr": str(home_abbr.mode().iloc[0]), "visitor_abbr": str(vis_abbr.mode().iloc[0]),
        "home_ids_unique": int(home_ids.nunique()), "visitor_ids_unique": int(vis_ids.nunique()),
    }
    scored = df[df.SCORE.notna()]
    vis, home = scored.SCORE.iloc[-1].split("-")
    info["final_visitor"], info["final_home"] = int(vis), int(home)
    info["period_scores"] = {}
    for p in sorted(df.PERIOD.unique()):
        s = scored[scored.PERIOD <= p]
        if len(s):
            v, h = s.SCORE.iloc[-1].split("-")
            info["period_scores"][int(p)] = {"visitor": int(v), "home": int(h)}
        else:
            info["period_scores"][int(p)] = {"visitor": 0, "home": 0}
    side_id = {"home": info["home_id"], "visitor": info["visitor_id"]}
    df["team_id"] = df["side"].map(side_id)
    df["game_id"] = info["game_id"]
    return df, info


def other(side: str | None) -> str | None:
    return {"home": "visitor", "visitor": "home"}.get(side)


@dataclass
class Chance:
    number: int
    period: int
    side: str | None           # chance team (after evidence)
    expected: str | None        # team from the rule that opened it
    start_type: str
    start_clock: float
    score_start: dict
    rows: list = field(default_factory=list)
    points: int = 0
    outcome: str | None = None
    and_one: bool = False
    steal: bool = False
    with_foul: bool = False
    evidence: str | None = None
    end_clock: float | None = None
    end_row: int | None = None


class ChanceBuilder:
    """Walks one game's events in file order and applies possession_rules of configs/3d_prereg.yaml."""

    def __init__(self, df: pd.DataFrame, info: dict):
        self.df = df
        self.info = info
        self.chances: list[Chance] = []
        self.chance_of_row = np.full(len(df), -1)
        self.score = {"home": 0, "visitor": 0}
        self.nonposs = {"home": 0, "visitor": 0}
        self.misattributed = {"home": 0, "visitor": 0}
        self.unattributed = {"home": 0, "visitor": 0}   # points while no chance is open (should be 0)
        self.diag = {"stray_rebounds": 0, "ignored_deadball_rebounds": 0, "no_rebound_after_miss": 0,
                     "evidence_mismatch": 0, "off_fouls": 0, "off_fouls_without_turnover": 0,
                     "clock_increase_in_period": 0, "and_one": 0}
        self._reset_period(None, 0)

    # ---------------------------------------------------------------- state helpers
    def _reset_period(self, period, length):
        self.cur: Chance | None = None
        self.pending: str | None = None        # "made_fg" / "last_ft": cur ended provisionally
        self.await_reb: str | None = None      # shooter side after a live miss
        self.ignore_reb = False
        self.next_side: str | None = None
        self.next_type = "start_of_period"
        self.buffer: list[int] = []
        self.period = period
        self.last_end_clock = float(length)

    def _open(self, side, start_type, row):
        ch = Chance(number=len(self.chances), period=self.period, side=side, expected=side, start_type=start_type,
                    start_clock=self.last_end_clock, score_start=dict(self.score))
        self.chances.append(ch)
        self.cur = ch
        for r in self.buffer:
            self._attach(r)
        self.buffer = []
        if row is not None:
            self._attach(row)
        return ch

    def _attach(self, row):
        self.chance_of_row[row] = self.cur.number
        self.cur.rows.append(row)
        self.cur.end_clock = float(self.df.clock.iat[row])

    def _close(self, outcome, row=None):
        ch = self.cur
        if ch is None:
            return
        if ch.outcome is None:
            ch.outcome = outcome
        if row is not None:
            ch.end_row = row
        elif ch.rows:
            ch.end_row = ch.rows[-1]
        self.last_end_clock = ch.end_clock if ch.end_clock is not None else self.last_end_clock
        if ch.side is None:
            ch.side = ch.evidence
        self.cur = None

    def _ensure(self, side_hint, row_for_evidence=None):
        if self.cur is None:
            side = self.next_side if self.next_side is not None else side_hint
            self._open(side, self.next_type, None)
            self.next_side, self.next_type = None, "other"
        return self.cur

    def _evidence(self, side):
        ch = self.cur
        if side is None:
            return
        ch.evidence = side
        if ch.side is None:
            ch.side = side
        elif ch.side != side:
            self.diag["evidence_mismatch"] += 1
            ch.side = side

    def _add_points(self, side, pts):
        if pts <= 0:
            return
        if self.cur is None:
            self.unattributed[side] += pts
        elif self.cur.side == side:
            self.cur.points += pts
        else:
            self.misattributed[side] += pts

    def _lost_by_foul_before_open(self, side):
        """Next chance belongs to the other team but this team shoots FTs first: that chance closes foul_change."""
        if self.cur is None and self.next_side is not None and self.next_side != side:
            self._ensure(None)
            self._close("foul_change")
            self.next_side, self.next_type = side, "after_turnover"

    def _finalize_pending(self):
        kind = self.pending
        self.pending = None
        side = self.cur.side
        self._close(self.cur.outcome)
        self.next_side = other(side)
        self.next_type = "after_made_basket" if kind == "made_fg" else "after_free_throw"

    # ---------------------------------------------------------------- main loop
    def build(self):
        df = self.df
        prev_clock = None
        for i in range(len(df)):
            r = df.iloc[i]
            t, side, row = int(r.EVENTMSGTYPE), r.side, i
            if t == START:
                if self.cur is not None:
                    self._close("end_of_period")
                p = int(r.PERIOD)
                self._reset_period(p, 720 if p <= 4 else 300)
                prev_clock = None
                continue
            if self.period is None:
                p = int(r.PERIOD)
                self._reset_period(p, 720 if p <= 4 else 300)
            if prev_clock is not None and r.clock > prev_clock:
                self.diag["clock_increase_in_period"] += 1
            prev_clock = r.clock
            self._step(t, side, row, r)
            if r.points:   # after the step, so a chance opened by this event starts from the earlier score
                self.score[side] += int(r.points)
        if self.cur is not None:
            if self.pending:
                self._finalize_pending()
            else:
                self._close("end_of_period")
        self._number_possessions()
        return self

    def _neutral(self, row):
        if self.cur is not None and self.pending is None:
            self._attach(row)
        else:
            self.buffer.append(row)

    def _step(self, t, side, row, r):
        # pending end after a made FG / made last FT
        if self.pending is not None:
            neutral = t in NEUTRAL_TYPES or (t == FT and r.ft_kind == "tech")
            if neutral:
                if t == FT:
                    self.nonposs[side] += int(r.points)
                self.buffer.append(row)
                return
            if t == FT and r.ft_kind == "normal" and self.pending == "made_fg" and side == self.cur.side:
                self.pending = None
                self.cur.and_one = True
                self.diag["and_one"] += 1
                for b in self.buffer:
                    self._attach(b)
                self.buffer = []
                # fall through: FT handled below inside the open chance
            else:
                self._finalize_pending()

        if t == END:
            if self.cur is not None:
                self._close("end_of_period", row)
            else:
                self.buffer = []
            self.await_reb = None
            return

        if t == REB:
            if self.ignore_reb:
                self.ignore_reb = False
                self.diag["ignored_deadball_rebounds"] += 1
                self._neutral(row)
                return
            if self.await_reb is not None and side is not None:
                start = "after_offensive_rebound" if side == self.await_reb else "after_defensive_rebound"
                self.await_reb = None
                self._open(side, start, row)
                self.next_side, self.next_type = None, "other"
                return
            self.diag["stray_rebounds"] += 1
            self._neutral(row)
            return

        if self.await_reb is not None and t not in NEUTRAL_TYPES and not (t == FT and r.ft_kind == "tech"):
            self.diag["no_rebound_after_miss"] += 1
            self.await_reb = None
            self.next_side, self.next_type = None, "other"

        if t in NEUTRAL_TYPES:
            if t == FOUL and r.EVENTMSGACTIONTYPE in (4, 26):
                self.diag["off_fouls"] += 1
                same = self.df[(self.df.EVENTMSGTYPE == TOV) & (self.df.PERIOD == r.PERIOD)
                               & (self.df.clock == r.clock) & (self.df.side == side)]
                if len(same) == 0:
                    self.diag["off_fouls_without_turnover"] += 1
            self._neutral(row)
            return

        if t == JUMP:
            gain = r.jump_side
            if self.cur is None:
                if gain is not None:
                    self.next_side = gain
                self.buffer.append(row)
            elif gain is not None and gain != self.cur.side:
                self._attach(row)
                self._close("jump_ball_lost", row)
                self.next_side, self.next_type = gain, "other"
            else:
                self._attach(row)
            return

        if t == FT:
            pts = int(r.points)
            if r.ft_kind == "tech":
                self.nonposs[side] += pts
                self._neutral(row)
                return
            self._lost_by_foul_before_open(side)
            if r.ft_kind == "flagrant":
                if self.cur is not None and self.cur.side != side:
                    self._close("foul_change")
                    self.next_side, self.next_type = side, "after_turnover"
                self._ensure(side)
                if self.cur.side is None:
                    self.cur.side = side
                self._attach(row)
                self._add_points(side, pts)
                return
            # normal FT
            if self.cur is not None and self.cur.side is not None and self.cur.side != side:
                self._close("foul_change")
                self.next_side, self.next_type = side, "after_turnover"
            self._ensure(side)
            self._attach(row)
            self._evidence(side)
            self._add_points(side, pts)
            if self.cur.outcome is None and not self.cur.and_one:
                self.cur.outcome = "fouled"
            if r.ft_last:
                if r.made:
                    self.pending = "last_ft"
                else:
                    self._close(self.cur.outcome or "fouled", row)
                    self.await_reb = side
            elif not r.made:
                self.ignore_reb = True
            return

        if t == MADE:
            self._ensure(side)
            self._attach(row)
            self._evidence(side)
            self._add_points(side, int(r.points))
            self.cur.outcome = "FG3_made" if r.is3 else "FG2_made"
            self.cur.end_row = row
            self.pending = "made_fg"
            return

        if t == MISS:
            self._ensure(side)
            self._attach(row)
            self._evidence(side)
            self._close("FG3_miss" if r.is3 else "FG2_miss", row)
            self.await_reb = side
            return

        if t == TOV:
            self._ensure(side)
            self._attach(row)
            self._evidence(side)
            ch = self.cur
            ch.steal = "STEAL" in (r.HOMEDESCRIPTION + r.VISITORDESCRIPTION)
            fouls = self.df[(self.df.EVENTMSGTYPE == FOUL) & (self.df.PERIOD == r.PERIOD)
                            & (self.df.clock == r.clock) & (self.df.side == side)]
            ch.with_foul = len(fouls) > 0
            self._close("turnover", row)
            self.next_side, self.next_type = other(side), "after_turnover"
            return

        # any other type: neutral
        self._neutral(row)

    def _number_possessions(self):
        poss, prev = -1, (None, None)
        for ch in self.chances:
            key = (ch.period, ch.side)
            if poss < 0 or ch.period != prev[0] or ch.side != prev[1] or ch.side is None:
                poss += 1
            ch.possession = poss
            prev = key

    def table(self) -> pd.DataFrame:
        side_id = {"home": self.info["home_id"], "visitor": self.info["visitor_id"]}
        out = []
        for ch in self.chances:
            if not ch.rows:
                continue
            team = ch.side
            opp = other(team)
            margin = (ch.score_start[team] - ch.score_start[opp]) if team else np.nan
            out.append({
                "game_id": self.info["game_id"], "chance": ch.number, "pbp_possession": ch.possession,
                "period": ch.period, "side": team, "team_id": side_id.get(team), "expected_side": ch.expected,
                "evidence_side": ch.evidence, "start_type": ch.start_type, "start_clock": ch.start_clock,
                "end_clock": ch.end_clock, "points": ch.points, "outcome": ch.outcome, "and_one": ch.and_one,
                "steal": ch.steal, "with_foul": ch.with_foul, "score_margin_start": margin,
                "end_eventnum": int(self.df.EVENTNUM.iat[ch.end_row]) if ch.end_row is not None else None,
                "n_events": len(ch.rows),
            })
        return pd.DataFrame(out)


# ---------------------------------------------------------------- join with pipeline runs
JOIN_PRIORITY = [1, 2, 5, 6, 3, 7, 9, 10, 13]


def run_outcome(ev) -> str:
    t, a = int(ev.EVENTMSGTYPE), int(ev.EVENTMSGACTIONTYPE)
    if t == MADE:
        return "FG3_made" if ev.is3 else "FG2_made"
    if t == MISS:
        return "FG3_miss" if ev.is3 else "FG2_miss"
    if t == TOV:
        return "turnover"
    if t == FT:
        return "fouled"
    if t == FOUL:
        return "fouled" if (a in SHOOTING_FOUL_ACTIONS or "S.FOUL" in ev.desc) else "foul_other"
    return {VIOL: "violation", TIMEOUT: "timeout", JUMP: "jump_ball", END: "end_of_period"}.get(t, "other")


def find_ending_event(events: pd.DataFrame, run, window=(-1.0, 3.0), types=JOIN_PRIORITY):
    """Ending PBP event of a run (join.ending_event of the prereg); None if none qualifies."""
    if pd.isna(run.game_clock_end) or not isinstance(run.event_ids, str) or not run.event_ids:
        return None
    ids = {int(x) for x in run.event_ids.split(";")}
    cand = events[events.EVENTNUM.isin(ids) & (events.PERIOD == run.quarter) & events.EVENTMSGTYPE.isin(types)]
    if cand.empty:
        return None
    d = cand.clock - run.game_clock_end
    cand = cand[(d >= window[0]) & (d <= window[1])]
    if cand.empty:
        return None
    rank = {t: k for k, t in enumerate(types)}
    cand = cand.assign(_r=cand.EVENTMSGTYPE.map(rank), _d=(cand.clock - run.game_clock_end).abs(), _n=-cand.EVENTNUM)
    return cand.sort_values(["_r", "_d", "_n"]).iloc[0]


def time_only_chance(chances: pd.DataFrame, run):
    """Chance whose [end_clock - 1, start_clock + 1] contains run.game_clock_end; unwidened containment first."""
    if pd.isna(run.game_clock_end):
        return None
    c = chances[chances.period == run.quarter]
    x = run.game_clock_end
    c = c[(c.end_clock - 1 <= x) & (x <= c.start_clock + 1)]
    if c.empty:
        return None
    inside = (c.end_clock <= x) & (x <= c.start_clock)
    dist = np.where(inside, 0.0, np.minimum((c.end_clock - x).abs(), (x - c.start_clock).abs()))
    return c.assign(_d=dist).sort_values(["_d", "chance"]).iloc[0]


def team_fouls_before(events: pd.DataFrame, period: int, side: str, clock: float) -> tuple[int, bool]:
    """Highest (Px.Tn) team-foul number and whether a .PN foul appears, for fouls strictly before clock."""
    f = events[(events.EVENTMSGTYPE == FOUL) & (events.PERIOD == period) & (events.side == side) & (events.clock > clock)]
    n = int(f.foul_t.max()) if f.foul_t.notna().any() else 0
    return n, bool(f.foul_pn.any())


# ---------------------------------------------------------------- join v2 (amendment 2, prereg v1.2): no EVENTNUM
OFF_FOUL_ACTIONS = {4, 26}
DEF_FOUL_ACTIONS = {1, 2, 9, 14, 15, 27, 28, 29}
DEF_VIOLATION_ACTIONS = {2, 5}


def offense_from_actor(ev) -> str | None:
    """join_v2.offense_from_actor: offense side implied by the player who performed the event; None if unknown."""
    t, a, side = int(ev.EVENTMSGTYPE), int(ev.EVENTMSGACTIONTYPE), ev.side
    if t in (MADE, MISS, TOV):
        return side
    if t == FT:
        return None if ev.ft_kind == "tech" else side
    if t == FOUL:
        if a in OFF_FOUL_ACTIONS:
            return side
        if a in DEF_FOUL_ACTIONS:
            return other(side)
        return None
    if t == VIOL:
        return other(side) if a in DEF_VIOLATION_ACTIONS else None
    if t == JUMP:
        return ev.jump_side
    return None


def find_ending_v2(events: pd.DataFrame, run, window, types=JOIN_PRIORITY) -> dict:
    """
    join_v2 of the prereg: candidates = events of the run's period with a candidate type (no technical FT) and
    clock - game_clock_end in window. events needs a "chance" column (-1 = row outside any chance).
    Returns match (ending / ambiguous_match / unmatched), the ending event row (or None), chance, offense side,
    and candidate counts.
    """
    res = {"match": "unmatched", "event": None, "chance": None, "offense": None, "n_candidates": 0, "n_chances": 0}
    if pd.isna(run.game_clock_end):
        return res
    d = events.clock - run.game_clock_end
    cand = events[(events.PERIOD == run.quarter) & events.EVENTMSGTYPE.isin(types) & (events.ft_kind != "tech")
                  & (d >= window[0]) & (d <= window[1])]
    res["n_candidates"] = len(cand)
    cand = cand[cand.chance >= 0]
    chances = sorted(set(cand.chance))
    res["n_chances"] = len(chances)
    if not chances:
        return res
    if len(chances) > 1:
        res["match"] = "ambiguous_match"
        return res
    rank = {t: k for k, t in enumerate(types)}
    cand = cand.assign(_r=cand.EVENTMSGTYPE.map(rank), _d=(cand.clock - run.game_clock_end).abs())
    cand = cand.sort_values(["_r", "_d", "row"])
    teams = [offense_from_actor(e) for e in cand.itertuples()]
    known = {t for t in teams if t is not None}
    if len(known) > 1:
        res["match"] = "ambiguous_match"
        return res
    res.update(match="ending", event=cand.iloc[0], chance=int(chances[0]),
               offense=next((t for t in teams if t is not None), None))
    return res
