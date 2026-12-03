"""3d-0: possession_rules of configs/3d_prereg.yaml on a small hand-written PBP game."""

import pandas as pd
import pytest

from smartcoach.data.pbp import ChanceBuilder, find_ending_event, find_ending_v2, load_game, offense_from_actor

HOME, VIS = 100, 200
COLS = ["GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "PERIOD", "PCTIMESTRING", "HOMEDESCRIPTION",
        "NEUTRALDESCRIPTION", "VISITORDESCRIPTION", "SCORE", "PERSON1TYPE", "PLAYER1_TEAM_ID",
        "PLAYER1_TEAM_ABBREVIATION", "PERSON3TYPE"]


def ev(n, t, a, clock, home="", vis="", score=None, p1=None, p3=0, period=1):
    team = {4: HOME, 5: VIS}.get(p1)
    abbr = {4: "HOM", 5: "VIS"}.get(p1)
    return ["0029900001", n, t, a, period, clock, home, "", vis, score, p1 if p1 is not None else 0, team, abbr, p3]


GAME = [
    ev(0, 12, 0, "12:00"),
    ev(1, 10, 0, "12:00", home="Jump Ball A vs. B", p1=4, p3=4),                        # home gains
    ev(2, 1, 1, "11:40", home="A 10' Jump Shot (2 PTS)", score="0 - 2", p1=4),          # home 2
    ev(3, 2, 1, "11:20", vis="MISS B 25' 3PT Jump Shot", p1=5),
    ev(4, 4, 0, "11:19", vis="B REBOUND (Off:1 Def:0)", p1=5),                          # OREB
    ev(5, 1, 1, "11:10", vis="B 24' 3PT Jump Shot (3 PTS)", score="3 - 2", p1=5),
    ev(6, 6, 2, "11:10", home="A S.FOUL (P1.T1)", p1=4),
    ev(7, 8, 0, "11:10", home="SUB: C FOR A", p1=4),
    ev(8, 3, 10, "11:10", vis="B Free Throw 1 of 1 (4 PTS)", score="4 - 2", p1=5),      # and-one (4-pt play)
    ev(9, 2, 1, "10:50", home="MISS C 5' Layup", p1=4),
    ev(10, 4, 0, "10:49", vis="Visitor Rebound", p1=3),                                 # DREB (team)
    ev(11, 5, 1, "10:30", vis="B Bad Pass Turnover (P1.T1)", home="C STEAL (1 STL)", p1=5),
    ev(12, 6, 2, "10:20", vis="B S.FOUL (P1.T1)", p1=5),
    ev(13, 3, 11, "10:20", home="MISS C Free Throw 1 of 2", p1=4),
    ev(14, 4, 0, "10:20", home="Home Rebound", p1=2),                                   # dead-ball rebound
    ev(15, 3, 12, "10:20", home="C Free Throw 2 of 2 (1 PTS)", score="4 - 3", p1=4),
    ev(16, 6, 11, "10:00", vis="B T.FOUL (P1.T1)", p1=5),
    ev(17, 3, 16, "10:00", home="C Free Throw Technical (2 PTS)", score="4 - 4", p1=4),  # technical
    ev(18, 6, 3, "9:50", home="C L.B.FOUL (P1.T2)", p1=4),                              # home fouls while visitor has the ball
    ev(19, 3, 11, "9:50", vis="B Free Throw 1 of 2 (5 PTS)", score="5 - 4", p1=5),
    ev(20, 3, 12, "9:50", vis="B Free Throw 2 of 2 (6 PTS)", score="6 - 4", p1=5),
    ev(21, 6, 1, "9:40", vis="B P.FOUL (P2.T2)", p1=5),                                 # home ball, home in bonus? no
    ev(22, 6, 3, "9:30", home="C L.B.FOUL (P2.T3)", p1=4),
    ev(23, 3, 11, "9:30", vis="B Free Throw 1 of 2 (7 PTS)", score="7 - 4", p1=5),      # FT not tied to home chance
    ev(24, 3, 12, "9:30", vis="MISS B Free Throw 2 of 2", p1=5),
    ev(25, 4, 0, "9:29", home="C REBOUND (Off:0 Def:1)", p1=4),
    ev(26, 13, 0, "0:00"),
]


@pytest.fixture()
def game(tmp_path):
    path = tmp_path / "g.csv"
    pd.DataFrame(GAME, columns=COLS).to_csv(path, index=False)
    return load_game(path)


def test_rules_on_small_game(game):
    df, info = game
    assert (info["home_id"], info["visitor_id"]) == (HOME, VIS)
    assert (info["final_visitor"], info["final_home"]) == (7, 4)
    b = ChanceBuilder(df, info).build()
    t = b.table()
    # team totals: chance points + technical FT = final score
    pts = t.groupby("side").points.sum()
    assert pts["home"] + b.nonposs["home"] == 4
    assert pts["visitor"] + b.nonposs["visitor"] == 7
    assert b.nonposs == {"home": 1, "visitor": 0}
    assert b.misattributed == {"home": 0, "visitor": 0}

    rows = t.to_dict("records")
    first = rows[0]
    assert first["side"] == "home" and first["start_type"] == "start_of_period" and first["outcome"] == "FG2_made"
    miss3 = rows[1]
    assert miss3["side"] == "visitor" and miss3["start_type"] == "after_made_basket" and miss3["outcome"] == "FG3_miss"
    and1 = rows[2]
    assert and1["start_type"] == "after_offensive_rebound" and and1["and_one"] and and1["points"] == 4
    assert and1["outcome"] == "FG3_made" and and1["end_eventnum"] == 8
    assert and1["pbp_possession"] == miss3["pbp_possession"]
    home_miss = rows[3]
    assert home_miss["start_type"] == "after_free_throw" and home_miss["outcome"] == "FG2_miss"
    tov = rows[4]
    assert tov["side"] == "visitor" and tov["start_type"] == "after_defensive_rebound"
    assert tov["outcome"] == "turnover" and tov["steal"]
    fouled = rows[5]
    assert fouled["side"] == "home" and fouled["start_type"] == "after_turnover" and fouled["outcome"] == "fouled"
    assert fouled["points"] == 1 and fouled["score_margin_start"] == -2   # home 2, visitor 4
    assert b.diag["ignored_deadball_rebounds"] == 1
    assert b.diag["and_one"] == 1


def test_score_margin_and_foul_change(game):
    df, info = game
    t = ChanceBuilder(df, info).build().table()
    rows = t.to_dict("records")
    # chance after the and-one: home trails 2-4
    assert rows[3]["score_margin_start"] == -2
    # visitor shoots after a home loose-ball foul: a visitor chance after_free_throw holds the FTs
    vis_ft = [r for r in rows if r["side"] == "visitor" and r["points"] == 2]
    assert len(vis_ft) == 1 and vis_ft[0]["start_type"] == "after_free_throw"
    # home has the ball (after visitor FTs), home fouls in the penalty: home chance closes foul_change,
    # visitor chance holds the FT trip and ends at the missed last FT, home DREB starts the next chance
    change = [r for r in rows if r["outcome"] == "foul_change"]
    assert len(change) == 1 and change[0]["side"] == "home"
    last = rows[-1]
    assert last["side"] == "home" and last["start_type"] == "after_defensive_rebound"
    assert last["outcome"] == "end_of_period"


def test_ending_event_window(game):
    df, _ = game
    run = pd.Series({"game_clock_end": 668.5, "event_ids": "4;5;6", "quarter": 1})   # 11:10 = 670 s
    e = find_ending_event(df, run)
    assert e is not None and int(e.EVENTNUM) == 5           # made FG outranks the foul at the same clock
    run2 = pd.Series({"game_clock_end": 672.0, "event_ids": "5", "quarter": 1})        # 670 - 672 = -2 < -1
    assert find_ending_event(df, run2) is None
    run3 = pd.Series({"game_clock_end": 668.5, "event_ids": "5", "quarter": 2})
    assert find_ending_event(df, run3) is None


def test_join_v2_clock_only(game):
    """Amendment 2: no EVENTNUM; window [-2.8, 1.4]; one chance -> ending, actor gives the offense team."""
    df, info = game
    df["chance"] = ChanceBuilder(df, info).build().chance_of_row
    w = (-2.8, 1.4)
    run = pd.Series({"game_clock_end": 669.5, "quarter": 1, "event_ids": "999"})   # 11:10 = 670 s, ids ignored
    m = find_ending_v2(df, run, w)
    assert m["match"] == "ending" and int(m["event"].EVENTNUM) == 5 and m["offense"] == "visitor"
    assert find_ending_v2(df, pd.Series({"game_clock_end": 668.5, "quarter": 1}), w)["match"] == "unmatched"  # +1.5
    assert find_ending_v2(df, pd.Series({"game_clock_end": 669.5, "quarter": 2}), w)["match"] == "unmatched"
    # technical FT at 10:00 is never a candidate; the T.FOUL there gives no offense team -> ending, offense unknown
    m = find_ending_v2(df, pd.Series({"game_clock_end": 600.5, "quarter": 1}), w)
    assert m["match"] in ("ending", "unmatched") and m["offense"] is None


def _ev(**k):
    base = {"PERIOD": 1, "EVENTMSGACTIONTYPE": 1, "ft_kind": "", "jump_side": None, "EVENTNUM": 0}
    return {**base, **k}


def test_join_v2_ambiguous_and_actor_rules():
    rows = [
        _ev(EVENTMSGTYPE=1, clock=100.0, chance=0, side="home", row=0),
        _ev(EVENTMSGTYPE=5, clock=99.0, chance=1, side="visitor", row=1),
    ]
    df = pd.DataFrame(rows)
    run = pd.Series({"game_clock_end": 100.5, "quarter": 1})
    assert find_ending_v2(df, run, (-2.8, 1.4))["match"] == "ambiguous_match"     # two chances, no pick
    # same chance, conflicting actor teams -> ambiguous
    df2 = df.assign(chance=0)
    assert find_ending_v2(df2, run, (-2.8, 1.4))["match"] == "ambiguous_match"
    r = lambda t, a, side, **k: pd.Series(_ev(EVENTMSGTYPE=t, EVENTMSGACTIONTYPE=a, side=side, **k))
    assert offense_from_actor(r(6, 2, "home")) == "visitor"        # shooting foul by defense
    assert offense_from_actor(r(6, 26, "home")) == "home"          # offensive charge
    assert offense_from_actor(r(6, 3, "home")) is None             # loose ball: unknown
    assert offense_from_actor(r(7, 2, "home")) == "visitor"        # defensive goaltending
    assert offense_from_actor(r(3, 16, "home", ft_kind="tech")) is None
    assert offense_from_actor(r(10, 0, "home", jump_side="visitor")) == "visitor"
    assert offense_from_actor(r(9, 1, "home")) is None
