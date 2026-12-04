"""3d join_v4 (prereg v1.5, fourth and last join) on fake data: earliest closing event, re-centred window, no widening."""

from types import SimpleNamespace

import pandas as pd
import pytest

from smartcoach.data import pbp_join4 as J4

TYPES = [1, 2, 5, 6, 3, 7, 9, 10, 13]
WINDOW = (-2.8, 1.4)


def events(rows):
    """rows: (EVENTNUM, chance, EVENTMSGTYPE, action, side, clock). Period 1, file row = list order."""
    return pd.DataFrame([{"EVENTNUM": n, "chance": c, "EVENTMSGTYPE": t, "EVENTMSGACTIONTYPE": a, "side": s,
                          "clock": clk, "PERIOD": 1, "ft_kind": "normal" if t == 3 else "", "is3": False,
                          "desc": "", "jump_side": None, "row": k}
                         for k, (n, c, t, a, s, clk) in enumerate(rows)])


def run(end=100.0):
    return SimpleNamespace(quarter=1, game_clock_end=end, game_clock_start=end + 10)


def test_ambiguous_made_fg_then_timeout_picks_first_chance():
    # A1: made FG closes chance 7 (home); timeout opens chance 8 (visitor) and is NOT chance 8's closing event
    ev = events([(10, 7, 1, 1, "home", 99.5), (11, 8, 9, 1, "visitor", 99.0), (14, 8, 2, 1, "visitor", 80.0)])
    end_ev = {7: 10, 8: 14}
    r = J4.join4_run(ev, run(), "ambiguous_match", WINDOW, TYPES, end_ev, shift=0.0)
    assert r["match"] == "ending" and r["rule"] == "i_earliest_closing"
    assert r["chance"] == 7 and int(r["event"].EVENTNUM) == 10 and r["offense"] == "home"


def test_ambiguous_two_closing_events_earliest_in_time_wins():
    # A2: missed FG (chance 3) then putback miss (chance 4, same team) 1.5 s later: the earlier one (larger clock) wins
    ev = events([(20, 3, 2, 1, "home", 100.0), (22, 4, 2, 1, "home", 98.5)])
    r = J4.join4_run(ev, run(), "ambiguous_match", WINDOW, TYPES, {3: 20, 4: 22}, shift=0.0)
    assert r["chance"] == 3 and int(r["event"].EVENTNUM) == 20
    # same clock -> smallest file row
    ev = events([(30, 5, 2, 1, "home", 100.0), (31, 6, 5, 1, "visitor", 100.0)])
    r = J4.join4_run(ev, run(), "ambiguous_match", WINDOW, TYPES, {5: 30, 6: 31}, shift=0.0)
    assert r["chance"] == 5


def test_ambiguous_without_closing_candidate_stays():
    ev = events([(40, 1, 6, 1, "home", 100.0), (41, 2, 9, 1, "visitor", 99.5)])
    r = J4.join4_run(ev, run(), "ambiguous_match", WINDOW, TYPES, {1: 39, 2: 45}, shift=0.0)
    assert r["match"] == "ambiguous_match" and r["chance"] is None


def test_single_chance_team_conflict_uses_earliest_closing():
    # A0: one chance, personal foul by home (-> visitor has the ball) and missed FG by home: conflict -> earliest
    # closing event (the FG, which closes the chance), offense = its actor
    ev = events([(50, 9, 6, 1, "home", 100.5), (51, 9, 2, 1, "home", 100.0)])
    r = J4.join4_run(ev, run(), "ambiguous_match", WINDOW, TYPES, {9: 51}, shift=0.0)
    assert r["rule"] == "i_earliest_closing" and int(r["event"].EVENTNUM) == 51 and r["offense"] == "home"


def test_unknown_actor_team_falls_back_to_other_candidates_of_chance():
    # closing event = timeout (team unknown); another candidate of the same chance gives home
    ev = events([(60, 2, 9, 1, "home", 100.0), (61, 2, 1, 1, "home", 99.0), (62, 3, 2, 1, "visitor", 98.0)])
    r = J4.join4_run(ev, run(), "ambiguous_match", WINDOW, TYPES, {2: 60, 3: 62}, shift=0.0)
    assert r["chance"] == 2 and r["offense"] == "home"


def test_unmatched_recentred_one_chance():
    # event 3.2 s after the run end (diff -3.2): outside [-2.8, 1.4], inside the window shifted by -0.6
    ev = events([(70, 4, 2, 1, "home", 96.8)])
    r0 = J4.join4_run(ev, run(), "unmatched", WINDOW, TYPES, {4: 70}, shift=0.0)
    assert r0["match"] == "unmatched"
    r = J4.join4_run(ev, run(), "unmatched", WINDOW, TYPES, {4: 70}, shift=-0.6)
    assert r["match"] == "ending" and r["rule"] == "ii_recentred_v2_single_chance" and r["chance"] == 4
    assert r["window"] == pytest.approx((-3.4, 0.8))


def test_unmatched_recentred_two_chances_stays_and_no_widening():
    ev = events([(80, 4, 2, 1, "home", 96.8), (81, 5, 5, 1, "visitor", 97.5)])
    r = J4.join4_run(ev, run(), "unmatched", WINDOW, TYPES, {4: 80, 5: 81}, shift=-0.6)
    assert r["match"] == "unmatched" and r["n_chances"] == 2
    # 1.0 s beyond the shifted edge: never found (no widening)
    ev = events([(90, 4, 2, 1, "home", 95.6)])
    assert J4.join4_run(ev, run(), "unmatched", WINDOW, TYPES, {4: 90}, shift=-0.6)["match"] == "unmatched"


def test_technical_ft_and_rows_outside_chances_ignored():
    ev = events([(95, -1, 2, 1, "home", 100.0), (96, 3, 3, 16, "visitor", 100.0)])
    ev.loc[1, "ft_kind"] = "tech"
    r = J4.join4_run(ev, run(), "unmatched", WINDOW, TYPES, {3: 96}, shift=0.0)
    assert r["match"] == "unmatched" and r["n_candidates"] == 1   # tech FT dropped before, row -1 after counting


def test_ending_runs_are_refused_and_shift_table():
    with pytest.raises(ValueError):
        J4.join4_run(events([]), run(), "ending", WINDOW, TYPES, {}, 0.0)
    r2 = pd.DataFrame({"game_id": ["g"] * 4, "quarter": [1, 1, 2, 2], "match": ["ending", "ending", "ending", "unmatched"],
                       "end_clock_diff": [-1.0, -2.0, -0.5, None]})
    gp, g = J4.period_shift(r2)
    assert gp[("g", 1)] == pytest.approx(-1.5 - J4.CENTRE_V2) and gp[("g", 2)] == pytest.approx(-0.5 - J4.CENTRE_V2)
    assert g["g"] == pytest.approx(-1.0 - J4.CENTRE_V2)


def test_g4a_predicate():
    ev = events([(1, 1, 2, 1, "home", 1.0), (2, 1, 6, 2, "home", 1.0), (3, 1, 6, 1, "home", 1.0), (4, 1, 5, 1, "home", 1.0)])
    assert [J4.is_fga_or_shooting(e) for e in ev.itertuples()] == [True, True, False, False]
