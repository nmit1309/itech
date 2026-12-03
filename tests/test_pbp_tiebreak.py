"""3d join_v3 tie-break (prereg v1.4) on fake data: clear pick, kept when the margin is small, other runs untouched."""

import math

import numpy as np
import pandas as pd
import pytest

from smartcoach.data import pbp_tiebreak as TB


def cand(rows):
    """rows: (chance, EVENTMSGTYPE, PERSON1TYPE, dist). FG made (type 1) -> actor's team."""
    return pd.DataFrame([{"chance": c, "EVENTMSGTYPE": t, "EVENTMSGACTIONTYPE": 1, "PERSON1TYPE": p, "PERSON3TYPE": 0,
                          "side": {4: "home", 5: "visitor"}[p], "ft_kind": None, "jump_side": None,
                          "EVENTNUM": k, "row": k, "clock": 10.0, "dist": d}
                         for k, (c, t, p, d) in enumerate(rows)])


def test_clear_pick():
    c = cand([(1, 1, 4, 12.0), (2, 1, 5, 2.0)])   # chance 2 (visitor) is much closer
    r = TB.tiebreak_v3(c, d_max=8.0, margin=1.5)
    assert r["resolved"] and r["chance"] == 2 and r["offense"] == "visitor"
    assert r["d1"] == 2.0 and r["d2"] == 12.0 and int(r["event"].EVENTNUM) == 1


def test_small_margin_keeps_ambiguous():
    c = cand([(1, 1, 4, 2.5), (2, 1, 5, 2.0)])
    r = TB.tiebreak_v3(c, d_max=8.0, margin=1.5)
    assert not r["resolved"] and r["reason"] == "margin"


def test_too_far_and_missing_player():
    assert TB.tiebreak_v3(cand([(1, 1, 4, 20.0), (2, 1, 5, 30.0)]), 8.0, 1.5)["reason"] == "too_far"
    r = TB.tiebreak_v3(cand([(1, 1, 4, 1.0), (2, 1, 5, math.nan)]), 8.0, 1.5)
    assert not r["resolved"] and r["reason"] == "player_missing"


def test_same_chance_team_conflict():
    # one chance, home FG close, visitor FG far: competitor is the visitor event (same chance, other known team)
    r = TB.tiebreak_v3(cand([(3, 1, 4, 1.0), (3, 1, 5, 9.0)]), 8.0, 1.5)
    assert r["resolved"] and r["chance"] == 3 and r["offense"] == "home"
    r = TB.tiebreak_v3(cand([(3, 1, 4, 1.0), (3, 1, 5, 1.5)]), 8.0, 1.5)
    assert r["reason"] == "margin"


def test_frame_distances():
    ids = np.array([11, 12, -1])
    xy = np.array([[0.0, 0.0], [3.0, 4.0], [np.nan, np.nan]])
    d = TB.frame_distances(ids, xy, np.array([0.0, 0.0, 5.0]))
    assert d == {11: 0.0, 12: 5.0}
    assert TB.top_gap(d) == 5.0
    assert TB.frame_distances(ids, xy, np.array([np.nan, np.nan, np.nan])) == {}
    ev = pd.Series({"PLAYER1_ID": 1610612737})   # team id: not tracked
    assert math.isnan(TB.actor_distance(ev, d))


def test_apply_touches_only_ambiguous_runs():
    runs = pd.DataFrame({"possession_id": ["a", "b", "c"], "match": ["ending", "ambiguous_match", "unmatched"],
                         "chance": [5.0, np.nan, np.nan], "offense_pbp": ["home", None, None]})
    out = TB.apply_resolutions(runs, {"b": {"match": "ending", "tiebreak": True, "chance": 7, "offense_pbp": "visitor"}})
    assert list(out.match) == ["ending", "ending", "unmatched"]
    assert list(out.match_v2) == ["ending", "ambiguous_match", "unmatched"]
    assert list(out.tiebreak) == [False, True, False]
    assert out.loc[0, "chance"] == 5.0 and out.loc[0, "offense_pbp"] == "home"
    assert out.loc[2].isna()[["chance"]].all()
    with pytest.raises(ValueError):
        TB.apply_resolutions(runs, {"a": {"match": "ending"}})
    with pytest.raises(ValueError):
        TB.apply_resolutions(runs, {"c": {"match": "ending"}})


def test_calibrate_rounding_and_condition():
    cal = TB.calibrate(np.arange(1, 11, dtype=float), np.array([1.0, 2.04, 3.0]))
    assert cal["d_max_ft"] == 9.1 and cal["margin_ft"] == 2.0   # p90 of 1..10 = 9.1
    assert TB.condition({"n": 99, "accuracy": 1.0}) == "n_too_small"
    assert TB.condition({"n": 150, "accuracy": 0.89}) == "accuracy_below"
    assert TB.condition({"n": 150, "accuracy": 0.95}) is None
