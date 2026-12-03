"""3d-2 context usage: fake-data tests (no real data, no hand label)."""

import numpy as np
import pandas as pd
import pytest

from smartcoach.evaluation import context_usage as cu


def _tl():
    # period, clock, visitor, home (file order)
    return pd.DataFrame({"period": [1, 1, 1, 2, 2], "clock": [700.0, 431.0, 431.0, 600.0, 10.0],
                         "visitor": [2, 2, 3, 5, 5], "home": [0, 1, 1, 4, 6]})


def test_score_at_ceil_and_same_second():
    tl = _tl()
    # clock 430.2 -> ceil 431: both rows at 431 are included (FT in the same second)
    assert cu.score_at(tl, 1, 430.2) == (3, 1)
    # clock 431.4 -> ceil 432: rows at 431 happen later, excluded
    assert cu.score_at(tl, 1, 431.4) == (2, 0)
    # start of period 1: nothing yet
    assert cu.score_at(tl, 1, 720.0) == (0, 0)
    # period 2 start carries period 1
    assert cu.score_at(tl, 2, 720.0) == (3, 1)
    assert cu.score_at(tl, 2, 0.0) == (5, 6)


def test_margins_side_and_shift():
    tl = _tl()
    m = cu.margins(tl, [1, 1], [430.2, 430.2], [True, False])
    assert list(m) == [-2, 2]
    # +2 s is earlier in game time -> before the 431 rows
    assert list(cu.margins(tl, [1], [430.2], [False], shift=2.0)) == [2]
    # clipped to the period length
    assert list(cu.margins(tl, [2], [719.5], [True], shift=2.0)) == [-2]


def test_margin_cell_bounds_and_clutch():
    assert [cu.margin_cell(x) for x in [-6, -5, 0, 5, 6]] == ["trail_gt5", "within5", "within5", "within5", "lead_gt5"]
    q = pd.Series([4, 5, 3, 4]); c = pd.Series([300.0, 10.0, 100.0, 301.0]); m = pd.Series([5.0, -5.0, 0.0, 0.0])
    assert cu.clutch(q, c, m).tolist() == [True, True, False, False]


def test_tier_a_cells():
    c = pd.Series([361.0, 360.0, 120.0, 119.9])
    assert cu.time_left_cell(c).tolist() == ["gt6", "m2_6", "m2_6", "lt2"]
    assert cu.quarter_cell(pd.Series([1, 4, 5, 6])).tolist() == ["q1", "q4", "ot", "ot"]
    s = cu.shot_clock_cell(pd.Series([24.0, 19.9, np.nan]))
    assert s.tolist()[:2] == ["ge20", "lt20"] and s.iloc[2] is None


def test_boot_shares_by_game():
    gidx = np.array([0, 0, 1, 1, 1])
    vals = np.array([[1, 0], [0, 1], [1, 0], [1, 0], [0, 1]], float)
    s, n = cu.per_game_sums(gidx, np.ones(5, bool), vals, 2)
    w = np.array([[1, 1], [2, 0], [0, 2]])
    b = cu.boot_shares(s, n, w)
    assert np.allclose(b[:, 0], [3 / 5, 1 / 2, 2 / 3])


def test_holm_step_down():
    rng = np.random.default_rng(0)
    strong = rng.normal(0.2, 0.01, 2000)
    null = rng.normal(0.0, 0.05, 2000)
    p = [cu.boot_p(strong), cu.boot_p(null), 1.0]
    h = cu.holm_ci(p, [strong, null, None])
    assert h[0]["holm_excludes_0"] and h[0]["rank"] == 1
    assert not h[1]["holm_excludes_0"] and not h[2]["holm_excludes_0"]
    # step-down: a later rank never holds after a failure
    h2 = cu.holm_ci([0.5, 0.0005], [null, strong + 0])
    assert h2[1]["holm_excludes_0"] and not h2[0]["holm_excludes_0"]


def test_invert_correction():
    true_pi = np.array([0.4, 0.1, 0.3, 0.2])
    conf = np.array([[8, 1, 1, 0], [2, 6, 1, 1], [1, 0, 8, 1], [1, 0, 1, 8]], float)
    m = conf / conf.sum(1, keepdims=True)
    q = m.T @ true_pi
    assert np.allclose(cu.invert_correction(conf, q), true_pi)
    assert cu.confusion_forced(["isolation", "isolation"], ["pick_and_roll", "isolation"])[1].tolist() == [1, 1, 0, 0]
