"""3d-2 supplement helpers, fake data only (no hand label, no real run)."""

import numpy as np
import pandas as pd

from smartcoach.evaluation import context_supplement as cs
from smartcoach.evaluation.context_usage import invert_correction


def test_overlap_class():
    feats = ["ball_speed_mean", "shot_clock"]
    det = {"shot_clock_start": ["shot_clock"], "quarter": ["period"]}
    assert cs.overlap_class("ball_speed_mean", feats, det) == "feature"
    assert cs.overlap_class("shot_clock_start", feats, det) == "transform"
    assert cs.overlap_class("quarter", feats, det) == "none"


def test_condition_identity_and_correction_identity():
    c = np.diag([10, 20, 30, 40])
    assert np.isclose(cs.condition_numbers(c)["cond_row_normalised"], 1.0)
    q = np.array([0.1, 0.2, 0.3, 0.4])
    draws = cs.resample_confusion(c, 50, 0)
    assert (draws.sum(axis=2) == np.array([10, 20, 30, 40])).all()
    tab = cs.correction_summary(c, q, draws, np.repeat(q[None], 50, axis=0))
    assert np.allclose(tab["corrected"], q)
    assert np.allclose(tab["ci_both_lo"], q) and np.allclose(tab["ci_both_hi"], q)
    assert not tab["negative_point"].any()


def test_corrected_draws_skips_empty_row():
    c = np.array([[[5, 0], [0, 5]], [[0, 0], [0, 5]]], float)
    q = np.array([[0.5, 0.5], [0.5, 0.5]])
    out = cs.corrected_draws(c, q)
    assert np.allclose(out[0], [0.5, 0.5]) and np.isnan(out[1]).all()


def test_correction_negative_kept():
    c = np.array([[8, 2], [2, 8]], float)
    pi = invert_correction(c, np.array([0.1, 0.9]))
    assert pi[0] < 0  # kept, not clipped
    tab = cs.correction_summary(c, np.array([0.1, 0.9]), cs.resample_confusion(c, 20, 1),
                                np.repeat(np.array([[0.1, 0.9]]), 20, axis=0), classes=["a", "b"])
    assert bool(tab.loc[0, "negative_point"])


def test_team_spearman_boot_point_and_nan():
    teams = ["A", "B", "C"]
    gidx = np.array([0, 0, 1, 1, 2, 2])
    team_of_row = np.array(["A", "B", "C", "A", "B", "C"])
    vals = np.array([[1.0], [0.0], [0.5], [1.0], [0.0], [0.5]])
    s, c = cs.team_game_sums(teams, gidx, team_of_row, vals, 3)
    w = np.ones((1, 3), int)
    rho = cs.team_spearman_boot({"A": 1, "B": -1}, teams, s, c, 0, w)
    assert np.isclose(rho[0], 1.0)
    w0 = np.array([[3, 0, 0]])  # team C absent -> nan
    assert np.isnan(cs.team_spearman_boot({"A": 1, "B": -1}, teams, s, c, 0, w0)[0])


def test_interpret_and_buzzer_and_holm_level():
    assert cs.interpret_n(3) == "không đủ để diễn giải"
    assert cs.interpret_n(5) is None
    assert cs.cut_by_period_end(pd.Series([0.0, 1.0, 1.01, 300.0])).tolist() == [True, True, False, False]
    assert np.isclose(cs.holm_level(1, 8), 1 - 0.05 / 8)


def test_global_table_and_crosstab():
    t = cs.global_share_table(np.ones(4) / 4, np.ones(4) / 4, np.ones(4) / 4, np.array([1, 1, 2, 0]),
                              np.array([2, 1, 1, 0]))
    assert np.isclose(t["human_e_main"].sum(), 1) and t.loc[2, "human_e_main"] == 0.5
    x = cs.weak_by_forced(["ambiguous", "isolation", "ambiguous"], ["pick_and_roll", "isolation", "pick_and_roll"])
    assert x.loc["ambiguous", "pick_and_roll"] == 2 and x.shape == (5, 4)


def test_spearman_table():
    ctx = pd.DataFrame({"c": [1, 2, 3, 4.0]})
    f = pd.DataFrame({"f": [2, 4, 6, 8.0], "g": [4, 3, 2, 1.0]})
    sp = cs.spearman_table(ctx, f).set_index("feature")["spearman"]
    assert np.isclose(sp["f"], 1) and np.isclose(sp["g"], -1)
