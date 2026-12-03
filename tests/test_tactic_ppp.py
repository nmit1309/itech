"""3d-1: cross-fitting folds (two required checks) and PPP statistics."""

import numpy as np
import pandas as pd
import pytest

from smartcoach.evaluation import tactic_ppp as tp


def _toy(n_games=10, per_game=8):
    games = np.repeat([f"g{i:02d}" for i in range(n_games)], per_game)
    ids = np.array([f"{g}_{j}" for j, g in enumerate(games)])
    return ids, games


def test_folds_fixed_and_independent_of_seed():
    _, games = _toy()
    a, b = tp.game_folds(games), tp.game_folds(games)
    assert a == b and set(a.values()) == set(range(5))


def test_no_excluded_id_in_fit_and_no_game_overlap():
    ids, games = _toy()
    folds = tp.game_folds(games)
    fold_of_row = np.array([folds[g] for g in games])
    excluded = set(ids[::7])
    keep = np.array([i not in excluded for i in ids])
    labeled = np.ones(len(ids), bool)
    for k in range(5):
        idx = tp.fold_indices(fold_of_row, k, keep, labeled)
        tp.check_fold(idx, ids, games, excluded)          # test 1 and test 2
        fit = np.concatenate([idx["train"], idx["val"]])
        assert not set(ids[fit]) & excluded
        assert not set(games[fit]) & set(games[idx["predict"]])
        # excluded rows of the predicted fold still get a prediction
        assert set(np.where(fold_of_row == k)[0]) == set(idx["predict"])


def test_check_fold_catches_leaks():
    ids, games = _toy()
    folds = tp.game_folds(games)
    fold_of_row = np.array([folds[g] for g in games])
    idx = tp.fold_indices(fold_of_row, 0, np.ones(len(ids), bool), np.ones(len(ids), bool))
    with pytest.raises(AssertionError):
        tp.check_fold(idx, ids, games, {ids[idx["train"][0]]})
    bad = dict(idx, train=np.concatenate([idx["train"], idx["predict"][:1]]))
    with pytest.raises(AssertionError):
        tp.check_fold(bad, ids, games, set())


def test_forced_tactic_ignores_ambiguous():
    names = ["pick_and_roll", "isolation", "motion_offense", "fast_break", "ambiguous"]
    p = np.array([[0.1, 0.05, 0.15, 0.1, 0.6]])
    tac, conf, p4 = tp.forced_tactic(p, names)
    assert tac[0] == "motion_offense" and conf[0] == pytest.approx(0.375)
    assert p4.sum() == pytest.approx(1.0)


def test_holm():
    adj = tp.holm([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.5])


def test_ols_cluster_recovers_coefficients():
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({"t": rng.choice(["a", "b", "c"], n), "x": rng.normal(size=n),
                       "g": rng.integers(0, 40, n).astype(str)})
    y = 1.0 + 0.5 * (df.t == "b") - 0.3 * (df.t == "c") + 0.2 * df.x + rng.normal(0, 0.1, n)
    X, names = tp.design(df, [("t", "cat", "a"), ("x", "num", None)])
    beta, se = tp.ols_cluster(y.to_numpy(), X, df.g.to_numpy())
    assert names == ["intercept", "t[b]", "t[c]", "x"]
    assert np.allclose(beta, [1.0, 0.5, -0.3, 0.2], atol=0.02)
    assert (se > 0).all()


def test_level_stats_difference_and_min_n():
    rng = np.random.default_rng(1)
    rows = []
    for g in range(20):
        for t, mu in [("pick_and_roll", 1.2), ("isolation", 0.8), ("motion_offense", 1.0)]:
            for _ in range(10):
                rows.append({"game_id": f"g{g}", "tactic": t, "points": mu + rng.normal(0, 0.1)})
    rows += [{"game_id": "g0", "tactic": "fast_break", "points": 2.0}] * 5
    df = pd.DataFrame(rows)
    draws = tp.game_draws(df.game_id.unique(), 500, 3)
    tac, pairs = tp.level_stats(df, "tactic", draws, min_n=30)
    pr = pairs.set_index(["tactic_a", "tactic_b"])
    r = pr.loc[("pick_and_roll", "isolation")]
    assert r.tested and r["diff"] == pytest.approx(0.4, abs=0.02) and r.ci_excludes_0
    assert not pr.loc[("pick_and_roll", "fast_break")].tested
    assert pr.loc[("pick_and_roll", "fast_break")].p == 1.0
