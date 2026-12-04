"""Pure functions of scripts/shap_m4_analyze.py on small synthetic arrays (no model, no data, no label)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import shap_m4_analyze as sa  # noqa: E402


def test_global_importance_sums_abs_over_outputs():
    sv = np.zeros((2, 3, 2))
    sv[0, 0] = [1.0, -1.0]
    sv[1, 0] = [0.5, 0.5]
    sv[:, 2, 1] = [-2.0, 2.0]
    np.testing.assert_allclose(sa.global_importance(sv), [1.5, 0.0, 2.0])


def test_group_shares_partition_to_one():
    rng = np.random.default_rng(0)
    sv = rng.normal(size=(20, 5, 3))
    a, b = [0, 2], [1, 3, 4]
    assert sa.group_share(sv, a) + sa.group_share(sv, b) == pytest.approx(1.0)
    assert sa.group_share(sv, a, k=1) + sa.group_share(sv, b, k=1) == pytest.approx(1.0)
    assert sa.group_share(sv, []) == 0.0


def test_direction_sign_and_constant():
    x = np.arange(10.0)
    assert sa.direction(x, 2 * x) == pytest.approx(1.0)
    assert sa.direction(x, -x) == pytest.approx(-1.0)
    assert np.isnan(sa.direction(np.ones(10), x))


def test_contrast_difference_and_empty_group():
    prof = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0]])
    g1 = np.array([True, True, False])
    g2 = np.array([False, False, True])
    np.testing.assert_allclose(sa.contrast(prof, g1, g2), [2.0, -2.0])
    assert np.isnan(sa.contrast(prof, g1, np.zeros(3, bool))).all()


def test_stage2_uncertain_features_from_35c():
    unc = sa.stage2_uncertain_features()
    assert unc == sorted(["nearest_player_switches", "ball_path_length", "nearest_player_speed_mean",
                          "ball_longitudinal_displacement", "offense_min_pair_distance_min"])


def test_output_subset_tactic4():
    sv = np.zeros((2, 2, 5))
    sv[:, 0, 4] = 3.0          # ambiguous output only
    sv[:, 1, 0] = -1.0
    np.testing.assert_allclose(sa.global_importance(sv, [0, 1, 2, 3]), [0.0, 1.0])
    np.testing.assert_allclose(sa.global_importance(sv), [3.0, 1.0])
    assert sa.group_share(sv, [1], [0, 1, 2, 3]) == pytest.approx(1.0)
    assert sa.group_share(sv, [1]) == pytest.approx(0.25)
    assert sa.group_share(sv, [0], 4) == pytest.approx(1.0)
