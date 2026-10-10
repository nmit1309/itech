"""Basic tests for SmartCoach schema and imports."""

import numpy as np
import pytest
from smartcoach.schema import (
    Context, LabelSource, Possession, PredictionResult,
    TacticRecommendation, TACTIC_CLASSES
)


def test_import_smartcoach():
    """Test that smartcoach package can be imported."""
    import smartcoach
    assert smartcoach.__version__ == "0.1.0"


def test_label_source_enum():
    """Test LabelSource enum."""
    assert LabelSource.weak == "weak"
    assert LabelSource.manual == "manual"
    assert LabelSource.synthetic == "synthetic"


def test_context_creation():
    """Test Context model creation and validation."""
    context = Context(
        shot_clock=12.5,
        score_diff=5,
        quarter=2,
        game_clock_sec=1200.0
    )
    assert context.shot_clock == 12.5
    assert context.score_diff == 5
    assert context.quarter == 2
    assert context.game_clock_sec == 1200.0


def test_context_validation():
    """Test Context validation."""
    # Test invalid shot clock
    with pytest.raises(ValueError):
        Context(shot_clock=25.0, score_diff=0, quarter=1)

    # Test invalid quarter
    with pytest.raises(ValueError):
        Context(shot_clock=12.0, score_diff=0, quarter=0)


def test_possession_creation():
    """Test Possession model creation."""
    # Create sample trajectory data
    T = 10  # 10 frames
    trajectory = np.random.rand(T, 11, 2).astype(np.float32) * 100  # Random positions

    possession = Possession(
        possession_id="poss_001",
        game_id="game_001",
        trajectory=trajectory,
        label="pick_and_roll",
        label_source=LabelSource.synthetic
    )

    assert possession.possession_id == "poss_001"
    assert possession.game_id == "game_001"
    assert possession.label == "pick_and_roll"
    assert possession.label_source == LabelSource.synthetic
    assert possession.trajectory.shape == (T, 11, 2)


def test_possession_validation():
    """Test Possession validation."""
    T = 5
    trajectory = np.random.rand(T, 11, 2).astype(np.float32)

    # Test invalid label
    with pytest.raises(ValueError):
        Possession(
            possession_id="poss_001",
            game_id="game_001",
            trajectory=trajectory,
            label="invalid_label"
        )

    # Test wrong trajectory shape
    with pytest.raises(ValueError):
        Possession(
            possession_id="poss_001",
            game_id="game_001",
            trajectory=np.random.rand(T, 10, 2),  # Wrong number of entities
            label="pick_and_roll"
        )

    # Test NaN values
    trajectory_with_nan = np.random.rand(T, 11, 2).astype(np.float32)
    trajectory_with_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        Possession(
            possession_id="poss_001",
            game_id="game_001",
            trajectory=trajectory_with_nan,
            label="pick_and_roll"
        )


def test_prediction_result():
    """Test PredictionResult model."""
    pred_result = PredictionResult(
        probabilities={
            "pick_and_roll": 0.1,
            "isolation": 0.2,
            "motion_offense": 0.5,
            "fast_break": 0.2
        },
        top1="motion_offense",
        confidence=0.5,
        model_name="test_model",
        is_synthetic_model=True
    )

    assert pred_result.top1 == "motion_offense"
    assert pred_result.confidence == 0.5
    assert pred_result.model_name == "test_model"
    assert pred_result.is_synthetic_model is True

    # Test probabilities sum to 1
    assert np.isclose(sum(pred_result.probabilities.values()), 1.0)


def test_prediction_result_validation():
    """Test PredictionResult validation."""
    # Test invalid probabilities sum
    with pytest.raises(ValueError):
        PredictionResult(
            probabilities={
                "pick_and_roll": 0.5,
                "isolation": 0.3,
                "motion_offense": 0.1,
                "fast_break": 0.2  # Sums to 1.1
            },
            top1="pick_and_roll",
            confidence=0.5,
            model_name="test_model",
            is_synthetic_model=False
        )

    # Test missing tactic class
    with pytest.raises(ValueError):
        PredictionResult(
            probabilities={
                "pick_and_roll": 0.25,
                "isolation": 0.25,
                "motion_offense": 0.5  # Missing fast_break
            },
            top1="motion_offense",
            confidence=0.5,
            model_name="test_model",
            is_synthetic_model=False
        )

    # Test invalid top1
    with pytest.raises(ValueError):
        PredictionResult(
            probabilities={
                "pick_and_roll": 0.25,
                "isolation": 0.25,
                "motion_offense": 0.25,
                "fast_break": 0.25
            },
            top1="invalid_tactic",
            confidence=0.25,
            model_name="test_model",
            is_synthetic_model=False
        )


def test_tactic_recommendation():
    """Test TacticRecommendation model (Phase 4 foundation)."""
    rec = TacticRecommendation(
        tactic="isolation",
        score=0.8,
        reasons=["Low shot clock", "Score difference favors isolation"]
    )

    assert rec.tactic == "isolation"
    assert rec.score == 0.8
    assert len(rec.reasons) == 2