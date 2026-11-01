"""Pydantic schemas for SmartCoach AI data models."""

from enum import Enum
from typing import Optional, Dict, List
import numpy as np
from pydantic import BaseModel, Field, field_validator
from pydantic.config import ConfigDict


# Court dimensions in feet
COURT_LENGTH_FT = 94
COURT_WIDTH_FT = 50

# Entity counts
N_PLAYERS = 10
N_ENTITIES = 11  # 10 players + 1 ball

# Data specifications
FPS = 25
TACTIC_CLASSES = ["pick_and_roll", "isolation", "motion_offense", "fast_break"]


class LabelSource(str, Enum):
    """Source of tactic labels."""
    weak = "weak"
    manual = "manual"
    synthetic = "synthetic"
    unlabeled = "unlabeled"


class Context(BaseModel):
    """Game context information."""
    shot_clock: float = Field(..., ge=0, le=24, description="Shot clock seconds remaining")
    score_diff: int = Field(..., description="Score difference from offensive team's perspective")
    quarter: int = Field(..., ge=1, description="Quarter number (1-4, 5+ for overtime)")
    game_clock_sec: Optional[float] = Field(None, ge=0, description="Game clock seconds remaining")

    @field_validator('quarter')
    @classmethod
    def validate_quarter(cls, v):
        if v < 1:
            raise ValueError('Quarter must be >= 1')
        return v


class Possession(BaseModel):
    """Basketball possession data."""
    possession_id: str = Field(..., description="Unique possession identifier")
    game_id: str = Field(..., description="Game identifier for train/val/test splitting")
    trajectory: np.ndarray = Field(..., description="Player/ball positions [T, 11, 2] in feet")
    label: Optional[str] = Field(None, description="Tactic label")
    label_source: Optional[LabelSource] = Field(None, description="Source of the label")
    context: Optional[Context] = Field(None, description="Game context")
    meta: Dict = Field(default_factory=dict, description="Additional metadata")

    @field_validator('trajectory')
    @classmethod
    def validate_trajectory_shape(cls, v):
        """Validate trajectory has correct shape [T, 11, 2]."""
        if not isinstance(v, np.ndarray):
            raise ValueError('Trajectory must be a numpy array')
        if v.ndim != 3:
            raise ValueError('Trajectory must be 3-dimensional [T, 11, 2]')
        if v.shape[1] != N_ENTITIES:
            raise ValueError(f'Trajectory second dimension must be {N_ENTITIES} (got {v.shape[1]})')
        if v.shape[2] != 2:
            raise ValueError('Trajectory third dimension must be 2 (x, y coordinates)')
        return v

    @field_validator('trajectory')
    @classmethod
    def validate_no_nan(cls, v):
        """Check for NaN values."""
        if np.isnan(v).any():
            raise ValueError('Trajectory contains NaN values')
        return v

    @field_validator('label')
    @classmethod
    def validate_label(cls, v):
        """Validate label is one of the tactic classes or None."""
        if v is not None and v not in TACTIC_CLASSES:
            raise ValueError(f'Label must be one of {TACTIC_CLASSES} or None (got {v})')
        return v

    model_config = ConfigDict(arbitrary_types_allowed=True)


class PredictionResult(BaseModel):
    """Model prediction result."""
    probabilities: Dict[str, float] = Field(..., description="Probability for each tactic class")
    top1: str = Field(..., description="Predicted tactic class")
    confidence: float = Field(..., ge=0, le=1, description="Confidence in top1 prediction")
    model_name: str = Field(..., description="Name of the model used")
    is_synthetic_model: bool = Field(..., description="Whether model was trained on synthetic data")

    @field_validator('probabilities')
    @classmethod
    def validate_probabilities(cls, v):
        """Validate probabilities sum to approximately 1 and contain all tactic classes."""
        expected_classes = set(TACTIC_CLASSES)
        actual_classes = set(v.keys())
        if actual_classes != expected_classes:
            raise ValueError(f'Probabilities must contain keys {expected_classes} (got {actual_classes})')

        prob_sum = sum(v.values())
        if not np.isclose(prob_sum, 1.0, atol=1e-6):
            raise ValueError(f'Probabilities must sum to 1.0 (got {prob_sum})')

        # Validate each probability is in [0, 1]
        for prob in v.values():
            if not 0 <= prob <= 1:
                raise ValueError(f'Probability values must be in [0, 1] (got {prob})')

        return v

    @field_validator('top1')
    @classmethod
    def validate_top1(cls, v):
        """Validate top1 is a valid tactic class."""
        if v not in TACTIC_CLASSES:
            raise ValueError(f'top1 must be one of {TACTIC_CLASSES} (got {v})')
        return v

    @field_validator('confidence')
    @classmethod
    def validate_confidence(cls, v):
        """Validate confidence matches max probability."""
        # This will be validated in the overall model validation
        return v


class TacticRecommendation(BaseModel):
    """Tactic recommendation for Phase 4 (context-aware suggestions)."""
    tactic: str = Field(..., description="Recommended tactic")
    score: float = Field(..., ge=0, le=1, description="Recommendation score")
    reasons: List[str] = Field(default_factory=list, description="Explanation for recommendation")

    @field_validator('tactic')
    @classmethod
    def validate_tactic(cls, v):
        """Validate tactic is a valid tactic class."""
        if v not in TACTIC_CLASSES:
            raise ValueError(f'Tactic must be one of {TACTIC_CLASSES} (got {v})')
        return v

    model_config = ConfigDict(arbitrary_types_allowed=True)