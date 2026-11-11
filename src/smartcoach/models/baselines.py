"""Baseline dạng bảng, chỉ để làm mốc: lớp phổ biến nhất và logistic regression."""

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from smartcoach.schema import TACTIC_CLASSES

NUM_CLASSES = len(TACTIC_CLASSES)


class MajorityModel:
    """Luôn đoán lớp phổ biến nhất của train; không dùng class weights, vì chúng làm các lớp ngang nhau."""

    history: Optional[List[Dict[str, float]]] = None
    best_epoch = 1
    early_stopped = False

    def __init__(self, num_classes: int = NUM_CLASSES):
        self.num_classes = num_classes

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, **_val: Any) -> "MajorityModel":
        self.frequencies_ = np.bincount(y, minlength=self.num_classes) / len(y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile(self.frequencies_, (X.shape[0], 1))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def num_parameters(self) -> int:
        return 0


class LogRegModel:
    """Logistic regression trên đặc trưng đã chuẩn hóa theo train."""

    history: Optional[List[Dict[str, float]]] = None
    best_epoch = 1
    early_stopped = False

    def __init__(self, C: float, max_iter: int, num_classes: int = NUM_CLASSES):
        self.num_classes = num_classes
        self.scaler = StandardScaler()
        self.classifier = LogisticRegression(C=C, max_iter=max_iter)

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, **_val: Any) -> "LogRegModel":
        self.classifier.fit(self.scaler.fit_transform(X), y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # Always NUM_CLASSES columns, even if train lacked a class
        probabilities = np.zeros((X.shape[0], self.num_classes))
        probabilities[:, self.classifier.classes_] = self.classifier.predict_proba(self.scaler.transform(X))
        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def num_parameters(self) -> int:
        return int(self.classifier.coef_.size + self.classifier.intercept_.size)
