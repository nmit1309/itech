"""XGBoost trên đặc trưng theo possession."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score

from smartcoach.schema import TACTIC_CLASSES

NUM_CLASSES = len(TACTIC_CLASSES)
SELECTION_SET = "val_shuffled"


def _classification_metrics(
    predictions: np.ndarray, data: xgb.DMatrix, num_classes: int = NUM_CLASSES
) -> List[Tuple[str, float]]:
    """Custom metric của xgboost: macro-F1 trên đủ các lớp, giống training/metrics.py."""
    y_true = data.get_label().astype(int)
    y_pred = predictions.argmax(axis=1)
    macro_f1 = f1_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0)
    return [("accuracy", float(accuracy_score(y_true, y_pred))), ("macro_f1", float(macro_f1))]


class XGBoostModel:
    """Boosting nhiều lớp; early stopping và chọn vòng tốt nhất chỉ theo val macro-F1 trên bản xáo."""

    def __init__(
        self,
        n_estimators: int,
        early_stopping_rounds: int,
        learning_rate: float,
        max_depth: int,
        subsample: float,
        colsample_bytree: float,
        reg_lambda: float,
        n_jobs: int,
        seed: int,
        num_classes: int = NUM_CLASSES,
    ):
        self.num_classes = num_classes
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.params = {
            "objective": "multi:softprob",
            "num_class": num_classes,
            "eval_metric": "mlogloss",
            "eta": learning_rate,
            "max_depth": max_depth,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "lambda": reg_lambda,
            "nthread": n_jobs,
            "seed": seed,
        }
        self.history: Optional[List[Dict[str, float]]] = None
        self.best_epoch = 0
        self.early_stopped = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_val_shuffled: np.ndarray,
    ) -> "XGBoostModel":
        results: Dict[str, Dict[str, List[float]]] = {}
        stopper = xgb.callback.EarlyStopping(
            rounds=self.early_stopping_rounds,
            metric_name="macro_f1",
            data_name=SELECTION_SET,
            maximize=True,
            save_best=True,
        )
        self.booster = xgb.train(
            self.params,
            xgb.DMatrix(X, label=y, weight=sample_weight),
            num_boost_round=self.n_estimators,
            evals=[
                (xgb.DMatrix(X, label=y, weight=sample_weight), "train"),
                (xgb.DMatrix(X_val, label=y_val), "val"),
                (xgb.DMatrix(X_val_shuffled, label=y_val), SELECTION_SET),
            ],
            custom_metric=lambda p, d: _classification_metrics(p, d, self.num_classes),
            callbacks=[stopper],
            evals_result=results,
            verbose_eval=False,
        )
        rounds = len(results["train"]["mlogloss"])
        self.history = [
            {
                "epoch": i + 1,
                "train_loss": results["train"]["mlogloss"][i],
                "val_loss": results["val"]["mlogloss"][i],
                "val_acc": results["val"]["accuracy"][i],
                "val_macro_f1": results["val"]["macro_f1"][i],
                "val_acc_shuffled": results[SELECTION_SET]["accuracy"][i],
                "val_macro_f1_shuffled": results[SELECTION_SET]["macro_f1"][i],
            }
            for i in range(rounds)
        ]
        self.best_epoch = self.booster.best_iteration + 1
        self.early_stopped = rounds < self.n_estimators
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.booster.predict(xgb.DMatrix(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def num_parameters(self) -> Optional[int]:
        """XGBoost không có tham số theo nghĩa của torch; trả về None và báo số cây ở bảng so sánh."""
        return None
