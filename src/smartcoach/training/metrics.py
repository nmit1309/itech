"""Chỉ số phân loại cho SmartCoach AI: Accuracy, Precision/Recall/F1, confusion matrix."""

from typing import Any, Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from smartcoach.schema import TACTIC_CLASSES


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Tính chỉ số theo lớp và macro, trả về dict có thể ghi thẳng ra JSON.

    Danh sách lớp luôn cố định theo class_names. Lớp vắng mặt vẫn có mặt trong kết quả
    (support = 0, chỉ số = 0 nhờ zero_division=0) và vẫn được tính vào trung bình macro.

    Args:
        y_true: nhãn thật (chỉ số lớp).
        y_pred: nhãn dự đoán (chỉ số lớp).
        class_names: tên lớp theo thứ tự chỉ số; mặc định là TACTIC_CLASSES.

    Returns:
        Dict gồm accuracy, macro_precision, macro_recall, macro_f1, per_class,
        class_names và confusion_matrix (hàng = thật, cột = dự đoán).
    """
    names = list(TACTIC_CLASSES if class_names is None else class_names)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics on an empty set")

    labels = list(range(len(names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(names)
        },
        "class_names": names,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
