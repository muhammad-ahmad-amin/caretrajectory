from typing import Tuple

import numpy as np

from .precision_recall_curve import _threshold_counts


def roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (fpr, tpr, thresholds) starting at (0, 0) and ending at (1, 1)."""
    fps, tps, thresholds = _threshold_counts(y_true, y_prob)
    total_pos = float(tps[-1]) if len(tps) > 0 else 0.0
    total_neg = float(fps[-1]) if len(fps) > 0 else 0.0

    tpr = tps / total_pos if total_pos > 0 else np.zeros_like(tps, dtype=np.float64)
    fpr = fps / total_neg if total_neg > 0 else np.zeros_like(fps, dtype=np.float64)

    fpr = np.r_[0.0, fpr]
    tpr = np.r_[0.0, tpr]
    thresholds = np.r_[np.inf, thresholds]
    return fpr, tpr, thresholds


def roc_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Area under the ROC curve using the trapezoidal rule."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    if len(np.unique(yt)) < 2:
        raise ValueError("Only one class present in y_true; ROC AUC is undefined.")
    fpr, tpr, _ = roc_curve(yt, y_prob)
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))
