import numpy as np

from .confusion_matrix import confusion_matrix


def precision_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    zero_division: float = 0.0,
) -> float:
    """TP / (TP + FP)."""
    _, fp, _, tp = confusion_matrix(y_true, y_pred).ravel()
    denom = tp + fp
    return float(tp / denom) if denom > 0 else float(zero_division)
