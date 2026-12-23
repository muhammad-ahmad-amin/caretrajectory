import numpy as np

from .precision import precision_score
from .recall import recall_score


def f1_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    zero_division: float = 0.0,
) -> float:
    """Harmonic mean of precision and recall."""
    p = precision_score(y_true, y_pred, zero_division=0.0)
    r = recall_score(y_true, y_pred, zero_division=0.0)
    denom = p + r
    return float(2.0 * p * r / denom) if denom > 0 else float(zero_division)
