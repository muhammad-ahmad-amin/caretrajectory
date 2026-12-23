import numpy as np


def brier_score_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error between predicted probabilities and binary labels."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    if len(yt) == 0:
        return 0.0
    return float(np.mean((yp - yt) ** 2))
