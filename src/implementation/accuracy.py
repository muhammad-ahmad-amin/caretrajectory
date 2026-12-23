import numpy as np


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of predictions that match the true label."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    yp = np.asarray(y_pred, dtype=np.int32).ravel()
    if len(yt) == 0:
        return 0.0
    return float(np.mean(yt == yp))
