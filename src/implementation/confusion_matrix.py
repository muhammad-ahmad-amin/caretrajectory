import numpy as np


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels=None,
) -> np.ndarray:
    """Returns 2x2 binary confusion matrix [[TN, FP], [FN, TP]]."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    yp = np.asarray(y_pred, dtype=np.int32).ravel()
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))
    return np.array([[tn, fp], [fn, tp]], dtype=np.int64)
