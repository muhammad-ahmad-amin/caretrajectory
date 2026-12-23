import numpy as np

from .confusion_matrix import confusion_matrix


def balanced_accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Average of true positive rate (sensitivity) and true negative rate (specificity)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return float(0.5 * (tpr + tnr))
