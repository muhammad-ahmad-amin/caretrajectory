from typing import Tuple

import numpy as np


def _threshold_counts(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cumulative (fps, tps, thresholds) sorted by descending score, grouping ties."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    scores = np.asarray(y_prob, dtype=np.float64).ravel()

    order = np.argsort(-scores, kind="mergesort")
    scores_sorted = scores[order]
    yt_sorted = (yt[order] == 1).astype(np.int64)

    distinct_idx = np.where(np.diff(scores_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, len(yt_sorted) - 1]

    tps = np.cumsum(yt_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    thresholds = scores_sorted[threshold_idxs]
    return fps, tps, thresholds


def precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (precisions, recalls, thresholds) with ascending thresholds."""
    fps, tps, thresholds = _threshold_counts(y_true, y_prob)
    total_pos = int(tps[-1]) if len(tps) > 0 else 0

    fps = fps[::-1]
    tps = tps[::-1]
    thresholds = thresholds[::-1]

    denom = tps + fps
    precisions = np.divide(
        tps, denom, out=np.ones_like(tps, dtype=np.float64), where=denom != 0
    )
    recalls = tps / float(total_pos) if total_pos > 0 else np.zeros_like(tps, dtype=np.float64)

    precisions = np.r_[precisions, 1.0]
    recalls = np.r_[recalls, 0.0]
    return precisions, recalls, thresholds


def average_precision_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Step-wise area under the precision-recall curve (AUPRC)."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    if len(yt) == 0 or np.sum(yt == 1) == 0:
        return 0.0
    precisions, recalls, _ = precision_recall_curve(yt, y_prob)
    return float(-np.sum(np.diff(recalls) * precisions[:-1]))
