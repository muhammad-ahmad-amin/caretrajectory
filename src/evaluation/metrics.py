"""
src/evaluation/metrics.py
================================================================================
CareTrajectory — Clinical Evaluation Engine & Publication Visualization Suite

Implements clinical discrimination and calibration metrics:
  - AUROC, AUPRC (Average Precision), validation-only threshold selection
    (f1_optimal, recall_at_90_sens, fixed_0.5)
  - Brier Calibration Score
  - Official PhysioNet 2019 Time-Shifted Normalized Utility Score
  - Legacy approximate row-level utility (clearly labeled)
  - Publication-grade multi-model visualization (ROC, PR, Calibration, Importances)
================================================================================
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")  # Headless backend for crash-free CLI and server execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger("CareTrajectory.Evaluation")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [CareTrajectory.Evaluation] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Publication styling defaults
PALETTE = ["#0284C7", "#E11D48", "#10B981", "#8B5CF6", "#F59E0B"]
sns.set_theme(style="whitegrid", font_scale=1.1)


# ==============================================================================
# 1. PhysioNet 2019 Official Time-Shifted Utility & Legacy Row Approximation
# ==============================================================================
def compute_physionet_utility(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray,
    times: np.ndarray,
    threshold: float = 0.5,
    dt_early: int = -12,
    dt_optimal: int = -6,
    dt_late: int = 3,
    max_tp_reward: float = 1.0,
    min_fn_penalty: float = -2.0,
    fp_penalty: float = -0.05,
) -> float:
    """
    Computes the official time-shifted PhysioNet 2019 Clinical Utility Score.

    Ported directly from PhysioNet/CinC Challenge 2019 `evaluate_sepsis_score.py`
    (BSD 2-Clause License, Copyright (c) 2019, PhysioNet).

    In PhysioNet 2019, `SepsisLabel` is already shifted 6 hours ahead of clinical
    onset, so for a septic patient sorted chronologically (`t = 0 .. n-1`),
    the official scorer anchors `t_sepsis` as:
        t_sepsis = np.argmax(p_true) - dt_optimal   (i.e. first_pos_idx + 6)
    With `dt = t - t_sepsis`:
      - Non-septic patient: pred == 1 incurs `fp_penalty` (-0.05); pred == 0 earns 0.0.
      - Septic patient:
          * TP (`pred == 1`, `dt <= dt_optimal`): `max(m_1 * dt + b_1, fp_penalty)`
            ramping linearly from 0.0 at `dt_early` (-12) to `max_tp_reward` (+1.0) at `dt_optimal` (-6),
            clamped at `fp_penalty` (-0.05) before `dt_early`.
          * TP (`pred == 1`, `dt_optimal < dt <= dt_late`): linear decay from +1.0 to 0.0 at `dt_late` (+3).
          * FN (`pred == 0`, `dt_optimal < dt <= dt_late`): linear decay from 0.0 to `min_fn_penalty` (-2.0).
          * `dt > dt_late` (+3): 0.0 regardless of prediction.

    Normalized across the whole dataset as:
        U_norm = (U_observed - U_inaction) / (U_perfect - U_inaction)
    """
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    pid_arr = np.asarray(patient_ids)
    time_arr = np.asarray(times, dtype=np.float64)

    if not (len(y_true_arr) == len(y_prob_arr) == len(pid_arr) == len(time_arr)):
        raise ValueError("y_true, y_prob, patient_ids, and times must have equal length.")

    if len(y_true_arr) == 0:
        return 0.0

    y_pred_arr = (y_prob_arr >= threshold).astype(np.int32)

    m_1 = float(max_tp_reward) / float(dt_optimal - dt_early)
    b_1 = -m_1 * float(dt_early)
    m_2 = float(-max_tp_reward) / float(dt_late - dt_optimal)
    b_2 = -m_2 * float(dt_late)
    m_3 = float(min_fn_penalty) / float(dt_late - dt_optimal)
    b_3 = -m_3 * float(dt_optimal)

    u_observed = 0.0
    u_inaction = 0.0
    u_perfect = 0.0

    # Group row indices by patient_id cleanly without assuming contiguous ordering
    order = np.argsort(pid_arr, kind="mergesort")
    sorted_pids = pid_arr[order]
    _, split_starts = np.unique(sorted_pids, return_index=True)
    patient_groups = np.split(order, split_starts[1:])

    for idx in patient_groups:
        # Sort each patient's rows chronologically by `times` so row index `t` matches ICU time order
        time_order = np.argsort(time_arr[idx], kind="mergesort")
        ordered_idx = idx[time_order]
        p_true = y_true_arr[ordered_idx]
        p_pred = y_pred_arr[ordered_idx]
        num_rows = len(p_true)

        if not np.any(p_true == 1):
            u_tp = np.full(num_rows, float(fp_penalty), dtype=np.float64)
            u_fn = np.zeros(num_rows, dtype=np.float64)
            best_pred = np.zeros(num_rows, dtype=np.int32)
        else:
            # Official rule: t_sepsis = argmax(labels) - dt_optimal (with dt_optimal=-6 => first_pos + 6)
            t_sepsis = int(np.argmax(p_true == 1)) - int(dt_optimal)
            t = np.arange(num_rows, dtype=np.float64)
            dt = t - float(t_sepsis)

            u_tp = np.zeros(num_rows, dtype=np.float64)
            u_fn = np.zeros(num_rows, dtype=np.float64)

            early_or_opt = dt <= dt_optimal
            late_window = (dt > dt_optimal) & (dt <= dt_late)

            u_tp[early_or_opt] = np.maximum(m_1 * dt[early_or_opt] + b_1, float(fp_penalty))
            u_tp[late_window] = m_2 * dt[late_window] + b_2
            u_fn[late_window] = m_3 * dt[late_window] + b_3

            best_pred = ((t >= (t_sepsis + dt_early)) & (t <= (t_sepsis + dt_late))).astype(np.int32)

        u_observed += float(np.sum(np.where(p_pred == 1, u_tp, u_fn)))
        u_inaction += float(np.sum(u_fn))
        u_perfect += float(np.sum(np.where(best_pred == 1, u_tp, u_fn)))

    denom = u_perfect - u_inaction
    if denom <= 0.0:
        return 0.0

    return float((u_observed - u_inaction) / denom)


def compute_approximate_row_utility(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """
    Legacy approximate row-level utility score (non-time-shifted).

    Scores each hourly row independently with constant weights (TP=+1.0,
    FP=-0.05, FN=-1.0, TN=0.0) without patient grouping or temporal proximity
    to t_sepsis. Retained only for reference comparison; use
    compute_physionet_utility() for official PhysioNet 2019 evaluation.
    """
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    y_true_arr = np.asarray(y_true).astype(int)

    u_tp = 1.0
    u_fp = -0.05
    u_fn = -1.0

    tp = np.sum((y_pred == 1) & (y_true_arr == 1))
    fp = np.sum((y_pred == 1) & (y_true_arr == 0))
    fn = np.sum((y_pred == 0) & (y_true_arr == 1))

    observed_utility = (tp * u_tp) + (fp * u_fp) + (fn * u_fn)
    max_utility = np.sum(y_true_arr == 1) * u_tp

    if max_utility <= 0:
        return 0.0

    normalized_utility = observed_utility / max_utility
    return float(np.clip(normalized_utility, -1.0, 1.0))


# ==============================================================================
# 2. Validation-Only Threshold Selection & Clinical Metrics Evaluator
# ==============================================================================
def find_optimal_threshold_f1(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """
    Finds probability threshold maximizing F1-score.
    Must ONLY be called on validation predictions, never on the test split.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0

    denom = precisions[:-1] + recalls[:-1]
    f1_scores = np.divide(
        2 * (precisions[:-1] * recalls[:-1]),
        denom,
        out=np.zeros_like(denom),
        where=denom != 0,
    )
    best_idx = int(np.argmax(f1_scores))
    best_f1 = float(f1_scores[best_idx])
    best_threshold = float(thresholds[best_idx])
    return best_threshold, best_f1


def find_threshold_at_sensitivity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_sensitivity: float = 0.90,
) -> Tuple[float, float]:
    """
    Finds the highest probability threshold achieving at least target_sensitivity
    (recall) so false alarms are minimized while meeting the sensitivity floor.
    Must ONLY be called on validation predictions, never on the test split.
    """
    _, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0

    valid_mask = recalls[:-1] >= target_sensitivity
    if np.any(valid_mask):
        # thresholds returned by precision_recall_curve are sorted ascending;
        # picking the last True index gives the highest threshold meeting target recall.
        idx = int(np.where(valid_mask)[0][-1])
    else:
        idx = 0

    return float(thresholds[idx]), float(recalls[idx])


def select_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    strategy: str = "f1_optimal",
    allow_single_class_fallback: bool = False,
) -> Tuple[float, str]:
    """
    Selects a binary decision threshold strictly from validation labels/probabilities.

    Supported strategies:
      - 'f1_optimal'
      - 'recall_at_90_sens'
      - 'fixed_0.5'
    """
    y_val_arr = np.asarray(y_val).astype(int)
    val_probs_arr = np.asarray(val_probs, dtype=np.float64)

    if len(y_val_arr) == 0 or len(np.unique(y_val_arr)) < 2:
        if allow_single_class_fallback:
            logger.warning(
                "Validation split has fewer than 2 classes; falling back to threshold=0.5 (synthetic mode)."
            )
            return 0.5, f"val:{strategy}:fallback_0.5"
        raise ValueError(
            "Validation split must contain both positive and negative classes for threshold selection."
        )

    if strategy == "fixed_0.5":
        return 0.5, "val:fixed_0.5"

    if strategy == "f1_optimal":
        thresh, _ = find_optimal_threshold_f1(y_val_arr, val_probs_arr)
        return thresh, "val:f1_optimal"

    if strategy == "recall_at_90_sens":
        thresh, _ = find_threshold_at_sensitivity(y_val_arr, val_probs_arr, target_sensitivity=0.90)
        return thresh, "val:recall_at_90_sens"

    raise ValueError(
        f"Unsupported threshold_strategy '{strategy}'. "
        "Expected one of: 'f1_optimal', 'recall_at_90_sens', 'fixed_0.5'."
    )


def compute_clinical_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    threshold: Optional[float] = None,
    threshold_source: Optional[str] = None,
    patient_ids: Optional[np.ndarray] = None,
    times: Optional[np.ndarray] = None,
) -> Dict[str, Union[float, int, str, None]]:
    """
    Computes discrimination, calibration, and utility metrics at an explicit threshold.

    If threshold is None, defaults to 0.5 without tuning on (y_true, y_prob) so
    threshold leakage into evaluation metrics is impossible.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(np.float64)

    # 1. Discrimination (Threshold-Independent)
    n_classes = len(np.unique(y_true))
    if n_classes < 2:
        logger.warning(
            f"Evaluation target for {model_name} contains only 1 class "
            f"(pos={np.sum(y_true == 1)}, neg={np.sum(y_true == 0)}). "
            "AUROC and AUPRC defaulted to baseline."
        )
        auroc = 0.5
        auprc = float(np.mean(y_true))
    else:
        try:
            auroc = float(roc_auc_score(y_true, y_prob))
            if np.isnan(auroc):
                auroc = 0.5
        except Exception:
            auroc = 0.5

        try:
            auprc = float(average_precision_score(y_true, y_prob))
            if np.isnan(auprc):
                auprc = float(np.mean(y_true))
        except Exception:
            auprc = float(np.mean(y_true))

    # 2. Threshold-Dependent Metrics (never tune on y_true)
    if threshold is None:
        chosen_threshold = 0.5
        resolved_source = threshold_source or "default_0.5"
    else:
        chosen_threshold = float(threshold)
        resolved_source = threshold_source or "explicit"

    y_pred = (y_prob >= chosen_threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # 3. Calibration & Clinical Utility
    brier = float(brier_score_loss(y_true, y_prob))
    approx_utility = compute_approximate_row_utility(
        y_true, y_prob, threshold=chosen_threshold
    )

    official_utility: Optional[float] = None
    if patient_ids is not None and times is not None:
        official_utility = round(
            compute_physionet_utility(
                y_true,
                y_prob,
                patient_ids=patient_ids,
                times=times,
                threshold=chosen_threshold,
            ),
            4,
        )

    prevalence = float(np.mean(y_true))

    metrics: Dict[str, Union[float, int, str, None]] = {
        "model_name": model_name,
        "test_rows": int(len(y_true)),
        "test_positives": int(np.sum(y_true == 1)),
        "prevalence": round(prevalence, 4),
        "AUROC": round(auroc, 4),
        "AUPRC": round(auprc, 4),
        "threshold": round(chosen_threshold, 4),
        "threshold_source": resolved_source,
        "Accuracy": round(acc, 4),
        "Balanced_Accuracy": round(bal_acc, 4),
        "Sensitivity_Recall": round(recall, 4),
        "Specificity": round(specificity, 4),
        "Precision_PPV": round(precision, 4),
        "F1_Score": round(f1, 4),
        "Brier_Score": round(brier, 4),
        "PhysioNet_Utility": official_utility,
        "Approx_Row_Utility": round(approx_utility, 4),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }
    return metrics


# ==============================================================================
# 3. Publication-Grade Visualization Suite (300 DPI)
# ==============================================================================
def plot_roc_curves(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """
    Plots high-resolution ROC curves for multiple models with AUC values and no-skill line.
    """
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=dpi)

    for idx, (model_name, (y_true, y_prob)) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)
        color = PALETTE[idx % len(PALETTE)]
        ax.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUROC = {auc_val:.3f})",
            color=color,
            lw=2.5,
            alpha=0.9,
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.6, label="Chance Baseline (0.500)")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=13, fontweight="bold")
    ax.set_title("CareTrajectory — ROC Discrimination Analysis", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Saved ROC curve figure to: {save_path}")
    return fig


def plot_precision_recall_curves(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """
    Plots high-resolution Precision-Recall curves with prevalence no-skill baseline.
    Vital for clinical deterioration where positive prevalence is low (~2%).
    """
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=dpi)

    prevalence = None
    for idx, (model_name, (y_true, y_prob)) in enumerate(results.items()):
        if prevalence is None:
            prevalence = np.mean(y_true)

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        auprc_val = average_precision_score(y_true, y_prob)
        color = PALETTE[idx % len(PALETTE)]
        ax.plot(
            rec,
            prec,
            label=f"{model_name} (AUPRC = {auprc_val:.3f})",
            color=color,
            lw=2.5,
            alpha=0.9,
        )

    if prevalence is not None:
        ax.axhline(
            y=prevalence,
            color="gray",
            linestyle="--",
            lw=1.5,
            label=f"Prevalence Baseline ({prevalence:.1%})",
        )

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("Recall (Sensitivity)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=13, fontweight="bold")
    ax.set_title("CareTrajectory — Precision-Recall Trajectory Curve", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Saved Precision-Recall figure to: {save_path}")
    return fig


def plot_calibration_curves(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: Optional[Union[str, Path]] = None,
    n_bins: int = 10,
    dpi: int = 300,
) -> plt.Figure:
    """
    Plots reliability diagram / probability calibration curve.
    Evaluates whether predicted probabilities match true empirical event frequencies.
    """
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=dpi)

    for idx, (model_name, (y_true, y_prob)) in enumerate(results.items()):
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
        brier = brier_score_loss(y_true, y_prob)
        color = PALETTE[idx % len(PALETTE)]
        ax.plot(
            prob_pred,
            prob_true,
            marker="o",
            markersize=6,
            label=f"{model_name} (Brier = {brier:.4f})",
            color=color,
            lw=2.2,
            alpha=0.9,
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.6, label="Perfect Calibration")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("Mean Predicted Probability", fontsize=13, fontweight="bold")
    ax.set_ylabel("Empirical Fraction of Positives", fontsize=13, fontweight="bold")
    ax.set_title("CareTrajectory — Clinical Probability Calibration", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Saved Calibration curve figure to: {save_path}")
    return fig


def plot_confusion_matrices(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: Optional[Union[str, Path]] = None,
    thresholds: Optional[Dict[str, float]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """
    Plots formatted confusion matrices side-by-side using fixed/validation thresholds.
    """
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5), dpi=dpi, squeeze=False)
    axes = axes.flatten()

    for idx, (model_name, (y_true, y_prob)) in enumerate(results.items()):
        thresh = float(thresholds.get(model_name, 0.5)) if thresholds else 0.5
        y_pred = (y_prob >= thresh).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

        ax = axes[idx]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            annot_kws={"size": 14, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(f"{model_name}\n(Threshold: {thresh:.4f})", fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Ground Truth", fontsize=11, fontweight="bold")
        ax.set_xticklabels(["Non-Deteriorating", "Deteriorating"])
        ax.set_yticklabels(["Non-Deteriorating", "Deteriorating"])

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Saved Confusion Matrices figure to: {save_path}")
    return fig


def plot_feature_importances(
    feature_names: List[str],
    importances: np.ndarray,
    top_n: int = 25,
    title: str = "Top 25 Physiological Trajectory Drivers",
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """
    Plots horizontal bar chart ranking top predictive physiological features.
    """
    top_n = min(top_n, len(feature_names))
    indices = np.argsort(importances)[::-1][:top_n]

    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=dpi)
    y_pos = np.arange(top_n)

    colors = sns.color_palette("mako", n_colors=top_n)[::-1]

    ax.barh(y_pos, sorted_importances, align="center", color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_features, fontsize=10, fontweight="medium")
    ax.invert_yaxis()
    ax.set_xlabel("Relative Feature Importance Score", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5, axis="x")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Saved Feature Importance figure to: {save_path}")
    return fig


# ==============================================================================
# 4. Report Exporters (JSON & Markdown)
# ==============================================================================
def save_metrics_report(
    metrics_list: List[Dict[str, Union[float, int, str, None]]],
    output_dir: Union[str, Path],
) -> Tuple[Path, Path]:
    """
    Saves performance benchmarks as both a JSON payload and a GitHub-flavored Markdown table.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / "baseline_metrics.json"
    md_path = out_path / "baseline_metrics.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_list, f, indent=2)

    df_metrics = pd.DataFrame(metrics_list)
    cols_order = [
        "model_name", "AUROC", "AUPRC", "F1_Score", "Sensitivity_Recall",
        "Specificity", "Precision_PPV", "PhysioNet_Utility", "Approx_Row_Utility",
        "Brier_Score", "threshold", "threshold_source",
    ]
    cols = [c for c in cols_order if c in df_metrics.columns]

    try:
        md_table = df_metrics[cols].to_markdown(index=False)
    except Exception:
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = []
        for _, row in df_metrics[cols].iterrows():
            rows.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
        md_table = "\n".join([header, sep] + rows)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# CareTrajectory — Baseline Model Benchmark Report\n\n")
        f.write("Generated across evaluated models on patient-level holdout test set using validation-selected thresholds.\n\n")
        f.write(md_table)
        f.write("\n\n### Metric Explanations:\n")
        f.write("- **AUROC**: Overall discrimination across all potential alarm cutoffs.\n")
        f.write("- **AUPRC**: Primary evaluation metric under extreme clinical class imbalance.\n")
        f.write("- **Sensitivity_Recall**: Percentage of true deteriorating hours flagged.\n")
        f.write("- **Specificity**: Percentage of non-deteriorating hours spared false alarms.\n")
        f.write("- **PhysioNet_Utility**: Official time-shifted PhysioNet 2019 patient utility normalized against inaction and perfect play.\n")
        f.write("- **Approx_Row_Utility**: Legacy row-level utility approximation (constant TP/FP/FN weights, non-time-shifted).\n")

    logger.info(f"Saved JSON metrics to: {json_path}")
    logger.info(f"Saved Markdown report to: {md_path}")
    return json_path, md_path
