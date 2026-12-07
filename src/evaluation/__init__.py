"""
src/evaluation/__init__.py
================================================================================
CareTrajectory — Clinical Evaluation & Benchmarking Package Exports
================================================================================
"""

from src.evaluation.metrics import (
    compute_approximate_row_utility,
    compute_clinical_metrics,
    compute_physionet_utility,
    find_optimal_threshold_f1,
    find_threshold_at_sensitivity,
    plot_calibration_curves,
    plot_confusion_matrices,
    plot_feature_importances,
    plot_precision_recall_curves,
    plot_roc_curves,
    save_metrics_report,
    select_threshold,
)

__all__ = [
    "compute_approximate_row_utility",
    "compute_clinical_metrics",
    "compute_physionet_utility",
    "find_optimal_threshold_f1",
    "find_threshold_at_sensitivity",
    "plot_roc_curves",
    "plot_precision_recall_curves",
    "plot_calibration_curves",
    "plot_confusion_matrices",
    "plot_feature_importances",
    "save_metrics_report",
    "select_threshold",
]
