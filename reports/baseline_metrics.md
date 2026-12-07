# CareTrajectory — Baseline Model Benchmark Report

Generated across evaluated models on patient-level holdout test set using validation-selected thresholds.

| model_name | AUROC | AUPRC | F1_Score | Sensitivity_Recall | Specificity | Precision_PPV | PhysioNet_Utility | Approx_Row_Utility | Brier_Score | threshold | threshold_source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.8246 | 0.0961 | 0.1654 | 0.2554 | 0.9661 | 0.1222 | 0.1585 | -0.5809 | 0.1218 | 0.7388 | val:f1_optimal |
| Logistic Regression | 0.7793 | 0.0722 | 0.1341 | 0.2606 | 0.9515 | 0.0903 | 0.1321 | -0.6101 | 0.1687 | 0.8059 | val:f1_optimal |

### Metric Explanations:
- **AUROC**: Overall discrimination across all potential alarm cutoffs.
- **AUPRC**: Primary evaluation metric under extreme clinical class imbalance.
- **Sensitivity_Recall**: Percentage of true deteriorating hours flagged.
- **Specificity**: Percentage of non-deteriorating hours spared false alarms.
- **PhysioNet_Utility**: Official time-shifted PhysioNet 2019 patient utility normalized against inaction and perfect play.
- **Approx_Row_Utility**: Legacy row-level utility approximation (constant TP/FP/FN weights, non-time-shifted).
