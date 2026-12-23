# CareTrajectory — Baseline Model Benchmark Report

Generated across evaluated models on patient-level holdout test set using validation-selected thresholds.

> **IMPORTANT TRAINING-ROW SUBSAMPLING NOTICE:**
> - **Logistic Regression**: SUBSAMPLED training rows (`train_rows_used=250,000`; Capped at 250,000 / 651,369 rows (100% of 14,095 positives kept).)

| model_name          |   AUROC |   AUPRC |   F1_Score |   Sensitivity_Recall |   Specificity |   Precision_PPV |   PhysioNet_Utility |   Approx_Row_Utility |   Brier_Score |   threshold | threshold_source   |   train_rows_used | subsampled   |   peak_rss_mb |
|:--------------------|--------:|--------:|-----------:|---------------------:|--------------:|----------------:|--------------------:|---------------------:|--------------:|------------:|:-------------------|------------------:|:-------------|--------------:|
| XGBoost             |  0.7346 |  0.0476 |     0.071  |               0.0506 |        0.9947 |          0.1194 |              0.0405 |              -0.9175 |        0.0734 |      0.6948 | val:f1_optimal     |            651369 | False        |         757.9 |
| Logistic Regression |  0.6716 |  0.0323 |     0.0659 |               0.2563 |        0.9063 |          0.0378 |              0.0685 |              -0.8137 |        0.2325 |      0.866  | val:f1_optimal     |            250000 | True         |         759   |

### Metric Explanations:
- **AUROC**: Overall discrimination across all potential alarm cutoffs.
- **AUPRC**: Primary evaluation metric under extreme clinical class imbalance.
- **Sensitivity_Recall**: Percentage of true deteriorating hours flagged.
- **Specificity**: Percentage of non-deteriorating hours spared false alarms.
- **PhysioNet_Utility**: Official time-shifted PhysioNet 2019 patient utility normalized against inaction and perfect play.
- **Approx_Row_Utility**: Legacy row-level utility approximation (constant TP/FP/FN weights, non-time-shifted).
