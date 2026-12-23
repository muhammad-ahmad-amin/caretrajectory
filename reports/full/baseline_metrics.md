# CareTrajectory — Baseline Model Benchmark Report

Generated across evaluated models on patient-level holdout test set using validation-selected thresholds.

> **IMPORTANT TRAINING-ROW SUBSAMPLING NOTICE:**
> - **Logistic Regression**: SUBSAMPLED training rows (`train_rows_used=250,000`; Capped at 250,000 / 1,088,449 rows (100% of 19,532 positives kept).)

| model_name          |   AUROC |   AUPRC |   F1_Score |   Sensitivity_Recall |   Specificity |   Precision_PPV |   PhysioNet_Utility |   Approx_Row_Utility |   Brier_Score |   threshold | threshold_source   |   train_rows_used | subsampled   |   peak_rss_mb |
|:--------------------|--------:|--------:|-----------:|---------------------:|--------------:|----------------:|--------------------:|---------------------:|--------------:|------------:|:-------------------|------------------:|:-------------|--------------:|
| XGBoost             |  0.8273 |  0.1003 |     0.1662 |               0.3449 |        0.9482 |          0.1095 |              0.269  |              -0.4504 |        0.131  |      0.7164 | val:f1_optimal     |           1088449 | False        |         911.2 |
| Logistic Regression |  0.7733 |  0.0769 |     0.1432 |               0.2445 |        0.9599 |          0.1012 |              0.1886 |              -0.6196 |        0.1853 |      0.8668 | val:f1_optimal     |            250000 | True         |         915   |

### Metric Explanations:
- **AUROC**: Overall discrimination across all potential alarm cutoffs.
- **AUPRC**: Primary evaluation metric under extreme clinical class imbalance.
- **Sensitivity_Recall**: Percentage of true deteriorating hours flagged.
- **Specificity**: Percentage of non-deteriorating hours spared false alarms.
- **PhysioNet_Utility**: Official time-shifted PhysioNet 2019 patient utility normalized against inaction and perfect play.
- **Approx_Row_Utility**: Legacy row-level utility approximation (constant TP/FP/FN weights, non-time-shifted).
