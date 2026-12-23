# CareTrajectory — Final Technical & Clinical Evaluation Report

Generated strictly from saved artifacts on `2026-12-22T11:04:06.356303+00:00` (`git commit: unknown`).

## 1. Dataset & Leakage-Free Method
- **Task**: Hour-by-hour early sepsis prediction (`SepsisLabel`, pre-shifted 6h ahead of onset).
- **Cohort**: PhysioNet/CinC 2019 (`training_setA` + `training_setB`).
- **No-Lookahead Guarantee**: Frozen causal rolling/delta feature pipeline (`src/features/*`) and causal persistence/cooldown alarm rules (pure classical ML; no neural networks).
- **Patient-Level Splits**: Strictly disjoint `patient_id` partitions persisted in `splits.json`.
- **Split Counts**: Train `28,234` | Val `6,049` | Test `6,053` patients (seed `42`).

## 2. Model Comparison (Test Set Metrics)
                               stage                   model  AUROC  AUPRC  PhysioNet_Utility  Brier_Score  threshold threshold_source  train_rows_used subsampled  peak_rss_mb
                in_hospital_baseline                 XGBoost 0.8273 0.1003             0.2690       0.1310     0.7164   val:f1_optimal        1088449.0      False        911.2
                in_hospital_baseline     Logistic Regression 0.7733 0.0769             0.1886       0.1853     0.8668   val:f1_optimal         250000.0       True        915.0
in_hospital_distillation_max_utility      Full (Vitals+Labs) 0.8273 0.1003             0.3760       0.1310     0.4900  val:max_utility              NaN        NaN          NaN
in_hospital_distillation_max_utility    Vitals-Only (Direct) 0.7509 0.0687             0.2393       0.1704     0.5575  val:max_utility              NaN        NaN          NaN
in_hospital_distillation_max_utility Vitals-Only (Distilled) 0.7593 0.0700             0.2464       0.0174     0.0222  val:max_utility              NaN        NaN          NaN
               cross_hospital_A_to_B                 XGBoost 0.7346 0.0476             0.0405       0.0734     0.6948   val:f1_optimal              NaN        NaN          NaN
               cross_hospital_A_to_B     Logistic Regression 0.6716 0.0323             0.0685       0.2325     0.8660   val:f1_optimal              NaN        NaN          NaN

## 3. 5-Fold StratifiedGroupKFold Cross-Validation
_5-fold CV results pending (`cv_5fold_results.json` not found)._

## 4. Calibration & Weighted Ensemble
_Calibration and ensemble evaluation pending (`tabular_evaluation.json` not found)._

## 4b. Idea 1 — Vitals-Only Distillation
- **Features**: Full `533` vs. Vitals-Only `144` (`alpha=0.5`).
- **AUROC Retention vs Full**: Direct `0.9077` | Distilled `0.9178`

## 4c. Idea 3 — Calibration & Alarm Policy
- In-hospital results saved in `reports/full/alarm_policy_table.md` and `alarm_policy_results.json`.
- Cross-hospital (`Set A -> Set B`) results saved in `reports/cross_hospital/alarm_policy_table.md` and `alarm_policy_results.json`.

## 5. SHAP Explainability & Clinical Lead-Time Analysis
- **Explained Model**: `xgboost_baseline` on `n=10000` stratified test rows.
- **Top-5 Drivers**: `FiO2_meas_count_6h` (0.341276), `Lactate_hours_since_last_meas` (0.303115), `HospAdmTime` (0.180266), `Temp_max_6h` (0.139317), `Unit1` (0.091918)
- **Missingness Features in Top-20**: `['FiO2_meas_count_6h', 'Lactate_hours_since_last_meas']`
- **Clinical Interpretation**: Missingness, measurement-count, and hours-since-measured features reflect clinician lab-ordering and bedside monitoring frequency (care-process signals) rather than direct physiology.
- **Lead-Time Model (`lightgbm` @ thresh=`0.49`)**:
  - Septic alerted: `397/441` (`90.02%`)
  - Median lead time before `t_sepsis`: **`30.0` hours** (IQR `67.0`h)
  - Alerted >= 6h early: **`78.23%`**
  - False alarms / non-septic patient-day: **`3.83`**

## 6. Performance by Hospital System
            model_name  test_rows  test_positives  prevalence  AUROC  AUPRC  threshold threshold_source  Accuracy  Balanced_Accuracy  Sensitivity_Recall  Specificity  Precision_PPV  F1_Score  Brier_Score  PhysioNet_Utility  Approx_Row_Utility   TP    FP    TN  FN
lightgbm_training_setA     120361            2577      0.0214 0.8029 0.1004       0.49  val:max_utility    0.7367             0.7264              0.7156       0.7371         0.0562    0.1042       0.1581             0.3811             -0.1696 1844 30960 86824 733
lightgbm_training_setB     112359            1644      0.0146 0.8504 0.1139       0.49  val:max_utility    0.8633             0.7458              0.6247       0.8668         0.0651    0.1179       0.0920             0.3623             -0.1990 1027 14744 95971 617

## 7. Limitations
- Official PhysioNet normalized utility scores here are evaluated on local patient-level test splits of Set A + Set B and are **not directly comparable** to the hidden Challenge leaderboard test set.
- Training and validation draw from two US hospital systems; cross-hospital transfer (`Set A -> Set B`) measures domain shift between those two centers only.
- Retrospective ICU hourly `.psv` recordings encode clinician test-ordering habits (lab missingness rates).
- Fitting post-hoc calibrators and selecting `max_utility` thresholds on the same validation fold can yield slightly optimistic validation cutoffs.

## 8. Reproducibility
- **Git commit**: `unknown`
- **Packages**: `{"numpy": "2.5.5", "pandas": "3.1.2", "scikit-learn": "1.10.0", "xgboost": "3.4.1", "lightgbm": "4.7.0", "optuna": "5.1.0", "shap": "0.54.1", "pyarrow": "26.0.1"}`
