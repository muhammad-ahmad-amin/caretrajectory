# CareTrajectory

Early hour-by-hour ICU sepsis prediction using classical machine learning on the PhysioNet/CinC Challenge 2019 dataset (40,336 patients, 1,552,210 hourly records).

The pipeline runs without neural networks or deep learning. It pairs custom NumPy implementations of core ML and evaluation primitives with gradient-boosted trees (XGBoost and LightGBM), then focuses on three practical questions for clinical deployment:

1. **Vitals-Only Knowledge Distillation:** How much performance can a model retain without laboratory tests by learning soft probability targets from a full (vitals + labs) teacher?
2. **Calibration and Bedside Alarm Control:** How do probability calibration, utility-aware thresholding, and causal persistence/cooldown rules reduce false alarms without missing septic patients?
3. **Explainability and Cross-Hospital Shift:** What features actually drive predictions, why does performance drop on an unseen hospital system, and what triggers individual errors?

---

## Dataset

Data is sourced from the public [PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) ICU cohort (`training_setA` and `training_setB`). The third Challenge hospital system (Set C) is not publicly released.

| Subset | Patients | Hourly Rows | Septic Patients | Positive Hours | Median Stay | Mean Age |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `training_setA` | 20,336 | 790,215 | 1,790 (8.80%) | 17,136 (2.17%) | 39 h | 62.6 yr |
| `training_setB` | 20,000 | 761,995 | 1,142 (5.71%) | 10,780 (1.41%) | 38 h | 60.6 yr |
| **Combined** | **40,336** | **1,552,210** | **2,932 (7.27%)** | **27,916 (1.80%)** | **38-39 h** | **61.6 yr** |

Key dataset properties handled by the pipeline:
- **Pre-shifted labels:** In the official PhysioNet 2019 files, `SepsisLabel = 1` begins 6 hours before clinical sepsis onset (`t_sepsis`). Labels are not shifted a second time.
- **Severe class imbalance:** Only 1.80% of hourly rows are positive, so accuracy is misleading. Evaluation focuses on AUROC, AUPRC, the official PhysioNet utility score, Brier score, Expected Calibration Error (ECE), patient-level sensitivity, lead time, and false alarms per non-septic patient-day.
- **No-leakage splits:** All partitions are strictly grouped by `patient_id` (`seed=42`): 28,234 train / 6,049 validation / 6,053 test patients (232,720 test rows; 441 septic and 5,612 non-septic patients).
- **Causal features:** Rolling windows (6 h, 12 h, 24 h), deltas (1 h, 3 h, 6 h), clinical scores, and missingness statistics use only past and current observations (`ICULOS <= t`, forward-fill only).

---

## Results

All calibrators, thresholds, and alarm rules are fit strictly on the validation set and applied unchanged to the held-out test set.

### In-Hospital Baselines (6,053 Test Patients)

| Model | Features | Train Rows | AUROC | AUPRC | Utility (F1) | Utility (MaxUtil) | Brier (Raw -> Iso) | ECE (Raw -> Iso) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost (Full) | 533 | 1,088,449 | **0.8273** | 0.1003 | **0.2690** | **0.3760** (0.3764 iso) | 0.1310 -> 0.0170 | 0.2804 -> 0.0008 |
| LightGBM (Full) | 533 | 1,088,449 | 0.8263 | **0.1039** | 0.2372 | 0.3738 (0.3748 iso) | 0.1262 -> 0.0170 | 0.2517 -> 0.0008 |
| Custom Logistic Regression | 533 | 250,000* | 0.7733 | 0.0769 | 0.1886 | 0.3010 (0.3005 iso) | 0.1853 -> 0.0173 | 0.3464 -> 0.0006 |

*\*Subsampled from 1,088,449 rows while retaining all 19,532 positive training hours.*

At its validation-selected `max_utility` threshold (`0.49`), LightGBM alerted 397 of 441 septic patients (90.02%) with a median lead time of 30.0 hours before `t_sepsis` (IQR 67.0 h) and 78.23% caught at least 6 hours early, at 3.83 raw false alarms per non-septic patient-day.

<p align="center">
  <img src="reports/full/figures/roc_curves.png" alt="In-Hospital ROC Curves" width="48%">
  <img src="reports/full/figures/precision_recall_curves.png" alt="In-Hospital Precision-Recall Curves" width="48%">
</p>

### Vitals-Only Knowledge Distillation

Out of 533 engineered features, 389 laboratory, lab-missingness, and lab-dependent clinical score features (including `sirs_resp`, which depends on `PaCO2`) are excluded to form a strict 144-feature vitals-only subset. A distilled XGBoost student (`reg:logistic`) trains on soft blended targets `0.5 * y_true + 0.5 * p_teacher_platt` using only those 144 features at inference time.

| Model (`val:max_utility`) | Features | AUROC | AUPRC | Utility | Raw Brier | Raw ECE | Pt. Sensitivity | Median Lead | Raw FA/pt-day |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Teacher (Vitals + Labs) | 533 | 0.8273 | 0.1003 | 0.3760 | 0.1310 | 0.2804 | 87.98% (388/441) | 29.0 h | 3.551 |
| Vitals-Only (Direct) | 144 | 0.7509 | 0.0687 | 0.2393 | 0.1704 | 0.3557 | 80.50% (355/441) | 27.0 h | 3.641 |
| Vitals-Only (Distilled) | 144 | **0.7593** | **0.0700** | **0.2464** | **0.0174** | **0.0010** | **84.35% (372/441)** | 27.5 h | 4.540 |

The distilled student retains 91.78% of the full teacher's AUROC (up from 90.77% direct), catches 17 additional septic patients, and produces well-calibrated raw probabilities without post-hoc scaling (raw Brier drops from 0.1704 to 0.0174, raw ECE from 0.3557 to 0.0010). Raw false alarms increase before cooldown is applied.

<p align="center">
  <img src="reports/full/figures/distillation_comparison.png" alt="Vitals-Only Distillation Comparison" width="76%">
</p>

### Calibration and Bedside Alarm Policy

Adding causal persistence (`k` consecutive hours above threshold) and cooldown (`c` hours suppressing repeat notifications after an alert) substantially reduces alert burden on non-septic patients. Results below are for the isotonic-calibrated full XGBoost teacher at `val:max_utility`:

| Persistence (`k`) | Cooldown (`c`) | Utility | Pt. Sensitivity | Caught >= 6 h Early | Median Lead (IQR) | FA / pt-day |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 h | 0 h (raw) | 0.3764 | 86.62% | 83.0% | 30.5 h (9.0-76.0) | 3.561 |
| 1 h | 6 h | 0.3764 | 86.62% | 83.0% | 30.5 h (9.0-76.0) | 0.797 |
| 1 h | 12 h | **0.3764** | **86.62%** | **83.0%** | 30.5 h (9.0-76.0) | **0.504 (-85.8%)** |
| 2 h | 6 h | 0.3711 | 82.54% | 79.4% | 29.5 h (9.0-75.0) | 0.669 (-81.2%) |
| 3 h | 12 h | 0.3590 | 79.14% | 79.9% | 29.0 h (9.0-75.0) | 0.378 (-89.4%) |

<p align="center">
  <img src="reports/full/figures/calibration_utility_comparison.png" alt="Calibration and Utility Threshold Comparison" width="49%">
  <img src="reports/full/figures/false_alarm_pareto.png" alt="False-Alarm Burden Pareto Trade-Off" width="49%">
</p>

### Cross-Hospital Generalization (Set A -> Set B)

When trained and validated strictly on `training_setA` and tested zero-shot on all 20,000 patients (761,995 hours) of `training_setB`:
- **XGBoost AUROC** drops to **0.7346** (AUPRC 0.0476), and `val:f1_optimal` thresholding collapses to **0.0405** utility (5.06% sensitivity).
- Switching to **Platt calibration + `val:max_utility`** recovers utility to **0.1482** (3.7x higher than F1 thresholding) and reduces Brier from 0.0734 to 0.0138 (ECE 0.2107 to 0.0042).
- Applying `k=2, c=6` cooldown reduces Set B false alarms from 1.477 to **0.286 per non-septic patient-day** (at 52.1% patient-level sensitivity).
- **Custom Logistic Regression** reaches 0.6716 AUROC (AUPRC 0.0323, F1 utility 0.0685).

<p align="center">
  <img src="reports/cross_hospital/figures/roc_curves.png" alt="Cross-Hospital Set A to Set B ROC Curves" width="48%">
  <img src="reports/cross_hospital/figures/false_alarm_pareto.png" alt="Cross-Hospital False-Alarm Trade-Off" width="48%">
</p>

### Explainability and Care-Process Shortcuts (SHAP)

SHAP `TreeExplainer` analysis on 10,000 stratified test rows (181 positive) shows that the full XGBoost model draws **19.52%** of its total attribution from missingness and ordering-frequency features (19.12% lab missingness, 0.40% vital missingness), alongside labs (41.72%), vitals (28.73%), demographics (8.04%), and clinical scores (1.99%). The top two drivers overall are `FiO2_meas_count_6h` (0.3413) and `Lactate_hours_since_last_meas` (0.3031), both clinician ordering signals rather than raw physiological values.

In the vitals-only models, missingness share drops to **0.62%** (Direct) and **0.70%** (Distilled), while vitals and vital-based clinical scores rise to nearly 79% of total attribution. Distillation also moves `score_modified_shock_index` from rank #10 to rank #7.

<p align="center">
  <img src="reports/full/figures/shap_top20_full.png" alt="Full XGBoost Top 20 SHAP Features" width="49%">
  <img src="reports/full/figures/shap_distill_comparison.png" alt="SHAP Group Attribution Across Models" width="49%">
</p>

### Per-Patient Error Analysis

Below are six real test-set patient trajectories (three timely alerts, one late alert, one missed sepsis case, and one false alarm). For example, non-septic patient `training_setA_p000001` triggers a false alarm at hour 45 driven primarily by `FiO2_meas_count_6h=1` (+0.49), `WBC_delta_6h=9.00` (+0.27), and `HR_max_6h=117.00` (+0.13).

*(Note: in the figure below, the plotted risk curves come from LightGBM while the overlaid text boxes report XGBoost SHAP explanations at the same hours.)*

<p align="center">
  <img src="reports/full/figures/patient_trajectories_6panel.png" alt="Six-Panel Patient Risk Trajectories and SHAP Reasons" width="90%">
</p>

---

## Custom Implementations

To keep the core machine learning primitives transparent and dependency-free, the following components are implemented from scratch in pure NumPy under `src/implementation/` and verified against scikit-learn in `tests/test_implementation.py`:

| Module | Component |
| :--- | :--- |
| `standard_scaler.py` | `StandardScaler` (`fit`, `transform`, `fit_transform`, `copy=False`) |
| `logistic_regression.py` | L2-regularized binary `LogisticRegression` (Adam optimizer, balanced class weights) |
| `confusion_matrix.py` | `confusion_matrix` |
| `accuracy.py`, `balanced_accuracy.py` | `accuracy_score`, `balanced_accuracy_score` |
| `precision.py`, `recall.py`, `f1.py` | `precision_score`, `recall_score`, `f1_score` |
| `brier_score.py` | `brier_score_loss` |
| `precision_recall_curve.py` | `precision_recall_curve`, `average_precision_score` |
| `roc_curve.py` | `roc_curve`, `roc_auc_score` |

`StratifiedGroupKFold`, `IsotonicRegression`, and `calibration_curve` are used from scikit-learn.

---

## Repository Structure

```text
.
├── configs/
│   └── base.yaml                    # Feature windows, splits, model & evaluation config
├── docs/
│   └── CareTrajectory_Project_Guide.pdf
├── notebooks/
│   └── caretrajectory_colab.ipynb   # Colab runner for full 40k-patient experiments
├── reports/
│   ├── full/                        # In-hospital metrics, predictions & 19 figures
│   ├── cross_hospital/              # Set A -> Set B metrics, predictions & 7 figures
│   └── final/                       # Consolidated FINAL_REPORT.md & results_summary.json
├── scripts/
│   ├── train_baseline.py            # Chunked feature cache, patient splits, XGBoost & custom LR
│   ├── train_tabular.py             # LightGBM, Optuna tuning, calibration & 5-fold CV
│   ├── train_distill.py             # Low-RAM row-group streamed vitals-only distillation
│   ├── evaluate_alarm_policy.py     # Calibration x threshold x persistence/cooldown sweep
│   ├── evaluate_explain.py          # Global/group SHAP & 6-panel patient error analysis
│   ├── make_final_report.py         # Builds reports/final from saved JSON artifacts
│   ├── profile_memory.py            # Memory profiling utility
│   ├── simulate_colab.py            # Local Colab memory simulation helper
│   └── build_colab_notebook.py      # Generator for notebooks/caretrajectory_colab.ipynb
├── src/
│   ├── implementation/              # Pure-NumPy ML & metric primitives
│   ├── features/                    # Clinical scores, causal rolling/deltas & group filters
│   ├── evaluation/                  # Official PhysioNet utility, thresholding & plotting
│   ├── io/                          # Parallel .psv loader
│   └── utils/                       # YAML config loader
├── tests/                           # 46 unit and integration tests
├── requirements.txt
└── requirements-dev.txt
```

Raw datasets (`data/`), engineered Parquet caches (`data_processed/`), and model checkpoints (`models/`) are gitignored. The saved validation and test prediction Parquets under `reports/` are kept intentionally so evaluation tables, calibration checks, and alarm-policy sweeps can be reproduced without retraining.

---

## Setup

### 1. Create a virtual environment and install dependencies

Python 3.12 is recommended.

```bash
python -m venv .venv
```

Activate on Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux/macOS:
```bash
source .venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 2. Download the PhysioNet 2019 dataset (required only to retrain)

```bash
aws s3 sync --no-sign-request s3://physionet-open/challenge-2019/1.0.0/training/ data/physionet_2019/
```

This places `training_setA` (20,336 `.psv` files) and `training_setB` (20,000 `.psv` files) under `data/physionet_2019/`.

### 3. Run the test suite

```bash
python -m unittest discover -s tests -v
```

All 46 unit and integration tests run on synthetic data and do not require downloading the raw dataset.

---

## Reproducing the Pipeline

The full 40,336-patient run uses chunked preprocessing and row-group streaming; on machines with limited RAM, Google Colab CPU/T4 is recommended.

```bash
# 1. Feature cache, patient splits, XGBoost and custom Logistic Regression
python scripts/train_baseline.py \
  --data_dir data/physionet_2019/training_setA data/physionet_2019/training_setB \
  --processed_dir data_processed/full --reports_dir reports/full --models_dir models/full \
  --chunk_size 500 --expected_counts training_setA=20336 training_setB=20000

# 2. LightGBM baseline
python scripts/train_tabular.py --mode lgbm \
  --processed_features data_processed/full/engineered_features.parquet \
  --splits_path reports/full/splits.json --reports_dir reports/full --models_dir models/full

# 3. Vitals-only direct and distilled student models
python scripts/train_distill.py \
  --processed_features data_processed/full/engineered_features.parquet \
  --splits_path reports/full/splits.json --models_dir models/full --reports_dir reports/full

# 4. Calibration, utility thresholding, and causal alarm-policy sweep (no raw data needed)
python scripts/evaluate_alarm_policy.py --reports_dir reports/full

# 5. SHAP explainability and 6-panel error analysis
python scripts/evaluate_explain.py \
  --parquet_path data_processed/full/engineered_features.parquet \
  --splits_path reports/full/splits.json --models_dir models/full --reports_dir reports/full \
  --compare_distill

# 6. Consolidate final report from saved artifacts
python scripts/make_final_report.py \
  --full_reports_dir reports/full --cross_reports_dir reports/cross_hospital --output_dir reports/final
```

To run the cross-hospital transfer experiment (`training_setA` -> `training_setB`), pass `--cross_hospital` to `scripts/train_baseline.py` with separate `cross_hospital` output directories, then run `scripts/evaluate_alarm_policy.py --reports_dir reports/cross_hospital`.

---

## Limitations

- **Single public benchmark:** Experiments cover two US hospital systems (`training_setA` and `training_setB`). Hidden Set C and external datasets such as MIMIC-IV are not evaluated.
- **Validation reuse:** Post-hoc calibrators and `max_utility` thresholds are fit on the same validation split, which may yield slightly optimistic cutoff estimates.
- **Subsampled linear baseline:** Due to runtime and memory limits, custom Logistic Regression trains on 250,000 rows (keeping all 19,532 positive hours), whereas XGBoost and LightGBM use all 1,088,449 rows.
- **Distillation trade-off:** The vitals-only AUROC gain over direct training is modest (+0.0084), and raw false alarms rise before cooldown is applied.
- **Not included in the final run:** Hyperparameter tuning (Optuna), 5-fold cross-validation, and weighted ensembling are implemented in `scripts/train_tabular.py` but omitted from the reported final experiment bundle.
- **Six-panel plot attribution:** Risk curves come from LightGBM while overlaid SHAP text boxes explain XGBoost at the same hours.

---

## Citation and Data Credit

Dataset from the PhysioNet/Computing in Cardiology Challenge 2019:

> Reyna MA, Josef CS, Jeter R, Shashikumar SP, Westover MB, Nemati S, Clifford GD, Sharma A. *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.* Critical Care Medicine. 2020;48(2):210-217.

## Team

CS-245 Machine Learning, BSCS-14C, National University of Sciences and Technology (NUST):
- Muhammad Ahmad Amin
- Hassan Jamal
- Tahreema Saleem
