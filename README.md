# CareTrajectory — Early Sepsis Prediction (Classical ML)

Non-lookahead clinical trajectory machine learning pipeline for early detection of sepsis onset on the **PhysioNet/CinC Challenge 2019** ICU cohort (`40,336` patients: `training_setA` + `training_setB`).

Built strictly with **classical ML** (no neural networks / deep learning): custom NumPy implementations under `src/implementation/`, plus XGBoost, LightGBM, calibration, bedside alarm-policy rules, and SHAP explainability.

---

## Core Project Focus

1. **From-Scratch ML Implementations (`src/implementation/`)** — clean, separate pure-NumPy files for `StandardScaler`, `LogisticRegression`, `confusion_matrix`, `accuracy_score`, `balanced_accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `brier_score_loss`, `precision_recall_curve` / `average_precision_score`, and `roc_curve` / `roc_auc_score`.
2. **Idea 1 — Low-Resource Vitals-Only Distillation (`scripts/train_distill.py`)** — compares Full (`Vitals + Labs`) XGBoost teacher vs. leak-free Vitals-Only Direct vs. Vitals-Only Distilled Student (`reg:logistic` soft targets).
3. **Idea 3 — Calibration & False-Alarm Control (`scripts/evaluate_alarm_policy.py`)** — compares uncalibrated / Platt / Isotonic probabilities across `f1_optimal`, `max_utility`, and `recall_at_90_sens` thresholds, plus causal persistence (`k` hours) and cooldown (`c` hours) alarm rules measured by false alarms per non-septic patient-day and alert lead time.
4. **Explainable AI & Error Analysis (`scripts/evaluate_explain.py`)** — SHAP `TreeExplainer` top-20 & beeswarm plots, feature-group attribution share (vitals vs. labs vs. clinical scores vs. missingness clues), comparative SHAP across distillation models, and 6-panel patient trajectories with top-3 plain-English SHAP reasons per alert.

---

## Folder Structure

```text
ML Project/
├── configs/
│   └── base.yaml                    # Master config (windows, splits, models, eval)
├── data/
│   └── physionet_2019/              # Downloaded dataset (gitignored)
│       ├── training_setA/           # 20,336 patient .psv files
│       └── training_setB/           # 20,000 patient .psv files
├── src/
│   ├── implementation/              # From-scratch NumPy ML helpers (one file per item)
│   │   ├── standard_scaler.py
│   │   ├── logistic_regression.py
│   │   ├── confusion_matrix.py
│   │   ├── accuracy.py
│   │   ├── balanced_accuracy.py
│   │   ├── precision.py
│   │   ├── recall.py
│   │   ├── f1.py
│   │   ├── brier_score.py
│   │   ├── precision_recall_curve.py
│   │   ├── roc_curve.py
│   │   └── __init__.py
│   ├── features/
│   │   ├── clinical_scores.py       # SI, MSI, Age-SI, PP, imputed MAP, BUN/Cr, P/F, SIRS, qSOFA
│   │   ├── temporal_features.py     # Causal rolling windows (6/12/24h), deltas (1/3/6h), missingness
│   │   └── feature_groups.py        # Leak-free vitals-only filter & group labels for SHAP
│   ├── evaluation/
│   │   └── metrics.py               # Official PhysioNet utility, thresholding, calibration, plots
│   ├── io/
│   │   └── physionet.py             # Parallel .psv discovery & reader
│   └── utils/
│       └── config.py                # YAML loader & defaults
├── scripts/
│   ├── train_baseline.py            # Chunked feature cache, patient splits, XGBoost & custom LR
│   ├── train_tabular.py             # LightGBM, Optuna tuning, calibration, ensemble, 5-fold CV
│   ├── train_distill.py             # Idea 1: Full vs. Vitals-Only Direct vs. Distilled Student
│   ├── evaluate_alarm_policy.py     # Idea 3: Calibration x Threshold x Persistence/Cooldown
│   ├── evaluate_explain.py          # Explainable AI: SHAP, group share, 6-panel error analysis
│   ├── make_final_report.py         # Artifact-driven FINAL_REPORT.md & results_summary.json
│   ├── profile_memory.py            # RAM profiler (in-memory vs. streaming)
│   ├── simulate_colab.py            # Local Colab memory simulation helper
│   └── build_colab_notebook.py      # Generator for caretrajectory_colab.ipynb
├── notebooks/
│   └── caretrajectory_colab.ipynb   # Colab tabular runner
├── tests/
│   ├── test_implementation.py       # Verifies src/implementation/ against scikit-learn
│   ├── test_features.py             # Zero-lookahead, patient isolation, utility, RAM guards
│   ├── test_paper_experiments.py    # Zero lab leakage, causal alarm policy, end-to-end Idea 1/3/XAI
│   ├── test_part2.py                # LightGBM, Optuna, calibration, CV, SHAP, report tests
│   └── test_notebook.py             # Notebook syntax, flags, and isolation tests
├── models/                          # Saved model checkpoints (.joblib / .txt)
├── reports/
│   ├── full/                        # In-hospital results (40,336 patients: Idea 1, Idea 3, SHAP)
│   ├── cross_hospital/              # Set A -> Set B domain-shift & alarm-policy results
│   └── final/                       # Consolidated FINAL_REPORT.md & results_summary.json
└── requirements.txt                 # Python dependencies (classical ML only, no torch)
```

---

## Quick Usage

### 1. Activate local environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Run test suite
```powershell
python -m unittest discover -s tests -v
```

### 3. Run full pipeline (recommended on Colab CPU/T4 for 12.7 GB RAM)
```bash
# 1. Baseline (feature cache + splits.json + XGBoost + custom LR)
python scripts/train_baseline.py \
  --data_dir data/physionet_2019/training_setA data/physionet_2019/training_setB \
  --processed_dir data_processed/full --reports_dir reports/full --models_dir models/full \
  --chunk_size 500 --expected_counts training_setA=20336 training_setB=20000

# 2. LightGBM baseline (optional)
python scripts/train_tabular.py --mode lgbm \
  --processed_features data_processed/full/engineered_features.parquet \
  --splits_path reports/full/splits.json --reports_dir reports/full --models_dir models/full

# 3. Idea 1: Vitals-Only Direct + Distilled Student
python scripts/train_distill.py \
  --processed_features data_processed/full/engineered_features.parquet \
  --splits_path reports/full/splits.json --models_dir models/full --reports_dir reports/full

# 4. Idea 3: Calibration, Utility Thresholds & False-Alarm Control
python scripts/evaluate_alarm_policy.py --reports_dir reports/full

# 5. Explainable AI: Comparative SHAP + 6-panel Error Analysis
python scripts/evaluate_explain.py \
  --parquet_path data_processed/full/engineered_features.parquet \
  --splits_path reports/full/splits.json --models_dir models/full --reports_dir reports/full \
  --compare_distill

# 6. Summary report
python scripts/make_final_report.py \
  --full_reports_dir reports/full --cross_reports_dir reports/cross_hospital --output_dir reports/final
```
