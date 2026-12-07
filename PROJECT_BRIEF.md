# CareTrajectory — Deep Project Brief

**Repository:** `muhammad-ahmad-amin/caretrajectory` (`main` @ `1a0307d`)  
**Version:** `1.0.0`  
**Current Milestone:** Deliverable 2 — Baseline Models & Feature Engineering

---

## 1. Project Overview & Goal

**CareTrajectory** is a non-lookahead clinical time-series machine learning pipeline built for early detection of:
- **Sepsis onset** (PhysioNet 2019 ICU `.psv` cohorts, target `SepsisLabel`)
- **Acute clinical deterioration** (planned MIMIC-IV Demo integration)

The platform is designed around strict patient-level isolation (preventing cross-patient and future lookahead leakage), class-imbalance resilience, memory efficiency (`float32` downcasting and chunked Parquet caching), and publication-grade clinical evaluation (`AUPRC` as the primary metric).

---

## 2. Repository Structure

```text
caretrajectory/
├── configs/
│   └── base.yaml                    # Master YAML configuration (features, splits, models, eval)
├── reports/
│   ├── baseline_metrics.json        # Quantitative benchmark output (latest run)
│   ├── baseline_metrics.md          # Markdown summary table
│   └── figures/                     # 300 DPI plots (ROC, PR, Calibration, Confusion, Importances)
├── scripts/
│   └── train_baseline.py            # End-to-end ingestion, caching, training & reporting script
├── src/
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py               # Clinical metrics, PhysioNet utility, 300 DPI plotting
│   ├── features/
│   │   ├── __init__.py
│   │   ├── clinical_scores.py       # Bedside physiological risk scores (SI, MSI, SIRS, qSOFA, etc.)
│   │   └── temporal_features.py     # Non-lookahead rolling stats, deltas & missingness engine
│   ├── io/
│   │   └── __init__.py              # Empty scaffold (intended for data loaders/parsers)
│   └── utils/
│       └── __init__.py              # Empty scaffold (intended for logging/config helpers)
├── tests/
│   ├── __init__.py
│   └── test_features.py             # Unit tests for scores, temporal features & metrics
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 3. What Has Already Been Done

### A. Master Configuration & Dependencies
- **`configs/base.yaml`**:
  - Defines `seed: 42`, raw/processed paths (`data/physionet_2019`, `data/mimic-iv-demo`, `data_processed`), `raw_file_format: "psv"`, and `chunk_size: 500`.
  - Lists **7 vital columns**, **26 lab columns**, and **6 demographic columns**.
  - Configures multi-horizon windows (`[6, 12, 24]` hours), aggregations (`mean`, `min`, `max`, `std`), and delta horizons (`[1, 3, 6]` hours).
  - Specifies `patient_level` split (`n_splits: 5`, `70/15/15`), Logistic Regression & XGBoost hyperparameters, and `primary_metric: "AUPRC"` (`dpi: 300`).
- **`requirements.txt`**: Specifies `pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `scipy`, `pyarrow`, `matplotlib`, `seaborn`, `pyyaml`, `joblib`, and `tqdm`.

### B. Bedside Clinical Risk Indices (`src/features/clinical_scores.py`)
Implemented 10 vectorized, `float32`, non-lookahead physiological derivations:
- **Shock Index (`score_shock_index`)**: `HR / SBP`
- **Modified Shock Index (`score_modified_shock_index`)**: `HR / MAP`
- **Age Shock Index (`score_age_shock_index`)**: `Age * (HR / SBP)`
- **Pulse Pressure (`score_pulse_pressure`)**: `SBP - DBP`
- **Imputed MAP (`score_imputed_map`)**: Preserves `MAP` when available; fills missing entries via `DBP + (SBP - DBP) / 3.0`
- **BUN/Creatinine Ratio (`score_bun_cr_ratio`)**: `BUN / Creatinine`
- **PaO2/FiO2 Ratio (`score_pf_ratio`)**: Uses `PaO2` (or falls back to `SaO2` / `O2Sat`) and normalizes `FiO2` from `%` to fraction when `> 1.0`
- **SIRS (`sirs_temp`, `sirs_hr`, `sirs_resp`, `sirs_wbc`, `sirs_score`, `sirs_positive`)**: Binary criteria and `0–4` score (`sirs_positive` when `>= 2.0`)
- **qSOFA (`qsofa_resp`, `qsofa_sbp`, `qsofa_score`)**: `Resp >= 22`, `SBP <= 100`, aggregate `0–2` score
- **Master pipeline (`compute_all_clinical_scores`)**

### C. High-Throughput Temporal Feature Engine (`src/features/temporal_features.py`)
Implemented `TemporalFeatureExtractor` (with `transform`, `fit_transform`, and functional wrapper `extract_features`):
- Strictly groups by `patient_id` and sorts chronologically by `ICULOS`, preventing any cross-patient leakage.
- Parallelizes per-patient extraction via `ThreadPoolExecutor` when cohort size exceeds 10 patients.
- Forward-fills vitals and labs *within each patient* prior to rolling calculations.
- Computes backward-looking (`closed="right"`) rolling `mean`, `min`, `max`, and `std` across configured windows (default `6h`, `12h`, `24h`).
- Computes absolute (`delta`) and relative (`reldelta`) changes over `1h`, `3h`, and `6h` for 9 priority channels (`HR`, `MAP`, `SBP`, `Resp`, `Temp`, `O2Sat`, `Lactate`, `Creatinine`, `WBC`).
- Models missingness dynamics:
  - Binary `<col>_is_measured` flags across all vital/lab channels
  - Rolling measurement frequency counts (`<col>_meas_count_<w>h`) for 8 key labs (`Lactate`, `Creatinine`, `WBC`, `Platelets`, `BUN`, `FiO2`, `pH`, `PaCO2`)
  - Elapsed time since last measurement (`<col>_hours_since_last_meas`) for 5 channels (`Lactate`, `Creatinine`, `WBC`, `MAP`, `HR`)
- Downcasts all `float64` columns to `float32`.

### D. End-to-End Baseline Training & Caching Pipeline (`scripts/train_baseline.py`)
- **Synthetic Cohort Generator (`generate_synthetic_icu_cohort`)**: Generates multi-hour ICU trajectories with progressive pre-onset sepsis dynamics for offline verification (`--use_synthetic`).
- **Multi-Dataset Ingestion**: Discovers `.psv`/`.csv` files across one or more directories (`--data_dir`), loads them concurrently with `ThreadPoolExecutor` and `PHYSIONET_DTYPES`, attaches `hospital_source` tags, and supports `--max_files` for fast trials.
- **Two-Level Fault-Tolerant Checkpointing**:
  1. Incremental chunk Parquet checkpoints (`data_processed/checkpoints/chunk_XXXX.parquet`, default 500 patients/chunk) for crash/interrupt resume.
  2. Master compiled feature cache (`data_processed/engineered_features.parquet`) with `--force_recompute` override.
- **Patient-Level Partitioning**:
  - **Stratified patient-level split**: Separately partitions positive (`SepsisLabel.max() > 0`) and negative patients (`70% / 15% / 15%`) into train/val/test sets.
  - **Cross-hospital domain transfer (`--cross_hospital`)**: Trains/validates on one `hospital_source` and tests on a second.
- **Baseline Models & Memory Guards**:
  - **XGBoost**: `tree_method="hist"`, `eval_metric="aucpr"`, `early_stopping_rounds=30`, dynamic `scale_pos_weight`, and a 200,000-row training subsample guard.
  - **Logistic Regression**: Median imputation, `np.nan_to_num`, `StandardScaler`, `class_weight="balanced"`, and a 150,000-row training subsample guard.
  - Saves `logistic_regression_baseline.joblib`, `xgboost_baseline.joblib`, `feature_medians.joblib`, and `feature_scaler.joblib` under `models/`.

### E. Evaluation & Publication Plotting Suite (`src/evaluation/metrics.py`)
- Computes `AUROC`, `AUPRC`, `Accuracy`, `Balanced_Accuracy`, `Sensitivity_Recall`, `Specificity`, `Precision_PPV`, `F1_Score`, `Brier_Score`, `PhysioNet_Utility`, and confusion counts (`TP`, `FP`, `TN`, `FN`).
- Generates 5 300-DPI figures in `reports/figures/`:
  - `roc_curves.png`
  - `precision_recall_curves.png`
  - `calibration_curves.png`
  - `confusion_matrices.png`
  - `feature_importance.png`
- Exports `reports/baseline_metrics.json` and `reports/baseline_metrics.md` (including a pure-Python Markdown table fallback).

### F. Automated Unit Tests (`tests/test_features.py`)
- **7 clinical score tests**: Shock Index, Modified Shock Index, Pulse Pressure, Imputed MAP, BUN/Creatinine ratio, SIRS, and qSOFA.
- **4 temporal extractor tests**: Zero-lookahead guarantee, patient boundary isolation, `float32` downcasting, and Parquet save/resume roundtrip.
- **2 evaluation tests**: Clinical metrics calculation and PhysioNet utility calculation.

---

## 4. Critical Findings, Bugs & Current Gaps

1. **Committed Benchmark Results Are From a Tiny Subset (Not Full PhysioNet 2019)**
   - In `reports/baseline_metrics.json`, the evaluated test partition contains only **178 rows** (`9` positive, `169` negative; prevalence `5.06%`), where Logistic Regression scored `AUROC: 1.0`, `AUPRC: 1.0`, `F1: 1.0` (`TP=9, FP=0, TN=169, FN=0`), and XGBoost scored `AUROC: 0.9704`, `AUPRC: 0.7856`, `F1: 0.8` (`TP=6, FP=0, TN=169, FN=3`, threshold `0.0078`).
   - Full PhysioNet 2019 benchmarking across Training Sets A & B (~40,000+ patients) has not yet been committed to `reports/`.

2. **Local Clone Has No Virtual Environment or Raw Dataset Yet**
   - `venv/`, `data/`, `data_processed/`, and `models/` are gitignored and absent in this fresh clone.
   - Running `python -m unittest tests/test_features.py` currently fails with `ModuleNotFoundError: No module named 'numpy'` on the system Python until a virtual environment is created and `requirements.txt` is installed.

3. **Test-Set Threshold Tuning Leakage (`src/evaluation/metrics.py` & `scripts/train_baseline.py`)**
   - `train_baseline.py` calls `compute_clinical_metrics(y_test, probs)` without passing a threshold, causing `compute_clinical_metrics` to optimize the F1 threshold (`find_optimal_threshold_f1`) directly on `y_test`. The threshold should be tuned on `y_val` and applied unchanged to `y_test`.

4. **5-Fold Cross-Validation & YAML Configs Are Partially Unwired**
   - `configs/base.yaml` specifies `n_splits: 5` (Stratified Group K-Fold), split fractions, Logistic Regression parameters, `xgboost.n_jobs: -1`, `data.chunk_size: 500`, `output.*`, and `evaluation.threshold_strategy`, but `train_baseline.py` only runs a single split and hardcodes most of these values.

5. **`hospital_source` Alignment Risk During Chunking (`scripts/train_baseline.py` lines 605–615)**
   - `chunk_features["hospital_source"] = batch_raw_df["hospital_source"].values` assigns `hospital_source` positionally after `extractor.transform(batch_raw_df)` (which groups by `patient_id` and sorts each stay by `ICULOS`). If rows are out of order or interleaved, `hospital_source` could misalign. Preserving `hospital_source` inside the extractor or mapping by `patient_id` is safer.

6. **Empty Scaffold Modules & Unused Dependencies**
   - `src/io/` and `src/utils/` contain only empty `__init__.py` files; all I/O, synthetic data generation, and checkpointing currently live inside the 1,688-line `scripts/train_baseline.py`.
   - `lightgbm>=4.0` is listed in `requirements.txt` but no LightGBM model is trained yet.
   - MIMIC-IV Demo (`data/mimic-iv-demo`) has no ingestion or schema harmonization pipeline yet.

7. **Simplified PhysioNet Utility & Untested Imports**
   - `compute_physionet_utility()` applies constant row-level rewards/penalties (`+1.0` TP, `-0.05` FP, `-1.0` FN) rather than the official PhysioNet 2019 time-shifted utility function relative to `t_sepsis`.
   - `tests/test_features.py` imports `compute_age_shock_index`, `compute_pao2_fio2_ratio`, and `train_and_evaluate_baselines` without test methods exercising them.

---

## 5. What Needs to Be Done Now (Recommended Priority Order)

### Step 1 — Environment, Data & Test Verification
- Create and activate a virtual environment, then install `requirements.txt`.
- Run `python -m unittest tests/test_features.py` to verify all existing unit tests pass locally.
- Place or link the PhysioNet 2019 dataset (`training_setA`, `training_setB`) under `data/`.

### Step 2 — Fix Pipeline Correctness & Methodology Bugs
- **Fix threshold leakage**: Tune decision thresholds (`f1_optimal` or `recall_at_90_sens`) on `y_val` and evaluate `y_test` using that fixed validation threshold.
- **Wire `configs/base.yaml` cleanly**: Read model hyperparameters, split ratios/folds, chunk size, threshold strategy, and output directories from YAML instead of hardcoding.
- **Fix `hospital_source` propagation**: Carry `hospital_source` via `patient_id` mapping or inside `TemporalFeatureExtractor` rather than positional array assignment.

### Step 3 — Run Full Real-Data Benchmarks
- Execute `scripts/train_baseline.py` on the full PhysioNet 2019 cohorts (`training_setA` + `training_setB`), as well as a `--cross_hospital` domain-transfer run (train Set A -> test Set B).
- Update `reports/baseline_metrics.json`, `reports/baseline_metrics.md`, and `reports/figures/` with full-cohort results.

### Step 4 — Strengthen Baselines & Code Architecture
- Implement **5-fold `StratifiedGroupKFold`** cross-validation reporting (`mean ± std` across folds).
- Add **LightGBM** as a third tabular baseline and **probability calibration** (Platt / isotonic scaling on validation predictions) to improve Brier scores and threshold reliability.
- Refactor file discovery, loading, synthetic cohort generation, and checkpointing out of `scripts/train_baseline.py` into `src/io/`, and logging/config loaders into `src/utils/`.
- Expand `tests/test_features.py` to test `compute_age_shock_index`, `compute_pao2_fio2_ratio`, multi-chunk checkpoint resume, `cross_hospital` splitting, and end-to-end `train_and_evaluate_baselines`.

### Step 5 — Next-Phase Modeling & Deliverables
- Build a **MIMIC-IV Demo** ingestion and feature harmonization module in `src/io/`.
- Implement **sequence / deep-learning trajectory models** (e.g., GPU-accelerated GRU/LSTM, 1D-CNN, or Transformer) to benchmark temporal representation learning against the tabular XGBoost/LightGBM baselines.
- Add **SHAP explainability** and per-patient risk trajectory plots to evaluate clinical interpretability and alert lead-time.
