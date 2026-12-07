# CareTrajectory — Clinical Deterioration & Sepsis Prediction

GPU-Accelerated, Non-Lookahead Clinical Trajectory Intelligence Platform for early detection of sepsis onset (PhysioNet 2019) and acute deterioration (MIMIC-IV Demo).

---

## 🎯 Deliverable 2: Baseline Models & Feature Engineering

This repository contains the production-grade implementation of:
1. **High-Throughput Feature Engineering (`src/features/`)**:
   - Multi-horizon non-lookahead rolling statistics (Mean, Min, Max, Std) over **6h, 12h, and 24h** windows.
   - Physiological velocity & acceleration (rate of change over **1h, 3h, and 6h**).
   - Bedside clinical risk scores: **Shock Index (SI)**, **Modified Shock Index (MSI)**, **Age-SI**, **Pulse Pressure (PP)**, **Imputed MAP**, **BUN/Creatinine Ratio**, **PaO2/FiO2 (Horowitz Index)**, **SIRS**, and **qSOFA**.
   - Missingness indicators and observation frequency counters (modeling Missingness-Not-At-Random clinical signals).
   - Strict patient boundary preservation (zero data bleeding across patient stays).
   - Memory optimization: Automatic downcasting of float channels to `float32`.

2. **Baseline Training & Benchmarking Pipeline (`scripts/train_baseline.py`)**:
   - **Patient-Level Group K-Fold / GroupShuffleSplit**: Guaranteed isolation of patient stays between train, validation, and test partitions (eliminating patient-identity leakage).
   - **Severe Imbalance Defenses**: Dynamic calculation of `scale_pos_weight` for XGBoost and `class_weight='balanced'` for Logistic Regression.
   - **Fast Gradient Boosting**: Histogram-based tree binning (`tree_method='hist'`) with early stopping on validation AUPRC.
   - **Publication-Grade Reporting Suite (`reports/`)**: Automatically outputs 300 DPI multi-model ROC curves, Precision-Recall curves, Calibration reliability diagrams, Confusion matrices, and Top-25 Feature Importance rankings.

---

## 📁 Repository Structure

```
caretrajectory/
├── configs/
│   └── base.yaml                 # Master configuration (windows, hyperparameters, metrics)
├── src/
│   ├── features/
│   │   ├── __init__.py           # Clean package exports
│   │   ├── clinical_scores.py    # SI, MSI, SIRS, qSOFA, P/F ratio, imputed MAP
│   │   └── temporal_features.py  # Non-lookahead rolling windows, deltas & missingness
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py            # AUROC, AUPRC, PhysioNet utility, publication 300 DPI plots
│   ├── io/                       # Data loading and format parsers
│   └── utils/                    # Common logging and configuration helpers
├── scripts/
│   └── train_baseline.py         # End-to-end reproducible baseline runner
├── tests/
│   ├── __init__.py
│   └── test_features.py          # Unit tests: zero-lookahead, patient isolation, scores
├── reports/
│   ├── baseline_metrics.json     # Quantitative benchmark results
│   ├── baseline_metrics.md       # Formatted Markdown report
│   └── figures/                  # 300 DPI publication plots (ROC, PR, Calibration, Importances)
├── models/                       # Serialized model checkpoints (.joblib)
├── requirements.txt              # Production dependency specifications
└── README.md
```

---

## 🚀 Execution Guide for the Team

### 1. Environment Setup
Activate the pre-configured virtual environment:
```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Linux / macOS
source venv/bin/activate
```

### 2. Run Pipeline with Google Drive Dataset(s)

#### A. Single Dataset / Folder
```bash
python scripts/train_baseline.py --data_dir data/physionet_2019 --config configs/base.yaml
```

#### B. Multiple Datasets / Multi-Hospital Folders (e.g. Set A and Set B)
You can pass multiple directories simultaneously. The pipeline will automatically ingest both, attach hospital tags, and perform a patient-level split:
```bash
python scripts/train_baseline.py --data_dir data/training_setA data/training_setB --config configs/base.yaml
```

#### C. Cross-Hospital Domain Transfer Evaluation
To train on Hospital A and test on Hospital B (zero-shot generalizability):
```bash
python scripts/train_baseline.py --data_dir data/training_setA data/training_setB --cross_hospital --config configs/base.yaml
```

#### D. Fast Verification on Real Data (Subset of Patients)
If you want to test on a quick subset (e.g. 500 patient files) before running all 40,000 files:
```bash
python scripts/train_baseline.py --data_dir data/training_setA --max_files 500
```

### 3. Fault-Tolerant Checkpointing & Resume System

CareTrajectory implements a **Two-Level Checkpoint Architecture** so long runs can be safely interrupted (`Ctrl+C` or battery/system shutdown) and resumed without losing work:

1. **Incremental Batch Checkpoints (`data_processed/checkpoints/chunk_XXXX.parquet`)**:
   - Patient files are processed in chunks (default 500 patients per chunk).
   - Each completed chunk is immediately written to disk.
   - If the script stops halfway (e.g., at patient 15,200 out of 40,000), running it again automatically detects finished chunks and **resumes from the exact point of interruption**.
2. **Master Feature Cache (`data_processed/engineered_features.parquet`)**:
   - Once all chunks finish, they are compiled into a master compressed Parquet cache.
   - Subsequent training runs load this master cache in **under 2 seconds**, completely skipping raw file re-ingestion and feature extraction.
3. **Forcing Full Recomputation**:
   - If you modify feature logic and wish to recompute from scratch:
     ```bash
     python scripts/train_baseline.py --data_dir data/training_setA --force_recompute
     ```

### 4. Run Pipeline in Synthetic / Simulation Mode
To run, benchmark, or verify the entire pipeline without downloading gigabytes of raw data:
```bash
python scripts/train_baseline.py --use_synthetic --n_patients 150
```
*This synthesizes 150 realistic ICU patient trajectories with clinical deterioration dynamics, runs the complete feature engineering pipeline, trains Logistic Regression and XGBoost, and generates all publication-grade figures in `reports/figures/`.*

### 5. Running on Google Colab (T4 GPU)
To run full-cohort benchmarks (40,336 patients) on Google Colab with GPU-accelerated XGBoost:
1. Ensure your PhysioNet 2019 dataset is on Google Drive under `MyDrive/caretrajectory_dataset/archive/` (or `archive.zip`).
2. Open [notebooks/caretrajectory_colab.ipynb](notebooks/caretrajectory_colab.ipynb) in Google Colab and switch runtime to **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`).
3. If the repository is private, add your GitHub PAT as `GITHUB_TOKEN` in Colab Secrets.
4. Run the cells in order: the notebook mounts Drive, verifies GPU/disk/RAM, clones the repo, installs `requirements.txt`, runs unit tests (stopping on failure), copies & flattens PhysioNet 2019 onto fast local `/content` disk, restores any prior checkpoints from Drive, executes the 200-file trial, full Set A+B (`--xgb_device cuda`), and `--cross_hospital` runs, and syncs artifacts back to `MyDrive/caretrajectory_outputs`.

### 6. Run Automated Test Suite
To verify zero lookahead leakage, patient boundary isolation, and clinical calculations:
```bash
python -m unittest tests/test_features.py
```

---

## 📊 Evaluation & Artifacts

All evaluation outputs are saved to `reports/`:
- `reports/baseline_metrics.json`: Full benchmark dictionary (AUROC, AUPRC, F1, Sensitivity, Specificity, Brier score, PhysioNet Utility).
- `reports/baseline_metrics.md`: Ready-to-copy Markdown table for course reports and papers.
- `reports/figures/roc_curves.png`: Multi-model ROC comparison.
- `reports/figures/precision_recall_curves.png`: Precision-Recall curves with prevalence baseline.
- `reports/figures/calibration_curves.png`: Reliability diagram assessing probability calibration.
- `reports/figures/confusion_matrices.png`: Formatted side-by-side confusion heatmaps.
- `reports/figures/feature_importance.png`: Top-25 physiological predictors from gradient boosting.
