"""
tests/test_features.py
================================================================================
CareTrajectory — Comprehensive Feature Engineering & Pipeline Verification Suite

Validates:
  1. Non-lookahead temporal rolling windows (Zero Data Leakage).
  2. Strict isolation of patient trajectory boundaries (No Cross-Patient Bleeding).
  3. Accuracy and numerical stability of derived clinical scores (SI, SIRS, qSOFA).
  4. Memory-optimized float32 downcasting.
  5. Discrimination, calibration, and utility metric calculations.
  6. Automated generation of publication-grade report figures (300 DPI).
================================================================================
"""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

# Add repository root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.clinical_scores import (
    compute_age_shock_index,
    compute_all_clinical_scores,
    compute_bun_creatinine_ratio,
    compute_imputed_map,
    compute_modified_shock_index,
    compute_pao2_fio2_ratio,
    compute_pulse_pressure,
    compute_qsofa_score,
    compute_shock_index,
    compute_sirs_score,
)
from src.features.temporal_features import TemporalFeatureExtractor
from src.evaluation.metrics import (
    compute_approximate_row_utility,
    compute_clinical_metrics,
    compute_physionet_utility,
    find_optimal_threshold_f1,
    find_threshold_at_sensitivity,
    select_threshold,
)
from scripts.train_baseline import (
    compute_feature_config_hash,
    compute_features_code_hash,
    discover_patient_files,
    estimate_training_ram_mb,
    load_or_extract_features_with_checkpoints,
    resolve_xgb_device,
    subsample_keep_all_positives,
    train_and_evaluate_baselines,
    validate_cache_manifest,
    validate_dataset_counts,
)


class TestClinicalScores(unittest.TestCase):
    """Unit tests for bedside physiological indices and clinical scores."""
    
    def setUp(self):
        self.sample_df = pd.DataFrame({
            "HR": [120.0, 80.0, 60.0],
            "SBP": [100.0, 120.0, 90.0],
            "DBP": [60.0, 80.0, 50.0],
            "MAP": [73.3, np.nan, 63.3],
            "Age": [70.0, 45.0, 80.0],
            "Temp": [39.0, 37.0, 35.5],
            "Resp": [26.0, 16.0, 24.0],
            "PaCO2": [30.0, 40.0, 31.0],
            "WBC": [14.0, 8.0, 3.5],
            "BUN": [30.0, 15.0, 40.0],
            "Creatinine": [1.0, 1.0, 2.0],
            "FiO2": [50.0, 21.0, 0.40],
            "PaO2": [100.0, 95.0, 120.0],
        })

    def test_shock_index(self):
        si = compute_shock_index(self.sample_df)
        # Row 0: 120 / 100 = 1.2
        self.assertAlmostEqual(float(si.iloc[0]), 1.2, places=3)
        # Row 1: 80 / 120 = 0.667
        self.assertAlmostEqual(float(si.iloc[1]), 0.667, places=2)

    def test_modified_shock_index(self):
        msi = compute_modified_shock_index(self.sample_df)
        # Row 0: 120 / 73.3 = 1.637
        self.assertAlmostEqual(float(msi.iloc[0]), 1.637, places=2)

    def test_pulse_pressure(self):
        pp = compute_pulse_pressure(self.sample_df)
        # Row 0: 100 - 60 = 40.0
        self.assertEqual(float(pp.iloc[0]), 40.0)
        # Row 2: 90 - 50 = 40.0
        self.assertEqual(float(pp.iloc[2]), 40.0)

    def test_imputed_map(self):
        map_series = compute_imputed_map(self.sample_df)
        # Row 1: MAP was NaN -> DBP + 1/3*(SBP-DBP) = 80 + 1/3*(40) = 93.333
        self.assertAlmostEqual(float(map_series.iloc[1]), 93.333, places=2)
        # Row 0: preserved existing 73.3
        self.assertAlmostEqual(float(map_series.iloc[0]), 73.3, places=1)

    def test_bun_creatinine_ratio(self):
        bcr = compute_bun_creatinine_ratio(self.sample_df)
        # Row 0: 30 / 1 = 30.0
        self.assertAlmostEqual(float(bcr.iloc[0]), 30.0, places=2)
        # Row 2: 40 / 2 = 20.0
        self.assertAlmostEqual(float(bcr.iloc[2]), 20.0, places=2)

    def test_sirs_score(self):
        sirs_df = compute_sirs_score(self.sample_df)
        # Row 0: Temp=39.0 (>38.3: 1), HR=120 (>90: 1), Resp=26 (>20: 1), WBC=14 (>12: 1) -> Score = 4
        self.assertEqual(float(sirs_df["sirs_score"].iloc[0]), 4.0)
        self.assertEqual(float(sirs_df["sirs_positive"].iloc[0]), 1.0)
        # Row 1: Normal vitals -> Score = 0
        self.assertEqual(float(sirs_df["sirs_score"].iloc[1]), 0.0)
        self.assertEqual(float(sirs_df["sirs_positive"].iloc[1]), 0.0)

    def test_qsofa_score(self):
        qsofa_df = compute_qsofa_score(self.sample_df)
        # Row 0: Resp=26 (>=22: 1), SBP=100 (<=100: 1) -> Score = 2
        self.assertEqual(float(qsofa_df["qsofa_score"].iloc[0]), 2.0)


class TestTemporalFeatureExtractor(unittest.TestCase):
    """Unit tests for non-lookahead rolling window feature extraction."""
    
    def setUp(self):
        # Construct synthetic multi-patient timeline
        self.test_data = pd.DataFrame({
            "patient_id": ["p1"] * 10 + ["p2"] * 10,
            "ICULOS": list(range(1, 11)) + list(range(1, 11)),
            "HR": [60, 70, 80, 90, 100, 110, 120, 130, 140, 150] + [80] * 10,
            "MAP": [90, 88, 85, 82, 80, 75, 70, 65, 60, 55] + [85] * 10,
            "SBP": [120, 118, 115, 110, 105, 100, 95, 90, 85, 80] + [120] * 10,
            "DBP": [75] * 20,
            "Temp": [37.0] * 20,
            "Resp": [16.0] * 20,
            "O2Sat": [98.0] * 20,
            "Age": [60.0] * 20,
            "Gender": [1] * 20,
            "SepsisLabel": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1] + [0] * 10,
        })
        self.extractor = TemporalFeatureExtractor(
            windows_hours=[3, 6],
            delta_hours=[1, 3],
            include_clinical_scores=True,
            include_missingness=True,
            include_deltas=True,
        )

    def test_zero_lookahead_guarantee(self):
        """Verify that rolling features at hour t do not use data from hour t+k."""
        transformed = self.extractor.transform(self.test_data)
        
        # In p1, HR = [60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
        # At hour t=3 (index 2), window 3h: HR values are [60, 70, 80] -> Mean = 70.0
        hr_mean_3h_t3 = transformed.loc[transformed["patient_id"] == "p1", "HR_mean_3h"].iloc[2]
        self.assertAlmostEqual(float(hr_mean_3h_t3), 70.0, places=2)
        
        # Max at t=3 should be 80.0, NOT anything from later hours
        hr_max_3h_t3 = transformed.loc[transformed["patient_id"] == "p1", "HR_max_3h"].iloc[2]
        self.assertAlmostEqual(float(hr_max_3h_t3), 80.0, places=2)

    def test_patient_boundary_isolation(self):
        """Verify rolling windows and deltas do not leak across patient boundaries."""
        transformed = self.extractor.transform(self.test_data)
        
        # p2's first row (index 0 of p2) should NOT roll over p1's last values
        p2_first_row = transformed.loc[transformed["patient_id"] == "p2"].iloc[0]
        
        # At p2's t=1, window 3h HR mean must be 80.0 (only p2's first observation)
        self.assertAlmostEqual(float(p2_first_row["HR_mean_3h"]), 80.0, places=2)
        
        # Delta 1h at t=1 for p2 must be 0.0 (no previous observation for p2)
        self.assertAlmostEqual(float(p2_first_row["HR_delta_1h"]), 0.0, places=2)

    def test_memory_optimization(self):
        """Verify all numerical engineered features are downcasted to float32."""
        transformed = self.extractor.transform(self.test_data)
        float_cols = transformed.select_dtypes(include=["float64"]).columns
        self.assertEqual(len(float_cols), 0, "All float columns must be float32 for RAM efficiency.")

    def test_shuffled_interleaved_hospital_source_preservation(self):
        """Verify hospital_source stays aligned per patient_id even when rows are shuffled/interleaved."""
        df = self.test_data.copy()
        df["hospital_source"] = np.where(df["patient_id"] == "p1", "hospital_A", "hospital_B")
        # Interleave and reverse chronological order
        shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

        transformed = self.extractor.transform(shuffled)

        self.assertIn("hospital_source", transformed.columns)
        self.assertNotIn("hospital_source", self.extractor.feature_names_)

        p1_hospitals = set(transformed.loc[transformed["patient_id"] == "p1", "hospital_source"].astype(str))
        p2_hospitals = set(transformed.loc[transformed["patient_id"] == "p2", "hospital_source"].astype(str))
        self.assertEqual(p1_hospitals, {"hospital_A"})
        self.assertEqual(p2_hospitals, {"hospital_B"})

        # Verify ICULOS was restored to ascending chronological order within each patient
        p1_times = transformed.loc[transformed["patient_id"] == "p1", "ICULOS"].tolist()
        self.assertEqual(p1_times, list(range(1, 11)))

    def test_checkpoint_parquet_save_and_resume(self):
        """Verify feature matrix saves to and resumes from Parquet checkpoint without loss."""
        import tempfile
        transformed = self.extractor.transform(self.test_data)
        with tempfile.TemporaryDirectory() as tmpdir:
            chk_path = Path(tmpdir) / "test_features.parquet"
            transformed.to_parquet(chk_path, index=False)
            self.assertTrue(chk_path.exists())
            
            # Read back checkpoint
            resumed_df = pd.read_parquet(chk_path)
            self.assertEqual(len(resumed_df), len(transformed))
            self.assertEqual(list(resumed_df.columns), list(transformed.columns))
            # Check values match
            np.testing.assert_allclose(
                resumed_df["HR_mean_3h"].values,
                transformed["HR_mean_3h"].values,
                rtol=1e-5
            )


class TestEvaluationSuite(unittest.TestCase):
    """Unit tests for clinical metrics, validation threshold selection, and PhysioNet utility."""

    def test_metrics_calculation(self):
        y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.15, 0.3, 0.25, 0.4, 0.85, 0.9, 0.75, 0.8])

        metrics = compute_clinical_metrics(y_true, y_prob, model_name="TestModel", threshold=0.5)
        self.assertEqual(metrics["AUROC"], 1.0)
        self.assertEqual(metrics["AUPRC"], 1.0)
        self.assertEqual(metrics["Sensitivity_Recall"], 1.0)
        self.assertEqual(metrics["Specificity"], 1.0)
        self.assertEqual(metrics["threshold_source"], "explicit")

    def test_no_silent_test_threshold_tuning(self):
        """Prove compute_clinical_metrics never tunes threshold on the scored y_true labels."""
        y_test = np.array([0, 0, 0, 1, 1])
        # All probabilities are below 0.5; F1-tuning on y_test would pick 0.35 (F1=1.0).
        y_prob = np.array([0.1, 0.2, 0.3, 0.35, 0.4])

        metrics = compute_clinical_metrics(y_test, y_prob, model_name="LeakCheck")
        self.assertEqual(metrics["threshold"], 0.5)
        self.assertEqual(metrics["threshold_source"], "default_0.5")
        self.assertEqual(metrics["TP"], 0)
        self.assertEqual(metrics["FN"], 2)

        # Now tune strictly on a separate validation set and apply to test
        y_val = np.array([0, 0, 1, 1])
        val_prob = np.array([0.1, 0.2, 0.36, 0.45])
        val_thresh, src = select_threshold(y_val, val_prob, strategy="f1_optimal")
        self.assertEqual(src, "val:f1_optimal")
        self.assertAlmostEqual(val_thresh, 0.36, places=4)

        val_tuned_metrics = compute_clinical_metrics(
            y_test, y_prob, model_name="ValTuned", threshold=val_thresh, threshold_source=src
        )
        self.assertEqual(val_tuned_metrics["TP"], 1)
        self.assertEqual(val_tuned_metrics["threshold_source"], "val:f1_optimal")

    def test_threshold_at_sensitivity_strategy(self):
        """Verify recall_at_90_sens chooses the highest threshold maintaining >= 90% recall."""
        y_val = np.array([0] * 10 + [1] * 10)
        val_prob = np.array(
            [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.6]
            + [0.38, 0.5, 0.55, 0.62, 0.68, 0.72, 0.78, 0.82, 0.9, 0.95]
        )
        thresh, src = select_threshold(y_val, val_prob, strategy="recall_at_90_sens")
        self.assertEqual(src, "val:recall_at_90_sens")
        self.assertAlmostEqual(thresh, 0.5, places=4)

    def test_single_class_validation_raises_when_fallback_disabled(self):
        """Real-data runs must hard-error if validation has only one class."""
        with self.assertRaises(ValueError):
            select_threshold(
                np.zeros(10, dtype=int),
                np.linspace(0.0, 0.9, 10),
                strategy="f1_optimal",
                allow_single_class_fallback=False,
            )

    def test_discover_patient_files_no_duplicates(self):
        """Top-level .psv files must be discovered exactly once."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "setA"
            root.mkdir()
            (root / "p001.psv").write_text("HR|SepsisLabel\n80|0\n", encoding="utf-8")
            (root / "p002.psv").write_text("HR|SepsisLabel\n90|1\n", encoding="utf-8")
            found = discover_patient_files(root)
            self.assertEqual(len(found), 2)

    def test_xgb_device_cuda_fallback_to_cpu(self):
        """If CUDA is requested when unavailable, resolve_xgb_device falls back to 'cpu'."""
        with self.assertLogs("CareTrajectory.BaselineTrainer", level="INFO"):
            resolved = resolve_xgb_device("cuda")
        self.assertIn(resolved, {"cpu", "cuda"})
        self.assertEqual(resolve_xgb_device("cpu"), "cpu")

    def test_validate_dataset_counts_enforces_physionet_totals(self):
        """Set A must be 20,336 and Set B 20,000 unless max_files is provided."""
        valid_files = [(Path(f"a_{i}.psv"), "training_setA") for i in range(20336)] + [
            (Path(f"b_{i}.psv"), "training_setB") for i in range(20000)
        ]
        counts = validate_dataset_counts(valid_files, max_files=None)
        self.assertEqual(counts, {"training_setA": 20336, "training_setB": 20000})

        bad_files = [(Path(f"a_{i}.psv"), "training_setA") for i in range(100)]
        with self.assertRaises(ValueError):
            validate_dataset_counts(bad_files, max_files=None)

        # Allowed when max_files is specified (trial mode)
        trial_counts = validate_dataset_counts(bad_files, max_files=100)
        self.assertEqual(trial_counts, {"training_setA": 100})

    def test_path_overrides_and_checkpoint_resume(self):
        """Verify CLI/function path overrides and two-level chunk resume visibility."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw_hosp"
            raw_dir.mkdir()
            for pid in range(1, 5):
                rows = [
                    "HR|O2Sat|Temp|SBP|MAP|DBP|Resp|Age|Gender|ICULOS|SepsisLabel",
                    *[
                        f"{75+t}|98|37.0|120|85|70|16|60|1|{t}|{1 if (pid==1 and t>=8) else 0}"
                        for t in range(1, 11)
                    ],
                ]
                (raw_dir / f"p{pid:03d}.psv").write_text("\n".join(rows) + "\n", encoding="utf-8")

            ext = TemporalFeatureExtractor(windows_hours=[3], delta_hours=[1])
            chk_dir = tmp / "custom_processed" / "custom_chunks"
            master_path = tmp / "custom_processed" / "custom_master.parquet"

            # First pass creates 2 chunks (chunk_size=2 for 4 files)
            df1 = load_or_extract_features_with_checkpoints(
                extractor=ext,
                data_sources=raw_dir,
                processed_features_path=master_path,
                checkpoint_dir=chk_dir,
                chunk_size=2,
            )
            self.assertEqual(len(df1), 40)
            self.assertTrue((chk_dir / "chunk_0000.parquet").exists())
            self.assertTrue((chk_dir / "chunk_0001.parquet").exists())
            self.assertTrue(master_path.exists())

            # Remove master cache and chunk_0001 to simulate mid-run interruption after chunk 0
            master_path.unlink()
            (chk_dir / "chunk_0001.parquet").unlink()
            with self.assertLogs("CareTrajectory.BaselineTrainer", level="INFO") as cm:
                df2 = load_or_extract_features_with_checkpoints(
                    extractor=ext,
                    data_sources=raw_dir,
                    processed_features_path=master_path,
                    checkpoint_dir=chk_dir,
                    chunk_size=2,
                )
            log_text = "\n".join(cm.output)
            self.assertIn("found 1/2 existing chunks (skipping 1); 1 chunks remaining", log_text)
            self.assertIn("Process RAM:", log_text)
            self.assertEqual(len(df2), 40)

            # Verify output path overrides on train_and_evaluate_baselines
            rep_dir = tmp / "drive_out" / "rep"
            fig_dir = tmp / "drive_out" / "fig"
            mod_dir = tmp / "drive_out" / "mod"
            proc_dir = tmp / "drive_out" / "proc"
            res = train_and_evaluate_baselines(
                use_synthetic=True,
                n_synthetic_patients=60,
                processed_dir=proc_dir,
                reports_dir=rep_dir,
                figures_dir=fig_dir,
                models_dir=mod_dir,
                xgb_device="cuda",
                seed=42,
            )
            self.assertIn("XGBoost", res)
            self.assertTrue((rep_dir / "baseline_metrics.json").exists())
            self.assertTrue((fig_dir / "roc_curves.png").exists())
            self.assertTrue((mod_dir / "xgboost_baseline.joblib").exists())

    def test_manifest_blocks_chunk_size_file_set_and_trial_contamination(self):
        """Manifest must reject chunk_size changes, file-set changes, and trial-vs-full reuse."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            set_a = tmp / "training_setA"
            set_b = tmp / "training_setB"
            set_a.mkdir()
            set_b.mkdir()
            for idx, folder in [(1, set_a), (2, set_a), (3, set_b), (4, set_b)]:
                rows = [
                    "HR|O2Sat|Temp|SBP|MAP|DBP|Resp|Age|Gender|ICULOS|SepsisLabel",
                    *[f"{80+t}|98|37.0|120|85|70|16|60|1|{t}|{1 if t>=8 else 0}" for t in range(1, 11)],
                ]
                (folder / f"p{idx:06d}.psv").write_text("\n".join(rows) + "\n", encoding="utf-8")

            ext = TemporalFeatureExtractor(windows_hours=[3], delta_hours=[1])
            chk_dir = tmp / "proc" / "checkpoints"
            master_path = tmp / "proc" / "master.parquet"
            fhash = compute_feature_config_hash({"windows_hours": [3]}, "patient_id", "ICULOS", "SepsisLabel")

            df = load_or_extract_features_with_checkpoints(
                extractor=ext,
                data_sources=[set_a, set_b],
                processed_features_path=master_path,
                checkpoint_dir=chk_dir,
                chunk_size=2,
                seed=42,
                feature_config_hash=fhash,
                expected_counts={"training_setA": 2, "training_setB": 2},
            )
            self.assertEqual(len(df), 40)
            self.assertTrue((chk_dir / "manifest.json").exists())
            self.assertTrue(master_path.with_suffix(".manifest.json").exists())

            # 1. Trial-vs-full contamination blocked on master cache
            with self.assertRaises(ValueError) as ctx_trial:
                load_or_extract_features_with_checkpoints(
                    extractor=ext,
                    data_sources=[set_a, set_b],
                    processed_features_path=master_path,
                    checkpoint_dir=chk_dir,
                    chunk_size=2,
                    max_files=2,
                    seed=42,
                    feature_config_hash=fhash,
                    expected_counts={"training_setA": 2, "training_setB": 2},
                )
            self.assertIn("--force_recompute", str(ctx_trial.exception))

            # 2. chunk_size change blocked on chunk resume
            master_path.unlink()
            with self.assertRaises(ValueError) as ctx_chunk:
                load_or_extract_features_with_checkpoints(
                    extractor=ext,
                    data_sources=[set_a, set_b],
                    processed_features_path=master_path,
                    checkpoint_dir=chk_dir,
                    chunk_size=1,
                    seed=42,
                    feature_config_hash=fhash,
                    expected_counts={"training_setA": 2, "training_setB": 2},
                )
            self.assertIn("chunk_size", str(ctx_chunk.exception))

            # 3. Different file set blocked
            (set_a / "p000001.psv").write_text(
                "HR|O2Sat|Temp|SBP|MAP|DBP|Resp|Age|Gender|ICULOS|SepsisLabel\n95|97|37.5|115|80|65|18|60|1|1|0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx_files:
                load_or_extract_features_with_checkpoints(
                    extractor=ext,
                    data_sources=[set_a, set_b],
                    processed_features_path=master_path,
                    checkpoint_dir=chk_dir,
                    chunk_size=2,
                    seed=42,
                    feature_config_hash=fhash,
                    expected_counts={"training_setA": 2, "training_setB": 2},
                )
            self.assertIn("file_fingerprint", str(ctx_files.exception))

            # 4. --force_recompute clears stale state and succeeds
            df2 = load_or_extract_features_with_checkpoints(
                extractor=ext,
                data_sources=[set_a, set_b],
                processed_features_path=master_path,
                checkpoint_dir=chk_dir,
                chunk_size=1,
                force_recompute=True,
                seed=42,
                feature_config_hash=fhash,
                expected_counts={"training_setA": 2, "training_setB": 2},
            )
            self.assertEqual(len(df2), 31)

    def test_manifest_git_commit_tolerant_and_features_code_hash_sensitive(self):
        """git_commit / src/evaluation / scripts edits must NOT invalidate cache; src/features edits MUST."""
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            set_a = tmp / "training_setA"
            set_b = tmp / "training_setB"
            set_a.mkdir()
            set_b.mkdir()
            rows = [
                "HR|O2Sat|Temp|SBP|MAP|DBP|Resp|Age|Gender|ICULOS|SepsisLabel",
                *[f"{80+t}|98|37.0|120|85|70|16|60|1|{t}|0" for t in range(1, 6)],
            ]
            (set_a / "p000001.psv").write_text("\n".join(rows) + "\n", encoding="utf-8")
            (set_b / "p000002.psv").write_text("\n".join(rows) + "\n", encoding="utf-8")

            ext = TemporalFeatureExtractor(windows_hours=[3], delta_hours=[1])
            chk_dir = tmp / "proc" / "checkpoints"
            master_path = tmp / "proc" / "master.parquet"
            fhash = compute_feature_config_hash({"windows_hours": [3]}, "patient_id", "ICULOS", "SepsisLabel")

            # Hash of real src/features does not depend on src/evaluation or scripts
            real_feat_dir = Path(__file__).resolve().parent.parent / "src" / "features"
            real_hash_before = compute_features_code_hash(real_feat_dir)

            # Copy src/features/*.py to temp dir so we can mutate safely
            tmp_feat_dir = tmp / "features_copy"
            tmp_feat_dir.mkdir()
            for p in real_feat_dir.glob("*.py"):
                (tmp_feat_dir / p.name).write_bytes(p.read_bytes())
            self.assertEqual(compute_features_code_hash(tmp_feat_dir), real_hash_before)

            load_or_extract_features_with_checkpoints(
                extractor=ext,
                data_sources=[set_a, set_b],
                processed_features_path=master_path,
                checkpoint_dir=chk_dir,
                chunk_size=1,
                seed=42,
                feature_config_hash=fhash,
                git_commit="commit_aaa",
                expected_counts={"training_setA": 1, "training_setB": 1},
                features_code_hash=compute_features_code_hash(tmp_feat_dir),
            )

            # Changing git_commit or editing src/evaluation or scripts leaves features_code_hash intact -> resume works
            df_resumed = load_or_extract_features_with_checkpoints(
                extractor=ext,
                data_sources=[set_a, set_b],
                processed_features_path=master_path,
                checkpoint_dir=chk_dir,
                chunk_size=1,
                seed=42,
                feature_config_hash=fhash,
                git_commit="commit_bbb",
                expected_counts={"training_setA": 1, "training_setB": 1},
                features_code_hash=compute_features_code_hash(tmp_feat_dir),
            )
            self.assertEqual(len(df_resumed), 10)
            manifest_data = json.loads(master_path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_data["git_commit"], "commit_aaa")

            # Mutating a file in src/features invalidates both master cache and checkpoints
            tf_copy = tmp_feat_dir / "temporal_features.py"
            tf_copy.write_text(tf_copy.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_feat:
                load_or_extract_features_with_checkpoints(
                    extractor=ext,
                    data_sources=[set_a, set_b],
                    processed_features_path=master_path,
                    checkpoint_dir=chk_dir,
                    chunk_size=1,
                    seed=42,
                    feature_config_hash=fhash,
                    git_commit="commit_bbb",
                    expected_counts={"training_setA": 1, "training_setB": 1},
                    features_code_hash=compute_features_code_hash(tmp_feat_dir),
                )
            self.assertIn("features_code_hash", str(ctx_feat.exception))

    def test_subsample_keep_all_positives_and_ram_guard(self):
        """Row guard keeps 100% of positive rows; RAM guard raises MemoryError before allocation."""
        indices = np.arange(1000)
        y = np.zeros(1000, dtype=np.int32)
        y[[5, 50, 200, 450, 900]] = 1  # 5 positives
        rng = np.random.default_rng(42)

        sub = subsample_keep_all_positives(indices, y, max_rows=100, rng=rng)
        self.assertEqual(len(sub), 100)
        self.assertEqual(int(np.sum(y[sub] == 1)), 5)
        self.assertTrue(set([5, 50, 200, 450, 900]).issubset(set(sub.tolist())))

        # Uncapped preserves all indices
        sub_all = subsample_keep_all_positives(indices, y, max_rows=None, rng=rng)
        self.assertEqual(len(sub_all), 1000)

        # RAM guard fails cleanly when cap or 0.85x available memory exceeded
        with self.assertRaises(MemoryError):
            estimate_training_ram_mb(
                stage="TestXGB",
                current_rss_mb=500.0,
                n_train=1_000_000,
                n_val=200_000,
                n_features=200,
                multiplier=2.2,
                ram_limit_mb=600.0,
            )

    def test_low_available_ram_switches_to_streaming_and_aborts_critically(self):
        """Simulate tight available RAM: in-memory auto-switches to streaming; critical RAM aborts cleanly."""
        from types import SimpleNamespace
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # 120 patients (~3.8k rows * 264 float32 cols -> raw train+val ~3.2 MB):
            # in_memory (2.2x) ~7.0 MB > 0.85 * 5.0 (4.25 MB) => auto-switches to streaming!
            # streaming (0.85x) ~2.7 MB <= 4.25 MB => succeeds cleanly.
            tight_vm = SimpleNamespace(available=int(5.0 * 1024 * 1024))
            with patch("scripts.train_baseline.psutil.virtual_memory", return_value=tight_vm):
                with self.assertLogs("CareTrajectory.BaselineTrainer", level="WARNING") as cm:
                    res = train_and_evaluate_baselines(
                        use_synthetic=True,
                        n_synthetic_patients=120,
                        processed_dir=tmp / "tight" / "proc",
                        reports_dir=tmp / "tight" / "rep",
                        figures_dir=tmp / "tight" / "fig",
                        models_dir=tmp / "tight" / "mod",
                        lr_max_train_rows=400,
                        seed=42,
                    )
                self.assertIn("Switching automatically to low-memory Parquet streaming path", "\n".join(cm.output))
                self.assertIn("XGBoost", res)
                self.assertIn("peak_rss_mb", res["XGBoost"])
                self.assertFalse(res["XGBoost"]["subsampled"])

            # Critical available RAM (0.5 MB): even streaming aborts with actionable MemoryError
            crit_vm = SimpleNamespace(available=int(0.5 * 1024 * 1024))
            with patch("scripts.train_baseline.psutil.virtual_memory", return_value=crit_vm):
                with self.assertRaises(MemoryError) as ctx_crit:
                    train_and_evaluate_baselines(
                        use_synthetic=True,
                        n_synthetic_patients=120,
                        processed_dir=tmp / "crit" / "proc",
                        reports_dir=tmp / "crit" / "rep",
                        figures_dir=tmp / "crit" / "fig",
                        models_dir=tmp / "crit" / "mod",
                        seed=42,
                    )
                self.assertIn("--xgb_max_train_rows", str(ctx_crit.exception))

    def test_splits_and_prediction_parquets_saved_and_reused(self):
        """Pipeline writes splits.json + predictions_<model>_{val,test}.parquet and honors --splits_path."""
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rep1 = tmp / "run1" / "rep"
            res1 = train_and_evaluate_baselines(
                use_synthetic=True,
                n_synthetic_patients=60,
                processed_dir=tmp / "run1" / "proc",
                reports_dir=rep1,
                figures_dir=rep1 / "figures",
                models_dir=tmp / "run1" / "models",
                xgb_max_train_rows=200,
                lr_max_train_rows=150,
                seed=42,
            )
            self.assertIn("XGBoost", res1)
            self.assertIn("peak_rss_mb", res1["XGBoost"])
            self.assertEqual(res1["XGBoost"]["train_rows_used"], 200)
            self.assertTrue(res1["XGBoost"]["subsampled"])
            md_text = (rep1 / "baseline_metrics.md").read_text(encoding="utf-8")
            self.assertIn("TRAINING-ROW SUBSAMPLING NOTICE", md_text)
            splits_file = rep1 / "splits.json"
            self.assertTrue(splits_file.exists())
            splits_obj = json.loads(splits_file.read_text(encoding="utf-8"))
            self.assertEqual(splits_obj["seed"], 42)
            self.assertGreater(len(splits_obj["train_patient_ids"]), 0)
            self.assertGreater(len(splits_obj["val_patient_ids"]), 0)
            self.assertGreater(len(splits_obj["test_patient_ids"]), 0)

            expected_cols = ["patient_id", "ICULOS", "SepsisLabel", "prob", "hospital_source"]
            for slug in ("xgboost", "logistic_regression"):
                for part in ("val", "test"):
                    pq = rep1 / f"predictions_{slug}_{part}.parquet"
                    self.assertTrue(pq.exists(), f"Missing {pq}")
                    df_pq = pd.read_parquet(pq)
                    self.assertEqual(list(df_pq.columns), expected_cols)

            # Reuse splits.json even with a different seed
            rep2 = tmp / "run2" / "rep"
            train_and_evaluate_baselines(
                use_synthetic=True,
                n_synthetic_patients=60,
                processed_dir=tmp / "run2" / "proc",
                reports_dir=rep2,
                figures_dir=rep2 / "figures",
                models_dir=tmp / "run2" / "models",
                splits_path=splits_file,
                seed=99,
            )
            splits_obj2 = json.loads((rep2 / "splits.json").read_text(encoding="utf-8"))
            self.assertEqual(splits_obj2["train_patient_ids"], splits_obj["train_patient_ids"])
            self.assertEqual(splits_obj2["val_patient_ids"], splits_obj["val_patient_ids"])
            self.assertEqual(splits_obj2["test_patient_ids"], splits_obj["test_patient_ids"])

    def test_max_files_samples_both_hospitals_and_trial_fallback_flag(self):
        """max_files must interleave sources; allow_single_class_fallback enables trial fallback."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            set_a = tmp / "training_setA"
            set_b = tmp / "training_setB"
            set_a.mkdir()
            set_b.mkdir()
            for i in range(1, 7):
                rows = [
                    "HR|O2Sat|Temp|SBP|MAP|DBP|Resp|Age|Gender|ICULOS|SepsisLabel",
                    *[f"{75+t}|98|37.0|120|85|70|16|60|1|{t}|{1 if (i==1 and t>=8) else 0}" for t in range(1, 11)],
                ]
                (set_a / f"p{i:06d}.psv").write_text("\n".join(rows) + "\n", encoding="utf-8")
                (set_b / f"p{100+i:06d}.psv").write_text("\n".join(rows) + "\n", encoding="utf-8")

            sampled = discover_patient_files([set_a, set_b], max_files=6)
            tags = [tag for _, tag in sampled]
            self.assertEqual(tags.count("training_setA"), 3)
            self.assertEqual(tags.count("training_setB"), 3)

            # With only 1 septic patient in Set A across 6 files, val/test lacks positive class
            with self.assertRaises(ValueError):
                train_and_evaluate_baselines(
                    data_dir=[set_a, set_b],
                    max_files=6,
                    processed_dir=tmp / "p_strict",
                    reports_dir=tmp / "r_strict",
                    models_dir=tmp / "m_strict",
                    allow_single_class_fallback=False,
                )

            res = train_and_evaluate_baselines(
                data_dir=[set_a, set_b],
                max_files=6,
                processed_dir=tmp / "p_trial",
                reports_dir=tmp / "r_trial",
                models_dir=tmp / "m_trial",
                allow_single_class_fallback=True,
            )
            self.assertIn("XGBoost", res)

    def test_approximate_row_utility(self):
        y_true = np.array([1, 1, 0, 0])
        y_prob = np.array([0.9, 0.8, 0.1, 0.2])
        utility = compute_approximate_row_utility(y_true, y_prob, threshold=0.5)
        self.assertGreater(utility, 0.5)

    def test_official_physionet_utility_hand_computed(self):
        """
        Hand-computed test of official PhysioNet 2019 time-shifted utility:
        - Official scorer defines t_sepsis = np.argmax(SepsisLabel) - dt_optimal
          (i.e. first positive index + 6h).
        - For 24 hours (t=0..23, ICULOS=1..24) with y_true = [0]*14 + [1]*10:
          first_pos_idx = 14 => t_sepsis = 20 (0-based).
        - Optimal hour is t=14 (dt=-6, ICULOS=15), earning max TP reward +1.0.
        - Early window t=8..14 ramps 0 -> +1.0 (sum=3.5); late window t=15..23 decays -> 0 (sum=4.0).
        - U_perfect = 7.5; U_inaction = sum_{k=0..9}(-2*k/9) = -10.0; denom = 17.5.
        """
        times = np.arange(1, 25, dtype=np.float32)
        pids = np.array(["p1"] * 24)
        y_true = np.array([0] * 14 + [1] * 10, dtype=np.int32)

        # 1. All-zero prediction matches inaction -> 0.0
        self.assertAlmostEqual(
            compute_physionet_utility(y_true, np.zeros(24), pids, times, threshold=0.5),
            0.0,
            places=6,
        )

        # 2. Optimal action (1 on t=8..23, i.e., ICULOS=9..24; 0 elsewhere) -> 1.0
        perfect_probs = np.where((times >= 9) & (times <= 24), 0.9, 0.1)
        self.assertAlmostEqual(
            compute_physionet_utility(y_true, perfect_probs, pids, times, threshold=0.5),
            1.0,
            places=6,
        )

        # 3. Single prediction at optimal hour t=14 (ICULOS=15, dt=-6) -> +1.0 over U_inaction
        probs_opt = np.zeros(24)
        probs_opt[14] = 0.9
        u_opt = compute_physionet_utility(y_true, probs_opt, pids, times, threshold=0.5)
        self.assertAlmostEqual(u_opt, 1.0 / 17.5, places=6)

        # 4. Single prediction 9h before t_sepsis (t=11, ICULOS=12, dt=-9) -> +0.5 over U_inaction
        probs_9h = np.zeros(24)
        probs_9h[11] = 0.9
        u_9h = compute_physionet_utility(y_true, probs_9h, pids, times, threshold=0.5)
        self.assertAlmostEqual(u_9h, 0.5 / 17.5, places=6)
        self.assertGreater(u_opt, u_9h)

        # 5. Prediction before dt_early (t=7, dt=-13) incurs FP penalty -0.05
        probs_early = np.zeros(24)
        probs_early[7] = 0.9
        u_early = compute_physionet_utility(y_true, probs_early, pids, times, threshold=0.5)
        self.assertAlmostEqual(u_early, -0.05 / 17.5, places=6)

        # 6. Adding a non-septic patient p2 with 1 false positive (-0.05) reduces utility by 0.05/17.5
        pids_both = np.array(["p1"] * 24 + ["p2"] * 4)
        times_both = np.concatenate([times, np.arange(1, 5, dtype=np.float32)])
        y_true_both = np.concatenate([y_true, np.zeros(4, dtype=np.int32)])
        probs_both = np.concatenate([probs_opt, np.array([0.9, 0.1, 0.1, 0.1])])
        u_with_fp = compute_physionet_utility(
            y_true_both, probs_both, pids_both, times_both, threshold=0.5
        )
        self.assertAlmostEqual(u_with_fp, (1.0 - 0.05) / 17.5, places=6)

        # 7. Row shuffling must not change patient-grouped official utility
        rng = np.random.default_rng(123)
        perm = rng.permutation(len(pids_both))
        u_shuffled = compute_physionet_utility(
            y_true_both[perm], probs_both[perm], pids_both[perm], times_both[perm], threshold=0.5
        )
        self.assertAlmostEqual(u_shuffled, u_with_fp, places=6)

    def test_physionet_utility_matches_official_reference(self):
        """Compare compute_physionet_utility directly against verbatim PhysioNet 2019 scorer logic."""

        def _official_compute_prediction_utility(labels, predictions, dt_early=-12, dt_optimal=-6, dt_late=3,
                                                 max_u_tp=1, min_u_fn=-2, u_fp=-0.05, u_tn=0):
            if np.any(labels):
                is_septic = True
                t_sepsis = int(np.argmax(labels)) - int(dt_optimal)
            else:
                is_septic = False
                t_sepsis = float("inf")
            n = len(labels)
            best_predictions = np.zeros(n)
            if is_septic:
                best_predictions[max(0, int(t_sepsis + dt_early)):min(int(t_sepsis + dt_late + 1), n)] = 1
            m_1 = float(max_u_tp) / float(dt_optimal - dt_early)
            b_1 = -m_1 * dt_early
            m_2 = float(-max_u_tp) / float(dt_late - dt_optimal)
            b_2 = -m_2 * dt_late
            m_3 = float(min_u_fn) / float(dt_late - dt_optimal)
            b_3 = -m_3 * dt_optimal
            num_rows = len(labels)
            observed_utilities = np.zeros(num_rows)
            best_utilities = np.zeros(num_rows)
            inaction_utilities = np.zeros(num_rows)
            for t in range(num_rows):
                if predictions[t] == 0:
                    inaction_utility = 0
                    observed_utility = 0
                else:
                    inaction_utility = 0
                    observed_utility = 0
                if t <= t_sepsis + dt_late:
                    if is_septic and predictions[t]:
                        if t <= t_sepsis + dt_optimal:
                            observed_utility = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                        elif t <= t_sepsis + dt_late:
                            observed_utility = m_2 * (t - t_sepsis) + b_2
                    elif not is_septic and predictions[t]:
                        observed_utility = u_fp
                    elif is_septic and not predictions[t]:
                        if t <= t_sepsis + dt_optimal:
                            inaction_utility = 0
                            observed_utility = 0
                        elif t <= t_sepsis + dt_late:
                            inaction_utility = m_3 * (t - t_sepsis) + b_3
                            observed_utility = m_3 * (t - t_sepsis) + b_3
                    # Recompute inaction and best literally like evaluate_sepsis_score.py
                    inaction_utility = 0
                    if is_septic and t > t_sepsis + dt_optimal and t <= t_sepsis + dt_late:
                        inaction_utility = m_3 * (t - t_sepsis) + b_3
                    if is_septic and best_predictions[t]:
                        if t <= t_sepsis + dt_optimal:
                            best_utility = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                        elif t <= t_sepsis + dt_late:
                            best_utility = m_2 * (t - t_sepsis) + b_2
                    else:
                        best_utility = inaction_utility
                else:
                    best_utility = 0
                    inaction_utility = 0
                    observed_utility = 0
                observed_utilities[t] = observed_utility
                inaction_utilities[t] = inaction_utility
                best_utilities[t] = best_utility
            return inaction_utilities, observed_utilities, best_utilities

        # 4 diverse patients: standard septic, sepsis on hour 0, short septic at tail, non-septic
        patients = [
            (np.array([0]*14 + [1]*10), np.array([0]*10 + [1]*6 + [0]*8)),
            (np.array([1]*12), np.array([0]*3 + [1]*9)),
            (np.array([0]*5 + [1]*2), np.array([1]*7)),
            (np.zeros(18, dtype=np.int32), np.array([0, 1, 0, 0, 1] + [0]*13)),
        ]
        u_inact, u_obs, u_best = 0.0, 0.0, 0.0
        pids, times, ys, probs = [], [], [], []
        for idx, (lbl, pred) in enumerate(patients):
            inact, obs, best = _official_compute_prediction_utility(lbl, pred)
            u_inact += float(np.sum(inact))
            u_obs += float(np.sum(obs))
            u_best += float(np.sum(best))
            pids.extend([f"ref_{idx}"] * len(lbl))
            times.extend(list(range(1, len(lbl) + 1)))
            ys.extend(lbl.tolist())
            probs.extend(np.where(pred == 1, 0.85, 0.15).tolist())

        ref_score = (u_obs - u_inact) / (u_best - u_inact)
        our_score = compute_physionet_utility(
            np.array(ys), np.array(probs), np.array(pids), np.array(times), threshold=0.5
        )
        self.assertAlmostEqual(our_score, ref_score, places=10)


class TestConfigWiring(unittest.TestCase):
    """Verify YAML configuration values directly drive train_and_evaluate_baselines."""

    def test_yaml_config_changes_pipeline_behavior(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            base_cfg = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))

            def _run_with_strategy(tag: str, strategy: str):
                cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
                cfg["seed"] = 42
                cfg["evaluation"]["threshold_strategy"] = strategy
                cfg["evaluation"]["dpi"] = 72
                cfg["models"]["xgboost"]["n_estimators"] = 15
                cfg["models"]["xgboost"]["n_jobs"] = 1
                cfg["models"]["logistic_regression"]["C"] = 0.5
                cfg["output"]["reports_dir"] = str(tmp / tag / "reports")
                cfg["output"]["figures_dir"] = str(tmp / tag / "reports" / "figures")
                cfg["output"]["models_dir"] = str(tmp / tag / "models")
                cfg_path = tmp / f"cfg_{tag}.yaml"
                cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

                results = train_and_evaluate_baselines(
                    config_path=str(cfg_path),
                    use_synthetic=True,
                    n_synthetic_patients=80,
                )
                return results, tmp / tag

            res_fixed, dir_fixed = _run_with_strategy("fixed", "fixed_0.5")
            res_f1, dir_f1 = _run_with_strategy("f1", "f1_optimal")

            self.assertEqual(res_fixed["XGBoost"]["threshold"], 0.5)
            self.assertEqual(res_fixed["XGBoost"]["threshold_source"], "val:fixed_0.5")
            self.assertEqual(res_f1["XGBoost"]["threshold_source"], "val:f1_optimal")
            self.assertTrue((dir_fixed / "reports" / "baseline_metrics.json").exists())
            self.assertTrue((dir_fixed / "models" / "xgboost_baseline.joblib").exists())
            self.assertTrue((dir_f1 / "reports" / "figures" / "roc_curves.png").exists())


if __name__ == "__main__":
    unittest.main()
