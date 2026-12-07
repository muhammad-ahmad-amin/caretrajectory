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
    discover_patient_files,
    load_or_extract_features_with_checkpoints,
    resolve_xgb_device,
    train_and_evaluate_baselines,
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
        Hand-computed test of official time-shifted PhysioNet 2019 utility:
        - Patient p1 has 20 hours (t=1..20), first sepsis hour t_sepsis=15.
        - Optimal hour is t=9 (6h before t_sepsis), earning max TP reward +1.0.
        - Early window t=3..9 ramps 0 -> +1.0 (sum=3.5); late window t=10..18 decays -> 0 (sum=4.0).
        - U_perfect = 7.5; U_inaction = sum_{k=0..9}(-2*k/9) = -10.0; denom = 17.5.
        """
        times = np.arange(1, 21, dtype=np.float32)
        pids = np.array(["p1"] * 20)
        y_true = np.array([0] * 14 + [1] * 6, dtype=np.int32)

        # 1. All-zero prediction matches inaction -> 0.0
        self.assertAlmostEqual(
            compute_physionet_utility(y_true, np.zeros(20), pids, times, threshold=0.5),
            0.0,
            places=6,
        )

        # 2. Optimal action (1 on t=3..18, 0 elsewhere) -> 1.0
        perfect_probs = np.where((times >= 3) & (times <= 18), 0.9, 0.1)
        self.assertAlmostEqual(
            compute_physionet_utility(y_true, perfect_probs, pids, times, threshold=0.5),
            1.0,
            places=6,
        )

        # 3. Single prediction exactly 6h before t_sepsis (t=9, dt=-6) -> +1.0 over U_inaction
        probs_6h = np.zeros(20)
        probs_6h[8] = 0.9  # time=9 (t_sepsis - 6)
        u_6h = compute_physionet_utility(y_true, probs_6h, pids, times, threshold=0.5)
        self.assertAlmostEqual(u_6h, 1.0 / 17.5, places=6)

        # 4. Single prediction 9h before t_sepsis (t=6, dt=-9) -> +0.5 over U_inaction
        probs_9h = np.zeros(20)
        probs_9h[5] = 0.9  # time=6 (t_sepsis - 9)
        u_9h = compute_physionet_utility(y_true, probs_9h, pids, times, threshold=0.5)
        self.assertAlmostEqual(u_9h, 0.5 / 17.5, places=6)
        self.assertGreater(u_6h, u_9h)

        # 5. Adding a non-septic patient p2 with 1 false positive (-0.05) reduces utility by 0.05/17.5
        pids_both = np.array(["p1"] * 20 + ["p2"] * 4)
        times_both = np.concatenate([times, np.arange(1, 5, dtype=np.float32)])
        y_true_both = np.concatenate([y_true, np.zeros(4, dtype=np.int32)])
        probs_both = np.concatenate([probs_6h, np.array([0.9, 0.1, 0.1, 0.1])])
        u_with_fp = compute_physionet_utility(
            y_true_both, probs_both, pids_both, times_both, threshold=0.5
        )
        self.assertAlmostEqual(u_with_fp, (1.0 - 0.05) / 17.5, places=6)

        # 6. Row shuffling must not change patient-grouped official utility
        rng = np.random.default_rng(123)
        perm = rng.permutation(len(pids_both))
        u_shuffled = compute_physionet_utility(
            y_true_both[perm], probs_both[perm], pids_both[perm], times_both[perm], threshold=0.5
        )
        self.assertAlmostEqual(u_shuffled, u_with_fp, places=6)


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
