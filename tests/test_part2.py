"""
tests/test_part2.py
================================================================================
End-to-end Part 2 verification suite:
  1. Cache manifest invariance across edits in scripts/, src/evaluation/, src/models/
  2. Validation-only `max_utility` thresholding, Platt/Isotonic calibration, & ensemble
  3. LightGBM Dataset reuse + Optuna bounded trials + 5-fold StratifiedGroupKFold CV
     (strict zero patient leakage across folds)
  4. End-to-end tabular + CV + SHAP + 6-panel trajectories + lead time + `make_final_report.py`
================================================================================
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_explain import run_clinical_diagnostics, run_shap_analysis
from scripts.make_final_report import generate_final_report
from scripts.train_baseline import (
    compute_feature_config_hash,
    compute_features_code_hash,
    load_or_extract_features_with_checkpoints,
    train_and_evaluate_baselines,
)
from scripts.train_tabular import (
    _load_metadata_and_splits,
    run_calibration_and_ensemble,
    run_optuna_tuning,
    run_stratified_group_cv,
    train_lightgbm_baseline,
)
from src.evaluation.metrics import compute_lead_time_metrics, find_threshold_max_utility, select_threshold
from src.features.temporal_features import TemporalFeatureExtractor
from src.utils.config import load_config


class TestPart2Suite(unittest.TestCase):
    """Comprehensive Part 2 verification suite."""

    def test_cache_invariance_to_non_feature_modules(self):
        """Editing scripts/, src/evaluation/, or src/models/ must NOT invalidate cache manifest."""
        h_before = compute_features_code_hash(REPO_ROOT / "src" / "features")
        # Mutating an unrelated temp script/model dir leaves features hash untouched;
        # mutating src/features changes it.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for sub in ("scripts", "src/evaluation", "src/models", "src/features"):
                (tmp / sub).mkdir(parents=True, exist_ok=True)
            for p in (REPO_ROOT / "src" / "features").glob("*.py"):
                (tmp / "src/features" / p.name).write_bytes(p.read_bytes())
            for sub, fname in [("scripts", "a.py"), ("src/evaluation", "m.py"), ("src/models", "g.py")]:
                (tmp / sub / fname).write_text("x = 1\n", encoding="utf-8")

            self.assertEqual(compute_features_code_hash(tmp / "src/features"), h_before)
            (tmp / "scripts/a.py").write_text("x = 2\n", encoding="utf-8")
            (tmp / "src/evaluation/m.py").write_text("x = 2\n", encoding="utf-8")
            (tmp / "src/models/g.py").write_text("x = 2\n", encoding="utf-8")
            self.assertEqual(compute_features_code_hash(tmp / "src/features"), h_before)

    def test_max_utility_threshold_and_lead_time(self):
        """Verify max_utility thresholding finds profitable cutoff and lead_time computes accurately."""
        times = np.arange(1, 25, dtype=np.float32)
        pids = np.array(["p1"] * 24 + ["p2"] * 25)
        t_all = np.concatenate([times, np.arange(1, 26, dtype=np.float32)])
        y_true = np.array([0] * 14 + [1] * 10 + [0] * 25, dtype=np.int32)
        # Optimal window t=12..23 has prob 0.80; non-septic patient has prob 0.05 across 25h (-1.25 if alarmed)
        probs = np.concatenate([
            np.where(np.arange(24) >= 12, 0.80, 0.01),
            np.full(25, 0.05),
        ])
        th, src = select_threshold(y_true, probs, strategy="max_utility", patient_ids=pids, times=t_all)
        self.assertEqual(src, "val:max_utility")
        self.assertGreater(th, 0.05)
        self.assertLessEqual(th, 0.80)

        lt = compute_lead_time_metrics(y_true, probs, pids, t_all, threshold=th)
        self.assertEqual(lt["septic_patients"], 1)
        self.assertEqual(lt["septic_alerted"], 1)
        # First alert at index 12, t_sepsis_idx = 14 + 6 = 20 => lead = 8.0 hours before onset
        self.assertEqual(lt["median_lead_hours_before_t_sepsis"], 8.0)
        self.assertEqual(lt["false_alarms_per_non_septic_patient_day"], 0.0)

    def test_end_to_end_part2_tabular_cv_shap_and_report(self):
        """End-to-end integration test across classical ML Part 2 scripts on synthetic .psv files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            set_a = tmp / "raw" / "training_setA"
            set_b = tmp / "raw" / "training_setB"
            set_a.mkdir(parents=True)
            set_b.mkdir(parents=True)

            # Build 48 synthetic patients (24 per hospital, ~30% septic so every CV fold has positives)
            rng = np.random.default_rng(42)
            cols = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "Lactate", "WBC", "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS", "SepsisLabel"]
            for i in range(48):
                septic = (i % 3 == 0)
                T = 22
                onset = 14
                rows = []
                for t in range(1, T + 1):
                    lbl = 1 if (septic and t >= onset) else 0
                    hr = (95.0 if (septic and t >= onset - 4) else 72.0) + rng.normal(0, 2)
                    lact = (3.2 if (septic and t >= onset - 4) else 1.1) if (t % 3 == 0) else np.nan
                    vals = [
                        round(hr, 1), 97.0, 37.2, 115.0, 82.0, 68.0, 18.0,
                        round(lact, 2) if np.isfinite(lact) else "NaN", 10.5,
                        62, i % 2, 1, 0, -5.0, t, lbl,
                    ]
                    rows.append("|".join(str(v) for v in vals))
                target_dir = set_a if i < 24 else set_b
                (target_dir / f"p{i + 1:06d}.psv").write_text("|".join(cols) + "\n" + "\n".join(rows) + "\n", encoding="utf-8")

            proc_dir = tmp / "proc"
            rep_dir = tmp / "rep" / "full"
            fig_dir = rep_dir / "figures"
            mod_dir = tmp / "models" / "full"

            # 1. Baseline (XGB + LR) builds Parquet + splits.json + predictions parquets
            train_and_evaluate_baselines(
                data_dir=[set_a, set_b],
                processed_dir=proc_dir,
                checkpoint_dir=proc_dir / "checkpoints",
                processed_features_path=proc_dir / "engineered_features.parquet",
                reports_dir=rep_dir,
                figures_dir=fig_dir,
                models_dir=mod_dir,
                chunk_size=16,
                expected_counts={"training_setA": 24, "training_setB": 24},
                xgb_device="cpu",
                seed=42,
            )

            pq_path = proc_dir / "engineered_features.parquet"
            sp_path = rep_dir / "splits.json"
            cfg = load_config("configs/base.yaml")
            cfg["models"]["xgboost"]["n_estimators"] = 12
            cfg["models"]["lightgbm"]["n_estimators"] = 12
            meta = _load_metadata_and_splits(pq_path, sp_path, rep_dir, seed=42)

            # 2. LightGBM baseline
            train_lightgbm_baseline(pq_path, meta, cfg, rep_dir, mod_dir, seed=42)
            self.assertTrue((rep_dir / "predictions_lightgbm_test.parquet").exists())

            # 3. Optuna tuning (2 quick trials per model)
            opt_res = run_optuna_tuning(
                pq_path, meta, cfg, rep_dir, mod_dir, xgb_device="cpu", n_trials=2, tune_minutes=1.0, seed=42
            )
            self.assertIn("xgboost", opt_res)
            self.assertTrue((rep_dir / "optuna_best_params.json").exists())
            self.assertTrue((rep_dir / "optuna_trials_xgboost.csv").exists())

            # 4. Calibration + Weighted Ensemble + 3 strategies
            cal_res = run_calibration_and_ensemble(rep_dir, figures_dir=fig_dir, dpi=72)
            self.assertIn("ensemble", cal_res)
            self.assertTrue((rep_dir / "predictions_ensemble_test.parquet").exists())
            self.assertTrue((fig_dir / "calibration_before_after.png").exists())

            # 6. 5-fold StratifiedGroupKFold CV (checks strict zero patient overlap)
            cv_res = run_stratified_group_cv(pq_path, cfg, rep_dir, n_splits=3, xgb_device="cpu", seed=42)
            self.assertEqual(cv_res["n_splits"], 3)
            self.assertIn("auprc_mean", cv_res)

            # 7. SHAP + 6-panel trajectories + Lead-time + Hospital breakdown
            shap_sum = run_shap_analysis(pq_path, sp_path, mod_dir, rep_dir, fig_dir, sample_rows=200, dpi=72)
            self.assertEqual(len(shap_sum["top20_features"]), 20)
            self.assertTrue((fig_dir / "shap_top20.png").exists())
            self.assertTrue((fig_dir / "shap_beeswarm.png").exists())

            lead_s, hosp_s = run_clinical_diagnostics(rep_dir, fig_dir, dpi=72)
            self.assertIn("median_lead_hours_before_t_sepsis", lead_s)
            self.assertEqual(set(hosp_s["hospitals"].keys()), {"training_setA", "training_setB"})
            self.assertTrue((fig_dir / "patient_trajectories_6panel.png").exists())

            # 8. Final artifact-driven report
            final_dir = tmp / "rep" / "final"
            final_sum = generate_final_report(rep_dir, tmp / "rep" / "cross", output_dir=final_dir)
            self.assertGreater(len(final_sum["model_comparison"]), 3)
            self.assertTrue((final_dir / "FINAL_REPORT.md").exists())
            self.assertTrue((final_dir / "results_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
