"""
tests/test_paper_experiments.py
================================================================================
Unit and end-to-end synthetic tests for:
  - src/features/feature_groups.py (zero lab leakage in vitals-only subset)
  - scripts/train_distill.py (Idea 1: Full vs Vitals-Only Direct vs Distilled)
  - scripts/evaluate_alarm_policy.py (Idea 3: causal persistence & cooldown)
  - scripts/evaluate_explain.py (comparative SHAP & plain-English reasons)
================================================================================
"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.evaluate_alarm_policy import (
    apply_causal_alarm_policy,
    compute_ece,
    run_alarm_policy_evaluation,
)
from scripts.evaluate_explain import run_clinical_diagnostics, run_comparative_shap
from scripts.train_baseline import generate_synthetic_icu_cohort
from scripts.train_distill import run_distillation_experiment
from src.features.feature_groups import (
    LAB_BASE_COLS,
    LAB_USING_SCORE_COLS,
    classify_feature,
    get_vitals_only_columns,
    is_missingness_feature,
)
from src.features.temporal_features import TemporalFeatureExtractor


class TestPaperExperiments(unittest.TestCase):
    def test_vitals_only_has_zero_lab_leakage(self):
        raw_df = generate_synthetic_icu_cohort(n_patients=12, seed=42)
        ext = TemporalFeatureExtractor()
        feat_df = ext.transform(raw_df)
        vitals_cols = get_vitals_only_columns(ext.feature_names_)

        self.assertGreater(len(vitals_cols), 30)
        self.assertLess(len(vitals_cols), len(ext.feature_names_))

        for col in vitals_cols:
            self.assertNotIn(col, LAB_USING_SCORE_COLS, f"Lab-using score leaked: {col}")
            self.assertNotIn("_meas_count_", col, f"Lab meas count leaked: {col}")
            for lab in LAB_BASE_COLS:
                self.assertFalse(
                    col == lab or col.startswith(lab + "_"),
                    f"Lab column leaked into vitals-only: {col}",
                )

        # Ensure _meas_count_ is recognized as a missingness feature
        self.assertTrue(is_missingness_feature("Lactate_meas_count_6h"))
        self.assertEqual(classify_feature("sirs_resp"), "clinical_scores_labs")
        self.assertEqual(classify_feature("qsofa_score"), "clinical_scores_vitals")

    def test_causal_alarm_policy_persistence_cooldown_no_lookahead(self):
        df = pd.DataFrame({
            "patient_id": ["p1"] * 10,
            "ICULOS": np.arange(1, 11, dtype=np.float32),
            "SepsisLabel": np.zeros(10, dtype=np.int32),
        })
        # Single-hour spike at hour 2, sustained run at hours 4-8
        probs_a = np.array([0.1, 0.9, 0.1, 0.8, 0.85, 0.9, 0.9, 0.8, 0.1, 0.1])
        act_k2, evt_k2 = apply_causal_alarm_policy(df, probs_a, threshold=0.5, persistence_k=2, cooldown_hours=4)

        # Spike at index 1 (hour 2) must be suppressed when persistence_k=2
        self.assertEqual(act_k2[1], 0)
        self.assertEqual(evt_k2[1], 0)
        # First alert fires at index 4 (hour 5, second consecutive hour >= 0.5)
        self.assertEqual(act_k2[4], 1)
        self.assertEqual(evt_k2[4], 1)
        # Cooldown of 4h suppresses alert events at hours 6, 7, 8 (diff < 4)
        self.assertEqual(int(np.sum(evt_k2[5:8])), 0)

        # No-lookahead check: altering hours 6..10 must not change hours 1..5
        probs_b = probs_a.copy()
        probs_b[5:] = 0.0
        act_b, evt_b = apply_causal_alarm_policy(df, probs_b, threshold=0.5, persistence_k=2, cooldown_hours=4)
        np.testing.assert_array_equal(act_k2[:5], act_b[:5])
        np.testing.assert_array_equal(evt_k2[:5], evt_b[:5])

        self.assertGreaterEqual(compute_ece(np.array([0, 1]), np.array([0.1, 0.9])), 0.0)

    def test_end_to_end_distill_alarm_and_xai(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_df = generate_synthetic_icu_cohort(n_patients=90, seed=7)
            raw_df["hospital_source"] = np.where(
                raw_df["patient_id"].str.extract(r"(\d+)")[0].astype(int) % 2 == 0,
                "training_setA",
                "training_setB",
            )
            feat_df = TemporalFeatureExtractor().transform(raw_df)
            pq_path = root / "engineered_features.parquet"
            feat_df.to_parquet(pq_path, index=False)

            pmax = feat_df.groupby("patient_id")["SepsisLabel"].max()
            pos_p = sorted(pmax[pmax == 1].index.astype(str).tolist())
            neg_p = sorted(pmax[pmax == 0].index.astype(str).tolist())

            def _split(lst):
                n = len(lst)
                a = max(1, int(n * 0.6))
                b = max(a + 1, int(n * 0.8))
                return lst[:a], lst[a:b], lst[b:]

            pt_tr, pt_va, pt_te = _split(pos_p)
            ng_tr, ng_va, ng_te = _split(neg_p)
            splits = {
                "train_patient_ids": pt_tr + ng_tr,
                "val_patient_ids": pt_va + ng_va,
                "test_patient_ids": pt_te + ng_te,
            }
            splits_path = root / "splits.json"
            splits_path.write_text(json.dumps(splits), encoding="utf-8")

            models_dir = root / "models"
            reports_dir = root / "reports"
            figures_dir = reports_dir / "figures"

            # 1. Idea 1: Distillation
            distill_res = run_distillation_experiment(
                parquet_path=pq_path,
                splits_path=splits_path,
                models_dir=models_dir,
                reports_dir=reports_dir,
                figures_dir=figures_dir,
                alpha=0.5,
                seed=42,
                reuse_teacher=False,
                dpi=100,
            )
            self.assertEqual(len(distill_res["models"]), 3)
            self.assertTrue((figures_dir / "distillation_comparison.png").exists())
            self.assertTrue((reports_dir / "distillation_metrics.json").exists())

            # 2. Idea 3: Alarm Policy
            alarm_res = run_alarm_policy_evaluation(
                reports_dir=reports_dir,
                figures_dir=figures_dir,
                persistence_grid=[1, 2],
                cooldown_grid=[0, 6],
                dpi=100,
            )
            self.assertIn("headline_model", alarm_res)
            self.assertTrue((figures_dir / "calibration_utility_comparison.png").exists())
            self.assertTrue((figures_dir / "false_alarm_pareto.png").exists())

            # 3. Comparative Explainable AI + Plain-English 6-panel alerts
            comp_shap = run_comparative_shap(
                parquet_path=pq_path,
                splits_path=splits_path,
                models_dir=models_dir,
                reports_dir=reports_dir,
                figures_dir=figures_dir,
                sample_rows=300,
                dpi=100,
            )
            self.assertEqual(set(comp_shap.keys()), {"full", "vitals_direct", "vitals_distilled"})
            self.assertTrue((figures_dir / "shap_distill_comparison.png").exists())
            self.assertTrue((figures_dir / "shap_group_share_vitals_distilled.png").exists())

            run_clinical_diagnostics(
                reports_dir=reports_dir,
                figures_dir=figures_dir,
                dpi=100,
                parquet_path=pq_path,
                models_dir=models_dir,
            )
            self.assertTrue((reports_dir / "patient_alert_explanations.json").exists())
            expl = json.loads((reports_dir / "patient_alert_explanations.json").read_text(encoding="utf-8"))
            self.assertGreater(len(expl), 0)
            self.assertGreater(len(expl[0]["top_shap_reasons"]), 0)


if __name__ == "__main__":
    unittest.main()
