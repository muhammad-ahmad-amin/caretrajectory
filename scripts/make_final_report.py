"""Builds FINAL_REPORT.md and results_summary.json strictly from saved evaluation artifacts."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _read_json_if_exists(path: Optional[Path]) -> Optional[Any]:
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            text=True,
            capture_output=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _package_versions() -> Dict[str, str]:
    pkgs = ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "optuna", "shap", "pyarrow"]
    out: Dict[str, str] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except Exception:
            out[pkg] = "not_installed"
    return out


def generate_final_report(
    full_reports_dir: Path = Path("reports/full"),
    cross_reports_dir: Path = Path("reports/cross_hospital"),
    output_dir: Path = Path("reports/final"),
    include_git_commit: bool = True,
) -> Dict[str, Any]:
    """Assembles `results_summary.json` and `FINAL_REPORT.md` strictly from saved artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = _read_json_if_exists(full_reports_dir / "splits.json")
    baseline = _read_json_if_exists(full_reports_dir / "baseline_metrics.json")
    tabular_eval = _read_json_if_exists(full_reports_dir / "tabular_evaluation.json")
    optuna_best = _read_json_if_exists(full_reports_dir / "optuna_best_params.json")
    cv_res = _read_json_if_exists(full_reports_dir / "cv_5fold_results.json")
    distill_res = _read_json_if_exists(full_reports_dir / "distillation_metrics.json")
    cross_base = _read_json_if_exists(cross_reports_dir / "baseline_metrics.json")
    cross_tab = _read_json_if_exists(cross_reports_dir / "tabular_evaluation.json")
    alarm_res = _read_json_if_exists(full_reports_dir / "alarm_policy_results.json")
    cross_alarm_res = _read_json_if_exists(cross_reports_dir / "alarm_policy_results.json")
    lead_res = _read_json_if_exists(full_reports_dir / "lead_time_metrics.json")
    hosp_res = _read_json_if_exists(full_reports_dir / "hospital_breakdown.json")
    shap_res = (
        _read_json_if_exists(full_reports_dir / "shap_summary.json")
        or _read_json_if_exists(full_reports_dir / "shap_summary_full.json")
    )
    shap_cmp = _read_json_if_exists(full_reports_dir / "shap_comparative_summary.json")

    commit = _git_commit() if include_git_commit else "unknown"
    pkg_versions = _package_versions()

    # Build unified model rows from saved metrics only
    comparison_rows: List[Dict[str, Any]] = []
    if isinstance(baseline, list):
        for m in baseline:
            comparison_rows.append(
                {
                    "stage": "in_hospital_baseline",
                    "model": m.get("model_name"),
                    "AUROC": m.get("AUROC"),
                    "AUPRC": m.get("AUPRC"),
                    "PhysioNet_Utility": m.get("PhysioNet_Utility"),
                    "Brier_Score": m.get("Brier_Score"),
                    "threshold": m.get("threshold"),
                    "threshold_source": m.get("threshold_source"),
                    "train_rows_used": m.get("train_rows_used"),
                    "subsampled": m.get("subsampled"),
                    "peak_rss_mb": m.get("peak_rss_mb"),
                }
            )

    if isinstance(tabular_eval, dict):
        for slug, obj in tabular_eval.get("models", {}).items():
            head = obj.get("calibrated_max_utility") or obj.get("strategies_raw", {}).get("max_utility", {})
            comparison_rows.append(
                {
                    "stage": "in_hospital_part2_max_utility",
                    "model": slug,
                    "AUROC": head.get("AUROC"),
                    "AUPRC": head.get("AUPRC"),
                    "PhysioNet_Utility": head.get("PhysioNet_Utility"),
                    "Brier_Score": head.get("Brier_Score"),
                    "threshold": head.get("threshold"),
                    "threshold_source": head.get("threshold_source"),
                    "calibrator": obj.get("brier", {}).get("selected_on_val"),
                }
            )
        ens_head = tabular_eval.get("ensemble", {}).get("strategies", {}).get("max_utility")
        if ens_head:
            comparison_rows.append(
                {
                    "stage": "in_hospital_ensemble_max_utility",
                    "model": "Ensemble",
                    "AUROC": ens_head.get("AUROC"),
                    "AUPRC": ens_head.get("AUPRC"),
                    "PhysioNet_Utility": ens_head.get("PhysioNet_Utility"),
                    "Brier_Score": ens_head.get("Brier_Score"),
                    "threshold": ens_head.get("threshold"),
                    "threshold_source": ens_head.get("threshold_source"),
                }
            )

    if isinstance(distill_res, dict):
        for m in distill_res.get("models", []):
            comparison_rows.append(
                {
                    "stage": "in_hospital_distillation_max_utility",
                    "model": m.get("model_name"),
                    "AUROC": m.get("AUROC"),
                    "AUPRC": m.get("AUPRC"),
                    "PhysioNet_Utility": m.get("PhysioNet_Utility"),
                    "Brier_Score": m.get("Brier_Score"),
                    "threshold": m.get("threshold"),
                    "threshold_source": m.get("threshold_source"),
                }
            )

    if isinstance(cross_base, list):
        for m in cross_base:
            comparison_rows.append(
                {
                    "stage": "cross_hospital_A_to_B",
                    "model": m.get("model_name"),
                    "AUROC": m.get("AUROC"),
                    "AUPRC": m.get("AUPRC"),
                    "PhysioNet_Utility": m.get("PhysioNet_Utility"),
                    "Brier_Score": m.get("Brier_Score"),
                    "threshold": m.get("threshold"),
                    "threshold_source": m.get("threshold_source"),
                }
            )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "package_versions": pkg_versions,
        "dataset_splits": {
            "seed": splits.get("seed") if splits else None,
            "train_patients": len(splits.get("train_patient_ids", [])) if splits else None,
            "val_patients": len(splits.get("val_patient_ids", [])) if splits else None,
            "test_patients": len(splits.get("test_patient_ids", [])) if splits else None,
        },
        "model_comparison": comparison_rows,
        "cv_5fold": cv_res,
        "optuna_best": optuna_best,
        "calibration_and_ensemble": tabular_eval,
        "distillation": distill_res,
        "alarm_policy_summary_present": bool(alarm_res),
        "cross_hospital_alarm_policy_present": bool(cross_alarm_res),
        "cross_hospital_tabular": cross_tab,
        "lead_time": lead_res,
        "hospital_breakdown": hosp_res,
        "shap": shap_res,
        "shap_comparative": shap_cmp,
    }
    (output_dir / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines: List[str] = [
        "# CareTrajectory — Final Technical & Clinical Evaluation Report",
        "",
        f"Generated strictly from saved artifacts on `{summary['generated_utc']}` (`git commit: {commit}`).",
        "",
        "## 1. Dataset & Leakage-Free Method",
        "- **Task**: Hour-by-hour early sepsis prediction (`SepsisLabel`, pre-shifted 6h ahead of onset).",
        "- **Cohort**: PhysioNet/CinC 2019 (`training_setA` + `training_setB`).",
        "- **No-Lookahead Guarantee**: Frozen causal rolling/delta feature pipeline (`src/features/*`) and causal persistence/cooldown alarm rules (pure classical ML; no neural networks).",
        "- **Patient-Level Splits**: Strictly disjoint `patient_id` partitions persisted in `splits.json`.",
    ]
    if splits:
        lines.append(
            f"- **Split Counts**: Train `{len(splits['train_patient_ids']):,}` | "
            f"Val `{len(splits['val_patient_ids']):,}` | Test `{len(splits['test_patient_ids']):,}` patients (seed `{splits.get('seed')}`)."
        )

    lines.extend(["", "## 2. Model Comparison (Test Set Metrics)"])
    if comparison_rows:
        df_cmp = pd.DataFrame(comparison_rows)
        try:
            lines.append(df_cmp.to_markdown(index=False))
        except Exception:
            lines.append(df_cmp.to_string(index=False))
    else:
        lines.append("_No model evaluation artifacts found yet._")

    lines.extend(["", "## 3. 5-Fold StratifiedGroupKFold Cross-Validation"])
    if cv_res:
        lines.append(
            f"- **AUROC**: `{cv_res['auroc_mean']:.4f} +/- {cv_res['auroc_std']:.4f}`\n"
            f"- **AUPRC**: `{cv_res['auprc_mean']:.4f} +/- {cv_res['auprc_std']:.4f}`\n"
            f"- **PhysioNet Utility**: `{cv_res['utility_mean']:.4f} +/- {cv_res['utility_std']:.4f}`"
        )
    else:
        lines.append("_5-fold CV results pending (`cv_5fold_results.json` not found)._")

    lines.extend(["", "## 4. Calibration & Weighted Ensemble"])
    if tabular_eval:
        lines.append(f"- **Ensemble Weights (tuned on Val)**: `{tabular_eval.get('ensemble', {}).get('weights')}`")
        lines.append(f"- **Ensemble Brier (Val -> Test)**: `{tabular_eval.get('ensemble', {}).get('brier_val')}` -> `{tabular_eval.get('ensemble', {}).get('brier_test')}`")
        lines.append(f"- **Methodological Limitation**: {tabular_eval.get('note_limitation')}")
    else:
        lines.append("_Calibration and ensemble evaluation pending (`tabular_evaluation.json` not found)._")

    if isinstance(distill_res, dict):
        ret = distill_res.get("retention_vs_full", {})
        lines.extend(["", "## 4b. Idea 1 — Vitals-Only Distillation"])
        fc = distill_res.get("feature_counts", {})
        lines.append(
            f"- **Features**: Full `{fc.get('full_total')}` vs. Vitals-Only `{fc.get('vitals_only_total')}` (`alpha={distill_res.get('alpha')}`)."
        )
        if "vitals_direct" in ret and "vitals_distilled" in ret:
            vd, vs = ret["vitals_direct"], ret["vitals_distilled"]
            lines.append(
                f"- **AUROC Retention vs Full**: Direct `{vd.get('auroc_ratio'):.4f}` | Distilled `{vs.get('auroc_ratio'):.4f}`"
            )

    if isinstance(alarm_res, dict) or isinstance(cross_alarm_res, dict):
        lines.extend(["", "## 4c. Idea 3 — Calibration & Alarm Policy"])
        if isinstance(alarm_res, dict):
            lines.append("- In-hospital results saved in `reports/full/alarm_policy_table.md` and `alarm_policy_results.json`.")
        if isinstance(cross_alarm_res, dict):
            lines.append("- Cross-hospital (`Set A -> Set B`) results saved in `reports/cross_hospital/alarm_policy_table.md` and `alarm_policy_results.json`.")

    lines.extend(["", "## 5. SHAP Explainability & Clinical Lead-Time Analysis"])
    if shap_res:
        lines.append(f"- **Explained Model**: `{shap_res.get('model_explained')}` on `n={shap_res.get('sample_rows')}` stratified test rows.")
        top5 = [f"`{x['feature']}` ({x['mean_abs_shap']})" for x in shap_res.get("top20_features", [])[:5]]
        lines.append(f"- **Top-5 Drivers**: {', '.join(top5)}")
        lines.append(f"- **Missingness Features in Top-20**: `{shap_res.get('missingness_features_in_top20')}`")
        lines.append(f"- **Clinical Interpretation**: {shap_res.get('clinical_note')}")
    else:
        lines.append("_SHAP summary pending._")

    if lead_res:
        lines.extend(
            [
                f"- **Lead-Time Model (`{lead_res.get('model_slug')}` @ thresh=`{lead_res.get('threshold')}`)**:",
                f"  - Septic alerted: `{lead_res.get('septic_alerted')}/{lead_res.get('septic_patients')}` (`{lead_res.get('pct_septic_alerted')}%`)",
                f"  - Median lead time before `t_sepsis`: **`{lead_res.get('median_lead_hours_before_t_sepsis')}` hours** (IQR `{lead_res.get('iqr_lead_hours')}`h)",
                f"  - Alerted >= 6h early: **`{lead_res.get('pct_alerted_ge_6h_early')}%`**",
                f"  - False alarms / non-septic patient-day: **`{lead_res.get('false_alarms_per_non_septic_patient_day')}`**",
            ]
        )

    if hosp_res and "hospitals" in hosp_res:
        lines.extend(["", "## 6. Performance by Hospital System"])
        df_h = pd.DataFrame(list(hosp_res["hospitals"].values()))
        try:
            lines.append(df_h.to_markdown(index=False))
        except Exception:
            lines.append(df_h.to_string(index=False))

    lines.extend(
        [
            "",
            "## 7. Limitations",
            "- Official PhysioNet normalized utility scores here are evaluated on local patient-level test splits of Set A + Set B and are **not directly comparable** to the hidden Challenge leaderboard test set.",
            "- Training and validation draw from two US hospital systems; cross-hospital transfer (`Set A -> Set B`) measures domain shift between those two centers only.",
            "- Retrospective ICU hourly `.psv` recordings encode clinician test-ordering habits (lab missingness rates).",
            "- Fitting post-hoc calibrators and selecting `max_utility` thresholds on the same validation fold can yield slightly optimistic validation cutoffs.",
            "",
            "## 8. Reproducibility",
            f"- **Git commit**: `{commit}`",
            f"- **Packages**: `{json.dumps(pkg_versions)}`",
        ]
    )

    (output_dir / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate CareTrajectory Final Report")
    parser.add_argument("--full_reports_dir", type=str, default="reports/full")
    parser.add_argument("--cross_reports_dir", type=str, default="reports/cross_hospital")
    parser.add_argument("--output_dir", type=str, default="reports/final")
    args = parser.parse_args()

    generate_final_report(
        full_reports_dir=Path(args.full_reports_dir),
        cross_reports_dir=Path(args.cross_reports_dir),
        output_dir=Path(args.output_dir),
    )
