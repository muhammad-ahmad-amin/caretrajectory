"""Explainable AI: SHAP rankings, group attribution, lead-time stats, and 6-panel trajectories."""

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train_baseline import _load_split_float32_from_parquet
from src.evaluation.metrics import (
    compute_clinical_metrics,
    compute_lead_time_metrics,
    select_threshold,
)
from src.features.feature_groups import (
    METADATA_COLS,
    classify_feature,
    is_missingness_feature,
)

logger = logging.getLogger("CareTrajectory.Explain")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [CareTrajectory.Explain] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _load_tree_model(fpath: Path) -> Tuple[Any, str]:
    if fpath.suffix.lower() == ".txt":
        return lgb.Booster(model_file=str(fpath)), fpath.stem
    clf = joblib.load(fpath)
    return (clf.get_booster() if hasattr(clf, "get_booster") else clf), fpath.stem


def _format_plain_reason(feat: str, val: float, shap_val: float) -> str:
    arrow = "UP" if shap_val > 0 else "DOWN"
    if "_is_measured" in feat:
        base = feat.replace("_is_measured", "")
        state = "measured" if val >= 0.5 else "not measured"
        return f"{base} {state} ({arrow} {shap_val:+.2f})"
    if "_hours_since_last_meas" in feat:
        base = feat.replace("_hours_since_last_meas", "")
        return f"{base} last seen {val:.0f}h ago ({arrow} {shap_val:+.2f})"
    if "_meas_count_" in feat:
        return f"{feat}={val:.0f} ({arrow} {shap_val:+.2f})"
    if np.isnan(val):
        return f"{feat}=missing ({arrow} {shap_val:+.2f})"
    return f"{feat}={val:.2f} ({arrow} {shap_val:+.2f})"


def run_shap_analysis(
    parquet_path: Path,
    splits_path: Path,
    models_dir: Path,
    reports_dir: Path,
    figures_dir: Path,
    sample_rows: int = 20_000,
    seed: int = 42,
    dpi: int = 300,
    model_path: Optional[Path] = None,
    feature_cols_override: Optional[List[str]] = None,
    output_tag: str = "",
) -> Dict[str, Any]:
    """Runs TreeExplainer on a stratified test sample and plots top-20, beeswarm, and group share."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Pick specified model or best available tree model
    model_obj = None
    model_name = "none"
    if model_path is not None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        model_obj, model_name = _load_tree_model(model_path)
    else:
        for candidate_name, fname in [
            ("XGBoost (Tuned)", "xgboost_tuned.joblib"),
            ("LightGBM (Tuned)", "lightgbm_tuned.txt"),
            ("XGBoost", "xgboost_baseline.joblib"),
            ("LightGBM", "lightgbm.txt"),
        ]:
            fpath = models_dir / fname
            if fpath.exists():
                model_obj, _ = _load_tree_model(fpath)
                model_name = candidate_name
                break

    if model_obj is None:
        raise FileNotFoundError(f"No saved XGBoost/LightGBM model found in {models_dir}")

    schema_names = pq.read_schema(parquet_path).names
    if feature_cols_override is not None:
        feature_cols = [c for c in feature_cols_override if c in schema_names]
    else:
        feature_cols = [c for c in schema_names if c not in METADATA_COLS]
    meta_df = pd.read_parquet(parquet_path, columns=["patient_id", "SepsisLabel"])

    sp = json.loads(splits_path.read_text(encoding="utf-8"))
    test_pids = {str(p) for p in sp["test_patient_ids"]}
    test_mask = meta_df["patient_id"].astype(str).isin(test_pids).to_numpy()
    y_all = meta_df["SepsisLabel"].to_numpy(dtype=np.int32)
    test_idx = np.flatnonzero(test_mask)
    del meta_df

    # Stratified test-row sample (preserve proportional class balance up to `sample_rows`)
    rng = np.random.default_rng(seed)
    if len(test_idx) > sample_rows:
        pos_i = test_idx[y_all[test_idx] == 1]
        neg_i = test_idx[y_all[test_idx] == 0]
        frac = float(sample_rows) / float(len(test_idx))
        n_pos_s = min(len(pos_i), max(min(len(pos_i), 1), int(round(len(pos_i) * frac))))
        n_neg_s = min(len(neg_i), max(0, sample_rows - n_pos_s))
        chosen = np.sort(
            np.concatenate([
                rng.choice(pos_i, size=n_pos_s, replace=False) if n_pos_s > 0 else np.empty(0, dtype=np.int64),
                rng.choice(neg_i, size=n_neg_s, replace=False) if n_neg_s > 0 else np.empty(0, dtype=np.int64),
            ])
        )
    else:
        chosen = test_idx

    sample_mask = np.zeros(len(y_all), dtype=bool)
    sample_mask[chosen] = True
    X_sample, y_sample = _load_split_float32_from_parquet(parquet_path, sample_mask, feature_cols, "SepsisLabel")

    explainer = shap.TreeExplainer(model_obj)
    sv = explainer.shap_values(X_sample)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv, dtype=np.float32)

    mean_abs = np.mean(np.abs(sv), axis=0)
    total_mean_abs = float(np.sum(mean_abs)) + 1e-12
    top_idx = np.argsort(mean_abs)[::-1][:20]
    top_features = [
        {
            "feature": feature_cols[int(i)],
            "mean_abs_shap": round(float(mean_abs[int(i)]), 6),
            "group": classify_feature(feature_cols[int(i)]),
            "is_missingness_feature": is_missingness_feature(feature_cols[int(i)]),
        }
        for i in top_idx
    ]

    # Group attribution share across ALL features (vitals vs labs vs scores vs missingness)
    group_totals: Dict[str, float] = {
        "vitals": 0.0,
        "labs": 0.0,
        "clinical_scores_vitals": 0.0,
        "clinical_scores_labs": 0.0,
        "missingness_vitals": 0.0,
        "missingness_labs": 0.0,
        "demographics": 0.0,
        "other": 0.0,
    }
    for i, fname in enumerate(feature_cols):
        group_totals[classify_feature(fname)] += float(mean_abs[i])
    group_share_pct = {
        k: round(100.0 * v / total_mean_abs, 2) for k, v in group_totals.items()
    }

    suffix = f"_{output_tag}" if output_tag else ""

    # Top-20 bar plot
    fig_bar, ax = plt.subplots(figsize=(9, 7), dpi=dpi)
    names = [d["feature"] for d in top_features][::-1]
    vals = [d["mean_abs_shap"] for d in top_features][::-1]
    colors = ["#F59E0B" if d["is_missingness_feature"] else "#0284C7" for d in top_features][::-1]
    ax.barh(names, vals, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_xlabel("Mean |SHAP value| (log-odds impact)")
    ax.set_title(f"Top-20 SHAP Drivers — {model_name} (n={len(X_sample):,} test rows)\n(Amber = Missingness/Ordering Behavior; Blue = Physiology)")
    ax.grid(True, linestyle="--", alpha=0.4, axis="x")
    plt.tight_layout()
    fig_bar.savefig(figures_dir / f"shap_top20{suffix}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig_bar)

    # Beeswarm plot
    plt.figure(figsize=(10, 7.5), dpi=dpi)
    X_sample_df = pd.DataFrame(X_sample, columns=feature_cols)
    shap.summary_plot(sv, X_sample_df, max_display=20, show=False)
    plt.title(f"SHAP Beeswarm — {model_name} (n={len(X_sample):,} stratified test rows)")
    plt.tight_layout()
    plt.savefig(figures_dir / f"shap_beeswarm{suffix}.png", dpi=dpi, bbox_inches="tight")
    plt.close()

    # Group attribution bar plot
    group_labels = [
        ("vitals", "Vitals (val/roll/delta)", "#0284C7"),
        ("labs", "Labs (val/roll/delta)", "#1E3A8A"),
        ("clinical_scores_vitals", "Scores (Vitals-only)", "#10B981"),
        ("clinical_scores_labs", "Scores (Lab-using)", "#047857"),
        ("missingness_vitals", "Missingness (Vitals)", "#FBBF24"),
        ("missingness_labs", "Missingness (Labs)", "#D97706"),
        ("demographics", "Demographics", "#64748B"),
    ]
    fig_grp, axg = plt.subplots(figsize=(8.5, 4.5), dpi=dpi)
    glabs = [lbl for k, lbl, _ in group_labels if group_share_pct[k] > 0.0]
    gvals = [group_share_pct[k] for k, _, _ in group_labels if group_share_pct[k] > 0.0]
    gcols = [col for k, _, col in group_labels if group_share_pct[k] > 0.0]
    bars = axg.barh(glabs[::-1], gvals[::-1], color=gcols[::-1], edgecolor="black", linewidth=0.4)
    for b, v in zip(bars, gvals[::-1]):
        axg.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
    axg.set_xlabel("% of Total Mean |SHAP| Attribution", fontweight="bold")
    axg.set_title(f"SHAP Attribution by Feature Group — {model_name}", fontweight="bold")
    axg.set_xlim(0, max(gvals, default=10.0) * 1.18)
    axg.grid(True, linestyle="--", alpha=0.4, axis="x")
    plt.tight_layout()
    fig_grp.savefig(figures_dir / f"shap_group_share{suffix}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig_grp)

    missingness_in_top20 = [d["feature"] for d in top_features if d["is_missingness_feature"]]
    summary = {
        "model_explained": model_name,
        "output_tag": output_tag or "default",
        "num_features": len(feature_cols),
        "sample_rows": int(len(X_sample)),
        "sample_positives": int(np.sum(y_sample == 1)),
        "group_share_pct": group_share_pct,
        "missingness_total_share_pct": round(
            group_share_pct["missingness_vitals"] + group_share_pct["missingness_labs"], 2
        ),
        "top20_features": top_features,
        "missingness_features_in_top20": missingness_in_top20,
        "clinical_note": (
            "Missingness, measurement-count, and hours-since-measured features reflect clinician "
            "lab-ordering and bedside monitoring frequency (care-process signals) rather than direct physiology."
        ),
    }
    (reports_dir / f"shap_summary{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        f"SHAP complete for {model_name} on {len(X_sample):,} rows -> shap_top20{suffix}.png / shap_group_share{suffix}.png"
    )
    return summary


def _select_best_model_and_threshold(reports_dir: Path) -> Tuple[str, float, str]:
    """Selects highest test-AUPRC (or headline Ensemble) prediction file + its val max_utility threshold."""
    tab_json = reports_dir / "tabular_evaluation.json"
    if tab_json.exists():
        data = json.loads(tab_json.read_text(encoding="utf-8"))
        best_slug = "ensemble" if (reports_dir / "predictions_ensemble_test.parquet").exists() else None
        if best_slug == "ensemble" and "ensemble" in data and "strategies" in data["ensemble"]:
            mu = data["ensemble"]["strategies"].get("max_utility", {})
            return "ensemble", float(mu.get("threshold", 0.5)), "ensemble"

    # Fallback: evaluate available test parquets directly via validation split
    best_slug = "xgboost"
    best_auprc = -1.0
    from src.implementation import average_precision_score

    for p in sorted(reports_dir.glob("predictions_*_val.parquet")):
        slug = p.stem[len("predictions_") : -len("_val")]
        if not (reports_dir / f"predictions_{slug}_test.parquet").exists():
            continue
        vdf = pd.read_parquet(p)
        yv = vdf["SepsisLabel"].to_numpy(dtype=np.int32)
        if len(np.unique(yv)) >= 2:
            ap = float(average_precision_score(yv, vdf["prob"].to_numpy()))
            if ap > best_auprc:
                best_auprc = ap
                best_slug = slug

    vdf = pd.read_parquet(reports_dir / f"predictions_{best_slug}_val.parquet")
    th, src = select_threshold(
        vdf["SepsisLabel"].to_numpy(dtype=np.int32),
        vdf["prob"].to_numpy(),
        strategy="max_utility",
        allow_single_class_fallback=(len(np.unique(vdf["SepsisLabel"])) < 2),
        patient_ids=vdf["patient_id"].to_numpy(),
        times=vdf["ICULOS"].to_numpy(dtype=np.float32),
    )
    return best_slug, float(th), src


def run_comparative_shap(
    parquet_path: Path,
    splits_path: Path,
    models_dir: Path,
    reports_dir: Path,
    figures_dir: Path,
    sample_rows: int = 10_000,
    seed: int = 42,
    dpi: int = 300,
) -> Dict[str, Any]:
    """Compares SHAP group attribution across Full, Vitals-Only Direct, and Distilled models."""
    vitals_cols_file = models_dir / "vitals_only_columns.json"
    if not vitals_cols_file.exists():
        raise FileNotFoundError(f"Missing {vitals_cols_file}; run scripts/train_distill.py first.")
    vitals_cols = json.loads(vitals_cols_file.read_text(encoding="utf-8"))

    teacher_path = None
    for fname in ("xgboost_tuned.joblib", "teacher_full_xgboost.joblib", "xgboost_baseline.joblib"):
        if (models_dir / fname).exists():
            teacher_path = models_dir / fname
            break

    runs: List[Tuple[str, str, Optional[Path], Optional[List[str]]]] = [
        ("full", "Full (Vitals+Labs)", teacher_path, None),
        ("vitals_direct", "Vitals-Only (Direct)", models_dir / "vitals_direct_xgboost.joblib", vitals_cols),
        ("vitals_distilled", "Vitals-Only (Distilled)", models_dir / "vitals_distilled_xgboost.joblib", vitals_cols),
    ]

    summaries: Dict[str, Any] = {}
    for tag, label, mpath, fcols in runs:
        if mpath is None or not mpath.exists():
            continue
        s = run_shap_analysis(
            parquet_path=parquet_path,
            splits_path=splits_path,
            models_dir=models_dir,
            reports_dir=reports_dir,
            figures_dir=figures_dir,
            sample_rows=sample_rows,
            seed=seed,
            dpi=dpi,
            model_path=mpath,
            feature_cols_override=fcols,
            output_tag=tag,
        )
        s["display_label"] = label
        summaries[tag] = s

    if summaries:
        tags = list(summaries.keys())
        labels = [summaries[t]["display_label"] for t in tags]
        buckets = [
            ("Vitals", ["vitals"], "#0284C7"),
            ("Labs", ["labs"], "#1E3A8A"),
            ("Clinical Scores", ["clinical_scores_vitals", "clinical_scores_labs"], "#10B981"),
            ("Missingness Clues", ["missingness_vitals", "missingness_labs"], "#F59E0B"),
            ("Demographics", ["demographics"], "#64748B"),
        ]
        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=dpi)
        bottoms = np.zeros(len(tags), dtype=np.float64)
        for blabel, keys, color in buckets:
            vals = np.array([
                sum(summaries[t]["group_share_pct"].get(k, 0.0) for k in keys) for t in tags
            ])
            ax.bar(labels, vals, bottom=bottoms, label=blabel, color=color, edgecolor="white", linewidth=0.7)
            bottoms += vals
        ax.set_ylabel("% of Total Mean |SHAP| Attribution", fontweight="bold")
        ax.set_ylim(0, 105)
        ax.set_title("Explainable AI: How Attribution Shifts Without Lab Tests", fontweight="bold")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35, axis="y")
        plt.tight_layout()
        fig.savefig(figures_dir / "shap_distill_comparison.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    out_path = reports_dir / "shap_comparative_summary.json"
    out_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


def _explain_patient_rows(
    parquet_path: Optional[Path],
    models_dir: Optional[Path],
    targets: List[Tuple[str, float]],
) -> Dict[Tuple[str, float], List[str]]:
    """Computes top-3 plain-English SHAP reasons for specific (patient_id, ICULOS) rows."""
    if parquet_path is None or models_dir is None or not targets:
        return {}
    if not parquet_path.exists():
        return {}

    mpath = None
    for fname in ("xgboost_tuned.joblib", "teacher_full_xgboost.joblib", "xgboost_baseline.joblib", "lightgbm_tuned.txt", "lightgbm.txt"):
        if (models_dir / fname).exists():
            mpath = models_dir / fname
            break
    if mpath is None:
        return {}

    model_obj, _ = _load_tree_model(mpath)
    schema_names = pq.read_schema(parquet_path).names
    feature_cols = [c for c in schema_names if c not in METADATA_COLS]
    pid_set = {p for p, _ in targets}
    target_set = {(p, float(t)) for p, t in targets}

    pf = pq.ParquetFile(parquet_path)
    parts: List[pd.DataFrame] = []
    for rg_idx in range(pf.num_row_groups):
        rg_pid = pf.read_row_group(rg_idx, columns=["patient_id"]).to_pandas()["patient_id"].astype(str)
        mask = rg_pid.isin(pid_set).to_numpy()
        if not np.any(mask):
            continue
        df_rg = pf.read_row_group(rg_idx, columns=["patient_id", "ICULOS"] + feature_cols).to_pandas()
        df_rg = df_rg.loc[mask].copy()
        df_rg["_key"] = list(zip(df_rg["patient_id"].astype(str), df_rg["ICULOS"].astype(float)))
        df_rg = df_rg.loc[df_rg["_key"].isin(target_set)]
        if not df_rg.empty:
            parts.append(df_rg)
    if not parts:
        return {}
    df = pd.concat(parts, ignore_index=True)

    X_rows = df[feature_cols].to_numpy(dtype=np.float32)
    explainer = shap.TreeExplainer(model_obj)
    sv = explainer.shap_values(X_rows)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv, dtype=np.float32)

    out: Dict[Tuple[str, float], List[str]] = {}
    for i in range(len(df)):
        row_sv = sv[i]
        top3 = np.argsort(np.abs(row_sv))[::-1][:3]
        reasons = [
            _format_plain_reason(feature_cols[int(j)], float(X_rows[i, int(j)]), float(row_sv[int(j)]))
            for j in top3
        ]
        out[df["_key"].iloc[i]] = reasons
    return out


def run_clinical_diagnostics(
    reports_dir: Path,
    figures_dir: Path,
    dpi: int = 300,
    parquet_path: Optional[Path] = None,
    models_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Computes lead-time metrics, hospital-stratified metrics (Set A vs Set B),
    and generates the 6-panel per-patient trajectory figure from saved test parquets.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    best_slug, threshold, thresh_src = _select_best_model_and_threshold(reports_dir)
    test_df = pd.read_parquet(reports_dir / f"predictions_{best_slug}_test.parquet")

    # 1. Lead time & false alarm burden
    lead_stats = compute_lead_time_metrics(
        y_true=test_df["SepsisLabel"].to_numpy(dtype=np.int32),
        y_prob=test_df["prob"].to_numpy(dtype=np.float64),
        patient_ids=test_df["patient_id"].to_numpy(),
        times=test_df["ICULOS"].to_numpy(dtype=np.float32),
        threshold=threshold,
    )
    lead_stats["model_slug"] = best_slug
    lead_stats["threshold"] = round(float(threshold), 6)
    lead_stats["threshold_source"] = thresh_src
    (reports_dir / "lead_time_metrics.json").write_text(json.dumps(lead_stats, indent=2), encoding="utf-8")

    # 2. Results by hospital_source
    hosp_breakdown: Dict[str, Any] = {"model_slug": best_slug, "threshold": round(float(threshold), 6), "hospitals": {}}
    for hosp, grp in test_df.groupby("hospital_source"):
        hosp_breakdown["hospitals"][str(hosp)] = compute_clinical_metrics(
            grp["SepsisLabel"].to_numpy(dtype=np.int32),
            grp["prob"].to_numpy(dtype=np.float64),
            model_name=f"{best_slug}_{hosp}",
            threshold=threshold,
            threshold_source=thresh_src,
            patient_ids=grp["patient_id"].to_numpy(),
            times=grp["ICULOS"].to_numpy(dtype=np.float32),
        )
    (reports_dir / "hospital_breakdown.json").write_text(json.dumps(hosp_breakdown, indent=2), encoding="utf-8")

    # 3. Per-patient 6-panel trajectory selection (3 timely, 1 late, 1 missed, 1 false alarm)
    timely, late, missed, false_alarm = [], [], [], []
    for pid, grp in test_df.groupby("patient_id"):
        g = grp.sort_values("ICULOS", kind="mergesort").reset_index(drop=True)
        pt = g["SepsisLabel"].to_numpy(dtype=np.int32)
        pp = g["prob"].to_numpy(dtype=np.float64)
        alarms = np.flatnonzero(pp >= threshold)
        if np.any(pt == 1):
            t_sepsis_idx = int(np.argmax(pt == 1)) + 6
            if len(alarms) == 0:
                missed.append((str(pid), g, t_sepsis_idx, None))
            else:
                lead = t_sepsis_idx - int(alarms[0])
                if lead >= 3:
                    timely.append((str(pid), g, t_sepsis_idx, int(alarms[0])))
                else:
                    late.append((str(pid), g, t_sepsis_idx, int(alarms[0])))
        else:
            if len(alarms) > 0:
                false_alarm.append((str(pid), g, None, int(alarms[0])))

    selected: List[Tuple[str, Tuple[Any, ...]]] = []
    for i, item in enumerate(timely[:3]):
        selected.append((f"Timely Alert #{i+1}", item))
    for item in late[:1]:
        selected.append(("Late Alert", item))
    for item in missed[:1]:
        selected.append(("Missed Sepsis", item))
    for item in false_alarm[:1]:
        selected.append(("False Alarm (Non-Septic)", item))

    # Fill up to 6 gracefully on tiny synthetic test cohorts if any bucket is empty
    all_pool = [(f"Septic Trajectory", x) for x in timely[3:] + late[1:] + missed[1:]] + [
        (f"Non-Septic Trajectory", x) for x in false_alarm[1:]
    ]
    for label, item in all_pool:
        if len(selected) >= 6:
            break
        selected.append((label, item))

    if selected:
        # Compute per-alert plain-English SHAP reasons at the first alert (or peak risk if missed)
        explain_targets: List[Tuple[str, float]] = []
        target_for_panel: List[Tuple[str, float]] = []
        for _, (pid, g, t_sep_idx, first_al_idx) in selected:
            hrs = g["ICULOS"].to_numpy(dtype=np.float32)
            probs = g["prob"].to_numpy(dtype=np.float32)
            row_idx = int(first_al_idx) if first_al_idx is not None else int(np.argmax(probs))
            key = (str(pid), float(hrs[row_idx]))
            target_for_panel.append(key)
            explain_targets.append(key)

        explanations_map = _explain_patient_rows(parquet_path, models_dir, explain_targets)
        explanations_dump: List[Dict[str, Any]] = []

        fig, axes = plt.subplots(3, 2, figsize=(13.5, 11.5), dpi=dpi)
        axes_flat = axes.flatten()
        for ax_idx, ax in enumerate(axes_flat):
            if ax_idx >= len(selected):
                ax.axis("off")
                continue
            cat_title, (pid, g, t_sep_idx, first_al_idx) = selected[ax_idx]
            hours = g["ICULOS"].to_numpy(dtype=np.float32)
            probs = g["prob"].to_numpy(dtype=np.float32)
            ax.plot(hours, probs, color="#0284C7", linewidth=2.0, label="Predicted Risk")
            ax.axhline(threshold, color="#DC2626", linestyle="--", linewidth=1.3, label=f"Threshold ({threshold:.3f})")
            if t_sep_idx is not None:
                t_sep_hr = hours[min(t_sep_idx, len(hours) - 1)]
                w_left = hours[max(0, t_sep_idx - 12)]
                w_right = hours[min(len(hours) - 1, t_sep_idx + 3)]
                ax.axvspan(w_left, w_right, color="#FDE68A", alpha=0.35, label="Utility Window")
                ax.axvline(t_sep_hr, color="#111827", linestyle="-.", linewidth=1.3, label=f"t_sepsis (idx={t_sep_idx})")
            if first_al_idx is not None:
                ax.scatter([hours[first_al_idx]], [probs[first_al_idx]], color="#D97706", s=80, zorder=5, label="First Alert")

            key = target_for_panel[ax_idx]
            reasons = explanations_map.get(key, [])
            if reasons:
                label_txt = "Top SHAP @ alert:\n" if first_al_idx is not None else "Top SHAP @ peak:\n"
                ax.text(
                    0.99,
                    0.04,
                    label_txt + "\n".join(reasons),
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=6.6,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#94A3B8", alpha=0.9),
                )
            explanations_dump.append({
                "category": cat_title,
                "patient_id": key[0],
                "explained_ICULOS": key[1],
                "event_type": "first_alert" if first_al_idx is not None else "peak_risk",
                "top_shap_reasons": reasons,
            })

            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{cat_title}: {pid} ({g['hospital_source'].iloc[0]})", fontsize=10, fontweight="bold")
            ax.set_xlabel("ICULOS (Hours)")
            ax.set_ylabel("Sepsis Probability")
            ax.legend(fontsize=7, loc="upper left")
            ax.grid(True, linestyle=":", alpha=0.5)
        plt.suptitle(f"CareTrajectory Per-Patient Risk Trajectories ({best_slug})", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(figures_dir / "patient_trajectories_6panel.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)

        (reports_dir / "patient_alert_explanations.json").write_text(
            json.dumps(explanations_dump, indent=2), encoding="utf-8"
        )

    logger.info(f"Clinical diagnostics saved ({best_slug}): median lead={lead_stats['median_lead_hours_before_t_sepsis']}h, FA/day={lead_stats['false_alarms_per_non_septic_patient_day']}")
    return lead_stats, hosp_breakdown


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CareTrajectory Part 2 SHAP & Clinical Evaluation")
    parser.add_argument("--parquet_path", type=str, default="data_processed/full/engineered_features.parquet")
    parser.add_argument("--splits_path", type=str, default="reports/full/splits.json")
    parser.add_argument("--models_dir", type=str, default="models/full")
    parser.add_argument("--reports_dir", type=str, default="reports/full")
    parser.add_argument("--figures_dir", type=str, default=None)
    parser.add_argument("--shap_sample_rows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--skip_shap", action="store_true")
    parser.add_argument("--compare_distill", action="store_true", help="Run comparative SHAP across Full, Vitals-Only Direct, and Distilled models")
    args = parser.parse_args()

    rep = Path(args.reports_dir)
    figs = Path(args.figures_dir) if args.figures_dir else (rep / "figures")
    if args.compare_distill:
        run_comparative_shap(
            parquet_path=Path(args.parquet_path),
            splits_path=Path(args.splits_path),
            models_dir=Path(args.models_dir),
            reports_dir=rep,
            figures_dir=figs,
            sample_rows=int(args.shap_sample_rows),
            seed=int(args.seed),
            dpi=int(args.dpi),
        )
    elif not args.skip_shap:
        run_shap_analysis(
            parquet_path=Path(args.parquet_path),
            splits_path=Path(args.splits_path),
            models_dir=Path(args.models_dir),
            reports_dir=rep,
            figures_dir=figs,
            sample_rows=int(args.shap_sample_rows),
            seed=int(args.seed),
            dpi=int(args.dpi),
        )
    run_clinical_diagnostics(
        reports_dir=rep,
        figures_dir=figs,
        dpi=int(args.dpi),
        parquet_path=Path(args.parquet_path) if not args.skip_shap else None,
        models_dir=Path(args.models_dir) if not args.skip_shap else None,
    )
