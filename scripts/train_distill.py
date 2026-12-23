"""Idea 1: Vitals-only sepsis prediction via XGBoost teacher -> student distillation."""

import argparse
import gc
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import (
    compute_clinical_metrics,
    compute_lead_time_metrics,
    fit_platt_calibrator,
    select_threshold,
)
from src.features.feature_groups import (
    METADATA_COLS,
    get_group_breakdown,
    get_vitals_only_columns,
)
from src.utils.config import load_config

logger = logging.getLogger("CareTrajectory.Distill")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [CareTrajectory.Distill] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _stream_load_split(
    parquet_path: Path,
    patient_ids: List[str],
    columns: List[str],
    max_rows: Optional[int] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Streams Parquet one row group at a time, keeping only requested patients & columns.
    When max_rows is set, keeps ALL positives and subsamples negatives cleanly.
    """
    meta_cols = ["patient_id", "ICULOS", "SepsisLabel", "hospital_source"]
    pf = pq.ParquetFile(parquet_path)
    avail = set(pf.schema_arrow.names)
    read_meta = [c for c in meta_cols if c in avail]
    pid_set = {str(p) for p in patient_ids}

    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    meta_parts: List[pd.DataFrame] = []

    for rg_idx in range(pf.num_row_groups):
        rg_pid = pf.read_row_group(rg_idx, columns=["patient_id"]).to_pandas()["patient_id"].astype(str)
        mask = rg_pid.isin(pid_set).to_numpy()
        if not np.any(mask):
            continue
        tbl = pf.read_row_group(rg_idx, columns=read_meta + columns)
        df_rg = tbl.to_pandas()
        df_rg = df_rg.loc[mask].reset_index(drop=True)
        meta_parts.append(df_rg[read_meta].copy())
        y_parts.append(df_rg["SepsisLabel"].to_numpy(dtype=np.int32))
        X_parts.append(df_rg[columns].to_numpy(dtype=np.float32, copy=True))
        del tbl, df_rg

    if not y_parts:
        empty_meta = pd.DataFrame(columns=read_meta)
        return np.empty((0, len(columns)), dtype=np.float32), np.empty(0, dtype=np.int32), empty_meta

    meta = pd.concat(meta_parts, ignore_index=True)
    y = np.concatenate(y_parts)
    X = np.concatenate(X_parts, axis=0)
    del X_parts, y_parts, meta_parts
    gc.collect()

    if max_rows is not None and len(y) > max_rows:
        rng = np.random.default_rng(seed)
        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)
        keep_neg = max(0, max_rows - len(pos_idx))
        if len(neg_idx) > keep_neg:
            neg_idx = rng.choice(neg_idx, size=keep_neg, replace=False)
        idx = np.sort(np.concatenate([pos_idx, neg_idx]))
        X = X[idx]
        y = y[idx]
        meta = meta.iloc[idx].reset_index(drop=True)
    return X, y, meta


def _stream_teacher_predict(
    parquet_path: Path,
    teacher: xgb.XGBClassifier,
    full_cols: List[str],
    train_pids: set,
    val_pids: set,
    test_pids: set,
) -> Tuple[Dict[Tuple[str, float], float], np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Runs full-feature teacher inference one row group at a time so the full
    533-column training matrix is NEVER held in RAM all at once.
    Returns (train_prob_map[(pid, ICULOS)] -> prob, p_va, p_te, meta_va, meta_te).
    """
    meta_cols = ["patient_id", "ICULOS", "SepsisLabel", "hospital_source"]
    pf = pq.ParquetFile(parquet_path)
    avail = set(pf.schema_arrow.names)
    read_meta = [c for c in meta_cols if c in avail]
    wanted = train_pids | val_pids | test_pids

    train_prob_map: Dict[Tuple[str, float], float] = {}
    p_va_parts: List[np.ndarray] = []
    p_te_parts: List[np.ndarray] = []
    meta_va_parts: List[pd.DataFrame] = []
    meta_te_parts: List[pd.DataFrame] = []

    for rg_idx in range(pf.num_row_groups):
        rg_pid = pf.read_row_group(rg_idx, columns=["patient_id"]).to_pandas()["patient_id"].astype(str)
        mask_any = rg_pid.isin(wanted).to_numpy()
        if not np.any(mask_any):
            continue
        tbl = pf.read_row_group(rg_idx, columns=read_meta + full_cols)
        df_rg = tbl.to_pandas().loc[mask_any].reset_index(drop=True)
        X_rg = df_rg[full_cols].to_numpy(dtype=np.float32)
        probs_rg = teacher.predict_proba(X_rg)[:, 1].astype(np.float32)
        pids_rg = df_rg["patient_id"].astype(str).to_numpy()
        times_rg = df_rg["ICULOS"].to_numpy(dtype=np.float64)

        m_tr = np.isin(pids_rg, list(train_pids)) if len(train_pids) < 500 else pd.Series(pids_rg).isin(train_pids).to_numpy()
        if np.any(m_tr):
            for p_id, t_val, pr in zip(pids_rg[m_tr], times_rg[m_tr], probs_rg[m_tr]):
                train_prob_map[(str(p_id), float(t_val))] = float(pr)

        m_va = pd.Series(pids_rg).isin(val_pids).to_numpy()
        if np.any(m_va):
            meta_va_parts.append(df_rg.loc[m_va, read_meta].copy())
            p_va_parts.append(probs_rg[m_va])

        m_te = pd.Series(pids_rg).isin(test_pids).to_numpy()
        if np.any(m_te):
            meta_te_parts.append(df_rg.loc[m_te, read_meta].copy())
            p_te_parts.append(probs_rg[m_te])

        del tbl, df_rg, X_rg

    meta_va = pd.concat(meta_va_parts, ignore_index=True)
    meta_te = pd.concat(meta_te_parts, ignore_index=True)
    p_va = np.concatenate(p_va_parts)
    p_te = np.concatenate(p_te_parts)
    gc.collect()
    return train_prob_map, p_va, p_te, meta_va, meta_te


def _save_pred_parquet(path: Path, meta: pd.DataFrame, probs: np.ndarray) -> None:
    out = meta.copy()
    out["prob"] = np.asarray(probs, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False, compression="snappy")


def _fit_or_load_teacher(
    parquet_path: Path,
    splits: Dict[str, Any],
    full_cols: List[str],
    models_dir: Path,
    xgb_params: Dict[str, Any],
    max_train_rows: Optional[int],
    seed: int,
    reuse_teacher: bool = True,
) -> Tuple[xgb.XGBClassifier, Dict[Tuple[str, float], float], np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Loads saved full-feature XGBoost teacher (low RAM!) or trains one streamed."""
    train_pids = {str(p) for p in splits["train_patient_ids"]}
    val_pids = {str(p) for p in splits["val_patient_ids"]}
    test_pids = {str(p) for p in splits["test_patient_ids"]}

    teacher = None
    if reuse_teacher:
        for fname in ("xgboost_tuned.joblib", "xgboost_baseline.joblib"):
            cand = models_dir / fname
            if cand.exists():
                obj = joblib.load(cand)
                if isinstance(obj, xgb.XGBClassifier):
                    logger.info(f"Reusing saved full-feature teacher model: {cand}")
                    teacher = obj
                    break

    if teacher is None:
        X_tr, y_tr, _ = _stream_load_split(parquet_path, list(train_pids), full_cols, max_rows=max_train_rows, seed=seed)
        X_va, y_va, _ = _stream_load_split(parquet_path, list(val_pids), full_cols)
        pos = max(1, int(np.sum(y_tr == 1)))
        neg = max(1, int(np.sum(y_tr == 0)))
        spw = float(neg / pos)
        logger.info(
            f"Training Full Teacher XGBoost on {len(y_tr):,} rows x {len(full_cols)} cols "
            f"(scale_pos_weight={spw:.2f})..."
        )
        teacher = xgb.XGBClassifier(
            n_estimators=int(xgb_params.get("n_estimators", 300)),
            learning_rate=float(xgb_params.get("learning_rate", 0.05)),
            max_depth=int(xgb_params.get("max_depth", 5)),
            subsample=float(xgb_params.get("subsample", 0.8)),
            colsample_bytree=float(xgb_params.get("colsample_bytree", 0.8)),
            tree_method="hist",
            device=str(xgb_params.get("device", "cpu")),
            eval_metric="aucpr",
            early_stopping_rounds=int(xgb_params.get("early_stopping_rounds", 30)),
            scale_pos_weight=spw,
            random_state=seed,
            n_jobs=-1,
        )
        teacher.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        del X_tr, y_tr, X_va, y_va
        gc.collect()
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(teacher, models_dir / "teacher_full_xgboost.joblib")

    logger.info("Streaming teacher inference row-group by row-group (low RAM)...")
    train_prob_map, p_va, p_te, meta_va, meta_te = _stream_teacher_predict(
        parquet_path=parquet_path,
        teacher=teacher,
        full_cols=full_cols,
        train_pids=train_pids,
        val_pids=val_pids,
        test_pids=test_pids,
    )
    return teacher, train_prob_map, p_va, p_te, meta_va, meta_te


def _eval_model(
    name: str,
    meta_va: pd.DataFrame,
    p_va: np.ndarray,
    meta_te: pd.DataFrame,
    p_te: np.ndarray,
    strategy: str = "max_utility",
) -> Dict[str, Any]:
    yv = meta_va["SepsisLabel"].to_numpy(dtype=np.int32)
    yt = meta_te["SepsisLabel"].to_numpy(dtype=np.int32)
    th, src = select_threshold(
        yv,
        p_va,
        strategy=strategy,
        allow_single_class_fallback=(len(np.unique(yv)) < 2),
        patient_ids=meta_va["patient_id"].to_numpy(),
        times=meta_va["ICULOS"].to_numpy(dtype=np.float32),
    )
    metrics = compute_clinical_metrics(
        yt,
        p_te,
        model_name=name,
        threshold=th,
        threshold_source=src,
        patient_ids=meta_te["patient_id"].to_numpy(),
        times=meta_te["ICULOS"].to_numpy(dtype=np.float32),
    )
    lead = compute_lead_time_metrics(
        y_true=yt,
        y_prob=p_te,
        patient_ids=meta_te["patient_id"].to_numpy(),
        times=meta_te["ICULOS"].to_numpy(dtype=np.float32),
        threshold=th,
    )
    metrics["lead_time"] = lead
    return metrics


def _plot_comparison(results: List[Dict[str, Any]], save_path: Path, dpi: int = 300) -> None:
    labels = [r["model_name"] for r in results]
    metrics_to_plot = [
        ("AUROC", "AUROC"),
        ("AUPRC", "AUPRC"),
        ("PhysioNet_Utility", "PhysioNet Utility"),
        ("F1_Score", "F1 Score"),
    ]
    x = np.arange(len(metrics_to_plot))
    width = 0.25
    colors = ["#0F172A", "#F59E0B", "#0284C7"]

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=dpi)
    for i, r in enumerate(results):
        vals = [r.get(k, 0.0) if r.get(k) is not None else 0.0 for k, _ in metrics_to_plot]
        bars = ax.bar(x + (i - (len(results) - 1) / 2.0) * width, vals, width, label=labels[i], color=colors[i % len(colors)], edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([t for _, t in metrics_to_plot], fontsize=11, fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title("Idea 1: Full (Vitals + Labs) vs. Vitals-Only Direct vs. Distilled Student", fontsize=12, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.4, axis="y")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def run_distillation_experiment(
    parquet_path: Path,
    splits_path: Path,
    models_dir: Path,
    reports_dir: Path,
    figures_dir: Path,
    config_path: Path = Path("configs/base.yaml"),
    alpha: float = 0.5,
    max_train_rows: Optional[int] = None,
    threshold_strategy: str = "max_utility",
    seed: int = 42,
    reuse_teacher: bool = True,
    dpi: int = 300,
) -> Dict[str, Any]:
    cfg = load_config(config_path)
    xgb_params = cfg.get("models", {}).get("xgboost", {})

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    schema_names = pq.read_schema(parquet_path).names
    full_cols = [c for c in schema_names if c not in METADATA_COLS]
    vitals_cols = get_vitals_only_columns(full_cols)
    breakdown = get_group_breakdown(full_cols)

    if len(vitals_cols) == 0:
        raise ValueError("No vitals-only columns found in feature parquet.")

    logger.info(
        f"Feature split verified: full={len(full_cols)} cols | vitals_only={len(vitals_cols)} cols "
        f"(excluded {len(full_cols) - len(vitals_cols)} lab/lab-score/lab-missingness cols)"
    )

    # 1. Teacher (Full Vitals + Labs, streamed low RAM)
    _, train_prob_map, p_va_teacher, p_te_teacher, meta_va, meta_te = _fit_or_load_teacher(
        parquet_path=parquet_path,
        splits=splits,
        full_cols=full_cols,
        models_dir=models_dir,
        xgb_params=xgb_params,
        max_train_rows=max_train_rows,
        seed=seed,
        reuse_teacher=reuse_teacher,
    )

    # Calibrate teacher probabilities on VAL only before building soft targets
    y_va = meta_va["SepsisLabel"].to_numpy(dtype=np.int32)
    calibrator = fit_platt_calibrator(y_va, p_va_teacher) if len(np.unique(y_va)) >= 2 else (lambda p: p)
    p_va_teacher_cal = calibrator(p_va_teacher)

    # Load ONLY vitals-only columns (144 cols -> tiny RAM!) for both student models
    Xv_tr, yv_tr, meta_v_tr = _stream_load_split(
        parquet_path, splits["train_patient_ids"], vitals_cols, max_rows=max_train_rows, seed=seed
    )
    Xv_va, yv_va, meta_v_va = _stream_load_split(parquet_path, splits["val_patient_ids"], vitals_cols)
    Xv_te, yv_te, meta_v_te = _stream_load_split(parquet_path, splits["test_patient_ids"], vitals_cols)

    # Align teacher train probabilities by exact (patient_id, ICULOS) key
    p_tr_raw_aligned = np.array(
        [
            train_prob_map.get((str(p), float(t)), 0.0)
            for p, t in zip(meta_v_tr["patient_id"].to_numpy(), meta_v_tr["ICULOS"].to_numpy(dtype=np.float64))
        ],
        dtype=np.float32,
    )
    p_tr_t_sub = np.asarray(calibrator(p_tr_raw_aligned), dtype=np.float32)
    del train_prob_map, meta_v_tr
    gc.collect()

    # Save exact feature column lists for downstream SHAP analysis
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "vitals_only_columns.json").write_text(
        json.dumps(vitals_cols, indent=2), encoding="utf-8"
    )

    # 2. Vitals-Only (Direct hard-label XGBoost)
    pos = max(1, int(np.sum(yv_tr == 1)))
    neg = max(1, int(np.sum(yv_tr == 0)))
    spw = float(neg / pos)

    logger.info(
        f"Training Vitals-Only (Direct) XGBoost on {len(yv_tr):,} rows x {len(vitals_cols)} cols..."
    )
    vitals_direct = xgb.XGBClassifier(
        n_estimators=int(xgb_params.get("n_estimators", 300)),
        learning_rate=float(xgb_params.get("learning_rate", 0.05)),
        max_depth=int(xgb_params.get("max_depth", 5)),
        subsample=float(xgb_params.get("subsample", 0.8)),
        colsample_bytree=float(xgb_params.get("colsample_bytree", 0.8)),
        tree_method="hist",
        device=str(xgb_params.get("device", "cpu")),
        eval_metric="aucpr",
        early_stopping_rounds=int(xgb_params.get("early_stopping_rounds", 30)),
        scale_pos_weight=spw,
        random_state=seed,
        n_jobs=-1,
    )
    vitals_direct.fit(Xv_tr, yv_tr, eval_set=[(Xv_va, yv_va)], verbose=False)
    pv_direct = vitals_direct.predict_proba(Xv_va)[:, 1].astype(np.float32)
    pt_direct = vitals_direct.predict_proba(Xv_te)[:, 1].astype(np.float32)
    joblib.dump(vitals_direct, models_dir / "vitals_direct_xgboost.joblib")

    # 3. Vitals-Only (Distilled Student via soft cross-entropy reg:logistic)
    y_soft_tr = np.clip(alpha * yv_tr.astype(np.float32) + (1.0 - alpha) * p_tr_t_sub, 1e-6, 1.0 - 1e-6)
    y_soft_va = np.clip(alpha * yv_va.astype(np.float32) + (1.0 - alpha) * p_va_teacher_cal, 1e-6, 1.0 - 1e-6)

    logger.info(
        f"Training Vitals-Only (Distilled, alpha={alpha:.2f}) XGBoost on {len(yv_tr):,} rows x {len(vitals_cols)} cols..."
    )
    vitals_student = xgb.XGBRegressor(
        objective="reg:logistic",
        n_estimators=int(xgb_params.get("n_estimators", 300)),
        learning_rate=float(xgb_params.get("learning_rate", 0.05)),
        max_depth=int(xgb_params.get("max_depth", 5)),
        subsample=float(xgb_params.get("subsample", 0.8)),
        colsample_bytree=float(xgb_params.get("colsample_bytree", 0.8)),
        tree_method="hist",
        device=str(xgb_params.get("device", "cpu")),
        eval_metric="logloss",
        early_stopping_rounds=int(xgb_params.get("early_stopping_rounds", 30)),
        random_state=seed,
        n_jobs=-1,
    )
    vitals_student.fit(Xv_tr, y_soft_tr, eval_set=[(Xv_va, y_soft_va)], verbose=False)
    pv_student = np.clip(vitals_student.predict(Xv_va), 0.0, 1.0).astype(np.float32)
    pt_student = np.clip(vitals_student.predict(Xv_te), 0.0, 1.0).astype(np.float32)
    joblib.dump(vitals_student, models_dir / "vitals_distilled_xgboost.joblib")

    # Save prediction parquets for Idea 3 alarm-policy analysis
    _save_pred_parquet(reports_dir / "predictions_teacher_full_val.parquet", meta_va, p_va_teacher)
    _save_pred_parquet(reports_dir / "predictions_teacher_full_test.parquet", meta_te, p_te_teacher)
    _save_pred_parquet(reports_dir / "predictions_vitals_direct_val.parquet", meta_v_va, pv_direct)
    _save_pred_parquet(reports_dir / "predictions_vitals_direct_test.parquet", meta_v_te, pt_direct)
    _save_pred_parquet(reports_dir / "predictions_vitals_distilled_val.parquet", meta_v_va, pv_student)
    _save_pred_parquet(reports_dir / "predictions_vitals_distilled_test.parquet", meta_v_te, pt_student)

    # Evaluate all 3 fairly with validation-selected thresholds
    res_teacher = _eval_model("Full (Vitals+Labs)", meta_va, p_va_teacher, meta_te, p_te_teacher, strategy=threshold_strategy)
    res_direct = _eval_model("Vitals-Only (Direct)", meta_v_va, pv_direct, meta_v_te, pt_direct, strategy=threshold_strategy)
    res_student = _eval_model("Vitals-Only (Distilled)", meta_v_va, pv_student, meta_v_te, pt_student, strategy=threshold_strategy)
    results = [res_teacher, res_direct, res_student]

    _plot_comparison(results, figures_dir / "distillation_comparison.png", dpi=dpi)

    # Retention ratios relative to Full teacher
    def _ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
        if num is None or den is None or den == 0:
            return None
        return round(float(num / den), 4)

    summary: Dict[str, Any] = {
        "alpha": float(alpha),
        "threshold_strategy": threshold_strategy,
        "feature_counts": {
            "full_total": len(full_cols),
            "vitals_only_total": len(vitals_cols),
            "by_group": {k: len(v) for k, v in breakdown.items()},
        },
        "models": results,
        "retention_vs_full": {
            "vitals_direct": {
                "auroc_ratio": _ratio(res_direct["AUROC"], res_teacher["AUROC"]),
                "auprc_ratio": _ratio(res_direct["AUPRC"], res_teacher["AUPRC"]),
                "utility_ratio": _ratio(res_direct["PhysioNet_Utility"], res_teacher["PhysioNet_Utility"]),
            },
            "vitals_distilled": {
                "auroc_ratio": _ratio(res_student["AUROC"], res_teacher["AUROC"]),
                "auprc_ratio": _ratio(res_student["AUPRC"], res_teacher["AUPRC"]),
                "utility_ratio": _ratio(res_student["PhysioNet_Utility"], res_teacher["PhysioNet_Utility"]),
            },
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "distillation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Idea 1 — Full (Vitals + Labs) vs. Vitals-Only Distillation",
        "",
        f"- **Full features**: {len(full_cols)} | **Vitals-only features**: {len(vitals_cols)} (0 lab columns)",
        f"- **Distillation blend**: `y_soft = {alpha:.2f} * y_true + {1.0 - alpha:.2f} * p_teacher_platt` (fit on train only)",
        f"- **Threshold strategy**: `val:{threshold_strategy}`",
        "",
        "| Model | AUROC | AUPRC | F1 | Utility | Brier | Sens | Spec | FA/pt-day |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        fa = r.get("lead_time", {}).get("false_alarms_per_non_septic_patient_day", None)
        fa_s = f"{fa:.3f}" if fa is not None else "n/a"
        util_s = f"{r['PhysioNet_Utility']:.4f}" if r.get("PhysioNet_Utility") is not None else "n/a"
        md_lines.append(
            f"| {r['model_name']} | {r['AUROC']:.4f} | {r['AUPRC']:.4f} | {r['F1_Score']:.4f} | "
            f"{util_s} | {r['Brier_Score']:.4f} | {r['Sensitivity_Recall']:.4f} | {r['Specificity']:.4f} | {fa_s} |"
        )
    (reports_dir / "distillation_metrics.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info(f"Saved distillation results -> {reports_dir / 'distillation_metrics.json'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Idea 1: Vitals-Only Teacher->Student Distillation")
    parser.add_argument("--processed_features", type=str, default="data_processed/full/engineered_features.parquet")
    parser.add_argument("--splits_path", type=str, default="reports/full/splits.json")
    parser.add_argument("--models_dir", type=str, default="models/full")
    parser.add_argument("--reports_dir", type=str, default="reports/full")
    parser.add_argument("--figures_dir", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--alpha", type=float, default=0.5, help="Weight on hard label in soft target blend")
    parser.add_argument("--max_train_rows", type=int, default=None)
    parser.add_argument("--threshold_strategy", type=str, default="max_utility", choices=["f1_optimal", "max_utility", "recall_at_90_sens"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrain_teacher", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    figures_dir = Path(args.figures_dir) if args.figures_dir else (reports_dir / "figures")
    run_distillation_experiment(
        parquet_path=Path(args.processed_features),
        splits_path=Path(args.splits_path),
        models_dir=Path(args.models_dir),
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        config_path=Path(args.config),
        alpha=args.alpha,
        max_train_rows=args.max_train_rows,
        threshold_strategy=args.threshold_strategy,
        seed=args.seed,
        reuse_teacher=not args.retrain_teacher,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
