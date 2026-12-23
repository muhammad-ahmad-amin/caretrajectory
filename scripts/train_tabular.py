"""Tabular modeling suite: LightGBM, Optuna tuning, calibration, ensemble, and 5-fold CV."""

import argparse
import gc
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedGroupKFold
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.implementation import average_precision_score, brier_score_loss, roc_auc_score

from scripts.train_baseline import (
    ParquetRowGroupDataIter,
    _load_split_float32_from_parquet,
    _parse_max_train_rows,
    _predict_and_stream_parquet,
    estimate_training_ram_mb,
    get_git_commit,
    get_process_ram_mb,
    resolve_xgb_device,
    subsample_keep_all_positives,
)
from src.evaluation.metrics import (
    compute_clinical_metrics,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    select_threshold,
    tune_ensemble_weights_val,
)
from src.utils.config import load_config

optuna.logging.set_verbosity(optuna.logging.WARNING)

logger = logging.getLogger("CareTrajectory.TabularSuite")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [CareTrajectory.Tabular] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _load_metadata_and_splits(
    parquet_path: Path,
    splits_path: Optional[Path],
    reports_dir: Path,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    id_col: str = "patient_id",
    time_col: str = "ICULOS",
    target_col: str = "SepsisLabel",
) -> Dict[str, Any]:
    """Reads only 4 metadata columns (~24 MB on 1.55M rows) and resolves splits.json."""
    schema_names = pq.read_schema(parquet_path).names
    exclude = {id_col, time_col, target_col, "hospital_source"}
    feature_cols = [c for c in schema_names if c not in exclude]
    meta_cols = [c for c in (id_col, time_col, target_col, "hospital_source") if c in schema_names]
    meta_df = pd.read_parquet(parquet_path, columns=meta_cols)
    pa.default_memory_pool().release_unused()

    resolved_splits = splits_path if (splits_path and splits_path.exists()) else (reports_dir / "splits.json")
    if resolved_splits.exists():
        sp = json.loads(resolved_splits.read_text(encoding="utf-8"))
        train_pids = {str(p) for p in sp["train_patient_ids"]}
        val_pids = {str(p) for p in sp["val_patient_ids"]}
        test_pids = {str(p) for p in sp["test_patient_ids"]}
    else:
        pmax = meta_df.groupby(id_col)[target_col].max()
        pos_p = np.array(pmax[pmax > 0].index.to_numpy(), copy=True)
        neg_p = np.array(pmax[pmax == 0].index.to_numpy(), copy=True)
        rng = np.random.default_rng(seed)
        rng.shuffle(pos_p)
        rng.shuffle(neg_p)

        def _split(arr):
            n = len(arr)
            if n < 3:
                return list(arr), [], []
            n_tr = max(1, int(n * train_frac))
            n_va = max(1, int(n * val_frac))
            if n_tr + n_va >= n:
                n_tr = max(1, n - 2)
                n_va = 1
            return list(arr[:n_tr]), list(arr[n_tr : n_tr + n_va]), list(arr[n_tr + n_va :])

        p_tr, p_va, p_te = _split(pos_p)
        n_tr, n_va, n_te = _split(neg_p)
        train_pids = {str(x) for x in p_tr + n_tr}
        val_pids = {str(x) for x in p_va + n_va}
        test_pids = {str(x) for x in p_te + n_te}
        reports_dir.mkdir(parents=True, exist_ok=True)
        resolved_splits.write_text(
            json.dumps(
                {
                    "seed": int(seed),
                    "cross_hospital": False,
                    "train_patient_ids": sorted(train_pids),
                    "val_patient_ids": sorted(val_pids),
                    "test_patient_ids": sorted(test_pids),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if (train_pids & val_pids) or (train_pids & test_pids) or (val_pids & test_pids):
        raise ValueError("Patient leakage detected across split sets in splits.json!")

    pid_str = meta_df[id_col].astype(str)
    train_mask = pid_str.isin(train_pids).to_numpy()
    val_mask = pid_str.isin(val_pids).to_numpy()
    test_mask = pid_str.isin(test_pids).to_numpy()

    return {
        "feature_cols": feature_cols,
        "total_rows": len(meta_df),
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "y": meta_df[target_col].to_numpy(dtype=np.int32),
        "patient_ids": pid_str.to_numpy(),
        "times": (
            meta_df[time_col].to_numpy(dtype=np.float32)
            if time_col in meta_df.columns
            else np.arange(len(meta_df), dtype=np.float32)
        ),
        "hospital_source": (
            meta_df["hospital_source"].astype(str).to_numpy()
            if "hospital_source" in meta_df.columns
            else np.full(len(meta_df), "unknown", dtype=object)
        ),
        "splits_path": str(resolved_splits),
    }


def _safe_lgb_datasets(
    parquet_path: Path,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    y: np.ndarray,
    feature_cols: List[str],
    target_col: str,
    max_train_rows: Optional[int],
    seed: int,
) -> Tuple[lgb.Dataset, Optional[lgb.Dataset], np.ndarray, float, int, bool]:
    """
    Loads train/val directly into float32 arrays, enforces 0.85x available RAM guard
    (subsampling negatives safely if uncapped exceeds RAM), constructs binned lgb.Dataset
    with free_raw_data=True & feature_pre_filter=False, and frees raw dense arrays.
    """
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)

    avail_mb = float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
    bytes_per_row = float(len(feature_cols)) * 4.0 / (1024.0 * 1024.0)
    # Single float32 train+val load + LightGBM bin allocation ~1.35x raw slice
    safe_rows_budget = int(max(10_000, (avail_mb * 0.65) / max(1e-6, bytes_per_row * 1.35) - len(val_idx)))

    eff_cap = max_train_rows
    if eff_cap is None and len(train_idx) > safe_rows_budget:
        eff_cap = safe_rows_budget
        logger.warning(
            f"LightGBM RAM Guard: uncapped train ({len(train_idx):,} rows) + val would exceed 65% "
            f"of available RAM ({avail_mb:.0f} MB); keeping 100% positives and subsampling negatives to {eff_cap:,} rows."
        )

    rng = np.random.default_rng(seed)
    lgb_train_idx = subsample_keep_all_positives(train_idx, y, max_rows=eff_cap, rng=rng)
    subsampled = bool(len(lgb_train_idx) < len(train_idx))

    lgb_train_mask = np.zeros(len(y), dtype=bool)
    lgb_train_mask[lgb_train_idx] = True

    estimate_training_ram_mb(
        stage="LightGBM-DatasetBuild",
        current_rss_mb=get_process_ram_mb(),
        n_train=len(lgb_train_idx),
        n_val=len(val_idx),
        n_features=len(feature_cols),
        multiplier=1.25,
    )

    X_tr, y_tr = _load_split_float32_from_parquet(parquet_path, lgb_train_mask, feature_cols, target_col)
    n_pos = int(np.sum(y_tr == 1))
    n_neg = int(np.sum(y_tr == 0))
    spw = max(1.0, float(n_neg) / max(1.0, float(n_pos)))

    ds_params = {"max_bin": 63, "feature_pre_filter": False, "verbose": -1}
    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_cols, params=ds_params, free_raw_data=True).construct()
    del X_tr
    gc.collect()

    dval = None
    y_va = y[val_idx]
    if len(val_idx) > 0 and len(np.unique(y_va)) >= 2:
        X_va, y_va_loaded = _load_split_float32_from_parquet(parquet_path, val_mask, feature_cols, target_col)
        dval = lgb.Dataset(
            X_va, label=y_va_loaded, reference=dtrain, feature_name=feature_cols, params=ds_params, free_raw_data=True
        ).construct()
        del X_va, y_va_loaded
        gc.collect()

    return dtrain, dval, y_va, spw, len(lgb_train_idx), subsampled


def train_lightgbm_baseline(
    parquet_path: Path,
    meta: Dict[str, Any],
    cfg: Dict[str, Any],
    reports_dir: Path,
    models_dir: Path,
    max_train_rows: Optional[int] = None,
    seed: int = 42,
    model_slug: str = "lightgbm",
    override_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Trains LightGBM on binned Datasets, streams val/test predictions to parquet, returns metrics."""
    eval_cfg = cfg["evaluation"]
    lgb_cfg = dict(cfg["models"].get("lightgbm", {}))
    if override_params:
        lgb_cfg.update(override_params)

    resolved_cap = _parse_max_train_rows(max_train_rows, lgb_cfg.get("max_train_rows"))
    dtrain, dval, y_va, spw, n_used, subsampled = _safe_lgb_datasets(
        parquet_path=parquet_path,
        train_mask=meta["train_mask"],
        val_mask=meta["val_mask"],
        y=meta["y"],
        feature_cols=meta["feature_cols"],
        target_col=eval_cfg.get("target_column", "SepsisLabel"),
        max_train_rows=resolved_cap,
        seed=seed,
    )

    params = {
        "objective": "binary",
        "metric": "average_precision",
        "boosting_type": "gbdt",
        "learning_rate": float(lgb_cfg.get("learning_rate", 0.05)),
        "num_leaves": int(lgb_cfg.get("num_leaves", 31)),
        "max_depth": int(lgb_cfg.get("max_depth", -1)),
        "feature_fraction": float(lgb_cfg.get("colsample_bytree", lgb_cfg.get("feature_fraction", 0.8))),
        "bagging_fraction": float(lgb_cfg.get("subsample", lgb_cfg.get("bagging_fraction", 0.8))),
        "bagging_freq": 1,
        "min_child_samples": int(lgb_cfg.get("min_child_samples", 50)),
        "lambda_l1": float(lgb_cfg.get("lambda_l1", 0.0)),
        "lambda_l2": float(lgb_cfg.get("lambda_l2", 0.0)),
        "scale_pos_weight": float(spw),
        "max_bin": 63,
        "feature_pre_filter": False,
        "n_jobs": int(lgb_cfg.get("n_jobs", -1)),
        "seed": int(seed),
        "verbose": -1,
    }
    n_estimators = int(lgb_cfg.get("n_estimators", 500))
    early_stop = int(lgb_cfg.get("early_stopping_rounds", 30))
    callbacks = [lgb.early_stopping(early_stop, verbose=False)] if dval is not None else []
    valid_sets = [dval] if dval is not None else None

    booster = lgb.train(params, dtrain, num_boost_round=n_estimators, valid_sets=valid_sets, callbacks=callbacks)
    del dtrain, dval
    gc.collect()

    models_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(models_dir / f"{model_slug}.txt"))

    id_col = eval_cfg.get("id_column", "patient_id")
    time_col = eval_cfg.get("time_column", "ICULOS")
    target_col = eval_cfg.get("target_column", "SepsisLabel")

    val_probs = _predict_and_stream_parquet(
        reports_dir=reports_dir,
        model_slug=model_slug,
        split_name="val",
        parquet_path=parquet_path,
        keep_mask=meta["val_mask"],
        feature_cols=meta["feature_cols"],
        patient_id_col=id_col,
        time_col=time_col,
        target_col=target_col,
        predict_fn=lambda Xb: booster.predict(Xb, num_iteration=booster.best_iteration or n_estimators),
    )

    val_mask = meta["val_mask"]
    thresh, thresh_src = select_threshold(
        meta["y"][val_mask],
        val_probs,
        strategy="max_utility",
        patient_ids=meta["patient_ids"][val_mask],
        times=meta["times"][val_mask],
        allow_single_class_fallback=(len(np.unique(meta["y"][val_mask])) < 2),
    )

    test_probs = _predict_and_stream_parquet(
        reports_dir=reports_dir,
        model_slug=model_slug,
        split_name="test",
        parquet_path=parquet_path,
        keep_mask=meta["test_mask"],
        feature_cols=meta["feature_cols"],
        patient_id_col=id_col,
        time_col=time_col,
        target_col=target_col,
        predict_fn=lambda Xb: booster.predict(Xb, num_iteration=booster.best_iteration or n_estimators),
    )

    test_mask = meta["test_mask"]
    metrics = compute_clinical_metrics(
        meta["y"][test_mask],
        test_probs,
        model_name=model_slug,
        threshold=thresh,
        threshold_source=thresh_src,
        patient_ids=meta["patient_ids"][test_mask],
        times=meta["times"][test_mask],
    )
    metrics["train_rows_used"] = int(n_used)
    metrics["subsampled"] = bool(subsampled)
    metrics["peak_rss_mb"] = round(get_process_ram_mb(), 1)
    logger.info(
        f"[{model_slug}] AUROC={metrics['AUROC']:.4f} | AUPRC={metrics['AUPRC']:.4f} | "
        f"Utility={metrics['PhysioNet_Utility']} | thresh={thresh:.4f} ({thresh_src})"
    )
    return metrics


def run_optuna_tuning(
    parquet_path: Path,
    meta: Dict[str, Any],
    cfg: Dict[str, Any],
    reports_dir: Path,
    models_dir: Path,
    xgb_device: str = "cpu",
    n_trials: int = 35,
    tune_minutes: float = 20.0,
    xgb_max_train_rows: Optional[int] = None,
    lgb_max_train_rows: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs bounded Optuna hyperparameter optimization (objective = validation AUPRC)
    for XGBoost (reusing QuantileDMatrix via DataIter) and LightGBM (reusing binned lgb.Dataset).
    Test split is NEVER touched during Optuna search.
    """
    reports_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = cfg["evaluation"]
    target_col = eval_cfg.get("target_column", "SepsisLabel")
    id_col = eval_cfg.get("id_column", "patient_id")
    time_col = eval_cfg.get("time_column", "ICULOS")
    per_model_sec = max(15.0, float(tune_minutes) * 60.0 * 0.5)

    y = meta["y"]
    train_idx = np.flatnonzero(meta["train_mask"])
    val_mask = meta["val_mask"]
    y_val = y[val_mask]
    feature_cols = meta["feature_cols"]

    # ---- 1. XGBoost Optuna ----
    xgb_cap = _parse_max_train_rows(xgb_max_train_rows, cfg["models"].get("xgboost", {}).get("max_train_rows"))
    xgb_tr_idx = subsample_keep_all_positives(train_idx, y, max_rows=xgb_cap, rng=np.random.default_rng(seed))
    xgb_tr_mask = np.zeros(len(y), dtype=bool)
    xgb_tr_mask[xgb_tr_idx] = True
    n_pos_x = int(np.sum(y[xgb_tr_idx] == 1))
    n_neg_x = int(np.sum(y[xgb_tr_idx] == 0))
    spw_x = max(1.0, float(n_neg_x) / max(1.0, float(n_pos_x)))

    dtrain_x = xgb.QuantileDMatrix(ParquetRowGroupDataIter(parquet_path, xgb_tr_mask, feature_cols, target_col))
    dtrain_x.feature_names = list(feature_cols)
    dval_x = xgb.QuantileDMatrix(ParquetRowGroupDataIter(parquet_path, val_mask, feature_cols, target_col), ref=dtrain_x)
    dval_x.feature_names = list(feature_cols)

    active_dev = resolve_xgb_device(xgb_device)
    has_val_both = len(np.unique(y_val)) >= 2

    def _xgb_objective(trial: optuna.Trial) -> float:
        nonlocal active_dev
        params = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "device": active_dev,
            "eval_metric": "aucpr",
            "scale_pos_weight": float(spw_x),
            "seed": int(seed),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "nthread": int(cfg["models"].get("xgboost", {}).get("n_jobs", -1)),
        }
        evals = [(dval_x, "val")] if has_val_both else []
        try:
            bst = xgb.train(
                params,
                dtrain_x,
                num_boost_round=500,
                evals=evals,
                early_stopping_rounds=30 if has_val_both else None,
                verbose_eval=False,
            )
        except xgb.core.XGBoostError:
            active_dev = "cpu"
            params["device"] = "cpu"
            bst = xgb.train(
                params,
                dtrain_x,
                num_boost_round=500,
                evals=evals,
                early_stopping_rounds=30 if has_val_both else None,
                verbose_eval=False,
            )
        preds = bst.predict(dval_x)
        trial.set_user_attr("best_iteration", int(getattr(bst, "best_iteration", 299) or 299))
        return float(average_precision_score(y_val, preds)) if has_val_both else 0.0

    logger.info(f"Starting Optuna tuning for XGBoost (max {n_trials} trials, timeout={per_model_sec:.0f}s)...")
    xgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    xgb_study.optimize(_xgb_objective, n_trials=n_trials, timeout=per_model_sec)
    xgb_study.trials_dataframe().to_csv(reports_dir / "optuna_trials_xgboost.csv", index=False)

    best_xgb_params = dict(xgb_study.best_params)
    best_xgb_full = {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "device": active_dev,
        "eval_metric": "aucpr",
        "scale_pos_weight": float(spw_x),
        "seed": int(seed),
        "nthread": int(cfg["models"].get("xgboost", {}).get("n_jobs", -1)),
        **best_xgb_params,
    }
    best_xgb_bst = xgb.train(
        best_xgb_full,
        dtrain_x,
        num_boost_round=500,
        evals=[(dval_x, "val")] if has_val_both else [],
        early_stopping_rounds=30 if has_val_both else None,
        verbose_eval=False,
    )
    del dtrain_x, dval_x
    gc.collect()

    best_xgb_bst.set_param({"device": "cpu"})
    xgb_clf = xgb.XGBClassifier(n_estimators=500, tree_method="hist", device=active_dev)
    xgb_clf._Booster = best_xgb_bst
    xgb_clf.n_classes_ = 2
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(xgb_clf, models_dir / "xgboost_tuned.joblib")

    _predict_and_stream_parquet(
        reports_dir=reports_dir,
        model_slug="xgboost_tuned",
        split_name="val",
        parquet_path=parquet_path,
        keep_mask=val_mask,
        feature_cols=feature_cols,
        patient_id_col=id_col,
        time_col=time_col,
        target_col=target_col,
        predict_fn=lambda Xb: xgb_clf.predict_proba(Xb)[:, 1],
    )
    _predict_and_stream_parquet(
        reports_dir=reports_dir,
        model_slug="xgboost_tuned",
        split_name="test",
        parquet_path=parquet_path,
        keep_mask=meta["test_mask"],
        feature_cols=feature_cols,
        patient_id_col=id_col,
        time_col=time_col,
        target_col=target_col,
        predict_fn=lambda Xb: xgb_clf.predict_proba(Xb)[:, 1],
    )
    del xgb_clf, best_xgb_bst
    gc.collect()

    # ---- 2. LightGBM Optuna ----
    dtrain_l, dval_l, y_va_l, spw_l, _, _ = _safe_lgb_datasets(
        parquet_path=parquet_path,
        train_mask=meta["train_mask"],
        val_mask=val_mask,
        y=y,
        feature_cols=feature_cols,
        target_col=target_col,
        max_train_rows=_parse_max_train_rows(lgb_max_train_rows, cfg["models"].get("lightgbm", {}).get("max_train_rows")),
        seed=seed,
    )

    def _lgb_objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "average_precision",
            "boosting_type": "gbdt",
            "scale_pos_weight": float(spw_l),
            "max_bin": 63,
            "feature_pre_filter": False,
            "bagging_freq": 1,
            "n_jobs": int(cfg["models"].get("lightgbm", {}).get("n_jobs", -1)),
            "seed": int(seed),
            "verbose": -1,
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 5.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        }
        cbs = [lgb.early_stopping(30, verbose=False)] if dval_l is not None else []
        vsets = [dval_l] if dval_l is not None else None
        bst = lgb.train(params, dtrain_l, num_boost_round=500, valid_sets=vsets, callbacks=cbs)
        return float(bst.best_score.get("valid_0", {}).get("average_precision", 0.0)) if dval_l is not None else 0.0

    logger.info(f"Starting Optuna tuning for LightGBM (max {n_trials} trials, timeout={per_model_sec:.0f}s)...")
    lgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    lgb_study.optimize(_lgb_objective, n_trials=n_trials, timeout=per_model_sec)
    lgb_study.trials_dataframe().to_csv(reports_dir / "optuna_trials_lightgbm.csv", index=False)

    best_lgb_params = dict(lgb_study.best_params)
    del dtrain_l, dval_l
    gc.collect()

    train_lightgbm_baseline(
        parquet_path=parquet_path,
        meta=meta,
        cfg=cfg,
        reports_dir=reports_dir,
        models_dir=models_dir,
        max_train_rows=lgb_max_train_rows,
        seed=seed,
        model_slug="lightgbm_tuned",
        override_params=best_lgb_params,
    )

    best_payload = {
        "xgboost": {
            "best_val_auprc": round(float(xgb_study.best_value), 6),
            "n_trials_completed": len(xgb_study.trials),
            "params": best_xgb_params,
        },
        "lightgbm": {
            "best_val_auprc": round(float(lgb_study.best_value), 6),
            "n_trials_completed": len(lgb_study.trials),
            "params": best_lgb_params,
        },
    }
    (reports_dir / "optuna_best_params.json").write_text(json.dumps(best_payload, indent=2), encoding="utf-8")
    return best_payload


def run_calibration_and_ensemble(
    reports_dir: Path,
    figures_dir: Optional[Path] = None,
    dpi: int = 300,
) -> Dict[str, Any]:
    """
    Loads ONLY saved `predictions_<model>_{val,test}.parquet` files (never touches
    the feature matrix). Fits Platt and Isotonic calibrators on validation only,
    tunes weighted ensemble on validation calibrated probabilities, selects thresholds
    across all 3 strategies (`max_utility` headline, `f1_optimal`, `recall_at_90_sens`),
    evaluates test once, and plots calibration before/after.
    """
    figures_dir = figures_dir or (reports_dir / "figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    discovered_slugs: List[str] = []
    for p in sorted(reports_dir.glob("predictions_*_test.parquet")):
        slug = p.stem[len("predictions_") : -len("_test")]
        if slug == "ensemble":
            continue
        if (reports_dir / f"predictions_{slug}_val.parquet").exists():
            discovered_slugs.append(slug)

    if not discovered_slugs:
        raise FileNotFoundError(f"No prediction parquet pairs found in {reports_dir}")

    cal_models_summary: Dict[str, Any] = {}
    best_cal_val: Dict[str, np.ndarray] = {}
    best_cal_test: Dict[str, np.ndarray] = {}
    ref_val_df = None
    ref_test_df = None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=dpi)

    for slug in discovered_slugs:
        vdf = pd.read_parquet(reports_dir / f"predictions_{slug}_val.parquet")
        tdf = pd.read_parquet(reports_dir / f"predictions_{slug}_test.parquet")
        if ref_val_df is None:
            ref_val_df = vdf
            ref_test_df = tdf

        yv = vdf["SepsisLabel"].to_numpy(dtype=np.int32)
        pv = vdf["prob"].to_numpy(dtype=np.float32)
        yt = tdf["SepsisLabel"].to_numpy(dtype=np.int32)
        pt = tdf["prob"].to_numpy(dtype=np.float32)

        allow_fb = len(np.unique(yv)) < 2
        brier_val_raw = float(brier_score_loss(yv, pv))
        brier_test_raw = float(brier_score_loss(yt, pt))

        platt_fn = fit_platt_calibrator(yv, pv)
        iso_fn = fit_isotonic_calibrator(yv, pv)
        pv_platt, pt_platt = platt_fn(pv), platt_fn(pt)
        pv_iso, pt_iso = iso_fn(pv), iso_fn(pt)

        brier_val_platt = float(brier_score_loss(yv, pv_platt))
        brier_test_platt = float(brier_score_loss(yt, pt_platt))
        brier_val_iso = float(brier_score_loss(yv, pv_iso))
        brier_test_iso = float(brier_score_loss(yt, pt_iso))

        chosen_cal = "isotonic" if brier_val_iso <= brier_val_platt else "platt"
        pv_best = pv_iso if chosen_cal == "isotonic" else pv_platt
        pt_best = pt_iso if chosen_cal == "isotonic" else pt_platt

        best_cal_val[slug] = pv_best
        best_cal_test[slug] = pt_best

        # Plot calibration before vs after on test
        if len(np.unique(yt)) >= 2:
            fp, mp = calibration_curve(yt, pt, n_bins=10, strategy="quantile")
            axes[0].plot(mp, fp, marker="o", label=f"{slug} raw (B={brier_test_raw:.4f})")
            fp_c, mp_c = calibration_curve(yt, pt_best, n_bins=10, strategy="quantile")
            axes[1].plot(mp_c, fp_c, marker="s", label=f"{slug} {chosen_cal} (B={min(brier_test_platt, brier_test_iso):.4f})")

        strat_results: Dict[str, Any] = {}
        for strat in ("max_utility", "f1_optimal", "recall_at_90_sens"):
            th, src = select_threshold(
                yv,
                pv,
                strategy=strat,
                allow_single_class_fallback=allow_fb,
                patient_ids=vdf["patient_id"].to_numpy(),
                times=vdf["ICULOS"].to_numpy(dtype=np.float32),
            )
            strat_results[strat] = compute_clinical_metrics(
                yt,
                pt,
                model_name=slug,
                threshold=th,
                threshold_source=src,
                patient_ids=tdf["patient_id"].to_numpy(),
                times=tdf["ICULOS"].to_numpy(dtype=np.float32),
            )

        # Also score calibrated probs with max_utility
        th_cal, src_cal = select_threshold(
            yv,
            pv_best,
            strategy="max_utility",
            allow_single_class_fallback=allow_fb,
            patient_ids=vdf["patient_id"].to_numpy(),
            times=vdf["ICULOS"].to_numpy(dtype=np.float32),
        )
        cal_headline = compute_clinical_metrics(
            yt,
            pt_best,
            model_name=f"{slug}_calibrated_{chosen_cal}",
            threshold=th_cal,
            threshold_source=f"val_{chosen_cal}:max_utility",
            patient_ids=tdf["patient_id"].to_numpy(),
            times=tdf["ICULOS"].to_numpy(dtype=np.float32),
        )

        cal_models_summary[slug] = {
            "brier": {
                "val_raw": round(brier_val_raw, 6),
                "test_raw": round(brier_test_raw, 6),
                "val_platt": round(brier_val_platt, 6),
                "test_platt": round(brier_test_platt, 6),
                "val_isotonic": round(brier_val_iso, 6),
                "test_isotonic": round(brier_test_iso, 6),
                "selected_on_val": chosen_cal,
            },
            "strategies_raw": strat_results,
            "calibrated_max_utility": cal_headline,
        }

    # Weighted Ensemble on calibrated validation probabilities (prefer non-redundant base models)
    assert ref_val_df is not None and ref_test_df is not None
    yv_ref = ref_val_df["SepsisLabel"].to_numpy(dtype=np.int32)
    yt_ref = ref_test_df["SepsisLabel"].to_numpy(dtype=np.int32)

    # Include tuned if present, otherwise baseline slugs
    ens_candidates = {
        s: best_cal_val[s]
        for s in discovered_slugs
        if not (s in ("xgboost", "lightgbm") and f"{s}_tuned" in discovered_slugs)
    }
    weights = tune_ensemble_weights_val(yv_ref, ens_candidates)
    pv_ens = np.zeros(len(yv_ref), dtype=np.float32)
    pt_ens = np.zeros(len(yt_ref), dtype=np.float32)
    for s, w in weights.items():
        pv_ens += float(w) * best_cal_val[s]
        pt_ens += float(w) * best_cal_test[s]

    ens_val_df = ref_val_df.copy()
    ens_val_df["prob"] = pv_ens
    ens_val_df.to_parquet(reports_dir / "predictions_ensemble_val.parquet", index=False)
    ens_test_df = ref_test_df.copy()
    ens_test_df["prob"] = pt_ens
    ens_test_df.to_parquet(reports_dir / "predictions_ensemble_test.parquet", index=False)

    allow_fb_ref = len(np.unique(yv_ref)) < 2
    ens_strats: Dict[str, Any] = {}
    for strat in ("max_utility", "f1_optimal", "recall_at_90_sens"):
        th_e, src_e = select_threshold(
            yv_ref,
            pv_ens,
            strategy=strat,
            allow_single_class_fallback=allow_fb_ref,
            patient_ids=ref_val_df["patient_id"].to_numpy(),
            times=ref_val_df["ICULOS"].to_numpy(dtype=np.float32),
        )
        ens_strats[strat] = compute_clinical_metrics(
            yt_ref,
            pt_ens,
            model_name="Ensemble",
            threshold=th_e,
            threshold_source=src_e,
            patient_ids=ref_test_df["patient_id"].to_numpy(),
            times=ref_test_df["ICULOS"].to_numpy(dtype=np.float32),
        )

    if len(np.unique(yt_ref)) >= 2:
        fp_e, mp_e = calibration_curve(yt_ref, pt_ens, n_bins=10, strategy="quantile")
        axes[1].plot(mp_e, fp_e, marker="^", linewidth=2.5, color="black", label=f"Ensemble (B={brier_score_loss(yt_ref, pt_ens):.4f})")

    for ax, title in [(axes[0], "Uncalibrated Test Reliability"), (axes[1], "Calibrated Test Reliability (Platt/Isotonic on Val)")]:
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(figures_dir / "calibration_before_after.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "note_limitation": (
            "Calibrators (Platt / Isotonic), ensemble weights, and decision thresholds "
            "(f1_optimal, recall_at_90_sens, max_utility) were all fitted/chosen on the "
            "validation split; reusing the same validation predictions for both calibration "
            "and threshold selection can make validation-derived cutoffs slightly optimistic."
        ),
        "headline_strategy": "max_utility",
        "models": cal_models_summary,
        "ensemble": {
            "weights": weights,
            "brier_val": round(float(brier_score_loss(yv_ref, pv_ens)), 6),
            "brier_test": round(float(brier_score_loss(yt_ref, pt_ens)), 6),
            "strategies": ens_strats,
        },
    }
    (reports_dir / "tabular_evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_stratified_group_cv(
    parquet_path: Path,
    cfg: Dict[str, Any],
    reports_dir: Path,
    n_splits: int = 5,
    xgb_device: str = "cpu",
    max_train_rows: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs patient-level n_splits StratifiedGroupKFold cross-validation (groups=patient_id,
    stratified on patient sepsis status) using the best tabular XGBoost configuration
    (no per-fold Optuna retuning). Streams fold batches via ParquetRowGroupDataIter.
    """
    reports_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = cfg["evaluation"]
    id_col = eval_cfg.get("id_column", "patient_id")
    time_col = eval_cfg.get("time_column", "ICULOS")
    target_col = eval_cfg.get("target_column", "SepsisLabel")

    schema_names = pq.read_schema(parquet_path).names
    feature_cols = [c for c in schema_names if c not in {id_col, time_col, target_col, "hospital_source"}]
    meta_cols = [c for c in (id_col, time_col, target_col) if c in schema_names]
    meta_df = pd.read_parquet(parquet_path, columns=meta_cols)
    pa.default_memory_pool().release_unused()

    pids = meta_df[id_col].astype(str).to_numpy()
    y = meta_df[target_col].to_numpy(dtype=np.int32)
    times = meta_df[time_col].to_numpy(dtype=np.float32) if time_col in meta_df.columns else np.arange(len(meta_df), dtype=np.float32)
    del meta_df
    gc.collect()

    # Stratify at patient level and project back to row labels cleanly
    patient_df = pd.DataFrame({"pid": pids, "y": y})
    pat_y_map = patient_df.groupby("pid")["y"].max().to_dict()
    row_strat_target = np.array([pat_y_map[p] for p in pids], dtype=np.int32)
    del patient_df

    best_params = dict(cfg["models"].get("xgboost", {}))
    best_json = reports_dir / "optuna_best_params.json"
    if best_json.exists():
        loaded = json.loads(best_json.read_text(encoding="utf-8"))
        if "xgboost" in loaded and "params" in loaded["xgboost"]:
            best_params.update(loaded["xgboost"]["params"])
            logger.info("5-fold CV reusing tuned XGBoost params from optuna_best_params.json")

    active_dev = resolve_xgb_device(xgb_device)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_results: List[Dict[str, Any]] = []
    seen_test_patients: set = set()

    for fold_id, (tv_idx, te_idx) in enumerate(sgkf.split(np.zeros(len(y)), row_strat_target, groups=pids)):
        tr_pats = set(pids[tv_idx].tolist())
        te_pats = set(pids[te_idx].tolist())
        if tr_pats & te_pats:
            raise AssertionError(f"Fold {fold_id}: patient overlap between train and test!")
        if seen_test_patients & te_pats:
            raise AssertionError(f"Fold {fold_id}: patient appeared in multiple test folds!")
        seen_test_patients |= te_pats

        # Inner patient-level val split (15% of tv) for early stopping + max_utility threshold
        inner_sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + fold_id)
        inner_tr_rel, inner_va_rel = next(inner_sgkf.split(np.zeros(len(tv_idx)), row_strat_target[tv_idx], groups=pids[tv_idx]))
        tr_idx = tv_idx[inner_tr_rel]
        va_idx = tv_idx[inner_va_rel]

        cap = _parse_max_train_rows(max_train_rows, best_params.get("max_train_rows"))
        tr_idx_sub = subsample_keep_all_positives(tr_idx, y, max_rows=cap, rng=np.random.default_rng(seed + fold_id))
        tr_mask = np.zeros(len(y), dtype=bool)
        tr_mask[tr_idx_sub] = True
        va_mask = np.zeros(len(y), dtype=bool)
        va_mask[va_idx] = True
        te_mask = np.zeros(len(y), dtype=bool)
        te_mask[te_idx] = True

        n_p = int(np.sum(y[tr_idx_sub] == 1))
        n_n = int(np.sum(y[tr_idx_sub] == 0))
        spw = max(1.0, float(n_n) / max(1.0, float(n_p)))

        dtr = xgb.QuantileDMatrix(ParquetRowGroupDataIter(parquet_path, tr_mask, feature_cols, target_col))
        dtr.feature_names = list(feature_cols)
        dva = xgb.QuantileDMatrix(ParquetRowGroupDataIter(parquet_path, va_mask, feature_cols, target_col), ref=dtr)
        dva.feature_names = list(feature_cols)
        has_va_both = len(np.unique(y[va_idx])) >= 2

        train_p = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "device": active_dev,
            "eval_metric": "aucpr",
            "learning_rate": float(best_params.get("learning_rate", 0.05)),
            "max_depth": int(best_params.get("max_depth", 5)),
            "subsample": float(best_params.get("subsample", 0.8)),
            "colsample_bytree": float(best_params.get("colsample_bytree", 0.8)),
            "min_child_weight": float(best_params.get("min_child_weight", 1.0)),
            "reg_lambda": float(best_params.get("reg_lambda", 1.0)),
            "reg_alpha": float(best_params.get("reg_alpha", 0.0)),
            "scale_pos_weight": spw,
            "seed": int(seed + fold_id),
            "nthread": int(best_params.get("n_jobs", -1)),
        }
        try:
            bst = xgb.train(
                train_p,
                dtr,
                num_boost_round=int(best_params.get("n_estimators", 400)),
                evals=[(dva, "val")] if has_va_both else [],
                early_stopping_rounds=30 if has_va_both else None,
                verbose_eval=False,
            )
        except xgb.core.XGBoostError:
            active_dev = "cpu"
            train_p["device"] = "cpu"
            bst = xgb.train(
                train_p,
                dtr,
                num_boost_round=int(best_params.get("n_estimators", 400)),
                evals=[(dva, "val")] if has_va_both else [],
                early_stopping_rounds=30 if has_va_both else None,
                verbose_eval=False,
            )
        bst.set_param({"device": "cpu"})
        val_probs = bst.predict(dva)
        del dtr, dva
        gc.collect()

        clf = xgb.XGBClassifier(n_estimators=int(best_params.get("n_estimators", 400)), tree_method="hist", device=active_dev)
        clf._Booster = bst
        clf.n_classes_ = 2

        th_f, src_f = select_threshold(
            y[va_idx],
            val_probs,
            strategy="max_utility",
            allow_single_class_fallback=(not has_va_both),
            patient_ids=pids[va_idx],
            times=times[va_idx],
        )

        # Predict fold test in row-group batches without allocating full test matrix
        pf = pq.ParquetFile(parquet_path)
        prob_chunks = []
        for rg_idx in range(pf.num_row_groups):
            pass  # use shared offset helper
        from scripts.train_baseline import _get_row_group_ranges

        for rg_idx, s_r, e_r in _get_row_group_ranges(pf):
            m = te_mask[s_r:e_r]
            nm = int(np.sum(m))
            if nm == 0:
                continue
            ft = pf.read_row_group(rg_idx, columns=feature_cols)
            Xb = np.empty((nm, len(feature_cols)), dtype=np.float32)
            for j, col in enumerate(ft.columns):
                Xb[:, j] = col.combine_chunks().to_numpy(zero_copy_only=False)[m]
            prob_chunks.append(clf.predict_proba(Xb)[:, 1])
            del ft, Xb
        pa.default_memory_pool().release_unused()
        te_probs = np.concatenate(prob_chunks)

        m_fold = compute_clinical_metrics(
            y[te_idx],
            te_probs,
            model_name=f"XGBoost_CV_Fold_{fold_id}",
            threshold=th_f,
            threshold_source=src_f,
            patient_ids=pids[te_idx],
            times=times[te_idx],
        )
        m_fold["fold"] = int(fold_id)
        m_fold["test_patients"] = int(len(te_pats))
        fold_results.append(m_fold)
        logger.info(
            f"[CV Fold {fold_id}/{n_splits-1}] AUROC={m_fold['AUROC']:.4f} | AUPRC={m_fold['AUPRC']:.4f} | "
            f"Utility={m_fold['PhysioNet_Utility']}"
        )

    aurocs = np.array([f["AUROC"] for f in fold_results], dtype=np.float64)
    auprcs = np.array([f["AUPRC"] for f in fold_results], dtype=np.float64)
    utils = np.array([f["PhysioNet_Utility"] for f in fold_results], dtype=np.float64)

    cv_payload = {
        "n_splits": int(n_splits),
        "seed": int(seed),
        "auroc_mean": round(float(np.mean(aurocs)), 4),
        "auroc_std": round(float(np.std(aurocs)), 4),
        "auprc_mean": round(float(np.mean(auprcs)), 4),
        "auprc_std": round(float(np.std(auprcs)), 4),
        "utility_mean": round(float(np.mean(utils)), 4),
        "utility_std": round(float(np.std(utils)), 4),
        "folds": fold_results,
    }
    (reports_dir / "cv_5fold_results.json").write_text(json.dumps(cv_payload, indent=2), encoding="utf-8")
    logger.info(
        f"[{n_splits}-Fold CV Summary] AUROC={cv_payload['auroc_mean']:.4f}+/-{cv_payload['auroc_std']:.4f} | "
        f"AUPRC={cv_payload['auprc_mean']:.4f}+/-{cv_payload['auprc_std']:.4f} | "
        f"Utility={cv_payload['utility_mean']:.4f}+/-{cv_payload['utility_std']:.4f}"
    )
    return cv_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CareTrajectory Part 2 Tabular Suite")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--mode", type=str, default="all", choices=["lgbm", "tune", "calibrate", "cv", "all"])
    parser.add_argument("--processed_features", type=str, default="data_processed/full/engineered_features.parquet")
    parser.add_argument("--splits_path", type=str, default=None)
    parser.add_argument("--reports_dir", type=str, default="reports/full")
    parser.add_argument("--figures_dir", type=str, default=None)
    parser.add_argument("--models_dir", type=str, default="models/full")
    parser.add_argument("--xgb_device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--n_trials", type=int, default=35)
    parser.add_argument("--tune_minutes", type=float, default=20.0)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--xgb_max_train_rows", type=int, default=None)
    parser.add_argument("--lgbm_max_train_rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    resolved_seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    rep_dir = Path(args.reports_dir)
    fig_dir = Path(args.figures_dir) if args.figures_dir else (rep_dir / "figures")
    mod_dir = Path(args.models_dir)
    pq_path = Path(args.processed_features)
    sp_path = Path(args.splits_path) if args.splits_path else None
    dev = args.xgb_device or cfg["models"]["xgboost"].get("device", "cpu")

    meta = None
    if args.mode in ("lgbm", "tune", "all"):
        meta = _load_metadata_and_splits(
            parquet_path=pq_path,
            splits_path=sp_path,
            reports_dir=rep_dir,
            seed=resolved_seed,
            train_frac=float(cfg["split"].get("train_frac", 0.70)),
            val_frac=float(cfg["split"].get("val_frac", 0.15)),
            id_col=cfg["evaluation"].get("id_column", "patient_id"),
            time_col=cfg["evaluation"].get("time_column", "ICULOS"),
            target_col=cfg["evaluation"].get("target_column", "SepsisLabel"),
        )

    if args.mode in ("lgbm", "all"):
        assert meta is not None
        train_lightgbm_baseline(
            parquet_path=pq_path,
            meta=meta,
            cfg=cfg,
            reports_dir=rep_dir,
            models_dir=mod_dir,
            max_train_rows=args.lgbm_max_train_rows,
            seed=resolved_seed,
        )

    if args.mode in ("tune", "all"):
        assert meta is not None
        run_optuna_tuning(
            parquet_path=pq_path,
            meta=meta,
            cfg=cfg,
            reports_dir=rep_dir,
            models_dir=mod_dir,
            xgb_device=dev,
            n_trials=min(40, int(args.n_trials)),
            tune_minutes=float(args.tune_minutes),
            xgb_max_train_rows=args.xgb_max_train_rows,
            lgb_max_train_rows=args.lgbm_max_train_rows,
            seed=resolved_seed,
        )

    if args.mode in ("calibrate", "all"):
        run_calibration_and_ensemble(
            reports_dir=rep_dir,
            figures_dir=fig_dir,
            dpi=int(cfg["evaluation"].get("dpi", 300)),
        )

    if args.mode in ("cv", "all"):
        run_stratified_group_cv(
            parquet_path=pq_path,
            cfg=cfg,
            reports_dir=rep_dir,
            n_splits=int(args.n_folds),
            xgb_device=dev,
            max_train_rows=args.xgb_max_train_rows,
            seed=resolved_seed,
        )
