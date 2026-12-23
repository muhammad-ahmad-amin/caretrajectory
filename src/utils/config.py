"""YAML configuration loader and default settings."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Union
import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 42,
    "project": {
        "name": "CareTrajectory",
        "version": "1.0.0",
    },
    "data": {
        "physionet_dir": "data/physionet_2019",
        "mimic_dir": "data/mimic-iv-demo",
        "processed_dir": "data_processed",
        "raw_file_format": "psv",
        "chunk_size": 500,
        "expected_counts": {
            "training_setA": 20336,
            "training_setB": 20000,
        },
    },
    "features": {
        "windows_hours": [6, 12, 24],
        "aggregations": ["mean", "min", "max", "std"],
        "delta_hours": [1, 3, 6],
        "include_missingness": True,
        "include_deltas": True,
        "include_clinical_scores": True,
        "vital_columns": ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"],
        "lab_columns": [
            "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
            "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
            "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
            "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
            "Fibrinogen", "Platelets",
        ],
        "demographic_columns": [
            "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"
        ],
    },
    "split": {
        "strategy": "patient_level",
        "n_splits": 5,
        "train_frac": 0.70,
        "val_frac": 0.15,
        "test_frac": 0.15,
    },
    "models": {
        "logistic_regression": {
            "penalty": "l2",
            "C": 0.1,
            "solver": "lbfgs",
            "max_iter": 1000,
            "class_weight": "balanced",
            "random_state": 42,
            "max_train_rows": 250000,
        },
        "xgboost": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "device": "cpu",
            "eval_metric": "aucpr",
            "early_stopping_rounds": 30,
            "random_state": 42,
            "n_jobs": -1,
            "max_train_rows": None,
        },
        "lightgbm": {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": -1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_samples": 50,
            "max_bin": 63,
            "early_stopping_rounds": 30,
            "random_state": 42,
            "n_jobs": -1,
            "max_train_rows": None,
        },
    },
    "tuning": {
        "n_trials": 35,
        "tune_minutes": 20,
    },
    "evaluation": {
        "target_column": "SepsisLabel",
        "id_column": "patient_id",
        "time_column": "ICULOS",
        "primary_metric": "AUPRC",
        "threshold_strategy": "f1_optimal",
        "dpi": 300,
    },
    "output": {
        "experiments_dir": "experiments",
        "models_dir": "models",
        "reports_dir": "reports",
        "figures_dir": "reports/figures",
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merges override values onto a deep copy of base."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(config_path: Union[str, Path] = "configs/base.yaml") -> Dict[str, Any]:
    """
    Loads YAML configuration from config_path and merges with DEFAULT_CONFIG.
    If config_path does not exist, returns DEFAULT_CONFIG.
    """
    path = Path(config_path)
    if not path.exists():
        return deepcopy(DEFAULT_CONFIG)

    with open(path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}

    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping at root of config file: {path}")

    return _deep_merge(DEFAULT_CONFIG, loaded)
