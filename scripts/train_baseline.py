"""
CareTrajectory — Reproducible Classical ML Baseline Training & Benchmark Runner

Trains and validates baseline clinical models (Logistic Regression & XGBoost)
on ICU patient deterioration trajectories. Enforces strict patient-level grouping
to prevent data leakage, handles class imbalance, and generates publication-grade
evaluation artifacts and visual reports.
"""

import argparse
from collections import Counter
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

import joblib
import numpy as np
import pandas as pd
import psutil
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.implementation import LogisticRegression, StandardScaler

from src.features.temporal_features import TemporalFeatureExtractor
from src.evaluation.metrics import (
    compute_clinical_metrics,
    plot_calibration_curves,
    plot_confusion_matrices,
    plot_feature_importances,
    plot_precision_recall_curves,
    plot_roc_curves,
    save_metrics_report,
    select_threshold,
)
from src.utils.config import load_config


logger = logging.getLogger("CareTrajectory.BaselineTrainer")

if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [CareTrajectory.Trainer] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


EXPECTED_PHYSIONET_COUNTS: Dict[str, int] = {
    "training_setA": 20336,
    "training_setB": 20000,
}


def get_process_ram_mb() -> float:
    """Returns current resident process memory (RSS) in MiB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def get_git_commit() -> str:
    """Returns short git commit hash of current workspace, or 'unknown'."""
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


def compute_feature_config_hash(
    feat_cfg: Dict[str, Any],
    id_col: str,
    time_col: str,
    target_col: str,
) -> str:
    """Computes deterministic SHA-256 hash of feature engineering configuration."""
    payload = {
        "features": feat_cfg,
        "id_column": id_col,
        "time_column": time_col,
        "target_column": target_col,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_file_fingerprint(all_files: List[Tuple[Path, str]]) -> str:
    """Computes deterministic SHA-256 over sorted (hospital_source, filename, byte_size)."""
    entries = sorted(
        (tag, p.name, p.stat().st_size if p.exists() else -1)
        for p, tag in all_files
    )
    encoded = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_features_code_hash(features_dir: Optional[Path] = None) -> str:
    """Computes deterministic SHA-256 over all *.py source files in src/features/."""
    target_dir = features_dir or (Path(__file__).resolve().parent.parent / "src" / "features")
    if not target_dir.exists():
        return "missing"
    hasher = hashlib.sha256()
    for py_path in sorted(target_dir.glob("*.py")):
        hasher.update(py_path.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(py_path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def parse_expected_counts(
    raw_items: Optional[List[str]],
    config_defaults: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """Parses CLI --expected_counts entries like ['training_setA=20336', 'training_setB=20000']."""
    if not raw_items:
        return {k: int(v) for k, v in (config_defaults or EXPECTED_PHYSIONET_COUNTS).items()}
    parsed: Dict[str, int] = {}
    for item in raw_items:
        if item.strip().startswith("{"):
            obj = json.loads(item)
            for k, v in obj.items():
                parsed[str(k)] = int(v)
        elif "=" in item:
            k, v = item.split("=", 1)
            parsed[k.strip()] = int(v.strip())
        else:
            raise ValueError(
                f"Invalid --expected_counts entry '{item}'. Expected 'name=count'."
            )
    return parsed


def build_cache_manifest(
    all_files: List[Tuple[Path, str]],
    counts: Dict[str, int],
    chunk_size: int,
    seed: int,
    max_files: Optional[int],
    feature_config_hash: str,
    code_version: str,
    git_commit: str,
    features_code_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds compatibility manifest dictionary for checkpoint and master caches."""
    return {
        "chunk_size": int(chunk_size),
        "seed": int(seed),
        "max_files": int(max_files) if max_files is not None else None,
        "file_count": int(len(all_files)),
        "counts_per_hospital": counts,
        "file_fingerprint": compute_file_fingerprint(all_files),
        "feature_config_hash": feature_config_hash,
        "features_code_hash": features_code_hash if features_code_hash is not None else compute_features_code_hash(),
        "code_version": code_version,
        "git_commit": git_commit,
    }


def validate_cache_manifest(
    manifest_path: Path,
    expected: Dict[str, Any],
    target_label: str,
) -> None:
    """
    Validates an existing checkpoint or master cache manifest against the current run.
    Raises a clear ValueError instructing cleanup or --force_recompute on mismatch.
    """
    if not manifest_path.exists():
        raise ValueError(
            f"{target_label} exists without a manifest ({manifest_path}). "
            f"Delete {manifest_path.parent} (or the stale cache file) or re-run with --force_recompute."
        )

    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    strict_keys = [
        "chunk_size",
        "seed",
        "max_files",
        "file_count",
        "file_fingerprint",
        "feature_config_hash",
        "features_code_hash",
    ]
    mismatches = [
        f"{k}: existing={existing.get(k)!r} vs current={expected.get(k)!r}"
        for k in strict_keys
        if existing.get(k) != expected.get(k)
    ]
    if mismatches:
        raise ValueError(
            f"{target_label} manifest mismatch ({'; '.join(mismatches)}). "
            f"Delete {manifest_path.parent} (or the stale cache file) or re-run with --force_recompute."
        )

    if existing.get("git_commit") != expected.get("git_commit"):
        logger.info(
            f"{target_label} was created at git commit {existing.get('git_commit')!r} "
            f"(current={expected.get('git_commit')!r}); features and config match, resuming."
        )


def resolve_xgb_device(requested_device: Optional[str]) -> str:
    """
    Validates requested XGBoost execution device ('cpu' or 'cuda').
    If 'cuda' is requested but unavailable, logs a warning and falls back to 'cpu'.
    """
    device = (requested_device or "cpu").strip().lower()
    if device == "cpu":
        return "cpu"
    if device != "cuda":
        logger.warning(
            f"Unknown XGBoost device '{requested_device}'; falling back to 'cpu'."
        )
        return "cpu"

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            probe = xgb.XGBClassifier(
                n_estimators=1,
                max_depth=1,
                tree_method="hist",
                device="cuda",
            )
            X_probe = np.array([[0.0], [1.0]], dtype=np.float32)
            y_probe = np.array([0, 1], dtype=np.int32)
            probe.fit(X_probe, y_probe)

        for w in caught:
            msg = str(w.message).lower()
            if (
                "no visible gpu" in msg
                or "changed from gpu to cpu" in msg
                or "not compiled with cuda" in msg
                or ("cuda" in msg and "fallback" in msg)
            ):
                logger.warning(
                    "Requested XGBoost device='cuda', but CUDA GPU is unavailable "
                    f"({w.message}). Falling back to device='cpu'."
                )
                return "cpu"

        logger.info("XGBoost CUDA GPU verified and enabled (device='cuda').")
        return "cuda"
    except Exception as exc:
        logger.warning(
            f"Requested XGBoost device='cuda', but CUDA probe failed ({exc}). "
            "Falling back to device='cpu'."
        )
        return "cpu"


def validate_dataset_counts(
    all_files: List[Tuple[Path, str]],
    max_files: Optional[int] = None,
    expected_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """
    Logs discovered file counts per hospital_source and enforces expected counts
    (default Set A = 20,336, Set B = 20,000) when max_files is not specified.
    """
    counts = dict(sorted(Counter(tag for _, tag in all_files).items()))
    logger.info(f"File counts per hospital_source: {counts}")

    targets = expected_counts if expected_counts is not None else EXPECTED_PHYSIONET_COUNTS
    if max_files is None:
        for set_name, expected_count in targets.items():
            if set_name in counts and counts[set_name] != expected_count:
                raise ValueError(
                    f"Dataset count mismatch for '{set_name}': expected {expected_count:,} "
                    f"files, found {counts[set_name]:,}."
                )

    return counts


# 1. Synthetic ICU Data Generator

def generate_synthetic_icu_cohort(
    n_patients: int = 120,
    seed: int = 42
) -> pd.DataFrame:

    np.random.seed(seed)
    records = []

    for pid in range(1, n_patients + 1):

        patient_id = f"p_{pid:05d}"

        los = np.random.randint(18, 50)
        age = float(np.random.normal(63.0, 12.0))
        gender = int(np.random.choice([0, 1]))
        is_septic = np.random.rand() < 0.12

        onset_hour = (
            np.random.randint(10, los - 4)
            if is_septic
            else 9999
        )

        hr_base = np.random.normal(76.0, 8.0)
        map_base = np.random.normal(86.0, 9.0)
        temp_base = np.random.normal(36.9, 0.4)
        resp_base = np.random.normal(16.0, 2.5)
        o2_base = np.random.normal(98.0, 1.2)
        lactate_base = np.random.normal(1.2, 0.3)
        creat_base = np.random.normal(0.9, 0.2)
        wbc_base = np.random.normal(7.5, 1.5)

        for t in range(1, los + 1):

            if is_septic and (t >= onset_hour - 6):

                hrs_since_deterioration = max(
                    0,
                    t - (onset_hour - 6)
                )

                hr_val = (
                    hr_base
                    + 3.2 * hrs_since_deterioration
                    + np.random.normal(0, 3.0)
                )

                map_val = (
                    map_base
                    - 2.8 * hrs_since_deterioration
                    + np.random.normal(0, 3.0)
                )

                temp_val = (
                    temp_base
                    + 0.18 * hrs_since_deterioration
                    + np.random.normal(0, 0.2)
                )

                resp_val = (
                    resp_base
                    + 1.1 * hrs_since_deterioration
                    + np.random.normal(0, 1.5)
                )

                o2_val = max(
                    84.0,
                    o2_base
                    - 0.9 * hrs_since_deterioration
                    + np.random.normal(0, 0.8)
                )

                lactate_val = (
                    lactate_base
                    + 0.35 * hrs_since_deterioration
                    + np.random.normal(0, 0.2)
                )

                creat_val = (
                    creat_base
                    + 0.12 * hrs_since_deterioration
                    + np.random.normal(0, 0.05)
                )

                wbc_val = (
                    wbc_base
                    + 0.8 * hrs_since_deterioration
                    + np.random.normal(0, 0.5)
                )

            else:

                hr_val = hr_base + np.random.normal(0, 3.5)
                map_val = map_base + np.random.normal(0, 4.0)
                temp_val = temp_base + np.random.normal(0, 0.25)
                resp_val = resp_base + np.random.normal(0, 1.5)

                o2_val = min(
                    100.0,
                    max(
                        90.0,
                        o2_base + np.random.normal(0, 1.0)
                    )
                )

                lactate_val = max(
                    0.5,
                    lactate_base + np.random.normal(0, 0.15)
                )

                creat_val = max(
                    0.4,
                    creat_base + np.random.normal(0, 0.08)
                )

                wbc_val = max(
                    3.0,
                    wbc_base + np.random.normal(0, 0.6)
                )

            label = (
                1
                if (is_septic and t >= onset_hour)
                else 0
            )

            row = {
                "patient_id": patient_id,
                "ICULOS": t,
                "Age": age,
                "Gender": gender,
                "HR": max(35.0, min(190.0, hr_val)),
                "MAP": max(30.0, min(140.0, map_val)),
                "SBP": max(50.0, min(210.0, map_val * 1.35)),
                "DBP": max(25.0, min(120.0, map_val * 0.75)),
                "Temp": max(34.0, min(41.5, temp_val)),
                "Resp": max(8.0, min(45.0, resp_val)),
                "O2Sat": max(70.0, min(100.0, o2_val)),
                "FiO2": (
                    0.40
                    if (
                        t % 8 == 0
                        or (is_septic and t >= onset_hour - 3)
                    )
                    else np.nan
                ),
                "Lactate": (
                    lactate_val
                    if (
                        t % 6 == 0
                        or (is_septic and t >= onset_hour - 4)
                    )
                    else np.nan
                ),
                "Creatinine": (
                    creat_val
                    if t % 12 == 0
                    else np.nan
                ),
                "BUN": (
                    creat_val * 15.0
                    if t % 12 == 0
                    else np.nan
                ),
                "WBC": (
                    wbc_val
                    if t % 12 == 0
                    else np.nan
                ),
                "Platelets": (
                    np.random.normal(210.0, 30.0)
                    if t % 12 == 0
                    else np.nan
                ),
                "SepsisLabel": label,
            }

            records.append(row)

    df = pd.DataFrame(records)

    logger.info(
        f"Synthesized ICU Cohort: {n_patients} patients, "
        f"{len(df)} total hours, "
        f"{df['SepsisLabel'].sum()} sepsis events "
        f"({df['SepsisLabel'].mean():.2%})."
    )

    return df


# 2. Multi-Dataset Loading

def discover_patient_files(
    data_sources: Union[str, Path, List[Union[str, Path]]],
    max_files: Optional[int] = None
) -> List[Tuple[Path, str]]:

    if isinstance(data_sources, (str, Path)):
        sources = [Path(data_sources)]
    else:
        sources = [Path(s) for s in data_sources]

    per_source_files: List[List[Tuple[Path, str]]] = []

    for src in sources:

        if not src.exists():
            logger.warning(
                f"Data source path does not exist: {src}"
            )
            continue

        source_tag = (
            src.name
            if src.is_dir()
            else src.parent.name
        )

        src_items: List[Tuple[Path, str]] = []
        if src.is_dir():

            found = sorted(
                set(src.glob("**/*.psv"))
                | set(src.glob("**/*.csv"))
            )

            for f in found:
                tag = (
                    f.parent.name
                    if f.parent.name in EXPECTED_PHYSIONET_COUNTS
                    else source_tag
                )
                src_items.append((f, tag))

        elif src.is_file():
            tag = (
                src.parent.name
                if src.parent.name in EXPECTED_PHYSIONET_COUNTS
                else source_tag
            )
            src_items.append((src, tag))

        if src_items:
            per_source_files.append(src_items)

    if not per_source_files:
        raise FileNotFoundError(
            f"No .psv or .csv patient files found across sources: "
            f"{data_sources}"
        )

    if max_files:
        # Interleave round-robin across data sources so small trials sample every hospital
        all_files: List[Tuple[Path, str]] = []
        idx = 0
        while len(all_files) < max_files:
            added_any = False
            for src_list in per_source_files:
                if idx < len(src_list):
                    all_files.append(src_list[idx])
                    added_any = True
                    if len(all_files) >= max_files:
                        break
            if not added_any:
                break
            idx += 1
    else:
        all_files = [item for src_list in per_source_files for item in src_list]

    return all_files


PHYSIONET_DTYPES = {
    "HR": "float32",
    "O2Sat": "float32",
    "Temp": "float32",
    "SBP": "float32",
    "MAP": "float32",
    "DBP": "float32",
    "Resp": "float32",
    "BaseExcess": "float32",
    "HCO3": "float32",
    "FiO2": "float32",
    "pH": "float32",
    "PaCO2": "float32",
    "SaO2": "float32",
    "AST": "float32",
    "BUN": "float32",
    "Alkalinephos": "float32",
    "Calcium": "float32",
    "Chloride": "float32",
    "Creatinine": "float32",
    "Bilirubin_direct": "float32",
    "Glucose": "float32",
    "Lactate": "float32",
    "Magnesium": "float32",
    "Phosphate": "float32",
    "Potassium": "float32",
    "Bilirubin_total": "float32",
    "TroponinI": "float32",
    "Hct": "float32",
    "Hgb": "float32",
    "PTT": "float32",
    "WBC": "float32",
    "Fibrinogen": "float32",
    "Platelets": "float32",
    "Age": "float32",
    "Gender": "float32",
    "Unit1": "float32",
    "Unit2": "float32",
    "HospAdmTime": "float32",
    "ICULOS": "float32",
    "SepsisLabel": "int32",
}


def _read_single_file_fast(
    item: Tuple[Path, str]
) -> Optional[pd.DataFrame]:

    fpath, src_tag = item

    sep = "|" if fpath.suffix.lower() == ".psv" else ","

    try:

        p_df = pd.read_csv(
            fpath,
            sep=sep,
            engine="c",
            dtype=PHYSIONET_DTYPES,
            low_memory=False,
        )

        p_df["patient_id"] = f"{src_tag}_{fpath.stem}"
        p_df["hospital_source"] = src_tag

        return p_df

    except Exception:

        try:

            p_df = pd.read_csv(
                fpath,
                sep=sep,
                engine="c",
                low_memory=False,
            )

            p_df["patient_id"] = f"{src_tag}_{fpath.stem}"
            p_df["hospital_source"] = src_tag

            return p_df

        except Exception:

            return None


def load_file_batch(
    file_batch: List[Tuple[Path, str]],
    max_workers: Optional[int] = None
) -> pd.DataFrame:

    workers = (
        max_workers
        or min(32, (os.cpu_count() or 4) * 4)
    )

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        results = list(
            executor.map(
                _read_single_file_fast,
                file_batch
            )
        )

    valid_dfs = [
        df
        for df in results
        if df is not None and not df.empty
    ]

    if not valid_dfs:
        return pd.DataFrame()

    return pd.concat(
        valid_dfs,
        ignore_index=True
    )


def load_raw_dataset(
    data_sources: Union[str, Path, List[Union[str, Path]]],
    max_files: Optional[int] = None,
    max_workers: Optional[int] = None,
) -> pd.DataFrame:

    all_files = discover_patient_files(
        data_sources,
        max_files=max_files
    )
    validate_dataset_counts(all_files, max_files=max_files)

    workers = (
        max_workers
        or min(32, (os.cpu_count() or 4) * 4)
    )

    logger.info(
        f"Fast Parallel Ingestion: reading "
        f"{len(all_files):,} records across "
        f"{workers} I/O threads..."
    )

    from tqdm import tqdm

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        results = list(
            tqdm(
                executor.map(
                    _read_single_file_fast,
                    all_files
                ),
                total=len(all_files),
                desc="Ingesting Records",
                unit="pt",
            )
        )

    valid_dfs = [
        df
        for df in results
        if df is not None and not df.empty
    ]

    if not valid_dfs:
        raise ValueError(
            "Could not successfully read any patient files."
        )

    combined_df = pd.concat(
        valid_dfs,
        ignore_index=True
    )

    logger.info(
        f"Ingested {len(valid_dfs):,} patients "
        f"({len(combined_df):,} hourly records) "
        f"in parallel."
    )

    return combined_df


def load_or_extract_features_with_checkpoints(
    extractor: TemporalFeatureExtractor,
    data_sources: Union[str, Path, List[Union[str, Path]]],
    processed_features_path: Path,
    checkpoint_dir: Path,
    chunk_size: int = 500,
    max_files: Optional[int] = None,
    force_recompute: bool = False,
    peak_ram_tracker: Optional[List[float]] = None,
    seed: int = 42,
    feature_config_hash: str = "",
    code_version: str = "1.0.0",
    git_commit: str = "unknown",
    expected_counts: Optional[Dict[str, int]] = None,
    features_code_hash: Optional[str] = None,
    return_path_only: bool = False,
) -> Optional[pd.DataFrame]:

    import pyarrow as pa
    import pyarrow.parquet as pq

    def _track_ram() -> float:
        ram_mb = get_process_ram_mb()
        if peak_ram_tracker is not None:
            peak_ram_tracker.append(ram_mb)
        return ram_mb

    all_files = discover_patient_files(
        data_sources,
        max_files=max_files
    )
    counts = validate_dataset_counts(
        all_files,
        max_files=max_files,
        expected_counts=expected_counts,
    )
    expected_manifest = build_cache_manifest(
        all_files=all_files,
        counts=counts,
        chunk_size=chunk_size,
        seed=seed,
        max_files=max_files,
        feature_config_hash=feature_config_hash,
        code_version=code_version,
        git_commit=git_commit,
        features_code_hash=features_code_hash,
    )
    master_manifest_path = processed_features_path.with_suffix(".manifest.json")

    # Level 1: Master cache

    if (
        not force_recompute
        and processed_features_path.exists()
    ):
        validate_cache_manifest(
            master_manifest_path,
            expected_manifest,
            target_label=f"Master feature cache ({processed_features_path})",
        )

        logger.info(
            f"Found master feature cache: "
            f"{processed_features_path}"
        )

        if return_path_only:
            pq_meta = pq.read_metadata(processed_features_path)
            ram_mb = _track_ram()
            pa.default_memory_pool().release_unused()
            logger.info(
                f"Master cache verified (streaming mode, skipping full RAM load): "
                f"{pq_meta.num_rows:,} rows, {pq_meta.num_columns:,} columns across "
                f"{pq_meta.num_row_groups} row groups. (Process RAM: {ram_mb:.1f} MB)"
            )
            return None

        logger.info(
            "Loading precomputed engineered features "
            "from disk (skipping raw ingestion)..."
        )

        feature_df = pd.read_parquet(
            processed_features_path
        )

        ram_mb = _track_ram()
        pa.default_memory_pool().release_unused()
        logger.info(
            f"Loaded feature matrix: "
            f"{feature_df.shape[0]:,} rows, "
            f"{feature_df.shape[1]:,} columns. "
            f"(Process RAM: {ram_mb:.1f} MB)"
        )
        if "hospital_source" in feature_df.columns and extractor.patient_id_col in feature_df.columns:
            hosp_patient_counts = (
                feature_df.groupby("hospital_source")[extractor.patient_id_col]
                .nunique()
                .to_dict()
            )
            logger.info(f"Cached patients per hospital_source: {hosp_patient_counts}")

        return feature_df

    # Level 2: Chunk checkpoints

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )
    checkpoint_manifest_path = checkpoint_dir / "manifest.json"
    existing_chunk_files = list(checkpoint_dir.glob("chunk_*.parquet"))

    if force_recompute:
        for stale_chunk in existing_chunk_files:
            stale_chunk.unlink()
        if checkpoint_manifest_path.exists():
            checkpoint_manifest_path.unlink()
        if processed_features_path.exists():
            processed_features_path.unlink()
        if master_manifest_path.exists():
            master_manifest_path.unlink()
    elif checkpoint_manifest_path.exists() or existing_chunk_files:
        validate_cache_manifest(
            checkpoint_manifest_path,
            expected_manifest,
            target_label=f"Checkpoint directory ({checkpoint_dir})",
        )

    checkpoint_manifest_path.write_text(
        json.dumps(expected_manifest, indent=2),
        encoding="utf-8",
    )

    n_files = len(all_files)

    chunks = [
        all_files[i:i + chunk_size]
        for i in range(
            0,
            n_files,
            chunk_size
        )
    ]

    total_chunks = len(chunks)
    if force_recompute:
        existing_count = 0
    else:
        existing_count = sum(
            1
            for idx in range(total_chunks)
            if (checkpoint_dir / f"chunk_{idx:04d}.parquet").exists()
        )
    remaining_count = total_chunks - existing_count
    logger.info(
        f"Discovered {n_files:,} patient records ({total_chunks} chunks of {chunk_size}). "
        f"Checkpoint Resume Status: found {existing_count}/{total_chunks} existing chunks "
        f"(skipping {existing_count}); {remaining_count} chunks remaining."
    )

    chunk_paths: List[Path] = []

    from tqdm import tqdm

    for idx, chunk in enumerate(
        tqdm(
            chunks,
            desc="Processing Patient Chunks",
            unit="chunk"
        )
    ):

        chunk_file = (
            checkpoint_dir
            / f"chunk_{idx:04d}.parquet"
        )

        if (
            not force_recompute
            and chunk_file.exists()
        ):

            logger.info(
                f"Skipping existing checkpoint "
                f"{idx + 1}/{total_chunks}: "
                f"{chunk_file.name}"
            )

            chunk_paths.append(chunk_file)
            continue

        batch_raw_df = load_file_batch(chunk)

        if batch_raw_df.empty:
            continue

        chunk_features = extractor.transform(
            batch_raw_df
        )
        del batch_raw_df

        chunk_features.to_parquet(
            chunk_file,
            index=False,
            compression="snappy"
        )

        n_chunk_rows = len(chunk_features)
        del chunk_features
        gc.collect()

        ram_mb = _track_ram()
        pa.default_memory_pool().release_unused()
        logger.info(
            f"Checkpoint saved: "
            f"{chunk_file.name} "
            f"({n_chunk_rows} rows) | Process RAM: {ram_mb:.1f} MB"
        )
        chunk_paths.append(chunk_file)

    logger.info(
        "Streaming chunk checkpoints into master feature dataset..."
    )

    processed_features_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = None
    writer_schema = None
    try:
        for cpath in chunk_paths:
            table = pq.read_table(cpath)
            if writer is None:
                writer_schema = table.schema
                writer = pq.ParquetWriter(
                    processed_features_path,
                    writer_schema,
                    compression="snappy",
                )
            elif table.schema != writer_schema:
                table = table.cast(writer_schema)
            writer.write_table(table)
            del table
    finally:
        if writer is not None:
            writer.close()

    gc.collect()
    pa.default_memory_pool().release_unused()

    logger.info(
        f"Master feature cache saved to: "
        f"{processed_features_path.resolve()}"
    )
    master_manifest_path.write_text(
        json.dumps(expected_manifest, indent=2),
        encoding="utf-8",
    )

    if return_path_only:
        return None

    df_out = pd.read_parquet(processed_features_path)
    pa.default_memory_pool().release_unused()
    return df_out


# 3. Model Training Engine

def _parse_max_train_rows(
    cli_val: Optional[int],
    cfg_val: Any,
) -> Optional[int]:
    """Resolves max_train_rows where None or <= 0 means uncapped."""
    raw = cli_val if cli_val is not None else cfg_val
    if raw is None:
        return None
    val = int(raw)
    return None if val <= 0 else val


def subsample_keep_all_positives(
    indices: np.ndarray,
    y: np.ndarray,
    max_rows: Optional[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Subsamples training row indices up to `max_rows` while keeping 100% of positive rows
    and subsampling negative rows only. Returns sorted original indices.
    """
    if max_rows is None or len(indices) <= max_rows:
        return indices

    pos_idx = indices[y[indices] == 1]
    neg_idx = indices[y[indices] != 1]

    if len(pos_idx) >= max_rows:
        logger.warning(
            f"Positive training rows ({len(pos_idx):,}) already meet/exceed "
            f"max_train_rows ({max_rows:,}); keeping all positive rows and 0 negative rows."
        )
        return np.sort(pos_idx)

    n_neg_keep = min(len(neg_idx), max_rows - len(pos_idx))
    chosen_neg = rng.choice(neg_idx, size=n_neg_keep, replace=False)
    combined = np.concatenate([pos_idx, chosen_neg])
    return np.sort(combined)


def estimate_training_ram_mb(
    stage: str,
    current_rss_mb: float,
    n_train: int,
    n_val: int,
    n_features: int,
    multiplier: float = 2.2,
    ram_limit_mb: Optional[float] = None,
) -> Tuple[float, float, float]:
    """
    Estimates peak training RAM before allocations and enforces the 0.85x available-memory
    guard cleanly with MemoryError and actionable guidance.
    """
    train_slice_mb = (float(n_train) * float(n_features) * 4.0) / (1024.0 * 1024.0)
    val_slice_mb = (float(n_val) * float(n_features) * 4.0) / (1024.0 * 1024.0)
    est_add_mb = (train_slice_mb + val_slice_mb) * float(multiplier)
    est_peak_mb = current_rss_mb + est_add_mb
    avail_mb = float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
    max_safe_add_mb = avail_mb * 0.85

    logger.info(
        f"[{stage}] Estimated peak RAM: {est_peak_mb:.1f} MB "
        f"(current RSS={current_rss_mb:.1f} MB, +{est_add_mb:.1f} MB working buffers, "
        f"system available={avail_mb:.1f} MB, 85% add budget={max_safe_add_mb:.1f} MB)"
    )

    if ram_limit_mb is not None and est_peak_mb > ram_limit_mb:
        raise MemoryError(
            f"[{stage}] Estimated peak RAM ({est_peak_mb:.1f} MB) exceeds configured cap "
            f"({ram_limit_mb:.1f} MB). Lower --xgb_max_train_rows / --lr_max_train_rows or --chunk_size."
        )

    if est_add_mb > max_safe_add_mb:
        raise MemoryError(
            f"[{stage}] Estimated additional RAM (+{est_add_mb:.1f} MB, projected peak={est_peak_mb:.1f} MB) "
            f"exceeds 0.85x available memory ({avail_mb:.1f} MB available, budget={max_safe_add_mb:.1f} MB). "
            f"Switch to streaming or lower --xgb_max_train_rows / --lr_max_train_rows / --chunk_size."
        )

    return est_peak_mb, est_add_mb, avail_mb


def _get_row_group_ranges(pf: Any) -> List[Tuple[int, int, int]]:
    """Returns [(rg_idx, start_row, end_row), ...] across all row groups in a ParquetFile."""
    ranges: List[Tuple[int, int, int]] = []
    cursor = 0
    for rg in range(pf.num_row_groups):
        n_rows = int(pf.metadata.row_group(rg).num_rows)
        ranges.append((rg, cursor, cursor + n_rows))
        cursor += n_rows
    return ranges


class ParquetRowGroupDataIter(xgb.DataIter):
    """
    Zero-DataFrame XGBoost DataIter yielding float32 NumPy row-group batches directly from
    Parquet for matching split rows so the full feature matrix never resides in host RAM.
    """

    def __init__(
        self,
        parquet_path: Path,
        keep_mask: np.ndarray,
        feature_cols: List[str],
        target_col: str,
    ) -> None:
        super().__init__()
        import pyarrow.parquet as pq

        self._pq_path = Path(parquet_path)
        self._pf = pq.ParquetFile(self._pq_path)
        self._keep_mask = np.asarray(keep_mask, dtype=bool)
        self._feature_cols = list(feature_cols)
        self._target_col = target_col
        self._ranges = _get_row_group_ranges(self._pf)
        self._cursor = 0

    def reset(self) -> None:
        self._cursor = 0

    def next(self, input_data) -> int:
        import pyarrow as pa

        while self._cursor < len(self._ranges):
            rg_idx, start_row, end_row = self._ranges[self._cursor]
            self._cursor += 1
            mask = self._keep_mask[start_row:end_row]
            n_match = int(np.sum(mask))
            if n_match == 0:
                continue

            y_tbl = self._pf.read_row_group(rg_idx, columns=[self._target_col])
            y_sub = (
                y_tbl.column(0)
                .combine_chunks()
                .to_numpy(zero_copy_only=False)[mask]
                .astype(np.int32, copy=False)
            )
            del y_tbl

            feat_tbl = self._pf.read_row_group(rg_idx, columns=self._feature_cols)
            X_chunk = np.empty((n_match, len(self._feature_cols)), dtype=np.float32)
            for j, col in enumerate(feat_tbl.columns):
                arr = col.combine_chunks().to_numpy(zero_copy_only=False)
                X_chunk[:, j] = arr[mask]
            del feat_tbl
            pa.default_memory_pool().release_unused()

            input_data(data=X_chunk, label=y_sub)
            return 1
        return 0


def _load_split_float32_from_parquet(
    parquet_path: Path,
    keep_mask: np.ndarray,
    feature_cols: List[str],
    target_col: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads matching rows directly from Parquet into one contiguous float32 ndarray
    without allocating an intermediate pandas DataFrame or duplicate NumPy copy.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    n_keep = int(np.sum(keep_mask))
    n_features = len(feature_cols)
    X_out = np.empty((n_keep, n_features), dtype=np.float32)
    y_out = np.empty(n_keep, dtype=np.int32)
    if n_keep == 0:
        return X_out, y_out

    pf = pq.ParquetFile(parquet_path)
    write_pos = 0
    for rg_idx, start_row, end_row in _get_row_group_ranges(pf):
        mask = keep_mask[start_row:end_row]
        n_match = int(np.sum(mask))
        if n_match == 0:
            continue

        y_tbl = pf.read_row_group(rg_idx, columns=[target_col])
        y_out[write_pos : write_pos + n_match] = (
            y_tbl.column(0)
            .combine_chunks()
            .to_numpy(zero_copy_only=False)[mask]
            .astype(np.int32, copy=False)
        )
        del y_tbl

        feat_tbl = pf.read_row_group(rg_idx, columns=feature_cols)
        for j, col in enumerate(feat_tbl.columns):
            arr = col.combine_chunks().to_numpy(zero_copy_only=False)
            X_out[write_pos : write_pos + n_match, j] = arr[mask]
        del feat_tbl
        write_pos += n_match

    pa.default_memory_pool().release_unused()
    return X_out, y_out


def _in_place_median_impute_float32(
    X: np.ndarray,
    medians: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Computes column medians (or reuses `medians`) and fills NaN/Inf in-place on float32 ndarray."""
    n_features = X.shape[1]
    if medians is None:
        medians = np.zeros(n_features, dtype=np.float32)
        compute = True
    else:
        compute = False

    for j in range(n_features):
        col = X[:, j]
        bad = ~np.isfinite(col)
        if compute:
            good = ~bad
            if np.any(good):
                med = float(np.median(col[good]))
                medians[j] = np.float32(0.0 if not np.isfinite(med) else med)
            else:
                medians[j] = np.float32(0.0)
        if np.any(bad):
            col[bad] = medians[j]
    return medians


def _spill_feature_matrix_to_parquet(
    feature_matrix: pd.DataFrame,
    out_path: Path,
    chunk_rows: int = 50_000,
) -> Path:
    """Writes an in-memory DataFrame to row-grouped Parquet so streaming training can proceed."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for start in range(0, len(feature_matrix), chunk_rows):
            chunk_df = feature_matrix.iloc[start : start + chunk_rows]
            tbl = pa.Table.from_pandas(chunk_df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, tbl.schema, compression="snappy")
            elif tbl.schema != writer.schema:
                tbl = tbl.cast(writer.schema)
            writer.write_table(tbl)
            del tbl
    finally:
        if writer is not None:
            writer.close()
    pa.default_memory_pool().release_unused()
    return out_path


def _predict_and_stream_parquet(
    reports_dir: Path,
    model_slug: str,
    split_name: str,
    parquet_path: Path,
    keep_mask: np.ndarray,
    feature_cols: List[str],
    patient_id_col: str,
    time_col: str,
    target_col: str,
    predict_fn,
) -> np.ndarray:
    """
    Streams Parquet row groups for `keep_mask`, calls `predict_fn(X_float32_batch)` to get 1D
    probabilities, writes predictions incrementally to `predictions_<model>_<split>.parquet`,
    and returns concatenated 1D probabilities.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / f"predictions_{model_slug}_{split_name}.parquet"

    schema = pa.schema(
        [
            pa.field("patient_id", pa.string()),
            pa.field("ICULOS", pa.float32()),
            pa.field("SepsisLabel", pa.int32()),
            pa.field("prob", pa.float32()),
            pa.field("hospital_source", pa.string()),
        ]
    )

    pf = pq.ParquetFile(parquet_path)
    pf_names = set(pf.schema_arrow.names)
    meta_cols = [patient_id_col, target_col]
    has_time = time_col in pf_names
    has_hosp = "hospital_source" in pf_names
    if has_time:
        meta_cols.append(time_col)
    if has_hosp:
        meta_cols.append("hospital_source")

    prob_chunks: List[np.ndarray] = []
    writer = pq.ParquetWriter(out_path, schema, compression="snappy")
    total_written = 0
    try:
        for rg_idx, start_row, end_row in _get_row_group_ranges(pf):
            mask = keep_mask[start_row:end_row]
            n_match = int(np.sum(mask))
            if n_match == 0:
                continue

            meta_tbl = pf.read_row_group(rg_idx, columns=meta_cols)
            pids_batch = meta_tbl[patient_id_col].to_pandas().astype(str).to_numpy()[mask]
            y_batch = (
                meta_tbl[target_col]
                .combine_chunks()
                .to_numpy(zero_copy_only=False)[mask]
                .astype(np.int32, copy=False)
            )
            if has_time:
                t_batch = (
                    meta_tbl[time_col]
                    .combine_chunks()
                    .to_numpy(zero_copy_only=False)[mask]
                    .astype(np.float32, copy=False)
                )
            else:
                t_batch = np.arange(total_written + 1, total_written + n_match + 1, dtype=np.float32)
            if has_hosp:
                hosp_batch = meta_tbl["hospital_source"].to_pandas().astype(str).to_numpy()[mask]
            else:
                hosp_batch = np.full(n_match, "unknown", dtype=object)
            del meta_tbl

            feat_tbl = pf.read_row_group(rg_idx, columns=feature_cols)
            X_batch = np.empty((n_match, len(feature_cols)), dtype=np.float32)
            for j, col in enumerate(feat_tbl.columns):
                arr = col.combine_chunks().to_numpy(zero_copy_only=False)
                X_batch[:, j] = arr[mask]
            del feat_tbl

            probs_batch = np.asarray(predict_fn(X_batch), dtype=np.float32)
            del X_batch
            pa.default_memory_pool().release_unused()

            prob_chunks.append(probs_batch)
            out_tbl = pa.table(
                {
                    "patient_id": pa.array(pids_batch.tolist(), type=pa.string()),
                    "ICULOS": pa.array(t_batch, type=pa.float32()),
                    "SepsisLabel": pa.array(y_batch, type=pa.int32()),
                    "prob": pa.array(probs_batch, type=pa.float32()),
                    "hospital_source": pa.array(hosp_batch.tolist(), type=pa.string()),
                },
                schema=schema,
            )
            writer.write_table(out_tbl)
            total_written += n_match
            del out_tbl
    finally:
        writer.close()

    logger.info(f"Saved {total_written:,} {split_name} predictions (streamed) -> {out_path.name}")
    return np.concatenate(prob_chunks) if prob_chunks else np.empty(0, dtype=np.float32)


def _fit_xgb_quantile_dmatrix_streaming(
    parquet_path: Path,
    train_keep_mask: np.ndarray,
    val_keep_mask: np.ndarray,
    feature_cols: List[str],
    target_col: str,
    xgb_params: Dict[str, Any],
    device: str,
    scale_pos_weight: float,
    resolved_seed: int,
    has_val_eval: bool,
) -> Tuple[xgb.XGBClassifier, str]:
    """
    Fits XGBoost using QuantileDMatrix backed by ParquetRowGroupDataIter so the full
    training matrix never resides in host RAM. Falls back cleanly from 'cuda' to 'cpu'.
    """
    n_estimators = int(xgb_params.get("n_estimators", 300))
    early_stopping_rounds = xgb_params.get("early_stopping_rounds", 30)
    if early_stopping_rounds is not None:
        early_stopping_rounds = int(early_stopping_rounds)
    if not has_val_eval:
        early_stopping_rounds = None

    train_params: Dict[str, Any] = {
        "objective": "binary:logistic",
        "learning_rate": float(xgb_params.get("learning_rate", 0.05)),
        "max_depth": int(xgb_params.get("max_depth", 5)),
        "subsample": float(xgb_params.get("subsample", 0.8)),
        "colsample_bytree": float(xgb_params.get("colsample_bytree", 0.8)),
        "scale_pos_weight": float(scale_pos_weight),
        "tree_method": str(xgb_params.get("tree_method", "hist")),
        "device": device,
        "eval_metric": str(xgb_params.get("eval_metric", "aucpr")),
        "seed": int(xgb_params.get("random_state", resolved_seed)),
        "nthread": int(xgb_params.get("n_jobs", -1)),
    }

    dtrain = xgb.QuantileDMatrix(
        ParquetRowGroupDataIter(parquet_path, train_keep_mask, feature_cols, target_col)
    )
    dtrain.feature_names = list(feature_cols)

    evals: List[Tuple[xgb.DMatrix, str]] = []
    dval = None
    if has_val_eval and int(np.sum(val_keep_mask)) > 0:
        dval = xgb.QuantileDMatrix(
            ParquetRowGroupDataIter(parquet_path, val_keep_mask, feature_cols, target_col),
            ref=dtrain,
        )
        dval.feature_names = list(feature_cols)
        evals = [(dval, "validation_0")]

    active_device = device
    try:
        booster = xgb.train(
            params=train_params,
            dtrain=dtrain,
            num_boost_round=n_estimators,
            evals=evals,
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=False,
        )
    except xgb.core.XGBoostError as exc:
        if active_device == "cuda":
            logger.warning(
                f"XGBoost CUDA streaming fit failed ({exc}); falling back to device='cpu'."
            )
            active_device = "cpu"
            train_params["device"] = "cpu"
            booster = xgb.train(
                params=train_params,
                dtrain=dtrain,
                num_boost_round=n_estimators,
                evals=evals,
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=False,
            )
        else:
            raise
    finally:
        del dtrain
        if dval is not None:
            del dval
        gc.collect()

    booster.set_param({"device": "cpu"})
    clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=train_params["learning_rate"],
        max_depth=train_params["max_depth"],
        subsample=train_params["subsample"],
        colsample_bytree=train_params["colsample_bytree"],
        scale_pos_weight=float(scale_pos_weight),
        tree_method=train_params["tree_method"],
        device=active_device,
        eval_metric=train_params["eval_metric"],
        early_stopping_rounds=early_stopping_rounds,
        random_state=train_params["seed"],
        n_jobs=train_params["nthread"],
    )
    clf._Booster = booster
    clf.n_classes_ = 2
    return clf, active_device


def save_split_predictions(
    reports_dir: Path,
    model_slug: str,
    split_name: str,
    feature_matrix: pd.DataFrame,
    split_indices: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    patient_id_col: str,
    time_col: str,
) -> Path:
    """
    Saves per-row prediction artifact `predictions_<model>_<split>.parquet` with schema:
    patient_id, ICULOS, SepsisLabel, prob, hospital_source.
    """
    reports_dir.mkdir(parents=True, exist_ok=True)
    if len(split_indices) == 0:
        out_df = pd.DataFrame(
            {
                "patient_id": pd.Series(dtype="object"),
                "ICULOS": pd.Series(dtype="float32"),
                "SepsisLabel": pd.Series(dtype="int32"),
                "prob": pd.Series(dtype="float32"),
                "hospital_source": pd.Series(dtype="object"),
            }
        )
    else:
        sub = feature_matrix.iloc[split_indices]
        hosp_vals = (
            sub["hospital_source"].astype(str).to_numpy()
            if "hospital_source" in sub.columns
            else np.full(len(split_indices), "unknown", dtype=object)
        )
        times_vals = (
            sub[time_col].to_numpy(dtype=np.float32)
            if time_col in sub.columns
            else np.arange(len(split_indices), dtype=np.float32)
        )
        out_df = pd.DataFrame(
            {
                "patient_id": sub[patient_id_col].astype(str).to_numpy(),
                "ICULOS": times_vals,
                "SepsisLabel": np.asarray(y_true, dtype=np.int32),
                "prob": np.asarray(probs, dtype=np.float32),
                "hospital_source": hosp_vals,
            }
        )

    out_path = reports_dir / f"predictions_{model_slug}_{split_name}.parquet"
    out_df.to_parquet(out_path, index=False)
    logger.info(f"Saved {len(out_df):,} {split_name} predictions -> {out_path.name}")
    return out_path


def _fit_xgb_quantile_dmatrix(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: Optional[pd.DataFrame],
    y_val: Optional[np.ndarray],
    xgb_params: Dict[str, Any],
    device: str,
    scale_pos_weight: float,
    resolved_seed: int,
    has_val_eval: bool,
) -> Tuple[xgb.XGBClassifier, str]:
    """
    Fits XGBoost using memory-efficient QuantileDMatrix and frees dense DataFrames
    immediately after DMatrix quantization. Falls back cleanly from 'cuda' to 'cpu'
    if CUDA execution fails.
    """
    n_estimators = int(xgb_params.get("n_estimators", 300))
    early_stopping_rounds = xgb_params.get("early_stopping_rounds", 30)
    if early_stopping_rounds is not None:
        early_stopping_rounds = int(early_stopping_rounds)
    if not has_val_eval:
        early_stopping_rounds = None

    train_params: Dict[str, Any] = {
        "objective": "binary:logistic",
        "learning_rate": float(xgb_params.get("learning_rate", 0.05)),
        "max_depth": int(xgb_params.get("max_depth", 5)),
        "subsample": float(xgb_params.get("subsample", 0.8)),
        "colsample_bytree": float(xgb_params.get("colsample_bytree", 0.8)),
        "scale_pos_weight": float(scale_pos_weight),
        "tree_method": str(xgb_params.get("tree_method", "hist")),
        "device": device,
        "eval_metric": str(xgb_params.get("eval_metric", "aucpr")),
        "seed": int(xgb_params.get("random_state", resolved_seed)),
        "nthread": int(xgb_params.get("n_jobs", -1)),
    }

    dtrain = xgb.QuantileDMatrix(X_train, label=y_train)
    evals: List[Tuple[xgb.DMatrix, str]] = []
    dval = None
    if has_val_eval and X_val is not None and y_val is not None and len(y_val) > 0:
        dval = xgb.QuantileDMatrix(X_val, label=y_val, ref=dtrain)
        evals = [(dval, "validation_0")]

    # Release dense training slice before tree construction (huge RAM savings at 1.5M rows)
    del X_train
    gc.collect()

    active_device = device
    try:
        booster = xgb.train(
            params=train_params,
            dtrain=dtrain,
            num_boost_round=n_estimators,
            evals=evals,
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=False,
        )
    except xgb.core.XGBoostError as exc:
        if active_device == "cuda":
            logger.warning(
                f"XGBoost CUDA QuantileDMatrix fit failed ({exc}); falling back to device='cpu'."
            )
            active_device = "cpu"
            train_params["device"] = "cpu"
            booster = xgb.train(
                params=train_params,
                dtrain=dtrain,
                num_boost_round=n_estimators,
                evals=evals,
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=False,
            )
        else:
            raise
    finally:
        del dtrain
        if dval is not None:
            del dval
        gc.collect()

    # Switch booster inference context to CPU before predicting on host DataFrames
    booster.set_param({"device": "cpu"})
    clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=train_params["learning_rate"],
        max_depth=train_params["max_depth"],
        subsample=train_params["subsample"],
        colsample_bytree=train_params["colsample_bytree"],
        scale_pos_weight=float(scale_pos_weight),
        tree_method=train_params["tree_method"],
        device=active_device,
        eval_metric=train_params["eval_metric"],
        early_stopping_rounds=early_stopping_rounds,
        random_state=train_params["seed"],
        n_jobs=train_params["nthread"],
    )
    clf._Booster = booster
    clf.n_classes_ = 2
    return clf, active_device


def train_and_evaluate_baselines(
    config_path: Union[str, Path] = "configs/base.yaml",
    data_dir: Optional[Union[str, Path, List[Union[str, Path]]]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    use_synthetic: bool = False,
    n_synthetic_patients: int = 150,
    max_files: Optional[int] = None,
    cross_hospital_split: bool = False,
    processed_dir: Optional[Union[str, Path]] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    processed_features_path: Optional[Union[str, Path]] = None,
    reports_dir: Optional[Union[str, Path]] = None,
    figures_dir: Optional[Union[str, Path]] = None,
    models_dir: Optional[Union[str, Path]] = None,
    chunk_size: Optional[int] = None,
    force_recompute: bool = False,
    seed: Optional[int] = None,
    xgb_device: Optional[str] = None,
    expected_counts: Optional[Union[Dict[str, int], List[str]]] = None,
    allow_single_class_fallback: bool = False,
    splits_path: Optional[Union[str, Path]] = None,
    xgb_max_train_rows: Optional[int] = None,
    lr_max_train_rows: Optional[int] = None,
    ram_limit_mb: Optional[float] = None,
) -> Dict[str, Dict[str, Union[float, int, str, None]]]:

    ram_samples_mb: List[float] = [get_process_ram_mb()]

    def _record_ram(stage: str) -> float:
        current_mb = get_process_ram_mb()
        ram_samples_mb.append(current_mb)
        logger.debug(f"[{stage}] Process RAM: {current_mb:.1f} MB")
        return current_mb

    # Load configuration from YAML (source of truth) with explicit CLI overrides
    cfg = load_config(config_path)

    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    split_cfg = cfg["split"]
    models_cfg = cfg["models"]
    eval_cfg = cfg["evaluation"]
    out_cfg = cfg["output"]

    resolved_seed = int(seed if seed is not None else cfg.get("seed", 42))
    np.random.seed(resolved_seed)

    resolved_chunk_size = int(
        chunk_size if chunk_size is not None else data_cfg.get("chunk_size", 500)
    )
    resolved_processed_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else Path(data_cfg.get("processed_dir", "data_processed"))
    )
    resolved_checkpoint_dir = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else resolved_processed_dir / "checkpoints"
    )
    resolved_processed_path = (
        Path(processed_features_path)
        if processed_features_path is not None
        else resolved_processed_dir / "engineered_features.parquet"
    )

    if reports_dir is not None:
        resolved_reports_dir = Path(reports_dir)
    elif output_dir is not None:
        resolved_reports_dir = Path(output_dir)
    else:
        resolved_reports_dir = Path(out_cfg.get("reports_dir", "reports"))

    if figures_dir is not None:
        resolved_figures_dir = Path(figures_dir)
    elif reports_dir is not None or output_dir is not None:
        resolved_figures_dir = resolved_reports_dir / "figures"
    else:
        resolved_figures_dir = Path(
            out_cfg.get("figures_dir", resolved_reports_dir / "figures")
        )

    resolved_models_dir = (
        Path(models_dir)
        if models_dir is not None
        else Path(out_cfg.get("models_dir", "models"))
    )

    xgb_params = models_cfg.get("xgboost", {})
    requested_xgb_device = xgb_device if xgb_device is not None else xgb_params.get("device", "cpu")
    resolved_xgb_device = resolve_xgb_device(requested_xgb_device)

    patient_id_col = eval_cfg.get("id_column", "patient_id")
    time_col = eval_cfg.get("time_column", "ICULOS")
    target_col = eval_cfg.get("target_column", "SepsisLabel")
    threshold_strategy = eval_cfg.get("threshold_strategy", "f1_optimal")
    dpi = int(eval_cfg.get("dpi", 300))

    train_frac = float(split_cfg.get("train_frac", 0.70))
    val_frac = float(split_cfg.get("val_frac", 0.15))
    n_splits = int(split_cfg.get("n_splits", 5))
    code_version = str(cfg.get("project", {}).get("version", "1.0.0"))
    git_commit = get_git_commit()
    feat_hash = compute_feature_config_hash(
        feat_cfg, id_col=patient_id_col, time_col=time_col, target_col=target_col
    )
    features_code_hash = compute_features_code_hash()
    if isinstance(expected_counts, dict):
        resolved_expected_counts = {str(k): int(v) for k, v in expected_counts.items()}
    else:
        resolved_expected_counts = parse_expected_counts(
            expected_counts,
            config_defaults=data_cfg.get("expected_counts"),
        )

    logger.info(
        f"Git commit: {git_commit} | Code version: {code_version} | "
        f"Config loaded ({config_path}): seed={resolved_seed}, "
        f"chunk_size={resolved_chunk_size}, split={train_frac:.2f}/{val_frac:.2f}/"
        f"{split_cfg.get('test_frac', 0.15):.2f} (n_splits={n_splits}), "
        f"threshold_strategy={threshold_strategy}, xgb_device={resolved_xgb_device}, "
        f"expected_counts={resolved_expected_counts}"
    )

    extractor = TemporalFeatureExtractor(
        windows_hours=feat_cfg.get("windows_hours", [6, 12, 24]),
        aggregations=feat_cfg.get("aggregations", ["mean", "min", "max", "std"]),
        delta_hours=feat_cfg.get("delta_hours", [1, 3, 6]),
        vital_columns=feat_cfg.get("vital_columns"),
        lab_columns=feat_cfg.get("lab_columns"),
        demographic_columns=feat_cfg.get("demographic_columns"),
        include_clinical_scores=feat_cfg.get("include_clinical_scores", True),
        include_missingness=feat_cfg.get("include_missingness", True),
        include_deltas=feat_cfg.get("include_deltas", True),
        patient_id_col=patient_id_col,
        time_col=time_col,
        target_col=target_col,
        passthrough_cols=["hospital_source"],
    )

    # Dataset acquisition

    is_synthetic_run = bool(use_synthetic or not data_dir)
    parquet_source_path: Optional[Path] = None
    temp_spill_dir_obj: Optional[Any] = None

    if is_synthetic_run:

        logger.info(
            "Initializing baseline training using "
            "synthesized ICU cohort..."
        )

        raw_df = generate_synthetic_icu_cohort(
            n_patients=n_synthetic_patients,
            seed=resolved_seed,
        )

        feature_matrix = extractor.transform(
            raw_df
        )
        del raw_df
        gc.collect()

    else:

        logger.info(
            f"Targeting data source(s): {data_dir}"
        )

        feature_matrix = (
            load_or_extract_features_with_checkpoints(
                extractor=extractor,
                data_sources=data_dir,
                processed_features_path=resolved_processed_path,
                checkpoint_dir=resolved_checkpoint_dir,
                chunk_size=resolved_chunk_size,
                max_files=max_files,
                force_recompute=force_recompute,
                peak_ram_tracker=ram_samples_mb,
                seed=resolved_seed,
                feature_config_hash=feat_hash,
                code_version=code_version,
                git_commit=git_commit,
                expected_counts=resolved_expected_counts,
                features_code_hash=features_code_hash,
                return_path_only=True,
            )
        )
        parquet_source_path = resolved_processed_path
    _record_ram("after_feature_load")

    # Feature preparation (metadata-only when backed by Parquet)

    exclude_cols = {
        patient_id_col,
        time_col,
        target_col,
        "hospital_source",
    }

    if parquet_source_path is not None and feature_matrix is None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema_names = pq.read_schema(parquet_source_path).names
        feature_cols = [c for c in schema_names if c not in exclude_cols]
        meta_cols = [c for c in (patient_id_col, time_col, target_col, "hospital_source") if c in schema_names]
        meta_df = pd.read_parquet(parquet_source_path, columns=meta_cols)
        pa.default_memory_pool().release_unused()
        total_rows = len(meta_df)
    else:
        assert feature_matrix is not None
        feature_cols = [c for c in feature_matrix.columns if c not in exclude_cols]
        float_cols = feature_matrix[feature_cols].select_dtypes(include=["float64"]).columns
        if len(float_cols) > 0:
            logger.info(f"Downcasting {len(float_cols)} float64 columns to float32...")
            feature_matrix[float_cols] = feature_matrix[float_cols].astype(np.float32)
        gc.collect()
        meta_cols = [c for c in (patient_id_col, time_col, target_col, "hospital_source") if c in feature_matrix.columns]
        meta_df = feature_matrix[meta_cols].copy()
        total_rows = len(feature_matrix)

    y = meta_df[target_col].to_numpy(dtype=np.int32)
    patient_ids = np.asarray(meta_df[patient_id_col].to_numpy())
    times = (
        meta_df[time_col].to_numpy(dtype=np.float32)
        if time_col in meta_df.columns
        else np.arange(total_rows, dtype=np.float32)
    )

    # Patient-level partitioning (operates purely on tiny `meta_df`)

    logger.info(
        "Partitioning cohort by unique patient IDs..."
    )

    hospitals = (
        meta_df["hospital_source"]
        if "hospital_source" in meta_df.columns
        else None
    )

    if (
        cross_hospital_split
        and hospitals is not None
        and len(hospitals.unique()) >= 2
    ):

        unique_hosp = sorted(
            str(h) for h in hospitals.unique()
        )

        train_hosp = unique_hosp[0]
        test_hosp = unique_hosp[1]

        logger.info(
            f"Cross-Hospital Domain Transfer: "
            f"Training on '{train_hosp}', "
            f"Testing on '{test_hosp}'"
        )

        hosp_str = hospitals.astype(str)
        train_val_mask = (
            hosp_str == train_hosp
        ).to_numpy()

        test_mask = (
            hosp_str == test_hosp
        ).to_numpy()
        test_pids = set(patient_ids[test_mask].tolist())

        train_val_max_label = (
            meta_df.loc[train_val_mask]
            .groupby(patient_id_col)[target_col]
            .max()
        )
        pos_tv = np.array(train_val_max_label[train_val_max_label > 0].index.to_numpy(), copy=True)
        neg_tv = np.array(train_val_max_label[train_val_max_label == 0].index.to_numpy(), copy=True)

        rng_split = np.random.default_rng(resolved_seed)
        rng_split.shuffle(pos_tv)
        rng_split.shuffle(neg_tv)

        tv_ratio = train_frac / max(1e-6, train_frac + val_frac)

        def _split_train_val(pids, ratio):
            n = len(pids)
            if n == 0:
                return [], []
            if n == 1:
                return list(pids), []
            split_pt = max(1, min(n - 1, int(n * ratio)))
            return list(pids[:split_pt]), list(pids[split_pt:])

        pos_tr, pos_va = _split_train_val(pos_tv, tv_ratio)
        neg_tr, neg_va = _split_train_val(neg_tv, tv_ratio)
        train_pids = set(pos_tr + neg_tr)
        val_pids = set(pos_va + neg_va)

        pid_series = pd.Series(
            patient_ids
        )
        train_mask = (
            train_val_mask
            & pid_series.isin(
                train_pids
            ).to_numpy()
        )

        val_mask = (
            train_val_mask
            & pid_series.isin(
                val_pids
            ).to_numpy()
        )

    else:

        # Stratified Patient-Level Partitioning
        # Ensures deteriorating patients are proportionally distributed across splits
        patient_max_label = (
            meta_df
            .groupby(patient_id_col)[target_col]
            .max()
        )
        pos_pids = np.array(patient_max_label[patient_max_label > 0].index.to_numpy(), copy=True)
        neg_pids = np.array(patient_max_label[patient_max_label == 0].index.to_numpy(), copy=True)

        rng_split = np.random.default_rng(resolved_seed)
        rng_split.shuffle(pos_pids)
        rng_split.shuffle(neg_pids)

        def _split_pids(pids, train_ratio=0.70, val_ratio=0.15):
            n = len(pids)
            if n == 0:
                return [], [], []
            if n == 1:
                return list(pids), [], []
            if n == 2:
                return [pids[0]], [], [pids[1]]
            n_tr = max(1, int(n * train_ratio))
            n_va = max(1, int(n * val_ratio))
            if n_tr + n_va >= n:
                n_tr = max(1, n - 2)
                n_va = 1
            n_te = n - (n_tr + n_va)
            if n_te <= 0 and n >= 3:
                n_te = 1
                if n_tr > 1:
                    n_tr -= 1
                else:
                    n_va = max(0, n_va - 1)
            return list(pids[:n_tr]), list(pids[n_tr:n_tr + n_va]), list(pids[n_tr + n_va:])

        pos_train, pos_val, pos_test = _split_pids(pos_pids, train_frac, val_frac)
        neg_train, neg_val, neg_test = _split_pids(neg_pids, train_frac, val_frac)

        train_pids = set(pos_train + neg_train)
        val_pids = set(pos_val + neg_val)
        test_pids = set(pos_test + neg_test)

        pid_series = pd.Series(
            patient_ids
        )

        train_mask = (
            pid_series
            .isin(train_pids)
            .to_numpy()
        )

        val_mask = (
            pid_series
            .isin(val_pids)
            .to_numpy()
        )

        test_mask = (
            pid_series
            .isin(test_pids)
            .to_numpy()
        )

    if splits_path is not None:
        loaded_splits_path = Path(splits_path)
        if loaded_splits_path.exists():
            split_obj = json.loads(loaded_splits_path.read_text(encoding="utf-8"))
            train_pids = {str(p) for p in split_obj.get("train_patient_ids", [])}
            val_pids = {str(p) for p in split_obj.get("val_patient_ids", [])}
            test_pids = {str(p) for p in split_obj.get("test_patient_ids", [])}
            if (train_pids & val_pids) or (train_pids & test_pids) or (val_pids & test_pids):
                raise ValueError(f"Loaded splits file {loaded_splits_path} contains overlapping patients.")
            pid_str_series = meta_df[patient_id_col].astype(str)
            train_mask = pid_str_series.isin(train_pids).to_numpy()
            val_mask = pid_str_series.isin(val_pids).to_numpy()
            test_mask = pid_str_series.isin(test_pids).to_numpy()
            logger.info(
                f"Loaded reusable patient splits from {loaded_splits_path} "
                f"(train={len(train_pids):,}, val={len(val_pids):,}, test={len(test_pids):,} patients)."
            )
        else:
            logger.info(f"--splits_path {loaded_splits_path} does not exist yet; saving generated splits there.")

    resolved_reports_dir.mkdir(parents=True, exist_ok=True)
    splits_payload = {
        "seed": int(resolved_seed),
        "cross_hospital": bool(cross_hospital_split),
        "train_patient_ids": sorted(str(p) for p in train_pids),
        "val_patient_ids": sorted(str(p) for p in val_pids),
        "test_patient_ids": sorted(str(p) for p in test_pids),
    }
    splits_out_path = resolved_reports_dir / "splits.json"
    splits_out_path.write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")
    if splits_path is not None:
        custom_splits_out = Path(splits_path)
        if not custom_splits_out.exists():
            custom_splits_out.parent.mkdir(parents=True, exist_ok=True)
            custom_splits_out.write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")
    logger.info(
        f"Saved patient splits -> {splits_out_path.name} "
        f"(train={len(train_pids):,}, val={len(val_pids):,}, test={len(test_pids):,} patients)"
    )

    y_train = y[
        train_mask
    ]

    y_val = y[
        val_mask
    ]

    y_test = y[
        test_mask
    ]

    patient_ids_test = patient_ids[test_mask]
    times_test = times[test_mask]
    del meta_df, hospitals, patient_ids, times
    gc.collect()
    _record_ram("after_split")

    logger.info(
        f"Data Partitioning: "
        f"Train={np.sum(train_mask):,} rows | "
        f"Val={np.sum(val_mask):,} rows | "
        f"Test={np.sum(test_mask):,} rows"
    )

    allow_fallback = bool(is_synthetic_run or allow_single_class_fallback)
    if allow_single_class_fallback and not is_synthetic_run:
        logger.warning(
            "LOUD WARNING: --allow_single_class_fallback is enabled on real data "
            "(intended ONLY for small --max_files trials)."
        )

    has_val_pos = bool(np.sum(y_val == 1) > 0)
    has_val_neg = bool(np.sum(y_val == 0) > 0)
    if not allow_fallback and not (has_val_pos and has_val_neg):
        raise ValueError(
            f"Real-data validation split must contain both classes "
            f"(got pos={int(np.sum(y_val == 1))}, neg={int(np.sum(y_val == 0))})."
        )
    has_test_pos = bool(np.sum(y_test == 1) > 0)
    has_test_neg = bool(np.sum(y_test == 0) > 0)
    if not allow_fallback and not (has_test_pos and has_test_neg):
        raise ValueError(
            f"Real-data test split must contain both classes "
            f"(got pos={int(np.sum(y_test == 1))}, neg={int(np.sum(y_test == 0))})."
        )

    # Class imbalance

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos = max(1.0, float(n_neg) / max(1.0, float(n_pos)))

    logger.info(
        f"Class Distribution: "
        f"{n_pos:,} Positive vs "
        f"{n_neg:,} Negative "
        f"(scale_pos_weight = {scale_pos:.2f})"
    )

    results_dict = {}
    thresholds_dict: Dict[str, float] = {}
    metrics_summary = []

    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)
    test_idx = np.flatnonzero(test_mask)

    resolved_xgb_max_rows = _parse_max_train_rows(
        xgb_max_train_rows,
        xgb_params.get("max_train_rows", None),
    )
    rng_xgb = np.random.default_rng(resolved_seed)
    xgb_train_idx = subsample_keep_all_positives(
        train_idx,
        y,
        max_rows=resolved_xgb_max_rows,
        rng=rng_xgb,
    )
    xgb_subsampled = bool(len(xgb_train_idx) < len(train_idx))
    if xgb_subsampled:
        xgb_sub_note = (
            f"PROMINENT SUBSAMPLING: kept all {int(np.sum(y[xgb_train_idx] == 1)):,} positives and "
            f"subsampled negatives to {len(xgb_train_idx):,} / {len(train_idx):,} rows "
            f"(cap={resolved_xgb_max_rows:,})."
        )
        logger.warning(f"XGBoost Row Guard: {xgb_sub_note}")
    else:
        xgb_sub_note = "Uncapped (100% of training rows used)."
        logger.info(
            f"XGBoost Row Guard: uncapped, using all {len(xgb_train_idx):,} training rows "
            f"with QuantileDMatrix (device={resolved_xgb_device})."
        )

    y_train_xgb = y[xgb_train_idx]
    n_pos_xgb = int(np.sum(y_train_xgb == 1))
    n_neg_xgb = int(np.sum(y_train_xgb == 0))
    scale_pos_xgb = max(1.0, float(n_neg_xgb) / max(1.0, float(n_pos_xgb)))

    use_streaming = bool(parquet_source_path is not None and feature_matrix is None)
    if not use_streaming:
        try:
            estimate_training_ram_mb(
                stage="XGBoost-InMemory",
                current_rss_mb=get_process_ram_mb(),
                n_train=len(xgb_train_idx),
                n_val=len(val_idx),
                n_features=len(feature_cols),
                multiplier=2.2,
                ram_limit_mb=ram_limit_mb,
            )
        except MemoryError as mem_exc:
            logger.warning(
                f"{mem_exc} Switching automatically to low-memory Parquet streaming path..."
            )
            import tempfile

            temp_spill_dir_obj = tempfile.TemporaryDirectory()
            parquet_source_path = _spill_feature_matrix_to_parquet(
                feature_matrix,
                Path(temp_spill_dir_obj.name) / "spilled_features.parquet",
            )
            del feature_matrix
            feature_matrix = None
            gc.collect()
            use_streaming = True

    try:
        # Model 1: XGBoost (QuantileDMatrix + 0.85x RAM Guard)
        logger.info("Training Model 1: XGBoost Gradient Boosting Classifier...")

        has_val_pos = bool(np.sum(y_val == 1) > 0)
        has_val_neg = bool(np.sum(y_val == 0) > 0)
        has_val_eval = bool(has_val_pos and has_val_neg)
        if not has_val_eval:
            logger.warning(
                "Validation set does not contain both classes; "
                "early stopping disabled for this run."
            )

        logger.info(
            f"XGBoost training rows: {len(y_train_xgb):,} "
            f"(pos={n_pos_xgb:,}, neg={n_neg_xgb:,}, scale_pos_weight={scale_pos_xgb:.2f}, "
            f"streaming={use_streaming})"
        )
        logger.info(f"XGBoost validation rows: {len(y_val):,}")

        if use_streaming:
            assert parquet_source_path is not None
            estimate_training_ram_mb(
                stage="XGBoost-Streaming",
                current_rss_mb=get_process_ram_mb(),
                n_train=len(xgb_train_idx),
                n_val=len(val_idx),
                n_features=len(feature_cols),
                multiplier=0.85,
                ram_limit_mb=ram_limit_mb,
            )
            xgb_train_mask = np.zeros(total_rows, dtype=bool)
            xgb_train_mask[xgb_train_idx] = True

            xgb_model, resolved_xgb_device = _fit_xgb_quantile_dmatrix_streaming(
                parquet_path=parquet_source_path,
                train_keep_mask=xgb_train_mask,
                val_keep_mask=val_mask,
                feature_cols=feature_cols,
                target_col=target_col,
                xgb_params=xgb_params,
                device=resolved_xgb_device,
                scale_pos_weight=scale_pos_xgb,
                resolved_seed=resolved_seed,
                has_val_eval=has_val_eval,
            )
            del xgb_train_mask, y_train_xgb
            gc.collect()
            _record_ram("after_xgboost_fit")

            if len(y_val) > 0:
                xgb_val_probs = _predict_and_stream_parquet(
                    reports_dir=resolved_reports_dir,
                    model_slug="xgboost",
                    split_name="val",
                    parquet_path=parquet_source_path,
                    keep_mask=val_mask,
                    feature_cols=feature_cols,
                    patient_id_col=patient_id_col,
                    time_col=time_col,
                    target_col=target_col,
                    predict_fn=lambda Xb: xgb_model.predict_proba(Xb)[:, 1],
                )
                xgb_thresh, xgb_thresh_src = select_threshold(
                    y_val,
                    xgb_val_probs,
                    strategy=threshold_strategy,
                    allow_single_class_fallback=allow_fallback,
                )
            elif allow_fallback:
                logger.warning("LOUD WARNING: Validation split is empty; falling back to threshold=0.5.")
                xgb_val_probs = np.empty(0, dtype=np.float32)
                xgb_thresh, xgb_thresh_src = 0.5, "val:empty_fallback_0.5"
                _predict_and_stream_parquet(
                    reports_dir=resolved_reports_dir,
                    model_slug="xgboost",
                    split_name="val",
                    parquet_path=parquet_source_path,
                    keep_mask=val_mask,
                    feature_cols=feature_cols,
                    patient_id_col=patient_id_col,
                    time_col=time_col,
                    target_col=target_col,
                    predict_fn=lambda Xb: np.empty(0, dtype=np.float32),
                )
            else:
                raise ValueError("Real-data validation split is empty; cannot select threshold.")
            _record_ram("after_xgboost_val_predict")

            logger.info(
                f"XGBoost threshold selected: {xgb_thresh:.4f} (source={xgb_thresh_src})"
            )

            xgb_probs = _predict_and_stream_parquet(
                reports_dir=resolved_reports_dir,
                model_slug="xgboost",
                split_name="test",
                parquet_path=parquet_source_path,
                keep_mask=test_mask,
                feature_cols=feature_cols,
                patient_id_col=patient_id_col,
                time_col=time_col,
                target_col=target_col,
                predict_fn=lambda Xb: xgb_model.predict_proba(Xb)[:, 1],
            )
            _record_ram("after_xgboost_test_predict")
        else:
            assert feature_matrix is not None
            X_train_xgb = feature_matrix.iloc[xgb_train_idx][feature_cols]
            X_val_xgb = feature_matrix.iloc[val_idx][feature_cols]

            xgb_model, resolved_xgb_device = _fit_xgb_quantile_dmatrix(
                X_train=X_train_xgb,
                y_train=y_train_xgb,
                X_val=X_val_xgb if len(val_idx) > 0 else None,
                y_val=y_val if len(val_idx) > 0 else None,
                xgb_params=xgb_params,
                device=resolved_xgb_device,
                scale_pos_weight=scale_pos_xgb,
                resolved_seed=resolved_seed,
                has_val_eval=has_val_eval,
            )
            del X_train_xgb, y_train_xgb
            _record_ram("after_xgboost_fit")

            if len(y_val) > 0:
                xgb_val_probs = xgb_model.predict_proba(X_val_xgb)[:, 1]
                xgb_thresh, xgb_thresh_src = select_threshold(
                    y_val,
                    xgb_val_probs,
                    strategy=threshold_strategy,
                    allow_single_class_fallback=allow_fallback,
                )
            elif allow_fallback:
                logger.warning("LOUD WARNING: Validation split is empty; falling back to threshold=0.5.")
                xgb_val_probs = np.empty(0, dtype=np.float32)
                xgb_thresh, xgb_thresh_src = 0.5, "val:empty_fallback_0.5"
            else:
                raise ValueError("Real-data validation split is empty; cannot select threshold.")

            save_split_predictions(
                reports_dir=resolved_reports_dir,
                model_slug="xgboost",
                split_name="val",
                feature_matrix=feature_matrix,
                split_indices=val_idx,
                y_true=y_val,
                probs=xgb_val_probs,
                patient_id_col=patient_id_col,
                time_col=time_col,
            )

            logger.info(
                f"XGBoost threshold selected: {xgb_thresh:.4f} (source={xgb_thresh_src})"
            )

            del X_val_xgb
            gc.collect()
            _record_ram("after_xgboost_val_predict")

            eval_batch_size = 200000
            xgb_prob_chunks = []
            for start in range(0, len(test_idx), eval_batch_size):
                batch_idx = test_idx[start:start + eval_batch_size]
                X_test_batch = feature_matrix.iloc[batch_idx][feature_cols]
                xgb_prob_chunks.append(xgb_model.predict_proba(X_test_batch)[:, 1])
                del X_test_batch
            xgb_probs = np.concatenate(xgb_prob_chunks) if xgb_prob_chunks else np.empty(0, dtype=np.float32)

            save_split_predictions(
                reports_dir=resolved_reports_dir,
                model_slug="xgboost",
                split_name="test",
                feature_matrix=feature_matrix,
                split_indices=test_idx,
                y_true=y_test,
                probs=xgb_probs,
                patient_id_col=patient_id_col,
                time_col=time_col,
            )
            _record_ram("after_xgboost_test_predict")

        results_dict["XGBoost"] = (y_test, xgb_probs)
        thresholds_dict["XGBoost"] = xgb_thresh

        xgb_metrics = compute_clinical_metrics(
            y_test,
            xgb_probs,
            model_name="XGBoost",
            threshold=xgb_thresh,
            threshold_source=xgb_thresh_src,
            patient_ids=patient_ids_test,
            times=times_test,
        )
        xgb_metrics["train_rows_used"] = int(len(xgb_train_idx))
        xgb_metrics["subsampled"] = bool(xgb_subsampled)
        xgb_metrics["subsampling_note"] = xgb_sub_note
        xgb_metrics["peak_rss_mb"] = round(float(max(ram_samples_mb)), 1)
        metrics_summary.append(xgb_metrics)

        logger.info(
            f"XGBoost Classifier — "
            f"AUROC: {xgb_metrics['AUROC']:.3f} | "
            f"AUPRC: {xgb_metrics['AUPRC']:.3f} | "
            f"F1: {xgb_metrics['F1_Score']:.3f} | "
            f"Utility: {xgb_metrics['PhysioNet_Utility']} | "
            f"Peak RSS: {xgb_metrics['peak_rss_mb']:.1f} MB"
        )
        gc.collect()

        # Model 2: Logistic Regression (in-place float32 imputation + scaling)
        logger.info("Training Model 2: Regularized Logistic Regression...")

        lr_params = models_cfg.get("logistic_regression", {})
        resolved_lr_max_rows = _parse_max_train_rows(
            lr_max_train_rows,
            lr_params.get("max_train_rows", 250000),
        )

        rng_lr = np.random.default_rng(resolved_seed)
        lr_train_idx = subsample_keep_all_positives(
            train_idx,
            y,
            max_rows=resolved_lr_max_rows,
            rng=rng_lr,
        )
        lr_subsampled = bool(len(lr_train_idx) < len(train_idx))
        if lr_subsampled:
            lr_sub_note = (
                f"Capped at {len(lr_train_idx):,} / {len(train_idx):,} rows "
                f"(100% of {int(np.sum(y[lr_train_idx] == 1)):,} positives kept)."
            )
            logger.info(f"Logistic Regression Row Guard: {lr_sub_note}")
        else:
            lr_sub_note = "Uncapped (100% of training rows used)."

        lr_kwargs = {
            "C": float(lr_params.get("C", 0.1)),
            "solver": lr_params.get("solver", "lbfgs"),
            "max_iter": int(lr_params.get("max_iter", 1000)),
            "class_weight": lr_params.get("class_weight", "balanced"),
            "random_state": int(lr_params.get("random_state", resolved_seed)),
        }
        penalty_val = lr_params.get("penalty", "l2")
        if penalty_val == "l1":
            lr_kwargs["l1_ratio"] = 1.0
        elif penalty_val not in (None, "l2"):
            lr_kwargs["penalty"] = penalty_val

        lr_model = LogisticRegression(**lr_kwargs)

        if use_streaming:
            assert parquet_source_path is not None
            estimate_training_ram_mb(
                stage="LogisticRegression-Streaming",
                current_rss_mb=get_process_ram_mb(),
                n_train=len(lr_train_idx),
                n_val=0,  # val streamed in batches, never held in RAM
                n_features=len(feature_cols),
                multiplier=1.25,
                ram_limit_mb=ram_limit_mb,
            )
            lr_train_mask = np.zeros(total_rows, dtype=bool)
            lr_train_mask[lr_train_idx] = True

            X_train_lr_arr, y_train_lr = _load_split_float32_from_parquet(
                parquet_path=parquet_source_path,
                keep_mask=lr_train_mask,
                feature_cols=feature_cols,
                target_col=target_col,
            )
            del lr_train_mask
            col_medians_arr = _in_place_median_impute_float32(X_train_lr_arr)
            col_medians = pd.Series(col_medians_arr, index=feature_cols, dtype=np.float32)

            scaler = StandardScaler(copy=False)
            scaler.fit_transform(X_train_lr_arr)
            lr_model.fit(X_train_lr_arr, y_train_lr)
            del X_train_lr_arr, y_train_lr
            gc.collect()
            _record_ram("after_lr_fit")

            def _lr_predict_batch_fn(X_batch: np.ndarray) -> np.ndarray:
                _in_place_median_impute_float32(X_batch, medians=col_medians_arr)
                scaler.transform(X_batch)
                return lr_model.predict_proba(X_batch)[:, 1]

            if len(y_val) > 0:
                lr_val_probs = _predict_and_stream_parquet(
                    reports_dir=resolved_reports_dir,
                    model_slug="logistic_regression",
                    split_name="val",
                    parquet_path=parquet_source_path,
                    keep_mask=val_mask,
                    feature_cols=feature_cols,
                    patient_id_col=patient_id_col,
                    time_col=time_col,
                    target_col=target_col,
                    predict_fn=_lr_predict_batch_fn,
                )
                lr_thresh, lr_thresh_src = select_threshold(
                    y_val,
                    lr_val_probs,
                    strategy=threshold_strategy,
                    allow_single_class_fallback=allow_fallback,
                )
            elif allow_fallback:
                logger.warning("LOUD WARNING: Validation split is empty; falling back to threshold=0.5.")
                lr_val_probs = np.empty(0, dtype=np.float32)
                lr_thresh, lr_thresh_src = 0.5, "val:empty_fallback_0.5"
                _predict_and_stream_parquet(
                    reports_dir=resolved_reports_dir,
                    model_slug="logistic_regression",
                    split_name="val",
                    parquet_path=parquet_source_path,
                    keep_mask=val_mask,
                    feature_cols=feature_cols,
                    patient_id_col=patient_id_col,
                    time_col=time_col,
                    target_col=target_col,
                    predict_fn=lambda Xb: np.empty(0, dtype=np.float32),
                )
            else:
                raise ValueError("Real-data validation split is empty; cannot select threshold.")
            _record_ram("after_lr_val_predict")

            logger.info(
                f"Logistic Regression threshold selected: {lr_thresh:.4f} (source={lr_thresh_src})"
            )

            lr_probs = _predict_and_stream_parquet(
                reports_dir=resolved_reports_dir,
                model_slug="logistic_regression",
                split_name="test",
                parquet_path=parquet_source_path,
                keep_mask=test_mask,
                feature_cols=feature_cols,
                patient_id_col=patient_id_col,
                time_col=time_col,
                target_col=target_col,
                predict_fn=_lr_predict_batch_fn,
            )
            _record_ram("after_lr_test_predict")
        else:
            assert feature_matrix is not None
            estimate_training_ram_mb(
                stage="LogisticRegression-InMemory",
                current_rss_mb=get_process_ram_mb(),
                n_train=len(lr_train_idx),
                n_val=len(val_idx),
                n_features=len(feature_cols),
                multiplier=1.6,
                ram_limit_mb=ram_limit_mb,
            )

            X_train_lr_arr = feature_matrix.iloc[lr_train_idx][feature_cols].to_numpy(dtype=np.float32, copy=True)
            y_train_lr = y[lr_train_idx]
            col_medians_arr = _in_place_median_impute_float32(X_train_lr_arr)
            col_medians = pd.Series(col_medians_arr, index=feature_cols, dtype=np.float32)

            scaler = StandardScaler(copy=False)
            scaler.fit_transform(X_train_lr_arr)
            lr_model.fit(X_train_lr_arr, y_train_lr)
            del X_train_lr_arr, y_train_lr
            gc.collect()
            _record_ram("after_lr_fit")

            if len(y_val) > 0:
                X_val_lr_arr = feature_matrix.iloc[val_idx][feature_cols].to_numpy(dtype=np.float32, copy=True)
                _in_place_median_impute_float32(X_val_lr_arr, medians=col_medians_arr)
                scaler.transform(X_val_lr_arr)
                lr_val_probs = lr_model.predict_proba(X_val_lr_arr)[:, 1]
                del X_val_lr_arr
                lr_thresh, lr_thresh_src = select_threshold(
                    y_val,
                    lr_val_probs,
                    strategy=threshold_strategy,
                    allow_single_class_fallback=allow_fallback,
                )
            elif allow_fallback:
                logger.warning("LOUD WARNING: Validation split is empty; falling back to threshold=0.5.")
                lr_val_probs = np.empty(0, dtype=np.float32)
                lr_thresh, lr_thresh_src = 0.5, "val:empty_fallback_0.5"
            else:
                raise ValueError("Real-data validation split is empty; cannot select threshold.")

            save_split_predictions(
                reports_dir=resolved_reports_dir,
                model_slug="logistic_regression",
                split_name="val",
                feature_matrix=feature_matrix,
                split_indices=val_idx,
                y_true=y_val,
                probs=lr_val_probs,
                patient_id_col=patient_id_col,
                time_col=time_col,
            )
            _record_ram("after_lr_val_predict")

            logger.info(
                f"Logistic Regression threshold selected: {lr_thresh:.4f} (source={lr_thresh_src})"
            )

            eval_batch_size = 200000
            lr_prob_chunks = []
            for start in range(0, len(test_idx), eval_batch_size):
                batch_idx = test_idx[start:start + eval_batch_size]
                X_test_arr = feature_matrix.iloc[batch_idx][feature_cols].to_numpy(dtype=np.float32, copy=True)
                _in_place_median_impute_float32(X_test_arr, medians=col_medians_arr)
                scaler.transform(X_test_arr)
                lr_prob_chunks.append(lr_model.predict_proba(X_test_arr)[:, 1])
                del X_test_arr
            lr_probs = np.concatenate(lr_prob_chunks) if lr_prob_chunks else np.empty(0, dtype=np.float32)

            save_split_predictions(
                reports_dir=resolved_reports_dir,
                model_slug="logistic_regression",
                split_name="test",
                feature_matrix=feature_matrix,
                split_indices=test_idx,
                y_true=y_test,
                probs=lr_probs,
                patient_id_col=patient_id_col,
                time_col=time_col,
            )
            _record_ram("after_lr_test_predict")

        results_dict["Logistic Regression"] = (y_test, lr_probs)
        thresholds_dict["Logistic Regression"] = lr_thresh

        lr_metrics = compute_clinical_metrics(
            y_test,
            lr_probs,
            model_name="Logistic Regression",
            threshold=lr_thresh,
            threshold_source=lr_thresh_src,
            patient_ids=patient_ids_test,
            times=times_test,
        )
        lr_metrics["train_rows_used"] = int(len(lr_train_idx))
        lr_metrics["subsampled"] = bool(lr_subsampled)
        lr_metrics["subsampling_note"] = lr_sub_note
        lr_metrics["peak_rss_mb"] = round(float(max(ram_samples_mb)), 1)
        metrics_summary.append(lr_metrics)

        logger.info(
            f"Logistic Regression — "
            f"AUROC: {lr_metrics['AUROC']:.3f} | "
            f"AUPRC: {lr_metrics['AUPRC']:.3f} | "
            f"F1: {lr_metrics['F1_Score']:.3f} | "
            f"Utility: {lr_metrics['PhysioNet_Utility']} | "
            f"Peak RSS: {lr_metrics['peak_rss_mb']:.1f} MB"
        )
        gc.collect()
    finally:
        if temp_spill_dir_obj is not None:
            temp_spill_dir_obj.cleanup()

    # 5. Export Reports

    resolved_figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Metrics report

    save_metrics_report(
        metrics_summary,
        output_dir=resolved_reports_dir
    )

    # Figures

    plot_roc_curves(
        results_dict,
        save_path=(
            resolved_figures_dir
            / "roc_curves.png"
        ),
        dpi=dpi
    )

    plot_precision_recall_curves(
        results_dict,
        save_path=(
            resolved_figures_dir
            / "precision_recall_curves.png"
        ),
        dpi=dpi
    )

    plot_calibration_curves(
        results_dict,
        save_path=(
            resolved_figures_dir
            / "calibration_curves.png"
        ),
        dpi=dpi
    )

    plot_confusion_matrices(
        results_dict,
        save_path=(
            resolved_figures_dir
            / "confusion_matrices.png"
        ),
        thresholds=thresholds_dict,
        dpi=dpi
    )

    plot_feature_importances(
        feature_names=feature_cols,
        importances=xgb_model.feature_importances_,
        top_n=25,
        title=(
            "Top 25 Physiological "
            "Trajectory Predictors (XGBoost)"
        ),
        save_path=(
            resolved_figures_dir
            / "feature_importance.png"
        ),
        dpi=dpi
    )

    # Save models

    resolved_models_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        lr_model,
        resolved_models_dir
        / "logistic_regression_baseline.joblib"
    )

    joblib.dump(
        xgb_model,
        resolved_models_dir
        / "xgboost_baseline.joblib"
    )

    joblib.dump(
        col_medians,
        resolved_models_dir
        / "feature_medians.joblib"
    )

    joblib.dump(
        scaler,
        resolved_models_dir
        / "feature_scaler.joblib"
    )

    logger.info(
        f"Saved model checkpoints and scalers to: "
        f"{resolved_models_dir.resolve()}"
    )

    _record_ram("end")
    peak_ram_mb = max(ram_samples_mb)
    logger.info(
        f"Peak Process RAM: {peak_ram_mb:.1f} MB ({peak_ram_mb / 1024.0:.2f} GB)"
    )

    logger.info(
        "=== Baseline Training and Evaluation "
        "Pipeline Finished Successfully ==="
    )

    return {
        m["model_name"]: m
        for m in metrics_summary
    }


# Main

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "CareTrajectory Baseline Training "
            "& Benchmark Runner"
        ),
        formatter_class=(
            argparse.ArgumentDefaultsHelpFormatter
        ),
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to YAML configuration"
    )

    parser.add_argument(
        "--data_dir",
        nargs="+",
        default=None,
        help=(
            "One or more directories containing "
            "raw patient PSV or CSV files"
        )
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Alias for --reports_dir (defaults to config)"
    )

    parser.add_argument(
        "--reports_dir",
        type=str,
        default=None,
        help="Override output directory for baseline_metrics.json/.md (defaults to config)"
    )

    parser.add_argument(
        "--figures_dir",
        type=str,
        default=None,
        help="Override output directory for 300 DPI figures (defaults to config)"
    )

    parser.add_argument(
        "--models_dir",
        type=str,
        default=None,
        help="Override output directory for serialized .joblib models (defaults to config)"
    )

    parser.add_argument(
        "--processed_dir",
        type=str,
        default=None,
        help="Override base directory for processed cache and checkpoints (defaults to config)"
    )

    parser.add_argument(
        "--use_synthetic",
        action="store_true",
        help="Force execution on synthetic ICU cohort"
    )

    parser.add_argument(
        "--n_patients",
        type=int,
        default=150,
        help=(
            "Number of synthetic patients "
            "if synthesizing"
        )
    )

    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help=(
            "Optional maximum number of patient "
            "files to load for quick trial"
        )
    )

    parser.add_argument(
        "--cross_hospital",
        action="store_true",
        help=(
            "Enable cross-hospital domain transfer "
            "evaluation"
        )
    )

    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help=(
            "Override directory to store intermediate batch checkpoints (defaults to config)"
        )
    )

    parser.add_argument(
        "--processed_features",
        type=str,
        default=None,
        help=(
            "Override path to master precomputed parquet feature table (defaults to config)"
        )
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=None,
        help=(
            "Override number of patient files per checkpoint chunk (defaults to config)"
        )
    )

    parser.add_argument(
        "--xgb_device",
        type=str,
        choices=["cpu", "cuda"],
        default=None,
        help="Override XGBoost execution device ('cpu' or 'cuda'; defaults to config)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed (defaults to config)"
    )

    parser.add_argument(
        "--expected_counts",
        nargs="+",
        default=None,
        help="Override expected file counts per hospital_source (e.g. training_setA=20336 training_setB=20000)"
    )

    parser.add_argument(
        "--allow_single_class_fallback",
        action="store_true",
        help="Allow threshold=0.5 fallback on single-class validation (intended ONLY for small --max_files trials)"
    )

    parser.add_argument(
        "--splits_path",
        type=str,
        default=None,
        help="Optional path to reusable splits.json (if exists, reuses identical patient splits)"
    )

    parser.add_argument(
        "--xgb_max_train_rows",
        type=int,
        default=None,
        help="Override models.xgboost.max_train_rows (<=0 means uncapped; defaults to config)"
    )

    parser.add_argument(
        "--lr_max_train_rows",
        type=int,
        default=None,
        help="Override models.logistic_regression.max_train_rows (<=0 means uncapped; defaults to config)"
    )

    parser.add_argument(
        "--ram_limit_mb",
        type=float,
        default=None,
        help="Optional hard projected peak RAM ceiling in MiB before model allocation"
    )

    parser.add_argument(
        "--force_recompute",
        action="store_true",
        help=(
            "Ignore existing checkpoints and "
            "force full re-computation"
        )
    )

    args = parser.parse_args()

    train_and_evaluate_baselines(
        config_path=args.config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        use_synthetic=args.use_synthetic,
        n_synthetic_patients=args.n_patients,
        max_files=args.max_files,
        cross_hospital_split=args.cross_hospital,
        processed_dir=args.processed_dir,
        checkpoint_dir=args.checkpoint_dir,
        processed_features_path=args.processed_features,
        reports_dir=args.reports_dir,
        figures_dir=args.figures_dir,
        models_dir=args.models_dir,
        chunk_size=args.chunk_size,
        force_recompute=args.force_recompute,
        seed=args.seed,
        xgb_device=args.xgb_device,
        expected_counts=args.expected_counts,
        allow_single_class_fallback=args.allow_single_class_fallback,
        splits_path=args.splits_path,
        xgb_max_train_rows=args.xgb_max_train_rows,
        lr_max_train_rows=args.lr_max_train_rows,
        ram_limit_mb=args.ram_limit_mb,
    )
