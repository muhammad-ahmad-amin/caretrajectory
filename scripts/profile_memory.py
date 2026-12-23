"""
scripts/profile_memory.py
================================================================================
Profiles exact host RSS (via psutil) across every stage of CareTrajectory tabular
training using a scaled-down 150,000-row x 537-column float32 Parquet matching
the real PhysioNet engineered-feature schema.

Compares:
  1. Legacy in-memory path (read_parquet -> DataFrame slices -> QuantileDMatrix)
  2. Low-memory streaming path (metadata-only split -> Parquet DataIter QuantileDMatrix)

Prints measured MB per stage, multiplier over raw matrix size, and extrapolated
1.55M-row ESTIMATE.
================================================================================
"""

import gc
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def _get_real_schema_names() -> List[str]:
    trial_pq = REPO_ROOT / "data_processed" / "trial" / "engineered_features.parquet"
    if trial_pq.exists():
        return pq.read_schema(trial_pq).names
    cols = ["patient_id", "ICULOS", "SepsisLabel", "hospital_source"]
    cols.extend(f"feat_{i:03d}" for i in range(533))
    return cols


def build_scaled_real_schema_parquet(
    out_path: Path,
    n_rows: int = 150_000,
    n_row_groups: int = 8,
    seed: int = 42,
) -> Tuple[Path, List[str]]:
    """Writes a 150k x 537 float32 synthetic Parquet matching the real schema."""
    col_names = _get_real_schema_names()
    feat_cols = [c for c in col_names if c not in ("patient_id", "ICULOS", "SepsisLabel", "hospital_source")]
    rng = np.random.default_rng(seed)

    rows_per_group = n_rows // n_row_groups
    writer = None
    patient_counter = 0
    try:
        for g in range(n_row_groups):
            gr = rows_per_group if g < n_row_groups - 1 else (n_rows - g * rows_per_group)
            n_patients_g = max(10, gr // 38)
            pid_idx = np.sort(rng.integers(0, n_patients_g, size=gr))
            pids = np.array([f"p{patient_counter + int(i):06d}" for i in pid_idx], dtype=object)
            hosp = np.where((pid_idx % 2) == 0, "training_setA", "training_setB")
            sepsis_patients = set(rng.choice(n_patients_g, size=max(2, int(n_patients_g * 0.06)), replace=False).tolist())
            y = np.array([1 if int(i) in sepsis_patients and (row_i % 5 == 0) else 0 for row_i, i in enumerate(pid_idx)], dtype=np.int32)
            iculos = np.arange(1, gr + 1, dtype=np.float32)

            data: Dict[str, Any] = {
                "patient_id": pa.array(pids.tolist(), type=pa.large_string()),
                "ICULOS": pa.array(iculos, type=pa.float32()),
                "SepsisLabel": pa.array(y, type=pa.int32()),
                "hospital_source": pa.array(hosp.tolist(), type=pa.large_string()),
            }
            for fc in feat_cols:
                vals = rng.standard_normal(gr).astype(np.float32)
                data[fc] = pa.array(vals, type=pa.float32())

            # Reorder columns identically to real parquet
            ordered_cols = {name: data[name] for name in col_names}
            table = pa.table(ordered_cols)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
            writer.write_table(table)
            patient_counter += n_patients_g
            del data, table
            gc.collect()
    finally:
        if writer is not None:
            writer.close()

    pa.default_memory_pool().release_unused()
    return out_path, feat_cols


def profile_in_memory_path(pq_path: Path, feat_cols: List[str], seed: int = 42) -> Dict[str, float]:
    """Measures peak RSS at each stage of the legacy full-DataFrame training path."""
    stages: Dict[str, float] = {}
    base_rss = _rss_mb()
    stages["baseline_rss_mb"] = base_rss

    # 1. Parquet load
    df = pd.read_parquet(pq_path)
    pa.default_memory_pool().release_unused()
    stages["after_parquet_load_mb"] = _rss_mb()

    # 2. Split + masks
    pmax = df.groupby("patient_id")["SepsisLabel"].max()
    pos_p = np.array(pmax[pmax > 0].index.to_numpy(), copy=True)
    neg_p = np.array(pmax[pmax == 0].index.to_numpy(), copy=True)
    rng = np.random.default_rng(seed)
    rng.shuffle(pos_p)
    rng.shuffle(neg_p)
    tr_p = set(pos_p[: int(len(pos_p) * 0.7)].tolist() + neg_p[: int(len(neg_p) * 0.7)].tolist())
    va_p = set(pos_p[int(len(pos_p) * 0.7) : int(len(pos_p) * 0.85)].tolist() + neg_p[int(len(neg_p) * 0.7) : int(len(neg_p) * 0.85)].tolist())
    te_p = set(pmax.index.astype(str)) - tr_p - va_p

    pid_s = df["patient_id"].astype(str)
    tr_idx = np.flatnonzero(pid_s.isin(tr_p).to_numpy())
    va_idx = np.flatnonzero(pid_s.isin(va_p).to_numpy())
    te_idx = np.flatnonzero(pid_s.isin(te_p).to_numpy())
    y = df["SepsisLabel"].to_numpy(dtype=np.int32)
    stages["after_split_mb"] = _rss_mb()

    # 3. Float32 downcast check + slice copies for train/val
    _ = df[feat_cols].select_dtypes(include=["float64"]).columns
    X_train = df.iloc[tr_idx][feat_cols]
    X_val = df.iloc[va_idx][feat_cols]
    y_train = y[tr_idx]
    y_val = y[va_idx]
    stages["after_train_val_slice_mb"] = _rss_mb()

    # 4. QuantileDMatrix construction
    dtrain = xgb.QuantileDMatrix(X_train, label=y_train)
    dval = xgb.QuantileDMatrix(X_val, label=y_val, ref=dtrain)
    stages["after_dmatrix_while_df_alive_mb"] = _rss_mb()

    del X_train
    gc.collect()
    stages["after_del_X_train_mb"] = _rss_mb()

    # 5. Train
    bst = xgb.train(
        {"objective": "binary:logistic", "tree_method": "hist", "device": "cpu", "eval_metric": "aucpr", "max_depth": 5},
        dtrain,
        num_boost_round=30,
        evals=[(dval, "val")],
        verbose_eval=False,
    )
    stages["after_xgb_train_mb"] = _rss_mb()

    # 6. Predict val/test
    _ = bst.inplace_predict(X_val)
    stages["after_val_predict_mb"] = _rss_mb()
    for start in range(0, len(te_idx), 50_000):
        Xb = df.iloc[te_idx[start : start + 50_000]][feat_cols]
        _ = bst.inplace_predict(Xb)
        del Xb
    stages["after_test_predict_mb"] = _rss_mb()

    del df, X_val, dtrain, dval, bst
    gc.collect()
    pa.default_memory_pool().release_unused()
    return stages


class _RowGroupDataIter(xgb.DataIter):
    def __init__(self, pq_path: Path, allowed_pids: set, feat_cols: List[str]):
        super().__init__()
        self._pf = pq.ParquetFile(pq_path)
        self._allowed = allowed_pids
        self._feat_cols = feat_cols
        self._rg = 0

    def reset(self):
        self._rg = 0

    def next(self, input_data):
        while self._rg < self._pf.num_row_groups:
            meta_tbl = self._pf.read_row_group(self._rg, columns=["patient_id", "SepsisLabel"])
            pids = meta_tbl["patient_id"].to_pandas().astype(str).to_numpy()
            mask = np.isin(pids, list(self._allowed))
            if not np.any(mask):
                self._rg += 1
                continue
            y_sub = meta_tbl["SepsisLabel"].to_numpy(zero_copy_only=False)[mask].astype(np.int32, copy=False)
            del meta_tbl, pids
            feat_tbl = self._pf.read_row_group(self._rg, columns=self._feat_cols)
            # Direct pyarrow -> float32 numpy allocation without pandas DataFrame copy
            n_match = int(np.sum(mask))
            X_chunk = np.empty((n_match, len(self._feat_cols)), dtype=np.float32)
            for j, col in enumerate(feat_tbl.columns):
                arr = col.combine_chunks().to_numpy(zero_copy_only=False)
                X_chunk[:, j] = arr[mask]
            del feat_tbl
            pa.default_memory_pool().release_unused()
            self._rg += 1
            input_data(data=X_chunk, label=y_sub)
            return 1
        return 0


def profile_streaming_path(pq_path: Path, feat_cols: List[str], seed: int = 42) -> Dict[str, float]:
    """Measures peak RSS across each stage of the low-memory Parquet streaming path."""
    stages: Dict[str, float] = {}
    base_rss = _rss_mb()
    stages["baseline_rss_mb"] = base_rss

    # 1. Metadata-only split load
    meta_df = pd.read_parquet(pq_path, columns=["patient_id", "ICULOS", "SepsisLabel", "hospital_source"])
    pa.default_memory_pool().release_unused()
    pmax = meta_df.groupby("patient_id")["SepsisLabel"].max()
    pos_p = np.array(pmax[pmax > 0].index.to_numpy(), copy=True)
    neg_p = np.array(pmax[pmax == 0].index.to_numpy(), copy=True)
    rng = np.random.default_rng(seed)
    rng.shuffle(pos_p)
    rng.shuffle(neg_p)
    tr_p = set(pos_p[: int(len(pos_p) * 0.7)].tolist() + neg_p[: int(len(neg_p) * 0.7)].tolist())
    va_p = set(pos_p[int(len(pos_p) * 0.7) : int(len(pos_p) * 0.85)].tolist() + neg_p[int(len(neg_p) * 0.7) : int(len(neg_p) * 0.85)].tolist())
    te_p = set(pmax.index.astype(str)) - tr_p - va_p
    del meta_df, pmax
    gc.collect()
    stages["after_metadata_split_mb"] = _rss_mb()

    # 2. Streaming QuantileDMatrix via DataIter (never holds full float32 train matrix)
    dtrain = xgb.QuantileDMatrix(_RowGroupDataIter(pq_path, tr_p, feat_cols))
    stages["after_dtrain_iter_mb"] = _rss_mb()

    dval = xgb.QuantileDMatrix(_RowGroupDataIter(pq_path, va_p, feat_cols), ref=dtrain)
    stages["after_dval_iter_mb"] = _rss_mb()

    # 3. Train
    bst = xgb.train(
        {"objective": "binary:logistic", "tree_method": "hist", "device": "cpu", "eval_metric": "aucpr", "max_depth": 5},
        dtrain,
        num_boost_round=30,
        evals=[(dval, "val")],
        verbose_eval=False,
    )
    stages["after_xgb_train_mb"] = _rss_mb()

    # 4. Batched val/test predict directly from ParquetFile
    pf = pq.ParquetFile(pq_path)
    for target_set, label in [(va_p, "after_val_predict_mb"), (te_p, "after_test_predict_mb")]:
        target_arr = list(target_set)
        for rg in range(pf.num_row_groups):
            m = pf.read_row_group(rg, columns=["patient_id"])["patient_id"].to_pandas().astype(str).to_numpy()
            mask = np.isin(m, target_arr)
            if not np.any(mask):
                continue
            ft = pf.read_row_group(rg, columns=feat_cols)
            X_b = np.empty((int(np.sum(mask)), len(feat_cols)), dtype=np.float32)
            for j, col in enumerate(ft.columns):
                X_b[:, j] = col.combine_chunks().to_numpy(zero_copy_only=False)[mask]
            _ = bst.inplace_predict(X_b)
            del ft, X_b
        pa.default_memory_pool().release_unused()
        stages[label] = _rss_mb()

    del dtrain, dval, bst
    gc.collect()
    return stages


def main() -> None:
    from typing import Any  # local sanity
    with tempfile.TemporaryDirectory() as tmpdir:
        pq_path = Path(tmpdir) / "scaled_150k_537.parquet"
        n_rows = 150_000
        _, feat_cols = build_scaled_real_schema_parquet(pq_path, n_rows=n_rows, n_row_groups=8)
        raw_matrix_mb = (n_rows * len(feat_cols) * 4.0) / (1024.0 * 1024.0)
        print(f"Synthetic real-schema Parquet: {n_rows:,} rows x {len(feat_cols) + 4} cols "
              f"(raw float32 feature matrix = {raw_matrix_mb:.1f} MB, parquet disk = {pq_path.stat().st_size / 1024**2:.1f} MB)")

        in_mem = profile_in_memory_path(pq_path, feat_cols)
        base_mem = in_mem["baseline_rss_mb"]
        peak_in_mem = max(v for k, v in in_mem.items() if k != "baseline_rss_mb")
        delta_in_mem = peak_in_mem - base_mem
        mult_in_mem = delta_in_mem / raw_matrix_mb

        print("\n=== LEGACY IN-MEMORY PATH (150k x 537) ===")
        for k, v in in_mem.items():
            print(f"  {k:34s}: {v:7.1f} MB (delta={v - base_mem:+7.1f} MB)")
        print(f"  Measured peak delta over baseline : {delta_in_mem:.1f} MB ({mult_in_mem:.2f}x raw float32 matrix)")

        stream = profile_streaming_path(pq_path, feat_cols)
        base_st = stream["baseline_rss_mb"]
        peak_st = max(v for k, v in stream.items() if k != "baseline_rss_mb")
        delta_st = peak_st - base_st
        mult_st = delta_st / raw_matrix_mb

        print("\n=== LOW-MEMORY STREAMING PATH (150k x 537) ===")
        for k, v in stream.items():
            print(f"  {k:34s}: {v:7.1f} MB (delta={v - base_st:+7.1f} MB)")
        print(f"  Measured peak delta over baseline : {delta_st:.1f} MB ({mult_st:.2f}x raw float32 matrix)")

        scale_155 = 1_552_210 / float(n_rows)
        raw_155_mb = raw_matrix_mb * scale_155
        print("\n=== EXTRAPOLATION TO 1,552,210 ROWS (ESTIMATE) ===")
        print(f"  ESTIMATE raw float32 matrix (1.55M x 533)         : {raw_155_mb:.1f} MB ({raw_155_mb / 1024:.2f} GB)")
        print(f"  ESTIMATE legacy in-memory peak delta ({mult_in_mem:.2f}x raw) : {delta_in_mem * scale_155:.1f} MB ({delta_in_mem * scale_155 / 1024:.2f} GB)")
        print(f"  ESTIMATE streaming peak delta ({mult_st:.2f}x raw)        : {delta_st * scale_155:.1f} MB ({delta_st * scale_155 / 1024:.2f} GB)")


if __name__ == "__main__":
    main()
