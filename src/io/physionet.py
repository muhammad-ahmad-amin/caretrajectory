"""PhysioNet 2019 .psv file discovery and parallel reader."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

VALID_PSV_FILENAME_RE = re.compile(r"^p\d{6}\.(psv|csv)$")


def discover_physionet_files(
    data_sources: Union[str, Path, List[Union[str, Path]]],
    max_files: Optional[int] = None,
) -> List[Tuple[Path, str]]:
    """
    Discovers canonical patient `.psv`/`.csv` files across one or more directories,
    interleaving across sources when `max_files` is set so small trials sample
    every hospital source proportionally.
    """
    if isinstance(data_sources, (str, Path)):
        sources = [Path(data_sources)]
    else:
        sources = [Path(p) for p in data_sources]

    per_source: List[List[Tuple[Path, str]]] = []
    for src_dir in sources:
        if not src_dir.exists():
            continue
        hospital_tag = src_dir.name
        psvs = [p for p in sorted(src_dir.rglob("*.psv")) if VALID_PSV_FILENAME_RE.match(p.name)]
        csvs = [p for p in sorted(src_dir.rglob("*.csv")) if VALID_PSV_FILENAME_RE.match(p.name)]
        files = psvs if psvs else csvs
        per_source.append([(p, hospital_tag) for p in files])

    if not per_source or sum(len(g) for g in per_source) == 0:
        raise FileNotFoundError(f"No valid canonical patient files found across {sources}")

    if max_files is not None and max_files > 0:
        all_files: List[Tuple[Path, str]] = []
        idx = 0
        while len(all_files) < max_files:
            added = False
            for group in per_source:
                if idx < len(group):
                    all_files.append(group[idx])
                    added = True
                    if len(all_files) >= max_files:
                        break
            if not added:
                break
            idx += 1
        return all_files

    return [item for group in per_source for item in group]


def read_single_physionet_file(file_info: Tuple[Path, str]) -> Optional[pd.DataFrame]:
    """Reads a single PhysioNet `.psv` or `.csv` patient file chronologically by ICULOS."""
    file_path, hospital_tag = file_info
    sep = "|" if file_path.suffix.lower() == ".psv" else ","
    try:
        df = pd.read_csv(file_path, sep=sep)
        df["patient_id"] = file_path.stem
        df["hospital_source"] = hospital_tag
        if "ICULOS" not in df.columns:
            df["ICULOS"] = np.arange(1, len(df) + 1, dtype=np.float32)
        else:
            df = df.sort_values("ICULOS", kind="mergesort").reset_index(drop=True)
        return df
    except Exception:
        return None


def load_raw_patient_frames(
    file_infos: List[Tuple[Path, str]],
    max_workers: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """Reads a list of patient files in parallel and returns `{patient_id: DataFrame}`."""
    workers = max_workers or min(32, (os.cpu_count() or 4) * 4)
    out: Dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for df in pool.map(read_single_physionet_file, file_infos):
            if df is not None and not df.empty:
                pid = str(df["patient_id"].iloc[0])
                out[pid] = df
    return out
