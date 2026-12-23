"""
scripts/simulate_colab.py
================================================================================
End-to-end local simulation of notebooks/caretrajectory_colab.ipynb.

1. Builds a fake PhysioNet archive.zip with nested layout
   (training_setA/training_setA/pXXXXXX.psv, training_setB/training_setB/...)
   plus one duplicate junk file "p100001 (1).psv".
2. Stubs google.colab (drive.mount, userdata) and redirects /content + Drive
   mounts to temporary directories.
3. Executes every code cell of notebooks/caretrajectory_colab.ipynb in order
   with RUN_MODE='all', XGB_DEVICE='cuda' (falling back to CPU locally).
4. Simulates a Colab disconnect (wiping local data_processed), restores from
   Drive, verifies chunk resume skips 4/4 chunks, and verifies a changed
   CHUNK_SIZE=10 is refused by the manifest.
================================================================================
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import zipfile

import nbformat
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.train_baseline import generate_synthetic_icu_cohort


def _write_psv_cohort(
    n_patients: int,
    seed: int,
    id_offset: int,
    min_septic: int = 8,
) -> dict[str, str]:
    """Generates PhysioNet-formatted .psv text payloads guaranteeing >= min_septic patients."""
    for attempt in range(20):
        df = generate_synthetic_icu_cohort(n_patients=n_patients, seed=seed + attempt)
        n_septic = int((df.groupby("patient_id")["SepsisLabel"].max() > 0).sum())
        if n_septic >= min_septic:
            break
    else:
        raise RuntimeError(f"Could not generate >= {min_septic} septic patients.")

    psv_cols = [c for c in df.columns if c != "patient_id"]
    files: dict[str, str] = {}
    for idx, (_, group) in enumerate(df.groupby("patient_id", sort=True), start=1):
        pid_num = id_offset + idx
        fname = f"p{pid_num:06d}.psv"
        files[fname] = group[psv_cols].to_csv(sep="|", index=False, na_rep="NaN")
    return files


def _build_nested_archive(zip_path: Path, n_per_set: int = 40) -> None:
    """Creates nested archive.zip matching PhysioNet Kaggle structure + junk file."""
    set_a = _write_psv_cohort(n_per_set, seed=101, id_offset=0, min_septic=8)
    set_b = _write_psv_cohort(n_per_set, seed=202, id_offset=100000, min_septic=8)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, content in set_a.items():
            zf.writestr(f"training_setA/training_setA/{fname}", content)
        for fname, content in set_b.items():
            zf.writestr(f"training_setB/training_setB/{fname}", content)
        # Deliberate junk duplicate to verify filtering
        first_b = next(iter(set_b.values()))
        zf.writestr("training_setB/training_setB/p100001 (1).psv", first_b)


def _create_temp_git_origin(dest_repo: Path) -> None:
    """Creates a temporary git repo snapshot of current tracked + new files for git clone."""
    dest_repo.mkdir(parents=True, exist_ok=True)
    copy_items = [
        "configs",
        "notebooks",
        "scripts",
        "src",
        "tests",
        "requirements.txt",
        "README.md",
        ".gitignore",
    ]
    for item in copy_items:
        src = REPO_ROOT / item
        dst = dest_repo / item
        if src.is_dir():
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints"),
            )
        elif src.is_file():
            shutil.copy2(src, dst)

    subprocess.run(["git", "init", "-b", "main"], cwd=dest_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "sim@caretrajectory.local"], cwd=dest_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Colab Simulator"], cwd=dest_repo, check=True)
    subprocess.run(["git", "add", "."], cwd=dest_repo, check=True)
    subprocess.run(["git", "commit", "-m", "sim snapshot"], cwd=dest_repo, check=True, capture_output=True)


def _install_colab_stub(drive_mount_root: Path) -> None:
    """Registers a minimal google.colab stub (drive.mount, userdata) in sys.modules."""
    google_mod = sys.modules.get("google") or types.ModuleType("google")
    colab_mod = types.ModuleType("google.colab")

    class _DriveStub:
        @staticmethod
        def mount(mountpoint: str, force_remount: bool = False):
            Path(mountpoint).mkdir(parents=True, exist_ok=True)
            print(f"[colab-stub] Mounted simulated Drive at {mountpoint}")

    class _UserDataStub:
        @staticmethod
        def get(key: str):
            return None

    colab_mod.drive = _DriveStub()
    colab_mod.userdata = _UserDataStub()
    google_mod.colab = colab_mod
    sys.modules["google"] = google_mod
    sys.modules["google.colab"] = colab_mod


def run_simulation() -> None:
    orig_cwd = os.getcwd()
    nb_path = REPO_ROOT / "notebooks" / "caretrajectory_colab.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    cells_by_id = {c["id"]: c["source"] for c in nb["cells"] if c["cell_type"] == "code"}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        content_root = tmp / "content"
        drive_mount_root = content_root / "drive"
        drive_dataset_dir = drive_mount_root / "MyDrive" / "caretrajectory_dataset"
        origin_repo = tmp / "origin_repo"

        content_root.mkdir(parents=True, exist_ok=True)
        _create_temp_git_origin(origin_repo)
        _build_nested_archive(drive_dataset_dir / "archive.zip", n_per_set=40)
        _install_colab_stub(drive_mount_root)

        old_env = {
            k: os.environ.get(k)
            for k in ("CARETRAJECTORY_CONTENT_ROOT", "CARETRAJECTORY_DRIVE_MOUNT", "CARETRAJECTORY_SKIP_PIP")
        }
        os.environ["CARETRAJECTORY_CONTENT_ROOT"] = str(content_root)
        os.environ["CARETRAJECTORY_DRIVE_MOUNT"] = str(drive_mount_root)
        os.environ["CARETRAJECTORY_SKIP_PIP"] = "1"

        try:
            ns: dict = {"__name__": "__main__"}

            def exec_cell(cell_id: str) -> None:
                print(f"\n==================== EXEC {cell_id} ====================")
                exec(compile(cells_by_id[cell_id], cell_id, "exec"), ns)

            # Step 1 & 2
            exec_cell("ct-01-runtime-code")
            exec_cell("ct-02-config-code")

            # Override config variables for small local simulation
            ns["REPO_URL"] = str(origin_repo)
            ns["EXPECTED_A"] = 40
            ns["EXPECTED_B"] = 40
            ns["MAX_FILES"] = 20
            ns["CHUNK_SIZE"] = 20
            ns["N_TRIALS"] = 2
            ns["N_FOLDS"] = 3
            ns["TUNE_MINUTES"] = 1.0
            ns["BACKGROUND_SYNC_INTERVAL_SEC"] = 2
            ns["RUN_MODE"] = "all"
            ns["XGB_DEVICE"] = "cuda"

            # Steps 3 through 11 (includes Part 2 tabular + report cell!)
            for cid in [
                "ct-03-helpers-code",
                "ct-04-setup-code",
                "ct-05-preflight-code",
                "ct-06-stage-data-code",
                "ct-07-restore-code",
                "ct-07b-cache-check-code",
                "ct-08-trial-code",
                "ct-09-full-code",
                "ct-10-cross-code",
                "ct-10b-part2-code",
                "ct-11-results-code",
            ]:
                exec_cell(cid)

            repo_dir = Path(ns["REPO_DIR"])
            drive_out = Path(ns["DRIVE_OUT"])

            # Verify Drive excluded trial outputs, synced master parquet (SYNC_MASTER_CACHE=True), splits & predictions
            assert not (drive_out / "reports" / "trial").exists(), "Trial outputs must NOT be synced to Drive!"
            assert (drive_out / "data_processed" / "full" / "engineered_features.parquet").exists(), (
                "Master parquet must be synced when SYNC_MASTER_CACHE=True!"
            )
            assert (drive_out / "reports" / "full" / "baseline_metrics.json").exists()
            assert (drive_out / "reports" / "full" / "splits.json").exists()
            assert (drive_out / "reports" / "full" / "predictions_xgboost_test.parquet").exists()
            assert (drive_out / "reports" / "full" / "predictions_logistic_regression_val.parquet").exists()
            assert (drive_out / "reports" / "full" / "tabular_evaluation.json").exists()
            assert (drive_out / "reports" / "full" / "cv_5fold_results.json").exists()
            assert (drive_out / "reports" / "full" / "lead_time_metrics.json").exists()
            assert (drive_out / "reports" / "final" / "FINAL_REPORT.md").exists()
            assert (drive_out / "reports" / "cross_hospital" / "baseline_metrics.json").exists()
            assert (drive_out / "data_processed" / "full" / "checkpoints" / "manifest.json").exists()

            # Simulate Sequence Colab notebook end-to-end reusing staged data & Drive splits
            print("\n==================== SIMULATE SEQUENCE NOTEBOOK ====================")
            seq_nb = nbformat.read(REPO_ROOT / "notebooks" / "caretrajectory_colab_sequence.ipynb", as_version=4)
            seq_cells = {c["id"]: c["source"] for c in seq_nb["cells"] if c["cell_type"] == "code"}
            ns_seq: dict = {"__name__": "__main__"}
            for cid in ("cts-01-runtime-code", "cts-02-config-code"):
                exec(compile(seq_cells[cid], cid, "exec"), ns_seq)
            ns_seq["REPO_URL"] = str(origin_repo)
            ns_seq["EXPECTED_A"] = 40
            ns_seq["EXPECTED_B"] = 40
            ns_seq["MAX_EPOCHS"] = 2
            ns_seq["BATCH_SIZE"] = 16
            ns_seq["MAX_MINUTES"] = 2.0
            for cid in ("cts-03-setup-code", "cts-04-stage-code", "cts-05-train-code", "cts-06-bundle-code"):
                exec(compile(seq_cells[cid], cid, "exec"), ns_seq)
            assert (drive_out / "reports" / "full" / "predictions_gru_test.parquet").exists()
            assert (drive_out / "caretrajectory_final_bundle.zip").exists()

            # Simulate disconnect: wipe local data_processed, restore from Drive, and resume Full run
            print("\n==================== SIMULATE DISCONNECT & RESUME ====================")
            shutil.rmtree(repo_dir / "data_processed")
            exec_cell("ct-07-restore-code")

            restored_chunks = sorted((repo_dir / "data_processed" / "full" / "checkpoints").glob("chunk_*.parquet"))
            assert len(restored_chunks) == 4, f"Expected 4 restored chunks, got {len(restored_chunks)}"
            assert (repo_dir / "data_processed" / "full" / "engineered_features.parquet").exists(), (
                "Restored master feature cache missing!"
            )

            ns["RUN_MODE"] = "full"
            exec_cell("ct-09-full-code")

            # Verify changing CHUNK_SIZE=10 is refused by Drive restore AND by train_baseline.py manifest check
            print("\n==================== VERIFY CHUNK_SIZE MISMATCH REFUSAL ====================")
            ns["CHUNK_SIZE"] = 10
            exec_cell("ct-07-restore-code")  # Logs incompatible manifest skip

            mismatch_cmd = [
                sys.executable,
                "scripts/train_baseline.py",
                "--data_dir",
                str(repo_dir / "data" / "physionet_2019" / "training_setA"),
                str(repo_dir / "data" / "physionet_2019" / "training_setB"),
                "--processed_dir",
                str(repo_dir / "data_processed" / "full"),
                "--checkpoint_dir",
                str(repo_dir / "data_processed" / "full" / "checkpoints"),
                "--processed_features",
                str(repo_dir / "data_processed" / "full" / "nonexistent_master.parquet"),
                "--reports_dir",
                str(repo_dir / "reports" / "mismatch_test"),
                "--chunk_size",
                "10",
                "--expected_counts",
                "training_setA=40",
                "training_setB=40",
            ]
            mismatch_proc = subprocess.run(
                mismatch_cmd, cwd=str(repo_dir), text=True, capture_output=True
            )
            assert mismatch_proc.returncode != 0, "Expected train_baseline.py to refuse mismatched chunk_size!"
            combined_out = mismatch_proc.stdout + "\n" + mismatch_proc.stderr
            assert "manifest mismatch" in combined_out and "--force_recompute" in combined_out, combined_out
            print("Manifest mismatch refusal verified:\n" + combined_out.strip().splitlines()[-1])

            print("\nALL COLAB SIMULATION CHECKS PASSED!")
        finally:
            os.chdir(orig_cwd)
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    run_simulation()
