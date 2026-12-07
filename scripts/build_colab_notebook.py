"""
scripts/build_colab_notebook.py
================================================================================
Generates notebooks/caretrajectory_colab.ipynb programmatically using nbformat
(nbformat 4.5, unique deterministic cell IDs, validated via nbformat.validate).

Usage:
    python scripts/build_colab_notebook.py
    python scripts/build_colab_notebook.py --check
================================================================================
"""

import argparse
from pathlib import Path
import sys
from typing import List, Tuple

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_PATH = REPO_ROOT / "notebooks" / "caretrajectory_colab.ipynb"


def _cell_specs() -> List[Tuple[str, str, str]]:
    """Returns ordered (cell_id, cell_type, source) tuples for the Colab notebook."""
    return [
        (
            "ct-00-title",
            "markdown",
            "# CareTrajectory — Google Colab Execution Notebook (Phase 3)\n\n"
            "Runs the end-to-end **CareTrajectory** early sepsis prediction pipeline "
            "on Google Colab (T4 GPU, ~12 GB RAM). Raw `.psv` files and intermediate "
            "artifacts stay on fast local disk (`/content`), while checkpoints, reports, "
            "and trained models sync safely to **Google Drive**.",
        ),
        (
            "ct-01-runtime-md",
            "markdown",
            "## Step 1: Runtime Check & Mount Google Drive\n"
            "Mounts Google Drive and reports GPU (`nvidia-smi`), local disk space, "
            "and system RAM before running any pipeline code.",
        ),
        (
            "ct-01-runtime-code",
            "code",
            "import os\n"
            "import shutil\n"
            "import subprocess\n"
            "import psutil\n"
            "from google.colab import drive\n\n"
            "CONTENT_ROOT = os.environ.get('CARETRAJECTORY_CONTENT_ROOT', '/content')\n"
            "DRIVE_MOUNT_ROOT = os.environ.get('CARETRAJECTORY_DRIVE_MOUNT', '/content/drive')\n\n"
            "drive.mount(DRIVE_MOUNT_ROOT)\n\n"
            "print('=== GPU Check (nvidia-smi) ===')\n"
            "try:\n"
            "    gpu_res = subprocess.run(['nvidia-smi'], text=True, capture_output=True)\n"
            "    print(gpu_res.stdout if gpu_res.returncode == 0 else 'WARNING: No GPU detected (Runtime -> Change runtime type -> T4 GPU).')\n"
            "except FileNotFoundError:\n"
            "    print('WARNING: nvidia-smi not found; GPU unavailable.')\n\n"
            "print(f'=== Disk Space ({CONTENT_ROOT}) ===')\n"
            "total, used, free = shutil.disk_usage(CONTENT_ROOT)\n"
            "print(f'Total: {total / (1024**3):.2f} GB | Used: {used / (1024**3):.2f} GB | Free: {free / (1024**3):.2f} GB')\n\n"
            "print('=== System RAM ===')\n"
            "vm = psutil.virtual_memory()\n"
            "print(f'Total: {vm.total / (1024**3):.2f} GB | Available: {vm.available / (1024**3):.2f} GB ({100 - vm.percent:.1f}% free)')",
        ),
        (
            "ct-02-config-md",
            "markdown",
            "## Step 2: Configuration\n"
            "Set repository, Google Drive dataset/output paths, and run parameters. "
            "`RUN_MODE` defaults to `'trial'` (`--max_files 200`); change it to `'full'`, "
            "`'cross_hospital'`, or `'all'` once the trial passes.",
        ),
        (
            "ct-02-config-code",
            "code",
            "import os\n"
            "from pathlib import Path\n\n"
            "CONTENT_ROOT = os.environ.get('CARETRAJECTORY_CONTENT_ROOT', '/content')\n"
            "DRIVE_MOUNT_ROOT = os.environ.get('CARETRAJECTORY_DRIVE_MOUNT', '/content/drive')\n\n"
            "REPO_URL = 'https://github.com/muhammad-ahmad-amin/caretrajectory.git'\n"
            "REPO_BRANCH = 'main'\n"
            "REPO_DIR = f'{CONTENT_ROOT}/caretrajectory'\n\n"
            "DRIVE_DATA_DIR = f'{DRIVE_MOUNT_ROOT}/MyDrive/caretrajectory_dataset'\n"
            "DRIVE_ZIP = f'{DRIVE_DATA_DIR}/archive.zip'\n"
            "DRIVE_UNZIPPED_FALLBACK = f'{DRIVE_DATA_DIR}/archive'\n"
            "DRIVE_OUT = f'{DRIVE_MOUNT_ROOT}/MyDrive/caretrajectory_outputs'\n\n"
            "MAX_FILES = 200\n"
            "CHUNK_SIZE = 500\n"
            "SEED = 42\n"
            "XGB_DEVICE = 'cuda'\n"
            "EXPECTED_A = 20336\n"
            "EXPECTED_B = 20000\n"
            "SYNC_MASTER_CACHE = False\n"
            "RUN_MODE = 'trial'  # Options: 'trial', 'full', 'cross_hospital', 'all'\n\n"
            "if not Path(DRIVE_ZIP).exists() and not Path(DRIVE_UNZIPPED_FALLBACK).exists():\n"
            "    parent = Path(DRIVE_DATA_DIR) if Path(DRIVE_DATA_DIR).exists() else Path(DRIVE_DATA_DIR).parent\n"
            "    listing = sorted(p.name for p in parent.iterdir()) if parent.exists() else ['<missing parent>']\n"
            "    print(f'WARNING: Neither {DRIVE_ZIP} nor {DRIVE_UNZIPPED_FALLBACK} found.')\n"
            "    print(f'Contents of {parent}: {listing}')\n\n"
            "print(f'Configured RUN_MODE={RUN_MODE!r}, MAX_FILES={MAX_FILES}, CHUNK_SIZE={CHUNK_SIZE}, XGB_DEVICE={XGB_DEVICE!r}, SYNC_MASTER_CACHE={SYNC_MASTER_CACHE}')",
        ),
        (
            "ct-03-helpers-md",
            "markdown",
            "## Step 3: Shared Notebook Helpers\n"
            "Defines `run_streaming()`, `get_core_versions()`, `print_core_versions()`, and `sync_to_drive()` once for all downstream cells.",
        ),
        (
            "ct-03-helpers-code",
            "code",
            "import importlib.metadata\n"
            "import os\n"
            "import shutil\n"
            "import subprocess\n"
            "import sys\n"
            "from collections import deque\n"
            "from pathlib import Path\n\n"
            "CORE_PACKAGES = ['numpy', 'pandas', 'scikit-learn', 'pyarrow', 'xgboost']\n\n"
            "def get_core_versions():\n"
            "    versions = {}\n"
            "    for pkg in CORE_PACKAGES:\n"
            "        try:\n"
            "            versions[pkg] = importlib.metadata.version(pkg)\n"
            "        except importlib.metadata.PackageNotFoundError:\n"
            "            versions[pkg] = 'NOT_INSTALLED'\n"
            "    return versions\n\n"
            "def print_core_versions(label, versions, previous=None):\n"
            "    print(f'=== Core Package Versions ({label}) ===')\n"
            "    changed = []\n"
            "    for pkg in CORE_PACKAGES:\n"
            "        ver = versions.get(pkg, 'unknown')\n"
            "        if previous is not None and previous.get(pkg) != ver:\n"
            "            print(f'  {pkg}: {previous.get(pkg)} -> {ver}  [CHANGED]')\n"
            "            changed.append(pkg)\n"
            "        else:\n"
            "            print(f'  {pkg}: {ver}')\n"
            "    if changed:\n"
            "        print('WARNING: Core packages changed during pip install:', changed)\n"
            "        print('ACTION REQUIRED: Restart the Colab runtime (Runtime -> Restart session) and re-run from Step 1.')\n"
            "    return changed\n\n"
            "def run_streaming(cmd, cwd=None):\n"
            "    cmd_list = [str(c) for c in cmd]\n"
            "    print('Running:', ' '.join(cmd_list), flush=True)\n"
            "    env = {**os.environ, 'PYTHONUNBUFFERED': '1'}\n"
            "    tail = deque(maxlen=40)\n"
            "    proc = subprocess.Popen(\n"
            "        cmd_list,\n"
            "        cwd=str(cwd) if cwd is not None else None,\n"
            "        stdout=subprocess.PIPE,\n"
            "        stderr=subprocess.STDOUT,\n"
            "        text=True,\n"
            "        bufsize=1,\n"
            "        env=env,\n"
            "    )\n"
            "    for line in proc.stdout:\n"
            "        tail.append(line)\n"
            "        print(line, end='', flush=True)\n"
            "    rc = proc.wait()\n"
            "    if rc != 0:\n"
            "        tail_text = ''.join(tail)\n"
            "        raise RuntimeError(f'Command failed (exit {rc}). Last 40 lines:\\n{tail_text}')\n\n"
            "def sync_to_drive(repo_dir, drive_out, sync_master_cache=False):\n"
            "    repo_path = Path(repo_dir)\n"
            "    drive_root = Path(drive_out)\n"
            "    drive_root.mkdir(parents=True, exist_ok=True)\n"
            "    _, _, free_bytes = shutil.disk_usage(drive_root)\n"
            "    free_gb = free_bytes / (1024 ** 3)\n"
            "    print(f'Drive free space at {drive_root}: {free_gb:.2f} GB')\n"
            "    if free_bytes < 100 * 1024 * 1024:\n"
            "        raise RuntimeError(f'Insufficient Drive space ({free_gb:.2f} GB free) to sync outputs safely.')\n\n"
            "    sync_targets = [\n"
            "        (repo_path / 'reports' / 'full', drive_root / 'reports' / 'full'),\n"
            "        (repo_path / 'reports' / 'cross_hospital', drive_root / 'reports' / 'cross_hospital'),\n"
            "        (repo_path / 'models' / 'full', drive_root / 'models' / 'full'),\n"
            "        (repo_path / 'models' / 'cross_hospital', drive_root / 'models' / 'cross_hospital'),\n"
            "        (repo_path / 'data_processed' / 'full' / 'checkpoints', drive_root / 'data_processed' / 'full' / 'checkpoints'),\n"
            "        (repo_path / 'data_processed' / 'cross_hospital' / 'checkpoints', drive_root / 'data_processed' / 'cross_hospital' / 'checkpoints'),\n"
            "    ]\n"
            "    for src_dir, dst_dir in sync_targets:\n"
            "        if not src_dir.exists():\n"
            "            continue\n"
            "        copied = 0\n"
            "        for src_file in src_dir.rglob('*'):\n"
            "            if src_file.is_dir():\n"
            "                continue\n"
            "            rel = src_file.relative_to(src_dir)\n"
            "            dst_file = dst_dir / rel\n"
            "            dst_file.parent.mkdir(parents=True, exist_ok=True)\n"
            "            if not dst_file.exists() or src_file.stat().st_size != dst_file.stat().st_size or src_file.stat().st_mtime > dst_file.stat().st_mtime:\n"
            "                shutil.copy2(src_file, dst_file)\n"
            "                copied += 1\n"
            "        print(f'Synced {src_dir.relative_to(repo_path)} -> {dst_dir} ({copied} new/updated files).')\n\n"
            "    for stage in ('full', 'cross_hospital'):\n"
            "        manifest_src = repo_path / 'data_processed' / stage / 'engineered_features.manifest.json'\n"
            "        if manifest_src.exists():\n"
            "            manifest_dst = drive_root / 'data_processed' / stage / 'engineered_features.manifest.json'\n"
            "            manifest_dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "            shutil.copy2(manifest_src, manifest_dst)\n"
            "        if sync_master_cache:\n"
            "            master_src = repo_path / 'data_processed' / stage / 'engineered_features.parquet'\n"
            "            if master_src.exists():\n"
            "                master_dst = drive_root / 'data_processed' / stage / 'engineered_features.parquet'\n"
            "                master_dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "                if not master_dst.exists() or master_src.stat().st_size != master_dst.stat().st_size:\n"
            "                    shutil.copy2(master_src, master_dst)\n"
            "                    print(f'Synced master cache: {master_src.name} -> {master_dst}')\n"
            "    print('Drive sync complete (trial outputs excluded).')",
        ),
        (
            "ct-04-setup-md",
            "markdown",
            "## Step 4: Clone Repository, Install Dependencies & Run Unit Tests\n"
            "Clones `REPO_URL` (reading `GITHUB_TOKEN` from Colab Secrets if private, then clearing the token from `.git/config`), installs `requirements.txt` via `sys.executable -m pip`, checks core package version changes, and runs `tests/test_features.py`.",
        ),
        (
            "ct-04-setup-code",
            "code",
            "import os\n"
            "import subprocess\n"
            "import sys\n"
            "from pathlib import Path\n"
            "from urllib.parse import urlparse\n\n"
            "def _sanitize(text, secret):\n"
            "    if secret and text:\n"
            "        return text.replace(secret, '***')\n"
            "    return text\n\n"
            "token = None\n"
            "try:\n"
            "    from google.colab import userdata\n"
            "    token = userdata.get('GITHUB_TOKEN')\n"
            "except Exception:\n"
            "    token = None\n\n"
            "clone_url = REPO_URL\n"
            "if token and REPO_URL.startswith(('http://', 'https://')):\n"
            "    parsed = urlparse(REPO_URL)\n"
            "    clone_url = f'{parsed.scheme}://x-access-token:{token}@{parsed.netloc}{parsed.path}'\n\n"
            "repo_path = Path(REPO_DIR)\n"
            "if not repo_path.exists():\n"
            "    res = subprocess.run(['git', 'clone', '--branch', REPO_BRANCH, clone_url, str(repo_path)], text=True, capture_output=True)\n"
            "    if res.returncode != 0:\n"
            "        err = _sanitize(res.stderr, token)\n"
            "        raise RuntimeError(f'Git clone failed (exit {res.returncode}): {err}')\n"
            "    subprocess.run(['git', '-C', str(repo_path), 'remote', 'set-url', 'origin', REPO_URL], check=True)\n"
            "    print('Repository cloned and remote URL reset without token.')\n"
            "else:\n"
            "    if token and REPO_URL.startswith(('http://', 'https://')):\n"
            "        subprocess.run(['git', '-C', str(repo_path), 'remote', 'set-url', 'origin', clone_url], check=True)\n"
            "    res = subprocess.run(['git', '-C', str(repo_path), 'pull', '--ff-only'], text=True, capture_output=True)\n"
            "    subprocess.run(['git', '-C', str(repo_path), 'remote', 'set-url', 'origin', REPO_URL], check=True)\n"
            "    if res.returncode != 0:\n"
            "        err = _sanitize(res.stderr, token)\n"
            "        raise RuntimeError(f'Git pull failed (exit {res.returncode}): {err}')\n"
            "    print(_sanitize(res.stdout.strip(), token) or 'Repository up to date.')\n\n"
            "os.chdir(repo_path)\n"
            "if str(repo_path) not in sys.path:\n"
            "    sys.path.insert(0, str(repo_path))\n\n"
            "commit_res = subprocess.run(['git', '-C', str(repo_path), 'log', '-1', '--oneline'], text=True, capture_output=True)\n"
            "print('Checked-out commit:', commit_res.stdout.strip())\n\n"
            "versions_before = get_core_versions()\n"
            "print_core_versions('before pip install', versions_before)\n\n"
            "if not os.environ.get('CARETRAJECTORY_SKIP_PIP'):\n"
            "    pip_res = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], text=True, capture_output=True)\n"
            "    if pip_res.returncode != 0:\n"
            "        print(pip_res.stdout)\n"
            "        print(pip_res.stderr)\n"
            "        raise RuntimeError('pip install -r requirements.txt failed.')\n\n"
            "versions_after = get_core_versions()\n"
            "print_core_versions('after pip install', versions_after, previous=versions_before)\n\n"
            "run_streaming([sys.executable, '-m', 'unittest', '-v', 'tests/test_features.py'], cwd=repo_path)",
        ),
        (
            "ct-05-preflight-md",
            "markdown",
            "## Step 5: Preflight CLI Flag Verification\n"
            "Verifies that every CLI flag used by this notebook exists in `scripts/train_baseline.py --help` before staging data or starting compute.",
        ),
        (
            "ct-05-preflight-code",
            "code",
            "import re\n"
            "import subprocess\n"
            "import sys\n\n"
            "NOTEBOOK_REQUIRED_FLAGS = {\n"
            "    '--data_dir',\n"
            "    '--max_files',\n"
            "    '--processed_dir',\n"
            "    '--checkpoint_dir',\n"
            "    '--processed_features',\n"
            "    '--reports_dir',\n"
            "    '--figures_dir',\n"
            "    '--models_dir',\n"
            "    '--chunk_size',\n"
            "    '--seed',\n"
            "    '--xgb_device',\n"
            "    '--expected_counts',\n"
            "    '--allow_single_class_fallback',\n"
            "    '--force_recompute',\n"
            "    '--cross_hospital',\n"
            "}\n\n"
            "help_res = subprocess.run([sys.executable, 'scripts/train_baseline.py', '--help'], cwd=REPO_DIR, text=True, capture_output=True)\n"
            "if help_res.returncode != 0:\n"
            "    raise RuntimeError(f'Failed to run train_baseline.py --help: {help_res.stderr}')\n\n"
            "available_flags = set(re.findall(r'--[a-zA-Z0-9_-]+', help_res.stdout))\n"
            "missing_flags = sorted(NOTEBOOK_REQUIRED_FLAGS - available_flags)\n"
            "if missing_flags:\n"
            "    raise RuntimeError(f'Missing required CLI flags in train_baseline.py: {missing_flags}')\n"
            "print(f'Preflight passed: all {len(NOTEBOOK_REQUIRED_FLAGS)} notebook flags verified in train_baseline.py.')",
        ),
        (
            "ct-06-stage-data-md",
            "markdown",
            "## Step 6: Stage & Flatten PhysioNet 2019 Dataset on Local Disk\n"
            "Prefers copying `DRIVE_ZIP` once to local disk and extracting/flattening locally (avoiding slow per-file reads over Drive FUSE). Falls back to `DRIVE_UNZIPPED_FALLBACK` with a slowness warning only if `DRIVE_ZIP` is absent. Asserts `EXPECTED_A` and `EXPECTED_B` counts.",
        ),
        (
            "ct-06-stage-data-code",
            "code",
            "import re\n"
            "import shutil\n"
            "import zipfile\n"
            "from concurrent.futures import ThreadPoolExecutor\n"
            "from pathlib import Path\n"
            "from tqdm.auto import tqdm\n\n"
            "VALID_PSV_RE = re.compile(r'^p\\d{6}\\.psv$')\n"
            "data_root = Path(REPO_DIR) / 'data' / 'physionet_2019'\n"
            "set_a_dir = data_root / 'training_setA'\n"
            "set_b_dir = data_root / 'training_setB'\n"
            "set_a_dir.mkdir(parents=True, exist_ok=True)\n"
            "set_b_dir.mkdir(parents=True, exist_ok=True)\n\n"
            "for d in (set_a_dir, set_b_dir):\n"
            "    extras = [p for p in d.glob('*.psv') if not VALID_PSV_RE.match(p.name)]\n"
            "    if extras:\n"
            "        print(f'Removing {len(extras)} non-canonical files from {d}: {[p.name for p in extras[:10]]}')\n"
            "        for p in extras:\n"
            "            p.unlink()\n\n"
            "existing_a = len(list(set_a_dir.glob('*.psv')))\n"
            "existing_b = len(list(set_b_dir.glob('*.psv')))\n\n"
            "if existing_a == EXPECTED_A and existing_b == EXPECTED_B:\n"
            "    print(f'Dataset already staged locally: training_setA={existing_a:,}, training_setB={existing_b:,}. Skipping.')\n"
            "elif Path(DRIVE_ZIP).is_file():\n"
            "    local_zip = Path(CONTENT_ROOT) / 'archive.zip'\n"
            "    print(f'Copying single archive {DRIVE_ZIP} -> {local_zip} ...')\n"
            "    shutil.copy2(DRIVE_ZIP, local_zip)\n"
            "    print('Extracting & flattening locally...')\n"
            "    with zipfile.ZipFile(local_zip, 'r') as zf:\n"
            "        for info in zf.infolist():\n"
            "            if info.is_dir():\n"
            "                continue\n"
            "            parts = info.filename.replace('\\\\', '/').split('/')\n"
            "            fname = parts[-1]\n"
            "            if not VALID_PSV_RE.match(fname):\n"
            "                continue\n"
            "            target_set = next((p for p in parts if p in ('training_setA', 'training_setB')), None)\n"
            "            if target_set is None:\n"
            "                continue\n"
            "            out_path = data_root / target_set / fname\n"
            "            with zf.open(info) as src, open(out_path, 'wb') as dst:\n"
            "                dst.write(src.read())\n"
            "    local_zip.unlink(missing_ok=True)\n"
            "elif Path(DRIVE_UNZIPPED_FALLBACK).is_dir():\n"
            "    print('WARNING: archive.zip not found; falling back to copying individual files over Drive FUSE (slower).')\n"
            "    archive_root = Path(DRIVE_UNZIPPED_FALLBACK)\n"
            "    for set_name, dst_dir in [('training_setA', set_a_dir), ('training_setB', set_b_dir)]:\n"
            "        src_root = archive_root / set_name\n"
            "        if not src_root.is_dir():\n"
            "            raise FileNotFoundError(f'Missing expected folder: {src_root}')\n"
            "        src_files = [p for p in sorted(src_root.rglob('*.psv')) if VALID_PSV_RE.match(p.name)]\n"
            "        def _copy_one(src_file: Path, out_dir: Path = dst_dir):\n"
            "            dst_file = out_dir / src_file.name\n"
            "            if not dst_file.exists():\n"
            "                shutil.copyfile(src_file, dst_file)\n"
            "        with ThreadPoolExecutor(max_workers=16) as pool:\n"
            "            list(tqdm(pool.map(_copy_one, src_files), total=len(src_files), desc=set_name, unit='file'))\n"
            "else:\n"
            "    parent = Path(DRIVE_DATA_DIR) if Path(DRIVE_DATA_DIR).exists() else Path(DRIVE_DATA_DIR).parent\n"
            "    listing = sorted(p.name for p in parent.iterdir()) if parent.exists() else ['<missing parent>']\n"
            "    raise FileNotFoundError(f'Dataset not found at {DRIVE_ZIP} or {DRIVE_UNZIPPED_FALLBACK}. Contents of {parent}: {listing}')\n\n"
            "existing_a = len(list(set_a_dir.glob('*.psv')))\n"
            "existing_b = len(list(set_b_dir.glob('*.psv')))\n"
            "print(f'Verified local file counts: training_setA={existing_a:,}, training_setB={existing_b:,}')\n"
            "assert existing_a == EXPECTED_A, f'Expected {EXPECTED_A} files in training_setA, found {existing_a}'\n"
            "assert existing_b == EXPECTED_B, f'Expected {EXPECTED_B} files in training_setB, found {existing_b}'",
        ),
        (
            "ct-07-restore-md",
            "markdown",
            "## Step 7: Restore Manifest-Verified Checkpoints from Google Drive\n"
            "Restores Drive checkpoints for `full` (and `cross_hospital` if present) only when their `manifest.json` matches the current `CHUNK_SIZE`, `SEED`, input files, and feature config; incompatible Drive caches are skipped with an explanation.",
        ),
        (
            "ct-07-restore-code",
            "code",
            "import shutil\n"
            "from pathlib import Path\n"
            "from src.utils.config import load_config\n"
            "from scripts.train_baseline import (\n"
            "    build_cache_manifest,\n"
            "    compute_feature_config_hash,\n"
            "    discover_patient_files,\n"
            "    get_git_commit,\n"
            "    validate_cache_manifest,\n"
            "    validate_dataset_counts,\n"
            ")\n\n"
            "cfg = load_config(Path(REPO_DIR) / 'configs' / 'base.yaml')\n"
            "eval_cfg = cfg['evaluation']\n"
            "feat_hash = compute_feature_config_hash(\n"
            "    cfg['features'],\n"
            "    id_col=eval_cfg.get('id_column', 'patient_id'),\n"
            "    time_col=eval_cfg.get('time_column', 'ICULOS'),\n"
            "    target_col=eval_cfg.get('target_column', 'SepsisLabel'),\n"
            ")\n"
            "data_sources = [\n"
            "    Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setA',\n"
            "    Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setB',\n"
            "]\n"
            "all_files = discover_patient_files(data_sources)\n"
            "counts = validate_dataset_counts(all_files, expected_counts={'training_setA': EXPECTED_A, 'training_setB': EXPECTED_B})\n"
            "expected_manifest = build_cache_manifest(\n"
            "    all_files=all_files,\n"
            "    counts=counts,\n"
            "    chunk_size=CHUNK_SIZE,\n"
            "    seed=SEED,\n"
            "    max_files=None,\n"
            "    feature_config_hash=feat_hash,\n"
            "    code_version=str(cfg.get('project', {}).get('version', '1.0.0')),\n"
            "    git_commit=get_git_commit(),\n"
            ")\n\n"
            "for stage in ('full', 'cross_hospital'):\n"
            "    drive_chk = Path(DRIVE_OUT) / 'data_processed' / stage / 'checkpoints'\n"
            "    local_chk = Path(REPO_DIR) / 'data_processed' / stage / 'checkpoints'\n"
            "    if not drive_chk.exists():\n"
            "        print(f'[{stage}] No Drive checkpoints found at {drive_chk}.')\n"
            "        continue\n"
            "    try:\n"
            "        validate_cache_manifest(drive_chk / 'manifest.json', expected_manifest, f'Drive {stage} checkpoints')\n"
            "    except ValueError as exc:\n"
            "        print(f'[{stage}] Skipping Drive restore — manifest incompatible: {exc}')\n"
            "        continue\n"
            "    local_chk.mkdir(parents=True, exist_ok=True)\n"
            "    restored = 0\n"
            "    for src_file in sorted(drive_chk.glob('*')):\n"
            "        if src_file.is_file():\n"
            "            dst_file = local_chk / src_file.name\n"
            "            if not dst_file.exists() or src_file.stat().st_size != dst_file.stat().st_size:\n"
            "                shutil.copy2(src_file, dst_file)\n"
            "                restored += 1\n"
            "    print(f'[{stage}] Restored {restored} verified files from {drive_chk}.')",
        ),
        (
            "ct-08-trial-md",
            "markdown",
            "## Step 8: Trial Run (`--max_files` Subset, Isolated Local Dirs)\n"
            "Verifies ingestion, feature extraction, training, and plotting end-to-end on `MAX_FILES` patients sampled across both hospitals using dedicated `trial` directories (never shared with `full` and never synced to Drive).",
        ),
        (
            "ct-08-trial-code",
            "code",
            "import sys\n"
            "from pathlib import Path\n\n"
            "if RUN_MODE in ('trial', 'all'):\n"
            "    trial_proc = Path(REPO_DIR) / 'data_processed' / 'trial'\n"
            "    trial_chk = trial_proc / 'checkpoints'\n"
            "    trial_master = trial_proc / 'engineered_features.parquet'\n"
            "    trial_rep = Path(REPO_DIR) / 'reports' / 'trial'\n"
            "    trial_fig = trial_rep / 'figures'\n"
            "    trial_mod = Path(REPO_DIR) / 'models' / 'trial'\n"
            "    cmd = [\n"
            "        sys.executable, 'scripts/train_baseline.py',\n"
            "        '--data_dir', str(Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setA'), str(Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setB'),\n"
            "        '--max_files', str(MAX_FILES),\n"
            "        '--processed_dir', str(trial_proc),\n"
            "        '--checkpoint_dir', str(trial_chk),\n"
            "        '--processed_features', str(trial_master),\n"
            "        '--reports_dir', str(trial_rep),\n"
            "        '--figures_dir', str(trial_fig),\n"
            "        '--models_dir', str(trial_mod),\n"
            "        '--chunk_size', str(CHUNK_SIZE),\n"
            "        '--seed', str(SEED),\n"
            "        '--xgb_device', XGB_DEVICE,\n"
            "        '--expected_counts', f'training_setA={EXPECTED_A}', f'training_setB={EXPECTED_B}',\n"
            "        '--allow_single_class_fallback',\n"
            "        '--force_recompute',\n"
            "    ]\n"
            "    run_streaming(cmd, cwd=REPO_DIR)\n"
            "else:\n"
            "    print(f'Skipping trial run because RUN_MODE={RUN_MODE!r}.')",
        ),
        (
            "ct-09-full-md",
            "markdown",
            "## Step 9: Full Cohort Benchmark (Set A + Set B)\n"
            "Runs on all patients using dedicated `full` directories with strict validation (no single-class fallback). Automatically syncs checkpoints, reports, and models to Google Drive in `finally:` even if interrupted.",
        ),
        (
            "ct-09-full-code",
            "code",
            "import sys\n"
            "from pathlib import Path\n\n"
            "if RUN_MODE in ('full', 'all'):\n"
            "    full_proc = Path(REPO_DIR) / 'data_processed' / 'full'\n"
            "    full_chk = full_proc / 'checkpoints'\n"
            "    full_master = full_proc / 'engineered_features.parquet'\n"
            "    full_rep = Path(REPO_DIR) / 'reports' / 'full'\n"
            "    full_fig = full_rep / 'figures'\n"
            "    full_mod = Path(REPO_DIR) / 'models' / 'full'\n"
            "    cmd = [\n"
            "        sys.executable, 'scripts/train_baseline.py',\n"
            "        '--data_dir', str(Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setA'), str(Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setB'),\n"
            "        '--processed_dir', str(full_proc),\n"
            "        '--checkpoint_dir', str(full_chk),\n"
            "        '--processed_features', str(full_master),\n"
            "        '--reports_dir', str(full_rep),\n"
            "        '--figures_dir', str(full_fig),\n"
            "        '--models_dir', str(full_mod),\n"
            "        '--chunk_size', str(CHUNK_SIZE),\n"
            "        '--seed', str(SEED),\n"
            "        '--xgb_device', XGB_DEVICE,\n"
            "        '--expected_counts', f'training_setA={EXPECTED_A}', f'training_setB={EXPECTED_B}',\n"
            "    ]\n"
            "    try:\n"
            "        run_streaming(cmd, cwd=REPO_DIR)\n"
            "    finally:\n"
            "        sync_to_drive(REPO_DIR, DRIVE_OUT, sync_master_cache=SYNC_MASTER_CACHE)\n"
            "else:\n"
            "    print(f'Skipping full run because RUN_MODE={RUN_MODE!r}.')",
        ),
        (
            "ct-10-cross-md",
            "markdown",
            "## Step 10: Cross-Hospital Domain Transfer (Set A -> Set B)\n"
            "Trains and selects thresholds strictly on `training_setA` and evaluates on `training_setB`. Reuses the `full` master feature cache **only if its manifest matches**; otherwise uses dedicated `cross_hospital` paths. Syncs to Drive in `finally:`.",
        ),
        (
            "ct-10-cross-code",
            "code",
            "import sys\n"
            "from pathlib import Path\n"
            "from src.utils.config import load_config\n"
            "from scripts.train_baseline import (\n"
            "    build_cache_manifest,\n"
            "    compute_feature_config_hash,\n"
            "    discover_patient_files,\n"
            "    get_git_commit,\n"
            "    validate_cache_manifest,\n"
            "    validate_dataset_counts,\n"
            ")\n\n"
            "if RUN_MODE in ('cross_hospital', 'all'):\n"
            "    cross_proc = Path(REPO_DIR) / 'data_processed' / 'cross_hospital'\n"
            "    cross_chk = cross_proc / 'checkpoints'\n"
            "    cross_master = cross_proc / 'engineered_features.parquet'\n"
            "    full_master = Path(REPO_DIR) / 'data_processed' / 'full' / 'engineered_features.parquet'\n\n"
            "    if full_master.exists():\n"
            "        cfg = load_config(Path(REPO_DIR) / 'configs' / 'base.yaml')\n"
            "        eval_cfg = cfg['evaluation']\n"
            "        feat_hash = compute_feature_config_hash(\n"
            "            cfg['features'],\n"
            "            id_col=eval_cfg.get('id_column', 'patient_id'),\n"
            "            time_col=eval_cfg.get('time_column', 'ICULOS'),\n"
            "            target_col=eval_cfg.get('target_column', 'SepsisLabel'),\n"
            "        )\n"
            "        all_files = discover_patient_files([\n"
            "            Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setA',\n"
            "            Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setB',\n"
            "        ])\n"
            "        counts = validate_dataset_counts(all_files, expected_counts={'training_setA': EXPECTED_A, 'training_setB': EXPECTED_B})\n"
            "        expected_manifest = build_cache_manifest(\n"
            "            all_files=all_files,\n"
            "            counts=counts,\n"
            "            chunk_size=CHUNK_SIZE,\n"
            "            seed=SEED,\n"
            "            max_files=None,\n"
            "            feature_config_hash=feat_hash,\n"
            "            code_version=str(cfg.get('project', {}).get('version', '1.0.0')),\n"
            "            git_commit=get_git_commit(),\n"
            "        )\n"
            "        try:\n"
            "            validate_cache_manifest(full_master.with_suffix('.manifest.json'), expected_manifest, 'Full master cache')\n"
            "            cross_master = full_master\n"
            "            print(f'Reusing verified full-run master feature cache: {cross_master}')\n"
            "        except ValueError as exc:\n"
            "            print(f'Full master cache not reused ({exc}); using {cross_master}')\n\n"
            "    cross_rep = Path(REPO_DIR) / 'reports' / 'cross_hospital'\n"
            "    cross_fig = cross_rep / 'figures'\n"
            "    cross_mod = Path(REPO_DIR) / 'models' / 'cross_hospital'\n"
            "    cmd = [\n"
            "        sys.executable, 'scripts/train_baseline.py',\n"
            "        '--data_dir', str(Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setA'), str(Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setB'),\n"
            "        '--cross_hospital',\n"
            "        '--processed_dir', str(cross_proc),\n"
            "        '--checkpoint_dir', str(cross_chk),\n"
            "        '--processed_features', str(cross_master),\n"
            "        '--reports_dir', str(cross_rep),\n"
            "        '--figures_dir', str(cross_fig),\n"
            "        '--models_dir', str(cross_mod),\n"
            "        '--chunk_size', str(CHUNK_SIZE),\n"
            "        '--seed', str(SEED),\n"
            "        '--xgb_device', XGB_DEVICE,\n"
            "        '--expected_counts', f'training_setA={EXPECTED_A}', f'training_setB={EXPECTED_B}',\n"
            "    ]\n"
            "    try:\n"
            "        run_streaming(cmd, cwd=REPO_DIR)\n"
            "    finally:\n"
            "        sync_to_drive(REPO_DIR, DRIVE_OUT, sync_master_cache=SYNC_MASTER_CACHE)\n"
            "else:\n"
            "    print(f'Skipping cross-hospital run because RUN_MODE={RUN_MODE!r}.')",
        ),
        (
            "ct-11-results-md",
            "markdown",
            "## Step 11: Results Display (Tables, Raw JSON, Markdown & 300 DPI Figures)\n"
            "Loads `baseline_metrics.json` and `baseline_metrics.md` for all completed stages, compares `AUPRC` directly against the test prevalence baseline, and renders the 5 figures inline.",
        ),
        (
            "ct-11-results-code",
            "code",
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n\n"
            "try:\n"
            "    from IPython.display import Image, Markdown, display\n"
            "except ImportError:\n"
            "    display = print\n"
            "    Image = lambda filename, **kw: f'[Image: {filename}]'\n"
            "    Markdown = lambda text: text\n\n"
            "DISPLAY_COLS = [\n"
            "    'model_name', 'test_rows', 'test_positives', 'prevalence',\n"
            "    'AUPRC', 'prevalence_baseline', 'AUROC', 'PhysioNet_Utility',\n"
            "    'Approx_Row_Utility', 'threshold', 'threshold_source',\n"
            "]\n\n"
            "for title, report_dir in [\n"
            "    ('Trial Run', Path(REPO_DIR) / 'reports' / 'trial'),\n"
            "    ('Full Cohort (Set A + Set B)', Path(REPO_DIR) / 'reports' / 'full'),\n"
            "    ('Cross-Hospital (Set A -> Set B)', Path(REPO_DIR) / 'reports' / 'cross_hospital'),\n"
            "]:\n"
            "    metrics_file = report_dir / 'baseline_metrics.json'\n"
            "    if not metrics_file.exists():\n"
            "        print(f'[{title}] Not generated in this session ({metrics_file}).')\n"
            "        continue\n\n"
            "    print(f'\\n==================== {title} ====================')\n"
            "    raw_text = metrics_file.read_text(encoding='utf-8')\n"
            "    data = json.loads(raw_text)\n"
            "    df = pd.json_normalize(data)\n"
            "    if 'prevalence' in df.columns:\n"
            "        df['prevalence_baseline'] = df['prevalence']\n"
            "    cols = [c for c in DISPLAY_COLS if c in df.columns]\n"
            "    display(df[cols])\n"
            "    print('Raw JSON:')\n"
            "    print(raw_text)\n\n"
            "    md_file = report_dir / 'baseline_metrics.md'\n"
            "    if md_file.exists():\n"
            "        display(Markdown(md_file.read_text(encoding='utf-8')))\n\n"
            "    fig_dir = report_dir / 'figures'\n"
            "    for fig_name in [\n"
            "        'roc_curves.png',\n"
            "        'precision_recall_curves.png',\n"
            "        'calibration_curves.png',\n"
            "        'confusion_matrices.png',\n"
            "        'feature_importance.png',\n"
            "    ]:\n"
            "        fig_path = fig_dir / fig_name\n"
            "        if fig_path.exists():\n"
            "            display(Image(filename=str(fig_path), width=650))",
        ),
        (
            "ct-12-troubleshoot-md",
            "markdown",
            "## Step 12: Troubleshooting\n\n"
            "- **Out of RAM / lowering `CHUNK_SIZE`**: If you change `CHUNK_SIZE` (e.g., from `500` to `250`), you **must delete that stage's `checkpoints/` folder** (or pass `--force_recompute`) because `manifest.json` intentionally refuses to mix chunks generated with different chunk sizes.\n"
            "- **Restart runtime after `pip install`**: If Step 4 warns that `numpy`, `pandas`, `scikit-learn`, `pyarrow`, or `xgboost` changed version during `pip install`, click **Runtime -> Restart session** and re-run from Step 1 so the running Python kernel loads the new binaries cleanly.\n"
            "- **CUDA not found / `nvidia-smi` fails**: Switch to **Runtime -> Change runtime type -> T4 GPU** and re-run Step 1. If CUDA is unavailable, `train_baseline.py` logs a warning and falls back to `cpu`.\n"
            "- **Google Drive I/O errors or slowness**: Keep `DRIVE_ZIP` as a single `archive.zip` so Step 6 copies one file to `/content` and extracts locally instead of reading 40,336 files over Drive FUSE.\n"
            "- **Colab disconnect mid-run**: Re-run Steps 1–7. Step 7 restores Drive checkpoints whose `manifest.json` matches your current config, and Step 9/10 resumes from the last completed chunk.",
        ),
    ]


def build_notebook() -> nbformat.NotebookNode:
    """Builds and validates the CareTrajectory Colab notebook (nbformat 4.5)."""
    cells = []
    for cell_id, cell_type, source in _cell_specs():
        if cell_type == "markdown":
            cell = new_markdown_cell(source=source)
        elif cell_type == "code":
            cell = new_code_cell(source=source)
        else:
            raise ValueError(f"Unsupported cell_type: {cell_type}")
        cell["id"] = cell_id
        cells.append(cell)

    nb = new_notebook(
        cells=cells,
        metadata={
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
    )
    nb["nbformat"] = 4
    nb["nbformat_minor"] = 5
    nbformat.validate(nb)
    return nb


def render_notebook_text() -> str:
    """Returns canonical JSON string of the generated notebook."""
    nb = build_notebook()
    return nbformat.writes(nb, version=4) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CareTrajectory Colab notebook.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Destination .ipynb path",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed notebook matches generator output without writing",
    )
    args = parser.parse_args()

    rendered = render_notebook_text()
    if args.check:
        existing = args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        if existing != rendered:
            print(f"ERROR: {args.output} is out of date with scripts/build_colab_notebook.py", file=sys.stderr)
            sys.exit(1)
        print(f"OK: {args.output} matches generator output.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"Generated and validated {args.output} ({len(build_notebook()['cells'])} cells).")


if __name__ == "__main__":
    main()
