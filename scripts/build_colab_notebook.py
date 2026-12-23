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
            "ct-00b-before-start",
            "markdown",
            "## Before you start (do this once on your computer)\n\n"
            "Colab downloads your code from GitHub, so GitHub must contain your latest work.\n\n"
            "```\n"
            "git status\n"
            "git check-ignore -v dataset/archive.zip   # must print a .gitignore rule\n"
            "git add -A\n"
            "git status --short                        # review: no .zip, no data/, no .psv, no venv/\n"
            "git commit -m \"Part 1: verified utility, splits/preds export, uncapped GPU XGBoost\"\n"
            "git push origin main\n"
            "```\n\n"
            "Also set the runtime to **GPU (T4)** and keep `archive.zip` on Drive at the path set in Step 2. "
            "Run the cells in order; start with `RUN_MODE = 'trial'` (`MAX_FILES = 2000`), then switch to `RUN_MODE = 'full'`.",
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
            "`RUN_MODE` defaults to `'full_and_cross'` (runs **Full Cohort** + **Cross-Hospital** reusing the full master feature cache); "
            "switch to `'trial'` for a quick `MAX_FILES = 2000` pass or `'full'` for Set A+B only.",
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
            "MAX_FILES = 2000\n"
            "CHUNK_SIZE = 500\n"
            "SEED = 42\n"
            "XGB_DEVICE = 'cuda'\n"
            "XGB_MAX_TRAIN_ROWS = None  # None = uncapped streaming DataIter; set int (e.g. 500000) as emergency cap\n"
            "TUNE_MINUTES = 20.0\n"
            "N_TRIALS = 35\n"
            "N_FOLDS = 5\n"
            "EXPECTED_A = 20336\n"
            "EXPECTED_B = 20000\n"
            "SYNC_MASTER_CACHE = True\n"
            "BACKGROUND_SYNC_INTERVAL_SEC = 300\n"
            "RUN_MODE = 'full_and_cross'  # Options: 'trial', 'full', 'cross_hospital', 'full_and_cross', 'tune', 'cv', 'report', 'all_part2', 'all'\n\n"
            "if not Path(DRIVE_ZIP).exists() and not Path(DRIVE_UNZIPPED_FALLBACK).exists():\n"
            "    parent = Path(DRIVE_DATA_DIR) if Path(DRIVE_DATA_DIR).exists() else Path(DRIVE_DATA_DIR).parent\n"
            "    listing = sorted(p.name for p in parent.iterdir()) if parent.exists() else ['<missing parent>']\n"
            "    print(f'WARNING: Neither {DRIVE_ZIP} nor {DRIVE_UNZIPPED_FALLBACK} found.')\n"
            "    print(f'Contents of {parent}: {listing}')\n"
            "    print('ACTION: edit DRIVE_DATA_DIR above so it matches the real Drive folder that contains archive.zip.')\n\n"
            "print(f'Configured RUN_MODE={RUN_MODE!r}, MAX_FILES={MAX_FILES}, CHUNK_SIZE={CHUNK_SIZE}, XGB_DEVICE={XGB_DEVICE!r}, XGB_MAX_TRAIN_ROWS={XGB_MAX_TRAIN_ROWS}, SYNC_MASTER_CACHE={SYNC_MASTER_CACHE}')",
        ),
        (
            "ct-03-helpers-md",
            "markdown",
            "## Step 3: Shared Notebook Helpers\n"
            "Defines `run_streaming()`, `get_core_versions()`, `print_core_versions()`, `safe_copy()`, "
            "`sync_to_drive()`, and `start_background_checkpoint_sync()` (copying new chunk checkpoints to Drive every ~5 min during long stages). "
            "`sync_to_drive()` never raises inside `finally:` blocks and checks Drive free space before copying large master caches.",
        ),
        (
            "ct-03-helpers-code",
            "code",
            "import importlib.metadata\n"
            "import os\n"
            "import shutil\n"
            "import subprocess\n"
            "import sys\n"
            "import threading\n"
            "import time\n"
            "from collections import deque\n"
            "from pathlib import Path\n"
            "import psutil\n\n"
            "CORE_PACKAGES = ['numpy', 'pandas', 'scikit-learn', 'pyarrow', 'xgboost']\n\n"
            "def print_ram_status(stage_label):\n"
            "    vm = psutil.virtual_memory()\n"
            "    print(f'=== [{stage_label}] System RAM: available={vm.available / 1024**3:.2f} GB ({vm.available / 1024**2:.0f} MB) / total={vm.total / 1024**3:.2f} GB ===')\n"
            "    try:\n"
            "        res = subprocess.run(['free', '-h'], text=True, capture_output=True)\n"
            "        if res.returncode == 0 and res.stdout:\n"
            "            print(res.stdout.strip())\n"
            "    except FileNotFoundError:\n"
            "        pass\n\n"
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
            "def safe_copy(src, dst):\n"
            "    \"\"\"Copy through a .part temp file then rename, so an interrupted copy never leaves a truncated file.\"\"\"\n"
            "    src, dst = Path(src), Path(dst)\n"
            "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "    tmp = dst.with_name(dst.name + '.part')\n"
            "    shutil.copyfile(src, tmp)\n"
            "    os.replace(tmp, dst)\n\n"
            "def _needs_copy(src, dst):\n"
            "    if not dst.exists():\n"
            "        return True\n"
            "    s, d = src.stat(), dst.stat()\n"
            "    return s.st_size != d.st_size or s.st_mtime > d.st_mtime + 2\n\n"
            "def _sync_checkpoint_dir_once(src_dir, dst_dir, copy_lock=None):\n"
            "    if not src_dir.exists():\n"
            "        return 0\n"
            "    files = [p for p in sorted(src_dir.glob('*')) if p.is_file() and not p.name.endswith('.part')]\n"
            "    # Always copy manifest.json first so Drive never holds orphan chunks\n"
            "    files.sort(key=lambda p: (p.name != 'manifest.json', p.name))\n"
            "    copied = 0\n"
            "    for src_file in files:\n"
            "        dst_file = dst_dir / src_file.name\n"
            "        if _needs_copy(src_file, dst_file):\n"
            "            if copy_lock is not None:\n"
            "                with copy_lock:\n"
            "                    safe_copy(src_file, dst_file)\n"
            "            else:\n"
            "                safe_copy(src_file, dst_file)\n"
            "            copied += 1\n"
            "    return copied\n\n"
            "def start_background_checkpoint_sync(local_chk_dir, drive_chk_dir, interval_sec=300):\n"
            "    \"\"\"Starts a daemon thread syncing new checkpoint chunks to Drive every `interval_sec` seconds.\"\"\"\n"
            "    stop_event = threading.Event()\n"
            "    copy_lock = threading.Lock()\n"
            "    src_dir, dst_dir = Path(local_chk_dir), Path(drive_chk_dir)\n"
            "    def _worker():\n"
            "        while not stop_event.wait(interval_sec):\n"
            "            try:\n"
            "                copied = _sync_checkpoint_dir_once(src_dir, dst_dir, copy_lock=copy_lock)\n"
            "                if copied > 0:\n"
            "                    print(f'[Background Sync] Copied {copied} new checkpoint file(s) -> {dst_dir}', flush=True)\n"
            "            except Exception as exc:\n"
            "                print(f'[Background Sync] Warning: {type(exc).__name__}: {exc}', flush=True)\n"
            "    thread = threading.Thread(target=_worker, daemon=True, name='drive-chk-sync')\n"
            "    thread.start()\n"
            "    return stop_event, thread\n\n"
            "def sync_to_drive(repo_dir, drive_out, sync_master_cache=True):\n"
            "    \"\"\"Copy reports/models/checkpoints (and optionally master parquet) to Drive. Never raises.\"\"\"\n"
            "    repo_path, drive_root = Path(repo_dir), Path(drive_out)\n"
            "    try:\n"
            "        drive_root.mkdir(parents=True, exist_ok=True)\n"
            "        small_pairs = []\n"
            "        master_pairs = []\n"
            "        for stage in ('full', 'cross_hospital'):\n"
            "            for rel in (Path('reports') / stage, Path('models') / stage, Path('data_processed') / stage / 'checkpoints'):\n"
            "                src_dir = repo_path / rel\n"
            "                if src_dir.exists():\n"
            "                    for f in src_dir.rglob('*'):\n"
            "                        if f.is_file() and not f.name.endswith('.part'):\n"
            "                            small_pairs.append((f, drive_root / rel / f.relative_to(src_dir)))\n"
            "            manifest_rel = Path('data_processed') / stage / 'engineered_features.manifest.json'\n"
            "            if (repo_path / manifest_rel).is_file():\n"
            "                small_pairs.append((repo_path / manifest_rel, drive_root / manifest_rel))\n"
            "            if sync_master_cache:\n"
            "                master_rel = Path('data_processed') / stage / 'engineered_features.parquet'\n"
            "                if (repo_path / master_rel).is_file():\n"
            "                    master_pairs.append((repo_path / master_rel, drive_root / master_rel))\n"
            "        final_rep_src = repo_path / 'reports' / 'final'\n"
            "        if final_rep_src.exists():\n"
            "            for f in final_rep_src.rglob('*'):\n"
            "                if f.is_file() and not f.name.endswith('.part'):\n"
            "                    small_pairs.append((f, drive_root / 'reports' / 'final' / f.relative_to(final_rep_src)))\n"
            "        small_todo = [(s, d) for s, d in small_pairs if _needs_copy(s, d)]\n"
            "        small_need = sum(s.stat().st_size for s, _ in small_todo)\n"
            "        try:\n"
            "            free = shutil.disk_usage(drive_root).free\n"
            "        except OSError:\n"
            "            free = None\n"
            "        if free is not None and small_need * 1.05 + 25 * 1024**2 > free:\n"
            "            print(f'WARNING: Drive free={free/1024**3:.2f} GB is insufficient for {small_need/1024**3:.2f} GB of reports/checkpoints - sync skipped.')\n"
            "            return False\n"
            "        failed = []\n"
            "        copied_count = 0\n"
            "        for s, d in small_todo:\n"
            "            try:\n"
            "                safe_copy(s, d)\n"
            "                copied_count += 1\n"
            "            except Exception as exc:\n"
            "                failed.append((s.name, f'{type(exc).__name__}: {exc}'))\n"
            "        master_todo = [(s, d) for s, d in master_pairs if _needs_copy(s, d)]\n"
            "        master_need = sum(s.stat().st_size for s, _ in master_todo)\n"
            "        if master_todo:\n"
            "            try:\n"
            "                free_after = shutil.disk_usage(drive_root).free\n"
            "            except OSError:\n"
            "                free_after = free\n"
            "            if free_after is not None and master_need * 1.05 + 50 * 1024**2 > free_after:\n"
            "                print(f'WARNING: Skipping master parquet sync ({master_need/1024**3:.2f} GB needed, {free_after/1024**3:.2f} GB free on Drive). Checkpoints/reports were synced.')\n"
            "            else:\n"
            "                for s, d in master_todo:\n"
            "                    try:\n"
            "                        safe_copy(s, d)\n"
            "                        copied_count += 1\n"
            "                    except Exception as exc:\n"
            "                        failed.append((s.name, f'{type(exc).__name__}: {exc}'))\n"
            "        print(f'Drive sync complete: {copied_count} copied/updated, {len(failed)} failed (trial outputs excluded).')\n"
            "        return not failed\n"
            "    except Exception as exc:\n"
            "        print(f'WARNING: Drive sync failed: {type(exc).__name__}: {exc}')\n"
            "        return False",
        ),
        (
            "ct-04-setup-md",
            "markdown",
            "## Step 4: Clone Repository, Install Dependencies & Run Unit Tests\n"
            "Clones `REPO_URL` (reading `GITHUB_TOKEN` from Colab Secrets if private, then clearing the token from `.git/config`), installs `requirements.txt` via `sys.executable -m pip`, checks core package version changes, and runs `tests/test_features.py`.\n\n"
            "**Fail-fast gate:** right after checkout, a version gate verifies that GitHub contains the Part 1 changes. If not, the cell stops immediately before installing or running tests.",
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
            "_script_text = (repo_path / 'scripts' / 'train_baseline.py').read_text(encoding='utf-8')\n"
            "_required_markers = [\n"
            "    '--xgb_device', '--processed_dir', '--reports_dir', '--figures_dir', '--models_dir',\n"
            "    '--seed', '--expected_counts', '--allow_single_class_fallback', '--splits_path',\n"
            "    '--xgb_max_train_rows', '--lr_max_train_rows',\n"
            "    'build_cache_manifest', 'validate_cache_manifest', 'validate_dataset_counts',\n"
            "    'compute_features_code_hash', 'subsample_keep_all_positives', 'save_split_predictions',\n"
            "    'ParquetRowGroupDataIter', 'estimate_training_ram_mb',\n"
            "]\n"
            "_missing = [m for m in _required_markers if m not in _script_text]\n"
            "if not (repo_path / 'src' / 'utils' / 'config.py').exists():\n"
            "    _missing.append('src/utils/config.py')\n"
            "if _missing:\n"
            "    raise RuntimeError(\n"
            "        'STOP: the code Colab checked out from GitHub is OUT OF DATE.\\n'\n"
            "        f'  Checked-out commit: {commit_res.stdout.strip()}\\n'\n"
            "        f'  Missing markers   : {_missing}\\n'\n"
            "        'Push your latest local commits to GitHub and re-run Step 4.'\n"
            "    )\n"
            "print('Code version gate passed: GitHub contains the latest Part 1 changes.')\n\n"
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
            "    '--splits_path',\n"
            "    '--xgb_max_train_rows',\n"
            "    '--lr_max_train_rows',\n"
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
            "## Step 7: Restore Manifest-Verified Checkpoints & Master Cache from Google Drive\n"
            "Restores Drive checkpoints (manifest first via `safe_copy`) and master feature cache for `full` and `cross_hospital` "
            "only when their manifest matches `CHUNK_SIZE`, `SEED`, input files, feature config, and `src/features/*.py`; incompatible caches are skipped cleanly.",
        ),
        (
            "ct-07-restore-code",
            "code",
            "from pathlib import Path\n\n"
            "def restore_drive_checkpoints():\n"
            "    from src.utils.config import load_config\n"
            "    from scripts.train_baseline import (\n"
            "        build_cache_manifest,\n"
            "        compute_feature_config_hash,\n"
            "        discover_patient_files,\n"
            "        get_git_commit,\n"
            "        validate_cache_manifest,\n"
            "        validate_dataset_counts,\n"
            "    )\n"
            "    cfg = load_config(Path(REPO_DIR) / 'configs' / 'base.yaml')\n"
            "    eval_cfg = cfg['evaluation']\n"
            "    feat_hash = compute_feature_config_hash(\n"
            "        cfg['features'],\n"
            "        id_col=eval_cfg.get('id_column', 'patient_id'),\n"
            "        time_col=eval_cfg.get('time_column', 'ICULOS'),\n"
            "        target_col=eval_cfg.get('target_column', 'SepsisLabel'),\n"
            "    )\n"
            "    data_sources = [\n"
            "        Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setA',\n"
            "        Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setB',\n"
            "    ]\n"
            "    all_files = discover_patient_files(data_sources)\n"
            "    counts = validate_dataset_counts(all_files, expected_counts={'training_setA': EXPECTED_A, 'training_setB': EXPECTED_B})\n"
            "    expected_manifest = build_cache_manifest(\n"
            "        all_files=all_files,\n"
            "        counts=counts,\n"
            "        chunk_size=CHUNK_SIZE,\n"
            "        seed=SEED,\n"
            "        max_files=None,\n"
            "        feature_config_hash=feat_hash,\n"
            "        code_version=str(cfg.get('project', {}).get('version', '1.0.0')),\n"
            "        git_commit=get_git_commit(),\n"
            "    )\n"
            "    for stage in ('full', 'cross_hospital'):\n"
            "        drive_stage = Path(DRIVE_OUT) / 'data_processed' / stage\n"
            "        local_stage = Path(REPO_DIR) / 'data_processed' / stage\n"
            "        drive_chk = drive_stage / 'checkpoints'\n"
            "        local_chk = local_stage / 'checkpoints'\n"
            "        if drive_chk.exists():\n"
            "            try:\n"
            "                validate_cache_manifest(drive_chk / 'manifest.json', expected_manifest, f'Drive {stage} checkpoints')\n"
            "                local_chk.mkdir(parents=True, exist_ok=True)\n"
            "                files = [p for p in drive_chk.glob('*') if p.is_file() and not p.name.endswith('.part')]\n"
            "                files.sort(key=lambda p: (p.name != 'manifest.json', p.name))\n"
            "                restored = 0\n"
            "                for src_file in files:\n"
            "                    dst_file = local_chk / src_file.name\n"
            "                    if _needs_copy(src_file, dst_file):\n"
            "                        safe_copy(src_file, dst_file)\n"
            "                        restored += 1\n"
            "                print(f'[{stage}] Restored {restored} verified checkpoint files from {drive_chk}.')\n"
            "            except Exception as exc:\n"
            "                print(f'[{stage}] Skipping Drive checkpoint restore: {exc}')\n"
            "        else:\n"
            "            print(f'[{stage}] No Drive checkpoints found at {drive_chk}.')\n\n"
            "        drive_master = drive_stage / 'engineered_features.parquet'\n"
            "        drive_master_manifest = drive_stage / 'engineered_features.manifest.json'\n"
            "        if drive_master.is_file() and drive_master_manifest.is_file():\n"
            "            try:\n"
            "                validate_cache_manifest(drive_master_manifest, expected_manifest, f'Drive {stage} master cache')\n"
            "                local_master = local_stage / 'engineered_features.parquet'\n"
            "                local_master_manifest = local_stage / 'engineered_features.manifest.json'\n"
            "                if _needs_copy(drive_master_manifest, local_master_manifest):\n"
            "                    safe_copy(drive_master_manifest, local_master_manifest)\n"
            "                if _needs_copy(drive_master, local_master):\n"
            "                    safe_copy(drive_master, local_master)\n"
            "                    print(f'[{stage}] Restored verified master feature cache -> {local_master}')\n"
            "            except Exception as exc:\n"
            "                print(f'[{stage}] Skipping Drive master cache restore: {exc}')\n\n"
            "try:\n"
            "    restore_drive_checkpoints()\n"
            "except Exception as exc:\n"
            "    print(f'WARNING: checkpoint restore skipped ({type(exc).__name__}: {exc}).')\n"
            "    print('This is safe: the run recomputes any missing chunks.')",
        ),
        (
            "ct-07b-cache-check-md",
            "markdown",
            "## Step 7b: Cache & Google Drive Space Check\n"
            "Inspects the local master feature cache (`full/engineered_features.parquet`), local chunk count, whether the cache is already backed up on Google Drive, and available Drive space.",
        ),
        (
            "ct-07b-cache-check-code",
            "code",
            "import shutil\n"
            "from pathlib import Path\n\n"
            "for stage in ('full', 'cross_hospital'):\n"
            "    local_stage = Path(REPO_DIR) / 'data_processed' / stage\n"
            "    drive_stage = Path(DRIVE_OUT) / 'data_processed' / stage\n"
            "    local_master = local_stage / 'engineered_features.parquet'\n"
            "    drive_master = drive_stage / 'engineered_features.parquet'\n"
            "    local_chunks = len(list((local_stage / 'checkpoints').glob('chunk_*.parquet'))) if (local_stage / 'checkpoints').exists() else 0\n"
            "    drive_chunks = len(list((drive_stage / 'checkpoints').glob('chunk_*.parquet'))) if (drive_stage / 'checkpoints').exists() else 0\n"
            "    local_sz = f'{local_master.stat().st_size / 1024**2:.1f} MB' if local_master.is_file() else 'missing'\n"
            "    drive_sz = f'{drive_master.stat().st_size / 1024**2:.1f} MB' if drive_master.is_file() else 'missing'\n"
            "    print(f'[{stage}] Local master cache: {local_sz} (chunks={local_chunks}) | Drive master cache: {drive_sz} (chunks={drive_chunks})')\n\n"
            "drive_root = Path(DRIVE_OUT)\n"
            "drive_root.mkdir(parents=True, exist_ok=True)\n"
            "free_gb = shutil.disk_usage(drive_root).free / (1024 ** 3)\n"
            "print(f'Google Drive free space at {drive_root}: {free_gb:.2f} GB')",
        ),
        (
            "ct-08-trial-md",
            "markdown",
            "## Step 8: Trial Run (`MAX_FILES = 2000`, Isolated Local Dirs)\n"
            "Verifies ingestion, feature extraction, uncapped GPU XGBoost (`QuantileDMatrix`), prediction/split export, and plotting on `MAX_FILES` patients using dedicated `trial` directories.",
        ),
        (
            "ct-08-trial-code",
            "code",
            "import sys\n"
            "import time\n"
            "from pathlib import Path\n\n"
            "if RUN_MODE in ('trial', 'all'):\n"
            "    print_ram_status('Trial Run')\n"
            "    t0 = time.perf_counter()\n"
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
            "    if XGB_MAX_TRAIN_ROWS is not None:\n"
            "        cmd.extend(['--xgb_max_train_rows', str(XGB_MAX_TRAIN_ROWS)])\n"
            "    run_streaming(cmd, cwd=REPO_DIR)\n"
            "    elapsed = time.perf_counter() - t0\n"
            "    print(f'[Trial Run] Wall-clock elapsed: {elapsed:.1f}s ({elapsed / 60.0:.2f} min)')\n"
            "else:\n"
            "    print(f'Skipping trial run because RUN_MODE={RUN_MODE!r}.')",
        ),
        (
            "ct-09-full-md",
            "markdown",
            "## Step 9: Full Cohort Benchmark (Set A + Set B)\n"
            "Runs on all patients using dedicated `full` directories with strict validation, exports `splits.json` + `predictions_*.parquet`, runs background checkpoint sync to Drive every ~5 min, and syncs all artifacts on exit.",
        ),
        (
            "ct-09-full-code",
            "code",
            "import sys\n"
            "import time\n"
            "from pathlib import Path\n\n"
            "if RUN_MODE in ('full', 'full_and_cross', 'all'):\n"
            "    print_ram_status('Full Cohort')\n"
            "    t0 = time.perf_counter()\n"
            "    full_proc = Path(REPO_DIR) / 'data_processed' / 'full'\n"
            "    full_chk = full_proc / 'checkpoints'\n"
            "    full_master = full_proc / 'engineered_features.parquet'\n"
            "    full_rep = Path(REPO_DIR) / 'reports' / 'full'\n"
            "    full_fig = full_rep / 'figures'\n"
            "    full_mod = Path(REPO_DIR) / 'models' / 'full'\n"
            "    drive_full_chk = Path(DRIVE_OUT) / 'data_processed' / 'full' / 'checkpoints'\n"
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
            "    if XGB_MAX_TRAIN_ROWS is not None:\n"
            "        cmd.extend(['--xgb_max_train_rows', str(XGB_MAX_TRAIN_ROWS)])\n"
            "    stop_sync, sync_thread = start_background_checkpoint_sync(\n"
            "        full_chk, drive_full_chk, interval_sec=BACKGROUND_SYNC_INTERVAL_SEC\n"
            "    )\n"
            "    try:\n"
            "        run_streaming(cmd, cwd=REPO_DIR)\n"
            "    finally:\n"
            "        stop_sync.set()\n"
            "        sync_thread.join(timeout=30)\n"
            "        sync_to_drive(REPO_DIR, DRIVE_OUT, sync_master_cache=SYNC_MASTER_CACHE)\n"
            "        elapsed = time.perf_counter() - t0\n"
            "        print(f'[Full Cohort] Wall-clock elapsed: {elapsed:.1f}s ({elapsed / 60.0:.2f} min)')\n"
            "else:\n"
            "    print(f'Skipping full run because RUN_MODE={RUN_MODE!r}.')",
        ),
        (
            "ct-10-cross-md",
            "markdown",
            "## Step 10: Cross-Hospital Domain Transfer (Set A -> Set B)\n"
            "Trains strictly on `training_setA` and evaluates on `training_setB`. Reuses the `full` master feature cache **only if its manifest matches**; runs background checkpoint sync and syncs outputs to Drive in `finally:`.",
        ),
        (
            "ct-10-cross-code",
            "code",
            "import sys\n"
            "import time\n"
            "from pathlib import Path\n\n"
            "if RUN_MODE in ('cross_hospital', 'full_and_cross', 'all'):\n"
            "    print_ram_status('Cross-Hospital')\n"
            "    t0 = time.perf_counter()\n"
            "    cross_proc = Path(REPO_DIR) / 'data_processed' / 'cross_hospital'\n"
            "    cross_chk = cross_proc / 'checkpoints'\n"
            "    cross_master = cross_proc / 'engineered_features.parquet'\n"
            "    full_master = Path(REPO_DIR) / 'data_processed' / 'full' / 'engineered_features.parquet'\n\n"
            "    if full_master.exists():\n"
            "        try:\n"
            "            from src.utils.config import load_config\n"
            "            from scripts.train_baseline import (\n"
            "                build_cache_manifest,\n"
            "                compute_feature_config_hash,\n"
            "                discover_patient_files,\n"
            "                get_git_commit,\n"
            "                validate_cache_manifest,\n"
            "                validate_dataset_counts,\n"
            "            )\n"
            "            cfg = load_config(Path(REPO_DIR) / 'configs' / 'base.yaml')\n"
            "            eval_cfg = cfg['evaluation']\n"
            "            feat_hash = compute_feature_config_hash(\n"
            "                cfg['features'],\n"
            "                id_col=eval_cfg.get('id_column', 'patient_id'),\n"
            "                time_col=eval_cfg.get('time_column', 'ICULOS'),\n"
            "                target_col=eval_cfg.get('target_column', 'SepsisLabel'),\n"
            "            )\n"
            "            all_files = discover_patient_files([\n"
            "                Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setA',\n"
            "                Path(REPO_DIR) / 'data' / 'physionet_2019' / 'training_setB',\n"
            "            ])\n"
            "            counts = validate_dataset_counts(all_files, expected_counts={'training_setA': EXPECTED_A, 'training_setB': EXPECTED_B})\n"
            "            expected_manifest = build_cache_manifest(\n"
            "                all_files=all_files,\n"
            "                counts=counts,\n"
            "                chunk_size=CHUNK_SIZE,\n"
            "                seed=SEED,\n"
            "                max_files=None,\n"
            "                feature_config_hash=feat_hash,\n"
            "                code_version=str(cfg.get('project', {}).get('version', '1.0.0')),\n"
            "                git_commit=get_git_commit(),\n"
            "            )\n"
            "            validate_cache_manifest(full_master.with_suffix('.manifest.json'), expected_manifest, 'Full master cache')\n"
            "            cross_master = full_master\n"
            "            print(f'Reusing verified full-run master feature cache: {cross_master}')\n"
            "        except Exception as exc:\n"
            "            print(f'Full master cache not reused ({type(exc).__name__}: {exc}); using {cross_master}')\n\n"
            "    cross_rep = Path(REPO_DIR) / 'reports' / 'cross_hospital'\n"
            "    cross_fig = cross_rep / 'figures'\n"
            "    cross_mod = Path(REPO_DIR) / 'models' / 'cross_hospital'\n"
            "    drive_cross_chk = Path(DRIVE_OUT) / 'data_processed' / 'cross_hospital' / 'checkpoints'\n"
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
            "    if XGB_MAX_TRAIN_ROWS is not None:\n"
            "        cmd.extend(['--xgb_max_train_rows', str(XGB_MAX_TRAIN_ROWS)])\n"
            "    stop_sync, sync_thread = start_background_checkpoint_sync(\n"
            "        cross_chk, drive_cross_chk, interval_sec=BACKGROUND_SYNC_INTERVAL_SEC\n"
            "    )\n"
            "    try:\n"
            "        run_streaming(cmd, cwd=REPO_DIR)\n"
            "    finally:\n"
            "        stop_sync.set()\n"
            "        sync_thread.join(timeout=30)\n"
            "        sync_to_drive(REPO_DIR, DRIVE_OUT, sync_master_cache=SYNC_MASTER_CACHE)\n"
            "        elapsed = time.perf_counter() - t0\n"
            "        print(f'[Cross-Hospital] Wall-clock elapsed: {elapsed:.1f}s ({elapsed / 60.0:.2f} min)')\n"
            "else:\n"
            "    print(f'Skipping cross-hospital run because RUN_MODE={RUN_MODE!r}.')",
        ),
        (
            "ct-10b-part2-md",
            "markdown",
            "## Step 10b: Part 2 Tabular Suite (LightGBM, Optuna Tuning, Calibration/Ensemble, 5-Fold CV & Report)\n"
            "Runs when `RUN_MODE` is `'tune'`, `'cv'`, `'report'`, `'all_part2'`, or `'all'`. Reuses the verified `full` feature cache and `splits.json`, enforces `--tune_minutes`, and syncs outputs to Drive.",
        ),
        (
            "ct-10b-part2-code",
            "code",
            "import sys\n"
            "import time\n"
            "from pathlib import Path\n\n"
            "if RUN_MODE in ('tune', 'cv', 'report', 'all_part2', 'all'):\n"
            "    print_ram_status('Part 2 Tabular Suite')\n"
            "    t0 = time.perf_counter()\n"
            "    full_proc = Path(REPO_DIR) / 'data_processed' / 'full'\n"
            "    full_master = full_proc / 'engineered_features.parquet'\n"
            "    full_rep = Path(REPO_DIR) / 'reports' / 'full'\n"
            "    full_fig = full_rep / 'figures'\n"
            "    full_mod = Path(REPO_DIR) / 'models' / 'full'\n"
            "    cross_rep = Path(REPO_DIR) / 'reports' / 'cross_hospital'\n"
            "    final_rep = Path(REPO_DIR) / 'reports' / 'final'\n\n"
            "    try:\n"
            "        if RUN_MODE in ('tune', 'all_part2', 'all'):\n"
            "            cmd_lgb = [\n"
            "                sys.executable, 'scripts/train_tabular.py',\n"
            "                '--mode', 'lgbm',\n"
            "                '--processed_features', str(full_master),\n"
            "                '--splits_path', str(full_rep / 'splits.json'),\n"
            "                '--reports_dir', str(full_rep),\n"
            "                '--figures_dir', str(full_fig),\n"
            "                '--models_dir', str(full_mod),\n"
            "                '--xgb_device', XGB_DEVICE,\n"
            "                '--seed', str(SEED),\n"
            "            ]\n"
            "            run_streaming(cmd_lgb, cwd=REPO_DIR)\n\n"
            "            cmd_tune = [\n"
            "                sys.executable, 'scripts/train_tabular.py',\n"
            "                '--mode', 'tune',\n"
            "                '--processed_features', str(full_master),\n"
            "                '--splits_path', str(full_rep / 'splits.json'),\n"
            "                '--reports_dir', str(full_rep),\n"
            "                '--figures_dir', str(full_fig),\n"
            "                '--models_dir', str(full_mod),\n"
            "                '--xgb_device', XGB_DEVICE,\n"
            "                '--n_trials', str(N_TRIALS),\n"
            "                '--tune_minutes', str(TUNE_MINUTES),\n"
            "                '--seed', str(SEED),\n"
            "            ]\n"
            "            if XGB_MAX_TRAIN_ROWS is not None:\n"
            "                cmd_tune.extend(['--xgb_max_train_rows', str(XGB_MAX_TRAIN_ROWS)])\n"
            "            run_streaming(cmd_tune, cwd=REPO_DIR)\n\n"
            "            cmd_cal = [\n"
            "                sys.executable, 'scripts/train_tabular.py',\n"
            "                '--mode', 'calibrate',\n"
            "                '--reports_dir', str(full_rep),\n"
            "                '--figures_dir', str(full_fig),\n"
            "            ]\n"
            "            run_streaming(cmd_cal, cwd=REPO_DIR)\n\n"
            "        if RUN_MODE in ('cv', 'all_part2', 'all'):\n"
            "            cmd_cv = [\n"
            "                sys.executable, 'scripts/train_tabular.py',\n"
            "                '--mode', 'cv',\n"
            "                '--processed_features', str(full_master),\n"
            "                '--reports_dir', str(full_rep),\n"
            "                '--xgb_device', XGB_DEVICE,\n"
            "                '--n_folds', str(N_FOLDS),\n"
            "                '--seed', str(SEED),\n"
            "            ]\n"
            "            if XGB_MAX_TRAIN_ROWS is not None:\n"
            "                cmd_cv.extend(['--xgb_max_train_rows', str(XGB_MAX_TRAIN_ROWS)])\n"
            "            run_streaming(cmd_cv, cwd=REPO_DIR)\n\n"
            "        if RUN_MODE in ('report', 'tune', 'cv', 'all_part2', 'all'):\n"
            "            if (full_rep / 'splits.json').exists():\n"
            "                cmd_exp = [\n"
            "                    sys.executable, 'scripts/evaluate_explain.py',\n"
            "                    '--parquet_path', str(full_master),\n"
            "                    '--splits_path', str(full_rep / 'splits.json'),\n"
            "                    '--models_dir', str(full_mod),\n"
            "                    '--reports_dir', str(full_rep),\n"
            "                    '--figures_dir', str(full_fig),\n"
            "                    '--seed', str(SEED),\n"
            "                ]\n"
            "                run_streaming(cmd_exp, cwd=REPO_DIR)\n\n"
            "            cmd_rep = [\n"
            "                sys.executable, 'scripts/make_final_report.py',\n"
            "                '--full_reports_dir', str(full_rep),\n"
            "                '--cross_reports_dir', str(cross_rep),\n"
            "                '--output_dir', str(final_rep),\n"
            "            ]\n"
            "            run_streaming(cmd_rep, cwd=REPO_DIR)\n"
            "    finally:\n"
            "        sync_to_drive(REPO_DIR, DRIVE_OUT, sync_master_cache=SYNC_MASTER_CACHE)\n"
            "        elapsed = time.perf_counter() - t0\n"
            "        print(f'[Part 2 Tabular] Wall-clock elapsed: {elapsed:.1f}s ({elapsed / 60.0:.2f} min)')\n"
            "else:\n"
            "    print(f'Skipping Part 2 stages because RUN_MODE={RUN_MODE!r}.')",
        ),
        (
            "ct-11-results-md",
            "markdown",
            "## Step 11: Results Display (Tables, Sanity Checks, Raw JSON & 300 DPI Figures)\n"
            "Loads `baseline_metrics.json`, `baseline_metrics.md`, `splits.json`, and prediction parquets for completed stages, flags leakage or small-sample warnings, and renders figures inline.",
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
            "    'AUPRC', 'AUPRC_lift_x', 'AUROC', 'PhysioNet_Utility',\n"
            "    'Approx_Row_Utility', 'threshold', 'threshold_source',\n"
            "    'train_rows_used', 'subsampled', 'peak_rss_mb',\n"
            "]\n\n"
            "for extra_name in ('tabular_evaluation.json', 'cv_5fold_results.json', 'lead_time_metrics.json', 'shap_summary.json'):\n"
            "    ep = Path(REPO_DIR) / 'reports' / 'full' / extra_name\n"
            "    if ep.exists():\n"
            "        print(f'Found Part 2 artifact: {ep} ({ep.stat().st_size:,} bytes)')\n"
            "final_md = Path(REPO_DIR) / 'reports' / 'final' / 'FINAL_REPORT.md'\n"
            "if final_md.exists():\n"
            "    print(f'Found Final Report: {final_md}')\n\n"
            "def metrics_to_frame(data):\n"
            "    \"\"\"Normalize baseline_metrics.json whether list, wrapped dict, or per-model dict.\"\"\"\n"
            "    if isinstance(data, dict):\n"
            "        for key in ('models', 'results', 'metrics'):\n"
            "            if isinstance(data.get(key), (list, dict)):\n"
            "                data = data[key]\n"
            "                break\n"
            "    if isinstance(data, dict):\n"
            "        nested = {k: v for k, v in data.items() if isinstance(v, dict)}\n"
            "        rows = [{'model_name': v.get('model_name', k), **v} for k, v in nested.items()] if nested else [data]\n"
            "    else:\n"
            "        rows = list(data)\n"
            "    df = pd.json_normalize(rows)\n"
            "    conf = [c for c in ('TP', 'FP', 'TN', 'FN') if c in df.columns]\n"
            "    if len(conf) == 4:\n"
            "        if 'test_rows' not in df.columns:\n"
            "            df['test_rows'] = df[conf].sum(axis=1)\n"
            "        if 'test_positives' not in df.columns:\n"
            "            df['test_positives'] = df['TP'] + df['FN']\n"
            "    if {'AUPRC', 'prevalence'} <= set(df.columns):\n"
            "        df['AUPRC_lift_x'] = (df['AUPRC'] / df['prevalence'].where(df['prevalence'] > 0)).round(2)\n"
            "    return df\n\n"
            "def sanity_warnings(df, stage_name):\n"
            "    for _, r in df.iterrows():\n"
            "        name = r.get('model_name', '?')\n"
            "        if 'AUROC' in r and 'AUPRC' in r and (r['AUROC'] >= 0.99 or r['AUPRC'] >= 0.99):\n"
            "            print(f'  WARNING [{name}]: near-perfect score on clinical data usually indicates leakage or tiny test set.')\n"
            "        if stage_name != 'Trial Run' and 'test_rows' in r and 'test_positives' in r and (r['test_rows'] < 5000 or r['test_positives'] < 100):\n"
            "            print(f\"  WARNING [{name}]: test set is small ({int(r['test_rows'])} rows, {int(r['test_positives'])} positives).\")\n"
            "        if r.get('subsampled') is True:\n"
            "            print(f\"  NOTE [{name}]: trained on subsampled rows (train_rows_used={int(r.get('train_rows_used', 0)):,}).\")\n"
            "        if stage_name != 'Trial Run':\n"
            "            src = r.get('threshold_source', None)\n"
            "            if src is None or (isinstance(src, float) and pd.isna(src)) or str(src).startswith('default'):\n"
            "                print(f'  WARNING [{name}]: threshold_source is {src!r}; expected validation-derived threshold.')\n\n"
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
            "    df = metrics_to_frame(json.loads(raw_text))\n"
            "    cols = [c for c in DISPLAY_COLS if c in df.columns]\n"
            "    display(df[cols].round(4) if cols else df)\n"
            "    sanity_warnings(df, title)\n"
            "    saved_artifacts = sorted(p.name for p in report_dir.glob('*') if p.is_file())\n"
            "    print('Saved report artifacts:', saved_artifacts)\n"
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
            "- **Step 4 stops with 'OUT OF DATE'**: push your latest commits from your computer (`git add -A`, verify `dataset/` and `data/` are excluded, `git commit`, `git push origin main`), then re-run Step 4.\n"
            "- **Out of RAM / lowering `CHUNK_SIZE`**: If you change `CHUNK_SIZE` (e.g., from `500` to `250`), you **must delete that stage's `checkpoints/` folder** (or pass `--force_recompute`) because `manifest.json` refuses to mix chunks generated with different chunk sizes.\n"
            "- **Restart runtime after `pip install`**: If Step 4 warns that core binaries changed during `pip install`, click **Runtime -> Restart session** and re-run from Step 1.\n"
            "- **CUDA not found / `nvidia-smi` fails**: Switch to **Runtime -> Change runtime type -> T4 GPU** and re-run Step 1.\n"
            "- **Google Drive I/O or space**: Keep `DRIVE_ZIP` as a single `archive.zip` so Step 6 copies one file to `/content`. If Drive lacks space for `engineered_features.parquet`, `sync_to_drive()` logs a warning, skips the master parquet, and still syncs checkpoints/reports/models.\n"
            "- **Colab disconnect mid-run**: Re-run Steps 1–7. Step 7 restores Drive checkpoints whose `manifest.json` matches your current config (ignoring git commit changes), and Step 9/10 resumes from the last synced chunk.",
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
