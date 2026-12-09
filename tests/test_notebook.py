"""
tests/test_notebook.py
================================================================================
Automated verification suite for notebooks/caretrajectory_colab.ipynb and
scripts/build_colab_notebook.py.
================================================================================
"""

import ast
from pathlib import Path
import re
import subprocess
import sys
import unittest

import nbformat

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.build_colab_notebook import DEFAULT_OUT_PATH, render_notebook_text


class TestColabNotebook(unittest.TestCase):
    """Validates notebook structure, AST, CLI flags, isolation, hygiene, and generator sync."""

    @classmethod
    def setUpClass(cls):
        cls.nb_path = DEFAULT_OUT_PATH
        cls.nb_text = cls.nb_path.read_text(encoding="utf-8")
        cls.nb = nbformat.reads(cls.nb_text, as_version=4)

    def test_nbformat_valid_4_5_with_unique_ids(self):
        self.assertEqual(self.nb["nbformat"], 4)
        self.assertEqual(self.nb["nbformat_minor"], 5)
        nbformat.validate(self.nb)

        ids = [c.get("id") for c in self.nb["cells"]]
        self.assertTrue(all(isinstance(cid, str) and len(cid) > 0 for cid in ids))
        self.assertEqual(len(ids), len(set(ids)), "Cell IDs must be unique.")

    def test_every_code_cell_parses_with_ast(self):
        for cell in self.nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            lines = [
                line
                for line in cell["source"].splitlines()
                if not line.lstrip().startswith(("!", "%"))
            ]
            cleaned = "\n".join(lines)
            try:
                ast.parse(cleaned)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in cell {cell.get('id')}: {exc}")

    def test_all_notebook_flags_exist_in_train_baseline_argparse(self):
        help_res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "train_baseline.py"), "--help"],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=True,
        )
        available_flags = set(re.findall(r"--[a-zA-Z0-9_-]+", help_res.stdout))

        # Check all flags passed to train_baseline.py or listed in preflight
        stage_cells = [
            c["source"]
            for c in self.nb["cells"]
            if c.get("id") in {
                "ct-05-preflight-code",
                "ct-08-trial-code",
                "ct-09-full-code",
                "ct-10-cross-code",
            }
        ]
        used_flags = set()
        for src in stage_cells:
            used_flags.update(re.findall(r"--[a-zA-Z0-9_-]+", src))

        missing = used_flags - available_flags
        self.assertEqual(missing, set(), f"Flags missing from train_baseline.py: {missing}")

    def test_stage_isolation_distinct_processed_and_checkpoint_dirs(self):
        by_id = {c["id"]: c["source"] for c in self.nb["cells"]}
        trial_src = by_id["ct-08-trial-code"]
        full_src = by_id["ct-09-full-code"]
        cross_src = by_id["ct-10-cross-code"]

        self.assertIn("'data_processed' / 'trial'", trial_src)
        self.assertIn("trial_chk = trial_proc / 'checkpoints'", trial_src)
        self.assertIn("'data_processed' / 'full'", full_src)
        self.assertIn("full_chk = full_proc / 'checkpoints'", full_src)
        self.assertIn("'data_processed' / 'cross_hospital'", cross_src)
        self.assertIn("cross_chk = cross_proc / 'checkpoints'", cross_src)

    def test_no_tokens_lockfile_install_or_windows_paths(self):
        full_text = "\n".join(c["source"] for c in self.nb["cells"])
        code_text = "\n".join(c["source"] for c in self.nb["cells"] if c["cell_type"] == "code")

        for pattern in [r"ghp_[A-Za-z0-9]{10,}", r"github_pat_[A-Za-z0-9_]{10,}", r"AIza[0-9A-Za-z_-]{10,}"]:
            self.assertIsNone(re.search(pattern, full_text), f"Found token-like pattern {pattern}")

        # Must install requirements.txt, never requirements.lock.txt
        self.assertIn("requirements.txt", code_text)
        self.assertNotIn("pip install -q -r requirements.lock.txt", code_text)
        self.assertNotIn("requirements.lock.txt", code_text)

        # Must contain zero hardcoded Windows paths or local user paths
        for bad in ["C:\\", "C:/", "Users\\PMLS", "Users/PMLS", "Desktop\\ML Project", "Desktop/ML Project"]:
            self.assertNotIn(bad, full_text, f"Found hardcoded local/Windows path {bad!r}")

        # Default RUN_MODE must never be 'all' (uses 'full_and_cross' or 'trial')
        config_src = {c["id"]: c["source"] for c in self.nb["cells"]}["ct-02-config-code"]
        self.assertIn("RUN_MODE = 'full_and_cross'", config_src)
        self.assertNotIn("RUN_MODE = 'all'", config_src)

    def test_committed_notebook_matches_generator(self):
        expected_text = render_notebook_text()
        self.assertEqual(
            self.nb_text,
            expected_text,
            "notebooks/caretrajectory_colab.ipynb is out of sync with scripts/build_colab_notebook.py",
        )


if __name__ == "__main__":
    unittest.main()
