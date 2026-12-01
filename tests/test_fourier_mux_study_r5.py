#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unittest integration hook for the pure-Q Fourier-Mux & SU(2) loop study."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
STUDY_DIR = REPO_ROOT / "studies" / "fourier-mux-holosphere-v5"


class TestFourierMuxStudyR5(unittest.TestCase):
    def test_01_verifier_3mode_isolated_bit_identical(self) -> None:
        script = str(STUDY_DIR / "verify_s164_fourier_mux_loop.py")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        digests = []
        for flags in (["-I", "-B"], ["-I", "-O", "-B"], ["-I", "-B", "-W", "error"]):
            proc = subprocess.run(
                [sys.executable, *flags, script, "--check", "--json"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            digests.append(hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest())
        self.assertEqual(len(set(digests)), 1)

    def test_02_r5_suite_passes(self) -> None:
        script = str(STUDY_DIR / "test_s164_fourier_mux_loop_r5.py")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-I", "-B", script],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
