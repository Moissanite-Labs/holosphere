#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unittest integration hook for Track S131 rational Cayley spherical steering study."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
STUDY_DIR = REPO_ROOT / "studies" / "rational-cayley-steering-s131"


class TestRationalCayleySteeringS131R5(unittest.TestCase):
    def test_01_oracle_and_bench_3mode_isolated_bit_identical(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cmds = (
            [str(STUDY_DIR / "verify_s131_cayley_steering.py"), "--check", str(STUDY_DIR / "s131_cayley_steering_certificate.json")],
            [str(STUDY_DIR / "bench_s131_cayley_steering.py"), "--check", str(STUDY_DIR / "s131_cayley_steering_bench_results.json")],
            [str(STUDY_DIR / "bench_s131_cayley_steering.py"), "--selftest-stdlib"],
        )
        for cmd in cmds:
            digests: list[str] = []
            for flags in (["-I", "-B"], ["-I", "-O", "-B"], ["-I", "-B", "-W", "error"]):
                proc = subprocess.run(
                    [sys.executable, *flags, *cmd],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                digests.append(hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest())
            self.assertEqual(len(set(digests)), 1)

    def test_02_r5_suites_pass_3mode_isolated(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for name in ("test_s131_cayley_steering_r5.py", "test_bench_s131_r5.py"):
            script = str(STUDY_DIR / name)
            for flags in (["-I", "-B"], ["-I", "-O", "-B"], ["-I", "-B", "-W", "error"]):
                proc = subprocess.run(
                    [sys.executable, *flags, script],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
