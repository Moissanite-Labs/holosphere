#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU Unit, C++17 Reference, R4 3-Mode -I Parity, & Negative-Control Suite for SiliSphere-2.0 (HoloSphere-V6 15M)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
V6_DIR = REPO_ROOT / "cuda" / "v6_silisphere"
RECEIPTS_DIR = REPO_ROOT / "receipts" / "v6_silisphere"

if str(V6_DIR) not in sys.path:
    sys.path.insert(0, str(V6_DIR))

import verify_silisphere_v2 as v6_ver  # noqa: E402


class TestSiliSphereV6CPU(unittest.TestCase):
    def test_01_pure_q_exact_provers(self) -> None:
        qh = v6_ver.prove_had16_3_d_h16_exact_q(v6_ver.D16_SIGN_MASK)
        qq = v6_ver.prove_two_sided_quat_hopf_exact_q()
        qm = v6_ver.prove_mesanet_2dca_exact_q()
        qi = v6_ver.prove_h2_h256_bent4_260_exact_q()
        qs = v6_ver.prove_secded72_exact_q()

        self.assertTrue(qh["q_had16_3_d_h16_ortho_exact"])
        self.assertEqual((qh["ek_max_crest_sq_num"], qh["ek_max_crest_sq_den"]), (4, 1))
        self.assertEqual(qh["walsh_max_crest_sq"], 1)
        self.assertTrue(qq["two_sided_pL_q_pR_inverse_exact"])
        self.assertTrue(qq["hopf_left_s1_fiber_invariant"])
        self.assertTrue(qq["sign_swap_trap_detected"])
        self.assertTrue(qm["dca_non_bypass_exact"])
        self.assertEqual(qm["mesanet_kappa_ceiling"], 1601)
        self.assertEqual(qi["unique_input_vectors"], 260)
        self.assertEqual(qi["max_offdiag_dot"], 0)
        self.assertEqual(qs["data_sec_healed"], 64)
        self.assertEqual(qs["ecc_sec_healed"], 8)
        self.assertEqual(qs["ded_pairs_detected"], 4)
        self.assertTrue(qs["odd_mbe_syn_gt_71_rejected"])

    def test_02_receipts_and_honest_gate_split(self) -> None:
        res = v6_ver.run_all_checks(REPO_ROOT)
        self.assertTrue(res["passed"])
        rc = res["receipts"]
        self.assertEqual(rc["ptxas_inference_kernels"], 17)
        self.assertEqual(rc["ptxas_train_ext_kernels"], 4)
        self.assertEqual(rc["ptxas_max_reg"], 40)
        self.assertEqual(rc["gates_passed"], 4)
        self.assertEqual(rc["gates_total"], 5)
        self.assertFalse(rc["overall_pass"])
        self.assertEqual(rc["decision"], "KILL_FALSIFIED")

    def test_03_cpp17_arena_reference_selftest(self) -> None:
        gxx = shutil.which("g++")
        self.assertIsNotNone(gxx, "g++ required for C++17 arena selftest")
        with tempfile.TemporaryDirectory(prefix="holosphere_v6_cpptest_") as td:
            src_cpp = Path(td) / "arena_selftest.cpp"
            out_bin = Path(td) / "silisphere_v2_cpu_test"
            src_cpp.write_text(
                '#include "silisphere_v2_arena.hpp"\nint main() { return silisphere_v2::run_arena_cpu_selftest(); }\n',
                encoding="utf-8",
            )
            cmd = [
                str(gxx),
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{V6_DIR}",
                str(src_cpp),
                "-lm",
                "-ldl",
                "-lpthread",
                "-o",
                str(out_bin),
            ]
            c_res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(c_res.returncode, 0, c_res.stderr)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            r_res = subprocess.run([str(out_bin)], capture_output=True, text=True, env=env, check=False)
            self.assertEqual(r_res.returncode, 0, r_res.stderr)

    def test_04_negative_controls_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="holosphere_v6_neg_") as td:
            tmp_root = Path(td)
            (tmp_root / "receipts" / "v6_silisphere").mkdir(parents=True)
            (tmp_root / "cuda" / "v6_silisphere").mkdir(parents=True)
            for fn in (
                "ptxas_zero_spill_receipt.json",
                "silisphere_v2_spec.json",
                "silisphere_v2_verdict.json",
                "verification_receipt.json",
                "silisphere_verification_receipt.json",
            ):
                shutil.copy2(RECEIPTS_DIR / fn, tmp_root / "receipts" / "v6_silisphere" / fn)
            for fn in ("modeling_silisphere_v2.py", "run_silisphere2_inference.py"):
                shutil.copy2(V6_DIR / fn, tmp_root / "cuda" / "v6_silisphere" / fn)

            # Mutate verdict overall_pass -> true must fail closed
            v_path = tmp_root / "receipts" / "v6_silisphere" / "silisphere_v2_verdict.json"
            v_obj: Dict[str, Any] = json.loads(v_path.read_text(encoding="utf-8"))
            bad_v = copy.deepcopy(v_obj)
            bad_v["overall_pass"] = True
            v_path.write_text(json.dumps(bad_v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(v6_ver.SiliSphereV2VerifyError, "HONEST_OVERALL_FAIL"):
                v6_ver.verify_receipts(tmp_root)

            # Restore valid verdict, mutate ptxas spill -> must fail closed
            v_path.write_text(json.dumps(v_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            p_path = tmp_root / "receipts" / "v6_silisphere" / "ptxas_zero_spill_receipt.json"
            bad_p = json.loads(p_path.read_text(encoding="utf-8"))
            bad_p["bench"]["max_spill_bytes"] = 4
            p_path.write_text(json.dumps(bad_p, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(v6_ver.SiliSphereV2VerifyError, "PTXAS_SPILL"):
                v6_ver.verify_receipts(tmp_root)

    def test_05_3mode_isolated_bit_identical(self) -> None:
        script = str(V6_DIR / "verify_silisphere_v2.py")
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
