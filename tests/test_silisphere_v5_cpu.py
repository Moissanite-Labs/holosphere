#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU Unit, C++20 Reference, R4 3-Mode -I Parity, & Negative-Control Suite for SiliSphere (HoloSphere-V5 15M)."""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent
V5_DIR = REPO_ROOT / "cuda" / "v5_silisphere"
RECEIPTS_DIR = REPO_ROOT / "receipts" / "v5_silisphere"

if str(V5_DIR) not in sys.path:
    sys.path.insert(0, str(V5_DIR))

import verify_silisphere_v5 as v5_ver  # noqa: E402


def _load_harness() -> Any:
    hp = V5_DIR / "train_and_verify_silisphere_v5.py"
    spec = importlib.util.spec_from_file_location("train_and_verify_silisphere_v5", str(hp))
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load train_and_verify_silisphere_v5.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_and_verify_silisphere_v5"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestSiliSphereV5CPU(unittest.TestCase):
    def test_01_pure_q_ortho_and_monarch3(self) -> None:
        res = v5_ver.verify_v5_orthogonality_and_monarch3()
        self.assertTrue(res["h4_orth"])
        self.assertTrue(res["sloane_had16_orth"])
        self.assertEqual(res["unique_input_vectors"], 260)
        self.assertEqual(res["monarch3_paths"], 16)

    def test_02_receipts_and_source_bindings_pass(self) -> None:
        res = v5_ver.run_all_checks(REPO_ROOT)
        self.assertTrue(res["passed"])
        self.assertEqual(res["ptxas"]["kernels_verified"], 14)
        self.assertEqual(res["ptxas"]["max_reg"], 40)
        self.assertEqual(res["ptxas"]["src_pins_verified"], 3)
        gates = res["verdict_check"]["gates"]
        self.assertTrue(gates["g1_build_sass"])
        self.assertTrue(gates["g2_quality_ortho_ablation"])
        self.assertFalse(gates["g3_parity_secded_iris_woodbury"])
        self.assertFalse(gates["g4_nvml_perf_energy"])
        self.assertEqual(gates["status"], "FAIL_GATE_WOODBURY_AND_B16_SPEEDUP")

    def test_03_cpp20_arena_reference_selftest(self) -> None:
        gxx = shutil.which("g++")
        self.assertIsNotNone(gxx, "g++ required for C++20 arena selftest")
        with tempfile.TemporaryDirectory(prefix="holosphere_v5_cpptest_") as td:
            out_bin = Path(td) / "silisphere_v5_cpu_test"
            cmd = [
                gxx,
                "-O3",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{V5_DIR}",
                str(V5_DIR / "silisphere_v5_cpu_selftest.cpp"),
                "-o",
                str(out_bin),
            ]
            c_res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(c_res.returncode, 0, c_res.stderr)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            r_res = subprocess.run([str(out_bin)], capture_output=True, text=True, env=env, check=False)
            self.assertEqual(r_res.returncode, 0, r_res.stderr)
            self.assertIn("CPU_SELFTEST_PASS", r_res.stdout)
            self.assertIn("secded72_bits=64+8", r_res.stdout)
            self.assertIn("iris_watchdog=OK", r_res.stdout)
            self.assertIn("bos_oob_contract=OK", r_res.stdout)

    def test_04_harness_ast_mock_and_negative_controls(self) -> None:
        mod = _load_harness()
        ast_res = mod.run_ast_scope_audit(sorted(V5_DIR.glob("*.py")))
        self.assertGreaterEqual(ast_res["files_checked"], 4)
        dry_res = mod.run_mock_verdict_dryrun()
        self.assertTrue(dry_res["mock_overall"])
        self.assertTrue(dry_res["mock_fail_ineq_ok"])

        spec = json.loads((RECEIPTS_DIR / "silisphere_v5_spec.json").read_text(encoding="utf-8"))
        verdict = json.loads((RECEIPTS_DIR / "silisphere_v5_verdict.json").read_text(encoding="utf-8"))

        # Negative control 1: reg > 48 must fail g1_build_sass
        bad_raw = copy.deepcopy(verdict["metrics"])
        bad_raw["sass_audit"]["bench_max_reg"] = 49
        g_reg = mod.evaluate_gates_from_raw(spec, bad_raw)
        self.assertFalse(g_reg["g1_build_sass"])
        self.assertFalse(g_reg["overall_pass"])

        # Negative control 1b: kernel count != 14 must fail g1_build_sass
        bad_k = copy.deepcopy(verdict["metrics"])
        bad_k["sass_audit"]["bench_kernels"] = 13
        self.assertFalse(mod.evaluate_gates_from_raw(spec, bad_k)["g1_build_sass"])

        # Negative control 2: ptxas tampering must raise SiliSphereV5VerifyError
        ptxas = v5_ver.load_json_pure_q(REPO_ROOT, "receipts/v5_silisphere/ptxas_zero_spill_receipt.json")
        bad_ptx = copy.deepcopy(ptxas)
        bad_ptx["so_max_local"] = 16
        with self.assertRaises(v5_ver.SiliSphereV5VerifyError) as ctx:
            v5_ver.verify_ptxas_receipt(REPO_ROOT, bad_ptx)
        self.assertEqual(ctx.exception.code, "PTXAS_LOCAL")

        # Negative control 3: removing uncontrolled disclaimer must fail
        hf_rcpt = v5_ver.load_json_pure_q(REPO_ROOT, "receipts/v5_silisphere/silisphere_verification_receipt.json")
        verdict_q = v5_ver.load_json_pure_q(REPO_ROOT, "receipts/v5_silisphere/silisphere_v5_verdict.json")
        spec_q = v5_ver.load_json_pure_q(REPO_ROOT, "receipts/v5_silisphere/silisphere_v5_spec.json")
        bad_verdict = copy.deepcopy(verdict_q)
        bad_verdict["provenance_tag"] = "CLAIMED"
        with self.assertRaises(v5_ver.SiliSphereV5VerifyError) as ctx2:
            v5_ver.verify_verdict_and_hf_receipt(REPO_ROOT, spec_q, bad_verdict, hf_rcpt)
        self.assertEqual(ctx2.exception.code, "VERDICT_BAD_POLICY")

        # Negative control 4: pure-Q rational check flips g3 & g4 to True if overhead <= 3.0% and speedup >= 4.0x
        good_q_metrics = copy.deepcopy(verdict_q["metrics"])
        good_q_metrics["sm86_bench"]["woodbury_overhead_pct"] = Fraction(25, 10)
        good_q_metrics["sm86_bench"]["b16_speedup_vs_b1"] = Fraction(45, 10)
        g_ok = v5_ver.rederive_gates_pure_q(spec_q, good_q_metrics)
        self.assertTrue(g_ok["g3_parity_secded_iris_woodbury"])
        self.assertTrue(g_ok["g4_nvml_perf_energy"])
        self.assertTrue(g_ok["overall_pass"])

        # Negative control 5: B=16 SEC 3/4, b>0 OOB miss, DED rollback miss, and degrading LoopCD must fail
        bad_b16sec = copy.deepcopy(good_q_metrics)
        bad_b16sec["sm86_bench"]["secded72_b16_sec_pass"] = 3
        self.assertFalse(v5_ver.rederive_gates_pure_q(spec_q, bad_b16sec)["g3_parity_secded_iris_woodbury"])

        bad_oob = copy.deepcopy(good_q_metrics)
        bad_oob["parity_and_safety"]["bos_oob_batch_rejected"] = False
        self.assertFalse(v5_ver.rederive_gates_pure_q(spec_q, bad_oob)["g3_parity_secded_iris_woodbury"])

        bad_oob_trap = copy.deepcopy(good_q_metrics)
        bad_oob_trap["sm86_bench"]["bos_oob_batch_trap_pass"] = 0
        self.assertFalse(v5_ver.rederive_gates_pure_q(spec_q, bad_oob_trap)["g3_parity_secded_iris_woodbury"])

        bad_ded = copy.deepcopy(good_q_metrics)
        bad_ded["sm86_bench"]["ded_zero_logits_and_rollback_verified"] = False
        self.assertFalse(v5_ver.rederive_gates_pure_q(spec_q, bad_ded)["g3_parity_secded_iris_woodbury"])

        bad_lcd = copy.deepcopy(good_q_metrics)
        bad_lcd["quality_and_quant"]["loopcd_calibration"]["best_omega"] = Fraction(1, 10)
        self.assertFalse(v5_ver.rederive_gates_pure_q(spec_q, bad_lcd)["g2_quality_ortho_ablation"])

        # Negative control 6: H1 dynamic inequality formatting in report
        bad_rep_m = copy.deepcopy(verdict["metrics"])
        bad_rep_m["sm86_bench"]["woodbury_overhead_pct"] = 3.25
        bad_rep_m["sm86_bench"]["b16_speedup_vs_b1"] = 3.92
        vd_fail = mod.build_stage2_verdict(spec, bad_rep_m)
        rep_fail = mod.build_stage2_report(vd_fail, spec)
        self.assertIn("3.250% > 3.000% (FAIL)", rep_fail)
        self.assertIn("3.92x < 4.00x (FAIL)", rep_fail)
        self.assertNotIn("<= 3.000% (FAIL)", rep_fail)

        # Negative control 7 (R2-M1): HF receipt status / overall_pass / gates / speedup tampering must fail closed
        bad_hf_status = copy.deepcopy(hf_rcpt)
        bad_hf_status["status"] = "PASS"
        with self.assertRaises(v5_ver.SiliSphereV5VerifyError) as ctx_hf1:
            v5_ver.verify_verdict_and_hf_receipt(REPO_ROOT, spec_q, verdict_q, bad_hf_status)
        self.assertEqual(ctx_hf1.exception.code, "HF_STATUS_MISMATCH")

        bad_hf_pass = copy.deepcopy(hf_rcpt)
        bad_hf_pass["overall_pass"] = True
        with self.assertRaises(v5_ver.SiliSphereV5VerifyError) as ctx_hf2:
            v5_ver.verify_verdict_and_hf_receipt(REPO_ROOT, spec_q, verdict_q, bad_hf_pass)
        self.assertEqual(ctx_hf2.exception.code, "HF_OVERALL_PASS_MISMATCH")

        bad_hf_gates = copy.deepcopy(hf_rcpt)
        bad_hf_gates["gates"]["g3_parity_secded_iris_woodbury"] = True
        with self.assertRaises(v5_ver.SiliSphereV5VerifyError) as ctx_hf3:
            v5_ver.verify_verdict_and_hf_receipt(REPO_ROOT, spec_q, verdict_q, bad_hf_gates)
        self.assertEqual(ctx_hf3.exception.code, "HF_GATES_MISMATCH")

        bad_hf_spd = copy.deepcopy(hf_rcpt)
        bad_hf_spd["b16_speedup_vs_b1"] = Fraction(45, 10)
        with self.assertRaises(v5_ver.SiliSphereV5VerifyError) as ctx_hf4:
            v5_ver.verify_verdict_and_hf_receipt(REPO_ROOT, spec_q, verdict_q, bad_hf_spd)
        self.assertEqual(ctx_hf4.exception.code, "HF_B16_SPEEDUP_MISMATCH")

        # Negative control 8 (R2-M2): Deleting immutable anchor keys must fail closed (no if-key-in skips)
        for missing_key in ("architecture_doc_sha256", "v5_modeling_sha256", "train_bytes"):
            bad_spec = copy.deepcopy(spec_q)
            del bad_spec["immutable_anchors"][missing_key]
            with self.assertRaises(v5_ver.SiliSphereV5VerifyError) as ctx_anc:
                v5_ver.verify_verdict_and_hf_receipt(REPO_ROOT, bad_spec, verdict_q, hf_rcpt)
            self.assertEqual(ctx_anc.exception.code, "MISSING_IMMUTABLE_ANCHOR")

        # Verify training harness includes unconditional b>0 OOB (>=260) and Python batch negative controls
        harness_txt = (V5_DIR / "train_and_verify_silisphere_v5.py").read_text(encoding="utf-8")
        self.assertIn("verify_repo_anchors_unconditional", harness_txt)
        self.assertIn("py_oob_rejected", harness_txt)
        self.assertIn("r_neg_oob", harness_txt)

    def test_04b_r2_m3_e2e_verify_fail_closed_before_weight_load(self) -> None:
        e2e_py = str(V5_DIR / "run_e2e_inference.py")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory(prefix="holosphere_v5_e2e_") as td:
            td_p = Path(td)
            st_bytes = b"dummy-safetensors-bytes"
            payload = b"\x02" * 64
            p_crc = zlib.crc32(payload) & 0xFFFFFFFF
            meta25 = [
                0x534C4853, 1, 3, 512, 16, 6, 800, 32, 8, 4, 260, 256, 256, 0, 4, 9,
                *struct.unpack("<6I", struct.pack("<6f", 0.25, 0.90, 0.15, 0.25, 0.0, 8.0)),
                p_crc, len(payload), 0,
            ]
            g_crc = zlib.crc32(struct.pack("<25I", *meta25)) & 0xFFFFFFFF
            hdr = struct.pack(
                "<16I6f2IQ6I",
                *meta25[:16], 0.25, 0.90, 0.15, 0.25, 0.0, 8.0,
                g_crc, p_crc, len(payload), 0, 0, 0, 0, 0, 0,
            )
            slhs_blob = hdr + payload
            (td_p / "model.safetensors").write_bytes(st_bytes)
            (td_p / "silisphere_v5_15m.slhs").write_bytes(slhs_blob)
            (td_p / "config.json").write_text(
                json.dumps({"iris_golden_crc32": f"0x{g_crc:08x}", "iris_step_device_fmix32": "0xdfaf7365"}),
                encoding="utf-8",
            )
            rcpt_ok = {
                "schema": "silisphere.v5.hf_release_receipt.v1",
                "status": "FAIL_GATE_WOODBURY_AND_B16_SPEEDUP",
                "overall_pass": False,
                "gates": {
                    "g1_build_sass": True,
                    "g2_quality_ortho_ablation": True,
                    "g3_parity_secded_iris_woodbury": False,
                    "g4_nvml_perf_energy": False,
                    "overall_pass": False,
                    "status": "FAIL_GATE_WOODBURY_AND_B16_SPEEDUP",
                },
                "model_safetensors_sha256": hashlib.sha256(st_bytes).hexdigest(),
                "model_safetensors_bytes": len(st_bytes),
                "slhs_sha256": hashlib.sha256(slhs_blob).hexdigest(),
                "slhs_bytes": len(slhs_blob),
                "iris_golden_crc32": f"0x{g_crc:08x}",
                "iris_step_device_fmix32": "0xdfaf7365",
                "iris_device_digest_alg": "murmur3-fmix32-sum-xor",
                "energy_power_status": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
            }
            (td_p / "verification_receipt.json").write_text(json.dumps(rcpt_ok), encoding="utf-8")

            r_ok = subprocess.run([sys.executable, "-I", "-B", e2e_py, "--model-dir", str(td_p), "--verify-manifest-only"], capture_output=True, text=True, env=env, check=False)
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            self.assertIn('"slhs_header_crc32_ok": true', r_ok.stdout)

            # Tamper .slhs -> --verify must fail BEFORE importing torch / loading weights
            (td_p / "silisphere_v5_15m.slhs").write_bytes(b"corrupt")
            r_bad_slhs = subprocess.run([sys.executable, "-I", "-B", e2e_py, "--model-dir", str(td_p), "--verify"], capture_output=True, text=True, env=env, check=False)
            self.assertNotEqual(r_bad_slhs.returncode, 0)
            self.assertIn("SLHS_SHA256_MISMATCH", r_bad_slhs.stderr)

            # Omit slhs_sha256 from receipt -> --verify must fail closed
            (td_p / "silisphere_v5_15m.slhs").write_bytes(slhs_blob)
            rcpt_no_sha = copy.deepcopy(rcpt_ok)
            del rcpt_no_sha["slhs_sha256"]
            (td_p / "verification_receipt.json").write_text(json.dumps(rcpt_no_sha), encoding="utf-8")
            r_no_sha = subprocess.run([sys.executable, "-I", "-B", e2e_py, "--model-dir", str(td_p), "--verify"], capture_output=True, text=True, env=env, check=False)
            self.assertNotEqual(r_no_sha.returncode, 0)
            self.assertIn("MISSING_SLHS_SHA256", r_no_sha.stderr)

            # Delete .slhs -> --verify must fail closed
            (td_p / "verification_receipt.json").write_text(json.dumps(rcpt_ok), encoding="utf-8")
            (td_p / "silisphere_v5_15m.slhs").unlink()
            r_miss = subprocess.run([sys.executable, "-I", "-B", e2e_py, "--model-dir", str(td_p), "--verify"], capture_output=True, text=True, env=env, check=False)
            self.assertNotEqual(r_miss.returncode, 0)
            self.assertIn("MISSING_SLHS", r_miss.stderr)

    def test_05_3mode_isolated_parity_verify_and_harness(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        flags_list = (["-I", "-B"], ["-I", "-O", "-B"], ["-I", "-B", "-W", "error"])
        for script_args in (
            [str(V5_DIR / "verify_silisphere_v5.py"), "--check", "--json"],
            [str(V5_DIR / "train_and_verify_silisphere_v5.py"), "--ast-mock-dryrun"],
            [str(V5_DIR / "train_and_verify_silisphere_v5.py"), "--check", "--allow-fail-gate"],
        ):
            digests = []
            for flags in flags_list:
                proc = subprocess.run(
                    [sys.executable, *flags, *script_args],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                digests.append(hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest())
            self.assertEqual(len(set(digests)), 1, f"Non-identical 3-mode output for {script_args}")

    def test_06_makefile_cya_gap_03_and_zero_internal_ids(self) -> None:
        mk_txt = (V5_DIR / "Makefile").read_text(encoding="utf-8")
        # Ensure clean target never runs unguarded rm -rf $(VAR)
        self.assertIsNone(re.search(r"rm\s+-[^\n]*\$\(", mk_txt))
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("https://huggingface.co/ahrazzle/Holosphere-v5-A16-BlockH4-SECDED-mlabs", readme_txt)
        v5_section = "\n".join(readme_txt.splitlines()[:45])
        rx_v5 = re.compile(
            r"\b(?:" + "tr" + r"ack[-_ ]s\d+|" + "EX" + r"P-Q\d+|" + "K" + r"G-[A-Z0-9_-]+|"
            + "SO" + r"P-\d+|" + "C" + r"S-\d+|" + "AU" + r"DIT-(?:S\d+|\d+)|" + "P23" + r"3d)\b",
            re.IGNORECASE,
        )
        self.assertIsNone(rx_v5.search(v5_section))


if __name__ == "__main__":
    unittest.main()
