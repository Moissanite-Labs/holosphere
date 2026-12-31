#!/usr/bin/env python3
"""Assertion-free R5 stdlib verification & tamper-refusal tests for Track S131 CPU benchmark guards."""

from __future__ import annotations

import ast
import copy
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_s131_cayley_steering as mod


def _make_sample_summaries(
    naive_drift: float = 0.40,
    proj_drift: float = 0.25,
    tan_drift: float = 0.15,
    plane_drift: float = 0.05,
    p_proj: float = 0.02,
    p_tan: float = 0.001,
    p_plane: float = 0.0001,
    naive_flip: float = 0.85,
    tan_flip: float = 0.85,
    plane_flip: float = 0.85,
) -> dict:
    return {
        "Naive_Additive": {
            "matched_target_flip_rate": naive_flip,
            "matched_mean_abs_bpb_drift": naive_drift,
        },
        "Projective_Renorm_Splash864": {
            "matched_target_flip_rate": 0.85,
            "matched_mean_abs_bpb_drift": proj_drift,
            "p_holm_vs_naive": p_proj,
        },
        "Rational_Cayley_Tangent": {
            "matched_target_flip_rate": tan_flip,
            "matched_mean_abs_bpb_drift": tan_drift,
            "p_holm_vs_naive": p_tan,
        },
        "Rational_Cayley_2DPlane": {
            "matched_target_flip_rate": plane_flip,
            "matched_mean_abs_bpb_drift": plane_drift,
            "p_holm_vs_naive": p_plane,
        },
    }


def _make_valid_record(wall_seconds: float = 1.25) -> dict:
    summaries = _make_sample_summaries()
    grading = mod.grade_exp_q29d(summaries, 0.05, pure_q_oracle_passed=True)
    rec = {
        "schema": mod.SCHEMA_BENCH_S131,
        "prereg_w13_sha256": mod.PREREG_W13_SHA256,
        "device": "cpu",
        "seeds": [42, 137, 2026],
        "method_summaries": summaries,
        "strong_steering_obs4b_diagnostic": {"alpha": 5.0, "methods": {}},
        "per_seed_results": [],
        "random_control": {"mean_target_flip_rate": 0.05, "mean_abs_bpb_drift": 0.01},
        "grading": grading,
        "ramppublic_metadata_diff": mod.RAMPPUBLIC_METADATA_DIFF,
        "wall_seconds": wall_seconds,
    }
    rec["result_sha256"] = mod.compute_result_sha256(rec)
    return rec


class TestBenchS131Guards(unittest.TestCase):
    def test_01_zero_bare_asserts(self) -> None:
        src = (HERE / "bench_s131_cayley_steering.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                self.fail("Bare assert found in bench_s131_cayley_steering.py")

    def test_02_paired_stats_and_holm_bonferroni(self) -> None:
        m, t, p = mod.paired_two_sided_normal_p([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(m, 2.5, places=6)
        self.assertAlmostEqual(t, 2.5 / math.sqrt((5.0 / 3.0) / 4.0), places=6)
        self.assertGreater(p, 0.0)
        self.assertLess(p, 0.01)

        # Constant zero and constant nonzero diffs
        self.assertEqual(mod.paired_two_sided_normal_p([0.0, 0.0, 0.0]), (0.0, 0.0, 1.0))
        m_nz, t_nz, p_nz = mod.paired_two_sided_normal_p([0.5, 0.5, 0.5])
        self.assertEqual(m_nz, 0.5)
        self.assertGreater(t_nz, 1e8)
        self.assertEqual(p_nz, 0.0)
        m_neg, t_neg, p_neg = mod.paired_two_sided_normal_p([-0.5, -0.5])
        self.assertEqual(m_neg, -0.5)
        self.assertLess(t_neg, -1e8)
        self.assertEqual(p_neg, 0.0)

        # Error guards
        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.paired_two_sided_normal_p([1.0])
        self.assertEqual(cm.exception.code, "TOO_FEW_DIFFS")
        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.paired_two_sided_normal_p([1.0, float("nan")])
        self.assertEqual(cm.exception.code, "NONFINITE_DIFF")

        # Holm-Bonferroni monotonicity & boundary capping
        adj = mod.holm_bonferroni_adjust([0.04, 0.002, 0.01])
        self.assertAlmostEqual(adj[1], 0.006, places=9)
        self.assertAlmostEqual(adj[2], 0.02, places=9)
        self.assertAlmostEqual(adj[0], 0.04, places=9)
        adj_cap = mod.holm_bonferroni_adjust([0.6, 0.5])
        self.assertEqual(adj_cap, [1.0, 1.0])
        adj_step = mod.holm_bonferroni_adjust([0.02, 0.015])  # 0.015*2=0.03 > 0.02*1 -> monotonic step-down raises 0.02 to 0.03!
        self.assertAlmostEqual(adj_step[1], 0.03, places=9)
        self.assertAlmostEqual(adj_step[0], 0.03, places=9)

        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.holm_bonferroni_adjust([])
        self.assertEqual(cm.exception.code, "EMPTY_PVALUES")
        for bad_p in (-0.01, 1.01, float("nan")):
            with self.assertRaises(mod.BenchS131Error) as cm:
                mod.holm_bonferroni_adjust([bad_p])
            self.assertEqual(cm.exception.code, "BAD_PVALUE")

    def test_03_select_matched_alpha_row(self) -> None:
        rows = [
            {"alpha": 0.5, "target_flip_rate": 0.40},
            {"alpha": 1.0, "target_flip_rate": 0.80},
            {"alpha": 2.0, "target_flip_rate": 0.95},
        ]
        self.assertEqual(mod.select_matched_alpha_row(rows, 0.80)["alpha"], 1.0)
        # Single-element boundary (kills len(rows) >= 1 -> > 1)
        self.assertEqual(mod.select_matched_alpha_row([{"alpha": 0.25, "target_flip_rate": 0.90}], 0.80)["alpha"], 0.25)
        # Fallback to max flip rate if none reaches threshold
        low_rows = [
            {"alpha": 0.5, "target_flip_rate": 0.30},
            {"alpha": 1.0, "target_flip_rate": 0.65},
            {"alpha": 2.0, "target_flip_rate": 0.50},
        ]
        self.assertEqual(mod.select_matched_alpha_row(low_rows, 0.80)["alpha"], 1.0)
        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.select_matched_alpha_row([], 0.80)
        self.assertEqual(cm.exception.code, "EMPTY_SWEEP")

    def test_04_literal_law4_grader_all_verdicts_and_guards(self) -> None:
        # Both Cayley methods pass -> CONFIRMED
        g_conf = mod.grade_exp_q29d(_make_sample_summaries(), 0.25, pure_q_oracle_passed=True)
        self.assertEqual(g_conf["verdict"], "CONFIRMED")
        self.assertTrue(g_conf["random_control_specificity_ok"])

        # Only 2D-Plane passes (Tangent fails ratio < 2.0) -> PARTIAL_CONFIRMED_2D_PLANE_ONLY
        g_part = mod.grade_exp_q29d(_make_sample_summaries(tan_drift=0.25), 0.10, pure_q_oracle_passed=True)
        self.assertEqual(g_part["verdict"], "PARTIAL_CONFIRMED_2D_PLANE_ONLY")
        self.assertFalse(g_part["per_method_gate"]["Rational_Cayley_Tangent"]["passes_exp_q29d_gate"])
        self.assertTrue(g_part["per_method_gate"]["Rational_Cayley_2DPlane"]["passes_exp_q29d_gate"])

        # Neither Cayley passes -> FALSIFIED
        g_fail = mod.grade_exp_q29d(_make_sample_summaries(tan_drift=0.35, plane_drift=0.30), 0.10, pure_q_oracle_passed=True)
        self.assertEqual(g_fail["verdict"], "FALSIFIED")

        # Oracle False or high random control flip -> FALSIFIED
        g_no_oracle = mod.grade_exp_q29d(_make_sample_summaries(), 0.05, pure_q_oracle_passed=False)
        self.assertEqual(g_no_oracle["verdict"], "FALSIFIED")
        g_bad_ctrl = mod.grade_exp_q29d(_make_sample_summaries(), 0.26, pure_q_oracle_passed=True)
        self.assertEqual(g_bad_ctrl["verdict"], "FALSIFIED")
        self.assertFalse(g_bad_ctrl["random_control_specificity_ok"])

        # Boundary checks: p_holm == 0.01 fails (< 0.01 strict), ratio == 2.0 passes (>= 2.0)
        g_edge = mod.grade_exp_q29d(
            _make_sample_summaries(naive_drift=0.40, tan_drift=0.20, plane_drift=0.20, p_tan=0.01, p_plane=0.009),
            0.05,
            pure_q_oracle_passed=True,
        )
        self.assertFalse(g_edge["per_method_gate"]["Rational_Cayley_Tangent"]["passes_exp_q29d_gate"])
        self.assertTrue(g_edge["per_method_gate"]["Rational_Cayley_2DPlane"]["passes_exp_q29d_gate"])

        # Guard rejections
        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.grade_exp_q29d(_make_sample_summaries(), 0.05, pure_q_oracle_passed=1)  # type: ignore[arg-type]
        self.assertEqual(cm.exception.code, "BAD_ORACLE_FLAG")
        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.grade_exp_q29d(_make_sample_summaries(), -0.1, pure_q_oracle_passed=True)
        self.assertEqual(cm.exception.code, "BAD_CTRL_FLIP")
        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.grade_exp_q29d({}, 0.05, pure_q_oracle_passed=True)
        self.assertEqual(cm.exception.code, "MISSING_NAIVE")
        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.grade_exp_q29d(_make_sample_summaries(naive_drift=-0.1), 0.05, pure_q_oracle_passed=True)
        self.assertEqual(cm.exception.code, "BAD_NAIVE_DRIFT")
        s_missing = _make_sample_summaries()
        del s_missing["Rational_Cayley_Tangent"]
        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.grade_exp_q29d(s_missing, 0.05, pure_q_oracle_passed=True)
        self.assertEqual(cm.exception.code, "MISSING_METHOD")
        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.grade_exp_q29d(_make_sample_summaries(tan_drift=-0.1), 0.05, pure_q_oracle_passed=True)
        self.assertEqual(cm.exception.code, "BAD_METHOD_DRIFT")
        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.grade_exp_q29d(_make_sample_summaries(p_tan=1.2), 0.05, pure_q_oracle_passed=True)
        self.assertEqual(cm.exception.code, "BAD_PHOLM")

    def test_05_result_sha_excludes_wall_seconds_and_validate_guards(self) -> None:
        r1 = _make_valid_record(wall_seconds=1.11)
        r2 = _make_valid_record(wall_seconds=9.99)
        self.assertEqual(r1["result_sha256"], r2["result_sha256"])
        mod.validate_bench_payload(r1)
        mod.validate_bench_payload(r2)

        with self.assertRaises(mod.BenchS131Error) as cm:
            mod.validate_bench_payload(["not_dict"])
        self.assertEqual(cm.exception.code, "BAD_ROOT")
        for k in list(r1.keys()):
            c = copy.deepcopy(r1)
            del c[k]
            with self.assertRaises(mod.BenchS131Error) as cm:
                mod.validate_bench_payload(c)
            self.assertEqual(cm.exception.code, "MISSING_KEY")
        for k, bad_val, code in [
            ("schema", "bad", "BAD_SCHEMA"),
            ("prereg_w13_sha256", "0" * 64, "BAD_PREREG"),
            ("device", "cuda", "BAD_DEVICE"),
            ("wall_seconds", -1.0, "BAD_WALL"),
            ("wall_seconds", "1.0", "BAD_WALL"),
            ("result_sha256", "0" * 64, "RESULT_SHA_MISMATCH"),
            ("result_sha256", 123, "RESULT_SHA_MISMATCH"),
        ]:
            c = copy.deepcopy(r1)
            c[k] = bad_val
            with self.assertRaises(mod.BenchS131Error) as cm:
                mod.validate_bench_payload(c)
            self.assertEqual(cm.exception.code, code)

    def test_06_cli_selftest_check_and_bad_file(self) -> None:
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = mod.main(["--selftest-stdlib"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["status"], "SELFTEST_OK")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "res.json"
            p.write_text(json.dumps(_make_valid_record()), encoding="utf-8")
            buf_c = io.StringIO()
            with mock.patch("sys.stdout", buf_c):
                rc_c = mod.main(["--check", str(p)])
            self.assertEqual(rc_c, 0)
            self.assertEqual(json.loads(buf_c.getvalue())["status"], "PASS")

            bad = Path(td) / "bad.json"
            bad.write_text("{corrupt", encoding="utf-8")
            err = io.StringIO()
            with mock.patch("sys.stderr", err):
                rc_b = mod.main(["--check", str(bad)])
            self.assertEqual(rc_b, 2)
            self.assertIn("READ_OR_JSON_ERR", err.getvalue())

    def test_07_cuda_disabled_guard_via_mock_torch(self) -> None:
        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True
        with mock.patch.dict("sys.modules", {"torch": fake_torch, "torch.nn": fake_torch.nn, "torch.nn.functional": fake_torch.nn.functional}):
            with self.assertRaises(mod.BenchS131Error) as cm:
                mod._run_torch_cpu_benchmark([42])
            self.assertEqual(cm.exception.code, "CUDA_NOT_DISABLED")


if __name__ == "__main__":
    unittest.main()
