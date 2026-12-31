#!/usr/bin/env python3
"""Assertion-free R5 verification & adversarial tamper-refusal suite for Track S131 pure-Q oracle."""

from __future__ import annotations

import ast
import copy
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_s131_cayley_steering as mod


class TestS131RationalCayleyOracle(unittest.TestCase):
    def test_01_ast_zero_floats_and_zero_bare_asserts(self) -> None:
        src = (HERE / "verify_s131_cayley_steering.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                self.fail("Bare assert found in oracle")
            if isinstance(node, ast.Constant) and type(node.value) is float:
                self.fail(f"Float literal found in oracle: {node.value!r}")

    def test_02_check_frac_and_vec_guards(self) -> None:
        self.assertEqual(mod.check_frac(3, "i"), Fraction(3, 1))
        self.assertEqual(mod.check_frac(Fraction(-5, 7), "f"), Fraction(-5, 7))
        self.assertEqual(mod.check_frac(mod.MAX_INT_ABS, "max_i"), Fraction(mod.MAX_INT_ABS, 1))
        self.assertEqual(mod.check_frac(-mod.MAX_INT_ABS, "min_i"), Fraction(-mod.MAX_INT_ABS, 1))
        self.assertEqual(
            mod.check_frac(Fraction(mod.MAX_INT_ABS, mod.MAX_INT_ABS - 1), "max_f"),
            Fraction(mod.MAX_INT_ABS, mod.MAX_INT_ABS - 1),
        )
        # Boundary rejections
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.check_frac(True, "b")
        self.assertEqual(cm.exception.code, "BAD_FRAC")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.check_frac(1.5, "fl")
        self.assertEqual(cm.exception.code, "BAD_FRAC")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.check_frac("1/2", "s")
        self.assertEqual(cm.exception.code, "BAD_FRAC")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.check_frac(mod.MAX_INT_ABS + 1, "big_i")
        self.assertEqual(cm.exception.code, "INT_RANGE")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.check_frac(-(mod.MAX_INT_ABS + 1), "neg_big_i")
        self.assertEqual(cm.exception.code, "INT_RANGE")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.check_frac(Fraction(mod.MAX_INT_ABS + 1, 1), "big_num")
        self.assertEqual(cm.exception.code, "FRAC_RANGE")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.check_frac(Fraction(1, mod.MAX_INT_ABS + 1), "big_den")
        self.assertEqual(cm.exception.code, "FRAC_RANGE")

        # Vector validation guards
        self.assertEqual(mod.check_vec([1, 0], "v"), (Fraction(1, 1), Fraction(0, 1)))
        self.assertEqual(mod.check_vec((0, 1), "v"), (Fraction(0, 1), Fraction(1, 1)))
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.check_vec({1, 2}, "bad_set")
        self.assertEqual(cm.exception.code, "BAD_VEC_TYPE")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.check_vec([1], "short")
        self.assertEqual(cm.exception.code, "BAD_VEC_DIM")

    def test_03_json_tree_validation_guards(self) -> None:
        mod.validate_json_tree_no_floats({"a": [1, "x", True, None]}, max_depth=4)
        # Exact depth cap boundary
        nested_ok = [[[[1]]]]  # depths: root=0, L1=1, L2=2, L3=3, int=4
        mod.validate_json_tree_no_floats(nested_ok, max_depth=4)
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.validate_json_tree_no_floats(nested_ok, max_depth=3)
        self.assertEqual(cm.exception.code, "JSON_DEPTH")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.validate_json_tree_no_floats({"f": 0.25})
        self.assertEqual(cm.exception.code, "FLOAT_FORBIDDEN")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.validate_json_tree_no_floats({1: "bad_key"})
        self.assertEqual(cm.exception.code, "BAD_KEY")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.validate_json_tree_no_floats({"t": (1, 2)})
        self.assertEqual(cm.exception.code, "BAD_JSON_TYPE")

    def test_04_linear_algebra_primitives_and_singular_guard(self) -> None:
        a = (Fraction(1, 1), Fraction(2, 1))
        b = (Fraction(3, 1), Fraction(4, 1))
        c3 = (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1))
        self.assertEqual(mod.vec_dot(a, b), Fraction(11, 1))
        self.assertEqual(mod.vec_add(a, b), (Fraction(4, 1), Fraction(6, 1)))
        self.assertEqual(mod.vec_sub(b, a), (Fraction(2, 1), Fraction(2, 1)))
        self.assertEqual(mod.vec_scale(Fraction(2, 1), a), (Fraction(2, 1), Fraction(4, 1)))
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.vec_dot(a, c3)
        self.assertEqual(cm.exception.code, "DIM_MISMATCH")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.vec_add(a, c3)
        self.assertEqual(cm.exception.code, "DIM_MISMATCH")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.vec_sub(a, c3)
        self.assertEqual(cm.exception.code, "DIM_MISMATCH")

        # mat_eye bounds
        eye2 = mod.mat_eye(2)
        self.assertEqual(eye2, ((Fraction(1, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(1, 1))))
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.mat_eye(1)
        self.assertEqual(cm.exception.code, "BAD_MAT_DIM")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.mat_eye(True)
        self.assertEqual(cm.exception.code, "BAD_MAT_DIM")

        # mat_solve_and_det_q with row swap (pivot search!) + singular rejection + dim mismatch
        swap_m = ((Fraction(0, 1), Fraction(2, 1)), (Fraction(3, 1), Fraction(1, 1)))
        inv_m, det_m = mod.mat_solve_and_det_q(swap_m, eye2)
        self.assertEqual(det_m, Fraction(-6, 1))
        self.assertEqual(mod.mat_mul(swap_m, inv_m), eye2)

        sing_m = ((Fraction(1, 1), Fraction(2, 1)), (Fraction(2, 1), Fraction(4, 1)))
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.mat_solve_and_det_q(sing_m, eye2)
        self.assertEqual(cm.exception.code, "SINGULAR_MATRIX")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.mat_solve_and_det_q(((Fraction(1, 1),),), ((Fraction(1, 1),),))
        self.assertEqual(cm.exception.code, "BAD_SOLVE_DIM")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.mat_solve_and_det_q(eye2, ((Fraction(1, 1), Fraction(0, 1)),))
        self.assertEqual(cm.exception.code, "BAD_SOLVE_DIM")

    def test_05_operator_input_guards_and_convention_b(self) -> None:
        h = (Fraction(3, 5), Fraction(4, 5), Fraction(0, 1))
        v = (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1))
        # tangent_project_q dim mismatch and non-unit h
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.tangent_project_q(h, (Fraction(1, 1), Fraction(0, 1)))
        self.assertEqual(cm.exception.code, "DIM_MISMATCH")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.tangent_project_q((Fraction(1, 1), Fraction(1, 1), Fraction(0, 1)), v)
        self.assertEqual(cm.exception.code, "NON_UNIT_H")

        # Verify Convention B matrix vs closed form explicitly
        res_b = mod.cayley_tangent_step_q(h, v, Fraction(1, 2), half_scale=False)
        a_skew = mod.rank2_skew_generator_q(h, res_b["v_perp"], Fraction(1, 2))
        q_b, det_b = mod.cayley_matrix_from_skew_q(a_skew, half_scale=False)
        self.assertEqual(det_b, Fraction(1, 1))
        self.assertEqual(mod.mat_vec_mul(q_b, h), res_b["h_prime"])
        self.assertEqual(res_b["norm_sq_after"], Fraction(1, 1))

        # cayley_plane_step_q guards
        e0 = (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1))
        e1 = (Fraction(0, 1), Fraction(1, 1), Fraction(0, 1))
        res_p = mod.cayley_plane_step_q(h, e0, e1, Fraction(2, 1))  # 90 deg rotation: (3/5, 4/5, 0) -> (-4/5, 3/5, 0)
        self.assertEqual(res_p["h_prime"], (Fraction(-4, 5), Fraction(3, 5), Fraction(0, 1)))
        self.assertEqual(res_p["cos_q"], Fraction(0, 1))
        self.assertEqual(res_p["sin_q"], Fraction(1, 1))

        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.cayley_plane_step_q(h, (Fraction(1, 1), Fraction(0, 1)), e1, Fraction(1, 1))
        self.assertEqual(cm.exception.code, "DIM_MISMATCH")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.cayley_plane_step_q(h, e0, (Fraction(0, 1), Fraction(1, 1)), Fraction(1, 1))
        self.assertEqual(cm.exception.code, "DIM_MISMATCH")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.cayley_plane_step_q((Fraction(2, 1), Fraction(0, 1), Fraction(0, 1)), e0, e1, Fraction(1, 1))
        self.assertEqual(cm.exception.code, "NON_UNIT_H")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.cayley_plane_step_q(h, (Fraction(2, 1), Fraction(0, 1), Fraction(0, 1)), e1, Fraction(1, 1))
        self.assertEqual(cm.exception.code, "NON_UNIT_BASIS")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.cayley_plane_step_q(h, e0, (Fraction(0, 1), Fraction(2, 1), Fraction(0, 1)), Fraction(1, 1))
        self.assertEqual(cm.exception.code, "NON_UNIT_BASIS")
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.cayley_plane_step_q(h, e0, (Fraction(3, 5), Fraction(4, 5), Fraction(0, 1)), Fraction(1, 1))
        self.assertEqual(cm.exception.code, "NON_ORTH_BASIS")

    def test_06_full_certificate_exact_values_and_theorems(self) -> None:
        cert = mod.build_certificate()
        self.assertTrue(cert["all_passed"])
        self.assertTrue(cert["zero_floats"])
        self.assertEqual(cert["schema"], mod.SCHEMA_S131)
        self.assertEqual(cert["prereg_w13_sha256"], mod.PREREG_W13_SHA256)

        t1 = cert["t1_norm_and_so_d"]
        self.assertTrue(t1["passed"])
        self.assertTrue(t1["radial_parallel_immune"])
        self.assertEqual(t1["radial_additive_norm_sq"], "4/1")
        self.assertEqual(len(t1["cases"]), 3)
        self.assertEqual(t1["cases"][0]["cayley_norm_sq"], "1/1")
        self.assertEqual(t1["cases"][0]["naive_additive_norm_sq"], "13/4")
        self.assertEqual(t1["cases"][0]["det_q"], "1/1")
        self.assertEqual(t1["cases"][0]["c_sq"], "9/16")

        t2 = cert["t2_monotonicity_splash_loopcd"]
        self.assertTrue(t2["passed"])
        self.assertTrue(t2["strict_monotone_0_to_1"])
        self.assertTrue(t2["exact_peak_at_c_eq_1"])
        self.assertTrue(t2["strict_post_peak_saturation"])
        self.assertEqual(t2["sweep"][1]["align_v"], "4/5")
        self.assertEqual(t2["sweep"][1]["dot_h"], "3/5")
        self.assertEqual(t2["sweep"][1]["chord_sq"], "4/5")
        self.assertEqual(t2["sweep"][1]["splash864_alpha_eff"], "4/3")
        self.assertEqual(t2["sweep"][1]["loopcd_contract_ratio"], "5/17")
        self.assertEqual(t2["sweep"][3]["align_v"], "1/1")
        self.assertEqual(t2["sweep"][3]["dot_h"], "0/1")
        self.assertEqual(t2["sweep"][3]["splash864_alpha_eff"], "pole_pi_over_2")

        t3 = cert["t3_orthogonal_w13_obs4b"]
        self.assertTrue(t3["passed"])
        self.assertEqual(t3["base_u_enc_dot_h"], "4/5")
        self.assertEqual(t3["plane_u_enc_dot_h_prime"], "4/5")
        self.assertEqual(t3["plane_attr_e1_readout"], "12/25")
        self.assertEqual(t3["tan_u_enc_dot_h_prime"], "12/25")
        self.assertEqual(t3["tan_orth_retention_sq"], "9/25")
        self.assertEqual(t3["splash864_beta_matched"], "4/3")
        self.assertEqual(t3["splash864_orth_retention_sq"], "9/25")
        self.assertEqual(t3["plane_orth_retention_sq"], "1/1")
        self.assertTrue(t3["unencoded_zero_leak"])
        self.assertTrue(t3["w13_obs4b_shrinkage_certified"])

    def test_07_validate_certificate_payload_tamper_refusal(self) -> None:
        base = mod.build_certificate()

        # Non-dict root
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.validate_certificate_payload(["not_a_dict"])
        self.assertEqual(cm.exception.code, "BAD_CERT_ROOT")

        # Missing each required key
        for k in list(base.keys()):
            c = copy.deepcopy(base)
            del c[k]
            with self.assertRaises(mod.CayleySteeringError) as cm:
                mod.validate_certificate_payload(c)
            self.assertEqual(cm.exception.code, "MISSING_KEY")

        # Bad schema / prereg / zero_floats
        for key, bad_val, code in [
            ("schema", "wrong.schema", "BAD_SCHEMA"),
            ("prereg_w13_sha256", "0" * 64, "BAD_PREREG"),
            ("zero_floats", False, "BAD_ZERO_FLOATS"),
            ("t1_norm_and_so_d", [], "BAD_THEOREM_DICT"),
            ("t2_monotonicity_splash_loopcd", [], "BAD_THEOREM_DICT"),
            ("t3_orthogonal_w13_obs4b", [], "BAD_THEOREM_DICT"),
            ("all_passed", False, "ALL_PASSED_FALSE"),
        ]:
            c = copy.deepcopy(base)
            c[key] = bad_val
            with self.assertRaises(mod.CayleySteeringError) as cm:
                mod.validate_certificate_payload(c)
            self.assertEqual(cm.exception.code, code)

        # Non-bool passed flag and False passed flag on each theorem
        for sec in ("t1_norm_and_so_d", "t2_monotonicity_splash_loopcd", "t3_orthogonal_w13_obs4b"):
            c = copy.deepcopy(base)
            c[sec]["passed"] = 1
            with self.assertRaises(mod.CayleySteeringError) as cm:
                mod.validate_certificate_payload(c)
            self.assertEqual(cm.exception.code, "BAD_PASS_FLAG")

            c2 = copy.deepcopy(base)
            c2[sec]["passed"] = False
            with self.assertRaises(mod.CayleySteeringError) as cm:
                mod.validate_certificate_payload(c2)
            self.assertEqual(cm.exception.code, "THEOREM_FAILED")

        # Tampered payload_sha256 and certificate_sha256 (including non-str)
        c = copy.deepcopy(base)
        c["payload_sha256"] = 123
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.validate_certificate_payload(c)
        self.assertEqual(cm.exception.code, "PAYLOAD_SHA_MISMATCH")

        c = copy.deepcopy(base)
        c["payload_sha256"] = "0" * 64
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.validate_certificate_payload(c)
        self.assertEqual(cm.exception.code, "PAYLOAD_SHA_MISMATCH")

        c = copy.deepcopy(base)
        c["certificate_sha256"] = 123
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.validate_certificate_payload(c)
        self.assertEqual(cm.exception.code, "CERT_SHA_MISMATCH")

        c = copy.deepcopy(base)
        c["certificate_sha256"] = "0" * 64
        with self.assertRaises(mod.CayleySteeringError) as cm:
            mod.validate_certificate_payload(c)
        self.assertEqual(cm.exception.code, "CERT_SHA_MISMATCH")

    def test_08_monkeypatch_in_memory_build_fail_closed(self) -> None:
        # Ensure build_certificate refuses to emit if any theorem fails (B1-style regression test)
        for fn_name in (
            "certify_t1_norm_and_linear_system",
            "certify_t2_monotonicity_splash_loopcd",
            "certify_t3_orthogonal_and_w13_obs4b",
        ):
            orig = getattr(mod, fn_name)()
            tampered = copy.deepcopy(orig)
            tampered["passed"] = False
            with mock.patch.object(mod, fn_name, return_value=tampered):
                with self.assertRaises(mod.CayleySteeringError) as cm:
                    mod.build_certificate()
                self.assertEqual(cm.exception.code, "THEOREM_FAILED")

    def test_09_cli_write_standalone_check_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cert.json"
            buf_w = io.StringIO()
            with mock.patch("sys.stdout", buf_w):
                rc_w = mod.main(["--write", str(p)])
            self.assertEqual(rc_w, 0)
            written_meta = json.loads(buf_w.getvalue())
            self.assertEqual(written_meta["status"], "WRITTEN")

            buf_s = io.StringIO()
            with mock.patch("sys.stdout", buf_s):
                rc_s = mod.main(["--standalone"])
            self.assertEqual(rc_s, 0)
            self.assertEqual(p.read_text(encoding="utf-8"), buf_s.getvalue())

            buf_c = io.StringIO()
            with mock.patch("sys.stdout", buf_c):
                rc_c = mod.main(["--check", str(p)])
            self.assertEqual(rc_c, 0)
            self.assertEqual(json.loads(buf_c.getvalue())["status"], "PASS")

            # Validly re-hashed semantic tamper must fail LIVE_RECOMPUTE_MISMATCH
            forged = json.loads(p.read_text(encoding="utf-8"))
            forged["t3_orthogonal_w13_obs4b"]["plane_orth_retention_sq"] = "99/100"
            payload = {k: forged[k] for k in forged if k not in ("payload_sha256", "certificate_sha256")}
            forged["payload_sha256"] = hashlib.sha256(mod._canonical_json_bytes(payload)).hexdigest()
            body = dict(payload)
            body["payload_sha256"] = forged["payload_sha256"]
            forged["certificate_sha256"] = hashlib.sha256(mod._canonical_json_bytes(body)).hexdigest()
            forged_path = Path(td) / "forged.json"
            forged_path.write_text(json.dumps(forged), encoding="utf-8")
            with self.assertRaises(mod.CayleySteeringError) as cm:
                mod.check_certificate_file(forged_path)
            self.assertEqual(cm.exception.code, "LIVE_RECOMPUTE_MISMATCH")

            # Missing / corrupt JSON -> exit code 2
            bad_path = Path(td) / "bad.json"
            bad_path.write_text("{not json", encoding="utf-8")
            err_buf = io.StringIO()
            with mock.patch("sys.stderr", err_buf):
                rc_bad = mod.main(["--check", str(bad_path)])
            self.assertEqual(rc_bad, 2)
            self.assertIn("READ_OR_JSON_ERR", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
