#!/usr/bin/env python3
"""Track S131 (EXP-Q29d / PREREG-W13): Pure-Q Exact Algebraic Oracle for
Rational Cayley Projective Tangent Steering, 2D-Plane Cayley Rotation,
splash#864 Algebraic Equivalence, LoopCD Chord Damping, and W13-OBS-4b
Collateral Orthogonal Shrinkage Obstruction.

Zero IEEE-754 floats (zero float literals in AST; int / fractions.Fraction only).
Zero bare asserts. Fail-closed CayleySteeringError on all invalid/tampered inputs.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import hmac
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_S131 = "aletheia.s131.rational_cayley_steering.v1"
PREREG_W13_SHA256 = "a3db34dbfd54fb4b081483b614f1a409434a35d009e84c09f7daa8d3deefa3cd"
MAX_JSON_DEPTH = 32
MAX_INT_ABS = 10**18


class CayleySteeringError(ValueError):
    """Fail-closed error for Track S131 pure-Q Cayley steering verification."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"[{code}] {detail}")


def require_ok(cond: bool, code: str, detail: str) -> None:
    if not cond:
        raise CayleySteeringError(code, detail)


def check_frac(val: Any, name: str) -> Fraction:
    if type(val) is Fraction:
        require_ok(abs(val.numerator) <= MAX_INT_ABS and val.denominator <= MAX_INT_ABS, "FRAC_RANGE", name)
        return val
    if type(val) is int:
        require_ok(abs(val) <= MAX_INT_ABS, "INT_RANGE", name)
        return Fraction(val, 1)
    raise CayleySteeringError("BAD_FRAC", f"{name} must be Fraction or int")


def check_vec(vec: Any, name: str) -> Tuple[Fraction, ...]:
    require_ok(type(vec) in (list, tuple), "BAD_VEC_TYPE", f"{name} must be list or tuple")
    require_ok(len(vec) >= 2, "BAD_VEC_DIM", f"{name} must have dim >= 2")
    return tuple(check_frac(x, f"{name}[{i}]") for i, x in enumerate(vec))


def frac_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}"


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def validate_json_tree_no_floats(root: Any, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Iterative depth-capped JSON tree check rejecting floats and non-str keys."""
    stack: List[Tuple[Any, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        require_ok(depth <= max_depth, "JSON_DEPTH", "JSON nesting exceeds cap")
        t = type(node)
        if t is float:
            raise CayleySteeringError("FLOAT_FORBIDDEN", "Float forbidden in pure-Q certificate")
        if t is dict:
            for k, v in node.items():
                require_ok(type(k) is str, "BAD_KEY", "Dict key must be str")
                stack.append((v, depth + 1))
        elif t is list:
            for item in node:
                stack.append((item, depth + 1))
        elif t in (int, str, bool) or node is None:
            continue
        else:
            raise CayleySteeringError("BAD_JSON_TYPE", f"Unsupported type {t.__name__}")


# ---------------------------------------------------------------------------
# Pure-Q Exact Vector & Matrix Primitives
# ---------------------------------------------------------------------------


def vec_dot(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    require_ok(len(a) == len(b), "DIM_MISMATCH", "vec_dot dimension mismatch")
    total = Fraction(0, 1)
    for x, y in zip(a, b):
        total += x * y
    return total


def vec_norm_sq(a: Sequence[Fraction]) -> Fraction:
    return vec_dot(a, a)


def vec_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[Fraction, ...]:
    require_ok(len(a) == len(b), "DIM_MISMATCH", "vec_add dimension mismatch")
    return tuple(x + y for x, y in zip(a, b))


def vec_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[Fraction, ...]:
    require_ok(len(a) == len(b), "DIM_MISMATCH", "vec_sub dimension mismatch")
    return tuple(x - y for x, y in zip(a, b))


def vec_scale(s: Fraction, a: Sequence[Fraction]) -> Tuple[Fraction, ...]:
    return tuple(s * x for x in a)


def mat_eye(n: int) -> Tuple[Tuple[Fraction, ...], ...]:
    require_ok(type(n) is int and n >= 2, "BAD_MAT_DIM", "Matrix dim must be int >= 2")
    return tuple(tuple(Fraction(1, 1) if i == j else Fraction(0, 1) for j in range(n)) for i in range(n))


def mat_transpose(m: Sequence[Sequence[Fraction]]) -> Tuple[Tuple[Fraction, ...], ...]:
    n = len(m)
    return tuple(tuple(m[r][c] for r in range(n)) for c in range(n))


def mat_vec_mul(m: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> Tuple[Fraction, ...]:
    return tuple(vec_dot(row, v) for row in m)


def mat_mul(a: Sequence[Sequence[Fraction]], b: Sequence[Sequence[Fraction]]) -> Tuple[Tuple[Fraction, ...], ...]:
    bt = mat_transpose(b)
    return tuple(tuple(vec_dot(row, col) for col in bt) for row in a)


def mat_solve_and_det_q(
    a_mat: Sequence[Sequence[Fraction]],
    b_mat: Sequence[Sequence[Fraction]],
) -> Tuple[Tuple[Tuple[Fraction, ...], ...], Fraction]:
    """Exact Gauss-Jordan solver over Q returning (X = A^{-1} B, det(A))."""
    n = len(a_mat)
    require_ok(n >= 2 and len(b_mat) == n, "BAD_SOLVE_DIM", "Square dimension mismatch")
    left = [list(row) for row in a_mat]
    right = [list(row) for row in b_mat]
    det = Fraction(1, 1)
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if left[r][col] != 0:
                piv = r
                break
        require_ok(piv != -1, "SINGULAR_MATRIX", "Singular matrix in exact Q solver")
        if piv != col:
            left[col], left[piv] = left[piv], left[col]
            right[col], right[piv] = right[piv], right[col]
            det = -det
        pv = left[col][col]
        det *= pv
        inv_pv = Fraction(1, 1) / pv
        left[col] = [x * inv_pv for x in left[col]]
        right[col] = [x * inv_pv for x in right[col]]
        for r in range(n):
            if r != col and left[r][col] != 0:
                factor = left[r][col]
                left[r] = [left[r][j] - factor * left[col][j] for j in range(n)]
                right[r] = [right[r][j] - factor * right[col][j] for j in range(n)]
    return tuple(tuple(row) for row in right), det


# ---------------------------------------------------------------------------
# Exact Rational Cayley Steering Operators
# ---------------------------------------------------------------------------


def tangent_project_q(h: Any, v: Any) -> Tuple[Fraction, ...]:
    """Project v onto tangent space T_h S^{d-1} where ||h||^2 == 1."""
    hv = check_vec(h, "h")
    vv = check_vec(v, "v")
    require_ok(vec_norm_sq(hv) == Fraction(1, 1), "NON_UNIT_H", "h must have exact unit squared norm 1")
    proj = vec_dot(vv, hv)
    return vec_sub(vv, vec_scale(proj, hv))


def rank2_skew_generator_q(
    e_src: Sequence[Fraction],
    e_tgt: Sequence[Fraction],
    alpha: Fraction,
) -> Tuple[Tuple[Fraction, ...], ...]:
    """Build exact rank-2 skew-symmetric generator A = alpha * (e_tgt e_src^T - e_src e_tgt^T)."""
    n = len(e_src)
    return tuple(
        tuple(alpha * (e_tgt[i] * e_src[j] - e_src[i] * e_tgt[j]) for j in range(n))
        for i in range(n)
    )


def cayley_matrix_from_skew_q(
    a_skew: Sequence[Sequence[Fraction]],
    half_scale: bool = True,
) -> Tuple[Tuple[Tuple[Fraction, ...], ...], Fraction]:
    """Compute exact Q = (I - s*A)^{-1} (I + s*A) in SO(d, Q) where s in {1/2, 1}, returning (Q, det(Q))."""
    n = len(a_skew)
    scale = Fraction(1, 2) if half_scale else Fraction(1, 1)
    lhs = tuple(
        tuple((Fraction(1, 1) if i == j else Fraction(0, 1)) - scale * a_skew[i][j] for j in range(n))
        for i in range(n)
    )
    rhs = tuple(
        tuple((Fraction(1, 1) if i == j else Fraction(0, 1)) + scale * a_skew[i][j] for j in range(n))
        for i in range(n)
    )
    q_mat, _ = mat_solve_and_det_q(lhs, rhs)
    _, det_q = mat_solve_and_det_q(q_mat, mat_eye(n))
    return q_mat, det_q


def cayley_tangent_step_q(
    h: Any,
    v: Any,
    alpha: Any,
    half_scale: bool = True,
) -> Dict[str, Any]:
    """Closed-form SFU-free Rational Cayley Tangent Steering on S^{d-1}.

    Convention A (half_scale=True): Q = (I - A/2)^{-1}(I + A/2) with A = alpha*(v_perp h^T - h v_perp^T),
      c^2 = (alpha^2 / 4) * ||v_perp||^2, h' = ((1 - c^2) * h + alpha * v_perp) / (1 + c^2).
    Convention B (half_scale=False): Q = (I - A)^{-1}(I + A),
      c^2 = alpha^2 * ||v_perp||^2, h' = ((1 - c^2) * h + 2 * alpha * v_perp) / (1 + c^2).
    """
    hv = check_vec(h, "h")
    vv = check_vec(v, "v")
    av = check_frac(alpha, "alpha")
    v_perp = tangent_project_q(hv, vv)
    n_sq = vec_norm_sq(v_perp)
    if half_scale:
        c_sq = (av * av * n_sq) / Fraction(4, 1)
        lin_coeff = av
    else:
        c_sq = av * av * n_sq
        lin_coeff = Fraction(2, 1) * av
    denom = Fraction(1, 1) + c_sq
    h_num = vec_add(vec_scale(Fraction(1, 1) - c_sq, hv), vec_scale(lin_coeff, v_perp))
    h_prime = vec_scale(Fraction(1, 1) / denom, h_num)
    return {
        "h_prime": h_prime,
        "v_perp": v_perp,
        "c_sq": c_sq,
        "norm_sq_after": vec_norm_sq(h_prime),
    }


def cayley_plane_step_q(
    h: Any,
    e0: Any,
    e1: Any,
    alpha: Any,
) -> Dict[str, Any]:
    """Exact 2D-Plane Rational Cayley Rotation in span{e0, e1} (eliminates W13-OBS-4b shrinkage)."""
    hv = check_vec(h, "h")
    u0 = check_vec(e0, "e0")
    u1 = check_vec(e1, "e1")
    av = check_frac(alpha, "alpha")
    require_ok(vec_norm_sq(hv) == Fraction(1, 1), "NON_UNIT_H", "h must have exact unit squared norm 1")
    require_ok(vec_norm_sq(u0) == Fraction(1, 1) and vec_norm_sq(u1) == Fraction(1, 1), "NON_UNIT_BASIS", "e0, e1 must be unit")
    require_ok(vec_dot(u0, u1) == Fraction(0, 1), "NON_ORTH_BASIS", "e0 and e1 must be orthogonal")

    t = av / Fraction(2, 1)
    t_sq = t * t
    denom = Fraction(1, 1) + t_sq
    cos_q = (Fraction(1, 1) - t_sq) / denom
    sin_q = (Fraction(2, 1) * t) / denom

    p0 = vec_dot(hv, u0)
    p1 = vec_dot(hv, u1)
    delta0 = (cos_q - Fraction(1, 1)) * p0 - sin_q * p1
    delta1 = sin_q * p0 + (cos_q - Fraction(1, 1)) * p1
    h_prime = vec_add(hv, vec_add(vec_scale(delta0, u0), vec_scale(delta1, u1)))
    return {
        "h_prime": h_prime,
        "cos_q": cos_q,
        "sin_q": sin_q,
        "norm_sq_after": vec_norm_sq(h_prime),
    }


def naive_additive_step_q(h: Any, v: Any, alpha: Any) -> Tuple[Fraction, ...]:
    hv = check_vec(h, "h")
    vv = check_vec(v, "v")
    av = check_frac(alpha, "alpha")
    return vec_add(hv, vec_scale(av, vv))


# ---------------------------------------------------------------------------
# Theorem Certifications (T1, T2, T3)
# ---------------------------------------------------------------------------


def certify_t1_norm_and_linear_system() -> Dict[str, Any]:
    """T1: Exact S^{d-1} norm conservation, direct linear-system Cayley solve Q in SO(d, Q),
    Convention-A/B factor-of-2 equivalence, radial-parallel immunity, and naive additive radial bleed.
    """
    cases = [
        (
            "s3_pure_tangent",
            (Fraction(1, 3), Fraction(2, 3), Fraction(2, 3), Fraction(0, 1)),
            (Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)),
            Fraction(3, 2),
        ),
        (
            "s3_non_tangent",
            (Fraction(3, 7), Fraction(2, 7), Fraction(6, 7), Fraction(0, 1)),
            (Fraction(1, 1), Fraction(0, 1), Fraction(1, 2), Fraction(1, 1)),
            Fraction(4, 3),
        ),
        (
            "s7_non_tangent",
            (
                Fraction(1, 5),
                Fraction(2, 5),
                Fraction(2, 5),
                Fraction(2, 5),
                Fraction(2, 5),
                Fraction(2, 5),
                Fraction(0, 1),
                Fraction(2, 5),
            ),
            (
                Fraction(1, 2),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(1, 1),
                Fraction(0, 1),
            ),
            Fraction(5, 4),
        ),
    ]

    records: List[Dict[str, Any]] = []
    all_case_ok = True
    for label, h, v, alpha in cases:
        res_a = cayley_tangent_step_q(h, v, alpha, half_scale=True)
        res_b = cayley_tangent_step_q(h, v, alpha / Fraction(2, 1), half_scale=False)
        a_skew = rank2_skew_generator_q(h, res_a["v_perp"], alpha)
        n = len(h)
        skew_ok = all(a_skew[i][j] + a_skew[j][i] == Fraction(0, 1) for i in range(n) for j in range(n))
        q_mat, det_q = cayley_matrix_from_skew_q(a_skew, half_scale=True)
        eye = mat_eye(n)
        orth_ok = mat_mul(mat_transpose(q_mat), q_mat) == eye
        q_h = mat_vec_mul(q_mat, h)
        lin_match = q_h == res_a["h_prime"]
        conv_ab_match = res_a["h_prime"] == res_b["h_prime"]
        unit_norm_ok = res_a["norm_sq_after"] == Fraction(1, 1)
        det_ok = det_q == Fraction(1, 1)

        h_add = naive_additive_step_q(h, v, alpha)
        add_norm_sq = vec_norm_sq(h_add)
        expected_add_sq = Fraction(1, 1) + Fraction(2, 1) * alpha * vec_dot(v, h) + alpha * alpha * vec_norm_sq(v)
        radial_bleed_ok = all((add_norm_sq == expected_add_sq, add_norm_sq > Fraction(1, 1)))

        case_ok = all((skew_ok, orth_ok, lin_match, conv_ab_match, unit_norm_ok, det_ok, radial_bleed_ok))
        all_case_ok = all((all_case_ok, case_ok))
        records.append(
            {
                "label": label,
                "dim": n,
                "alpha": frac_str(alpha),
                "c_sq": frac_str(res_a["c_sq"]),
                "cayley_norm_sq": frac_str(res_a["norm_sq_after"]),
                "naive_additive_norm_sq": frac_str(add_norm_sq),
                "det_q": frac_str(det_q),
                "case_passed": case_ok,
            }
        )

    # Radial-parallel degeneracy control: v = 2*h -> v_perp == 0 -> h' == h identically, additive inflates
    h_rad = (Fraction(1, 3), Fraction(2, 3), Fraction(2, 3), Fraction(0, 1))
    v_rad = vec_scale(Fraction(2, 1), h_rad)
    rad_res = cayley_tangent_step_q(h_rad, v_rad, Fraction(1, 2), half_scale=True)
    h_rad_add = naive_additive_step_q(h_rad, v_rad, Fraction(1, 2))
    radial_immune_ok = all(
        (
            rad_res["h_prime"] == h_rad,
            rad_res["c_sq"] == Fraction(0, 1),
            vec_norm_sq(h_rad_add) == Fraction(4, 1),
        )
    )

    passed = all((all_case_ok, radial_immune_ok))
    return {
        "theorem_id": "T1_H3B_NORM_AND_SO_D_LINEAR_SYSTEM",
        "cases": records,
        "radial_parallel_immune": radial_immune_ok,
        "radial_additive_norm_sq": frac_str(vec_norm_sq(h_rad_add)),
        "passed": passed,
    }


def certify_t2_monotonicity_splash_loopcd() -> Dict[str, Any]:
    """T2: Exact monotonicity on c in [0, 1], peak at c == 1 (theta = pi/2),
    bounded anti-wraparound, exact algebraic equivalence to splash#864 projective tangent
    under beta = alpha / (1 - c^2) (zero sqrt!), and Track S121 LoopCD chord contraction.
    """
    h = (Fraction(3, 5), Fraction(4, 5), Fraction(0, 1), Fraction(0, 1))
    v = (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1))  # unit tangent: ||v_perp|| == 1
    c_grid = [
        Fraction(1, 4),
        Fraction(1, 2),
        Fraction(3, 4),
        Fraction(1, 1),
        Fraction(3, 2),
        Fraction(2, 1),
        Fraction(4, 1),
    ]
    gamma = Fraction(1, 2)

    sweep: List[Dict[str, Any]] = []
    align_vals: List[Fraction] = []
    all_step_ok = True
    for c in c_grid:
        alpha = Fraction(2, 1) * c
        res = cayley_tangent_step_q(h, v, alpha, half_scale=True)
        h_prime = res["h_prime"]
        align = vec_dot(h_prime, v)
        expected_align = (Fraction(2, 1) * c) / (Fraction(1, 1) + c * c)
        rho_sq = align * align
        dot_h = vec_dot(h_prime, h)
        expected_dot_h = (Fraction(1, 1) - c * c) / (Fraction(1, 1) + c * c)
        chord_sq = vec_norm_sq(vec_sub(h_prime, h))
        expected_chord_sq = (Fraction(4, 1) * c * c) / (Fraction(1, 1) + c * c)

        # LoopCD chord damping: c -> gamma * c strictly contracts squared chord length
        res_damp = cayley_tangent_step_q(h, v, gamma * alpha, half_scale=True)
        damp_chord_sq = vec_norm_sq(vec_sub(res_damp["h_prime"], h))
        expected_ratio = (gamma * gamma * (Fraction(1, 1) + c * c)) / (Fraction(1, 1) + gamma * gamma * c * c)
        loopcd_ok = all((damp_chord_sq == expected_ratio * chord_sq, expected_ratio < Fraction(1, 1)))

        splash_eq_ok = True
        alpha_eff_str = "pole_pi_over_2"
        if c < Fraction(1, 1):
            alpha_eff = alpha / (Fraction(1, 1) - c * c)
            alpha_eff_str = frac_str(alpha_eff)
            # Projective tangent denominator^2 == ((1 + c^2)/(1 - c^2))^2 is an EXACT rational square!
            proj_denom_sq = Fraction(1, 1) + alpha_eff * alpha_eff
            rat_denom = (Fraction(1, 1) + c * c) / (Fraction(1, 1) - c * c)
            h_proj = vec_scale(Fraction(1, 1) / rat_denom, vec_add(h, vec_scale(alpha_eff, v)))
            splash_eq_ok = all((proj_denom_sq == rat_denom * rat_denom, h_proj == h_prime))

        step_ok = all(
            (
                res["c_sq"] == c * c,
                align == expected_align,
                dot_h == expected_dot_h,
                chord_sq == expected_chord_sq,
                chord_sq < Fraction(4, 1),
                rho_sq <= Fraction(1, 1),
                loopcd_ok,
                splash_eq_ok,
            )
        )
        all_step_ok = all((all_step_ok, step_ok))
        align_vals.append(align)
        sweep.append(
            {
                "c": frac_str(c),
                "alpha": frac_str(alpha),
                "align_v": frac_str(align),
                "dot_h": frac_str(dot_h),
                "chord_sq": frac_str(chord_sq),
                "loopcd_contract_ratio": frac_str(expected_ratio),
                "splash864_alpha_eff": alpha_eff_str,
                "step_passed": step_ok,
            }
        )

    # Strict monotonic increase for c in {1/4, 1/2, 3/4, 1}, exact peak == 1 at c == 1, strict decrease for c > 1
    mono_inc_ok = align_vals[0] < align_vals[1] < align_vals[2] < align_vals[3]
    peak_ok = all((align_vals[3] == Fraction(1, 1), sweep[3]["dot_h"] == "0/1"))
    post_peak_dec_ok = align_vals[3] > align_vals[4] > align_vals[5] > align_vals[6] > Fraction(0, 1)
    passed = all((all_step_ok, mono_inc_ok, peak_ok, post_peak_dec_ok))
    return {
        "theorem_id": "T2_MONOTONICITY_SPLASH864_AND_LOOPCD",
        "sweep": sweep,
        "strict_monotone_0_to_1": mono_inc_ok,
        "exact_peak_at_c_eq_1": peak_ok,
        "strict_post_peak_saturation": post_peak_dec_ok,
        "passed": passed,
    }


def certify_t3_orthogonal_and_w13_obs4b() -> Dict[str, Any]:
    """T3: Orthogonal-subspace invariance & W13-OBS-4b Collateral Orthogonal Shrinkage Obstruction.

    On S^7 with superposition state h carrying both attribute-plane component (e0, e1) and
    encoded orthogonal task feature u_enc (u_enc . h = 4/5 != 0, u_enc perp span{e0, e1}) plus
    unencoded probe u_zero (u_zero perp span{h, e0, e1}):
      1. Unencoded complement: Q_tan u_zero == u_zero and <u_zero, h'_tan> == 0/1.
      2. 2D-Plane Cayley Q_plane(e0, e1; alpha): exact norm 1/1, exact SO(8) matrix match,
         AND exact 1/1 preservation <u_enc, Q_plane h> == <u_enc, h> (0/1 W13-OBS-4b shrinkage!).
      3. Post-Renormalized Additive (splash#864) AND State-Dependent Cayley Tangent:
         both exhibit exact W13-OBS-4b shrinkage R^2 < 1 on <u_enc, h'> (identical under beta = alpha/(1-c^2)!).
    """
    h = (
        Fraction(3, 5),
        Fraction(0, 1),
        Fraction(12, 25),
        Fraction(16, 25),
        Fraction(0, 1),
        Fraction(0, 1),
        Fraction(0, 1),
        Fraction(0, 1),
    )
    e0 = (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))
    e1 = (Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))
    u_enc = (Fraction(0, 1), Fraction(0, 1), Fraction(3, 5), Fraction(4, 5), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))
    u_zero = (Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))

    alpha = Fraction(1, 1)  # c = 1/2, t = 1/2 -> cos=3/5, sin=4/5 (exact Pythagorean 3-4-5 rotation!)
    base_u_enc = vec_dot(u_enc, h)
    setup_ok = all(
        (
            vec_norm_sq(h) == Fraction(1, 1),
            base_u_enc == Fraction(4, 5),
            vec_dot(u_enc, e0) == Fraction(0, 1),
            vec_dot(u_enc, e1) == Fraction(0, 1),
            vec_dot(u_zero, h) == Fraction(0, 1),
            vec_dot(u_zero, e1) == Fraction(0, 1),
        )
    )

    # 1. State-dependent Cayley Tangent along v = e1
    tan_res = cayley_tangent_step_q(h, e1, alpha, half_scale=True)
    a_tan = rank2_skew_generator_q(h, tan_res["v_perp"], alpha)
    q_tan, det_tan = cayley_matrix_from_skew_q(a_tan, half_scale=True)
    zero_leak_ok = all(
        (
            mat_vec_mul(q_tan, u_zero) == u_zero,
            vec_dot(u_zero, tan_res["h_prime"]) == Fraction(0, 1),
            det_tan == Fraction(1, 1),
        )
    )

    # 2. 2D-Plane Rational Cayley Rotation in span{e0, e1}
    plane_res = cayley_plane_step_q(h, e0, e1, alpha)
    a_plane = rank2_skew_generator_q(e0, e1, alpha)
    q_plane, det_plane = cayley_matrix_from_skew_q(a_plane, half_scale=True)
    plane_orth_ok = all((mat_mul(mat_transpose(q_plane), q_plane) == mat_eye(8), det_plane == Fraction(1, 1)))
    plane_vec_match = mat_vec_mul(q_plane, h) == plane_res["h_prime"]
    plane_u_enc = vec_dot(u_enc, plane_res["h_prime"])
    plane_zero_shrink_ok = all(
        (
            plane_res["norm_sq_after"] == Fraction(1, 1),
            plane_u_enc == base_u_enc,
            vec_dot(e1, plane_res["h_prime"]) == Fraction(12, 25),
        )
    )

    # 3. Exact W13-OBS-4b Shrinkage on u_enc for State-Dependent Tangent & Post-Renorm Additive (splash#864)
    c_sq = tan_res["c_sq"]  # 1/4
    tan_u_enc = vec_dot(u_enc, tan_res["h_prime"])
    tan_ret_sq = (tan_u_enc * tan_u_enc) / (base_u_enc * base_u_enc)
    expected_tan_ret_sq = ((Fraction(1, 1) - c_sq) / (Fraction(1, 1) + c_sq)) ** 2  # (3/5)^2 = 9/25

    # Matched splash#864 renormalized additive step beta = alpha / (1 - c^2) = 4/3
    beta_splash = alpha / (Fraction(1, 1) - c_sq)
    renorm_denom_sq = vec_norm_sq(naive_additive_step_q(h, e1, beta_splash))  # 1 + (4/3)^2 = 25/9
    renorm_ret_sq = Fraction(1, 1) / renorm_denom_sq  # 9/25
    obs4b_shrinkage_ok = all(
        (
            tan_ret_sq == expected_tan_ret_sq,
            renorm_ret_sq == expected_tan_ret_sq,
            renorm_ret_sq < Fraction(1, 1),
        )
    )

    passed = all((setup_ok, zero_leak_ok, plane_orth_ok, plane_vec_match, plane_zero_shrink_ok, obs4b_shrinkage_ok))
    return {
        "theorem_id": "T3_ORTHOGONAL_INVARIANCE_AND_W13_OBS4B",
        "alpha": frac_str(alpha),
        "base_u_enc_dot_h": frac_str(base_u_enc),
        "plane_u_enc_dot_h_prime": frac_str(plane_u_enc),
        "plane_attr_e1_readout": frac_str(vec_dot(e1, plane_res["h_prime"])),
        "tan_u_enc_dot_h_prime": frac_str(tan_u_enc),
        "tan_orth_retention_sq": frac_str(tan_ret_sq),
        "splash864_beta_matched": frac_str(beta_splash),
        "splash864_orth_retention_sq": frac_str(renorm_ret_sq),
        "plane_orth_retention_sq": "1/1",
        "unencoded_zero_leak": zero_leak_ok,
        "w13_obs4b_shrinkage_certified": obs4b_shrinkage_ok,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Fail-Closed Certificate Builder & Verifier
# ---------------------------------------------------------------------------


def validate_certificate_payload(cert: Any) -> None:
    """Fail-closed semantic & cryptographic validation enforced on BOTH build and check."""
    validate_json_tree_no_floats(cert)
    require_ok(type(cert) is dict, "BAD_CERT_ROOT", "Certificate root must be dict")
    required_keys = (
        "schema",
        "prereg_w13_sha256",
        "zero_floats",
        "t1_norm_and_so_d",
        "t2_monotonicity_splash_loopcd",
        "t3_orthogonal_w13_obs4b",
        "all_passed",
        "payload_sha256",
        "certificate_sha256",
    )
    for k in required_keys:
        require_ok(k in cert, "MISSING_KEY", f"Missing required key {k}")

    require_ok(cert["schema"] == SCHEMA_S131, "BAD_SCHEMA", "Schema mismatch")
    require_ok(cert["prereg_w13_sha256"] == PREREG_W13_SHA256, "BAD_PREREG", "PREREG-W13 SHA-256 mismatch")
    require_ok(cert["zero_floats"] is True, "BAD_ZERO_FLOATS", "zero_floats must be True")

    t1 = cert["t1_norm_and_so_d"]
    t2 = cert["t2_monotonicity_splash_loopcd"]
    t3 = cert["t3_orthogonal_w13_obs4b"]
    require_ok(type(t1) is dict and type(t2) is dict and type(t3) is dict, "BAD_THEOREM_DICT", "Theorem sections must be dicts")
    t1_p = t1.get("passed")
    t2_p = t2.get("passed")
    t3_p = t3.get("passed")
    require_ok(type(t1_p) is bool and type(t2_p) is bool and type(t3_p) is bool, "BAD_PASS_FLAG", "Theorem passed flags must be bool")
    require_ok(t1_p and t2_p and t3_p, "THEOREM_FAILED", "One or more theorem certifications failed")
    require_ok(cert["all_passed"] is True, "ALL_PASSED_FALSE", "all_passed must be True")

    payload = {
        "schema": cert["schema"],
        "prereg_w13_sha256": cert["prereg_w13_sha256"],
        "zero_floats": cert["zero_floats"],
        "t1_norm_and_so_d": t1,
        "t2_monotonicity_splash_loopcd": t2,
        "t3_orthogonal_w13_obs4b": t3,
        "all_passed": cert["all_passed"],
    }
    expected_payload_sha = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    got_payload_sha = cert["payload_sha256"]
    require_ok(
        type(got_payload_sha) is str and hmac.compare_digest(got_payload_sha, expected_payload_sha),
        "PAYLOAD_SHA_MISMATCH",
        "payload_sha256 digest mismatch",
    )

    body_for_cert_sha = dict(payload)
    body_for_cert_sha["payload_sha256"] = expected_payload_sha
    expected_cert_sha = hashlib.sha256(_canonical_json_bytes(body_for_cert_sha)).hexdigest()
    got_cert_sha = cert["certificate_sha256"]
    require_ok(
        type(got_cert_sha) is str and hmac.compare_digest(got_cert_sha, expected_cert_sha),
        "CERT_SHA_MISMATCH",
        "certificate_sha256 digest mismatch",
    )


def build_certificate() -> Dict[str, Any]:
    t1 = certify_t1_norm_and_linear_system()
    t2 = certify_t2_monotonicity_splash_loopcd()
    t3 = certify_t3_orthogonal_and_w13_obs4b()
    all_passed = all((bool(t1["passed"]), bool(t2["passed"]), bool(t3["passed"])))
    payload: Dict[str, Any] = {
        "schema": SCHEMA_S131,
        "prereg_w13_sha256": PREREG_W13_SHA256,
        "zero_floats": True,
        "t1_norm_and_so_d": t1,
        "t2_monotonicity_splash_loopcd": t2,
        "t3_orthogonal_w13_obs4b": t3,
        "all_passed": all_passed,
    }
    payload_sha = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    cert = dict(payload)
    cert["payload_sha256"] = payload_sha
    cert["certificate_sha256"] = hashlib.sha256(_canonical_json_bytes(cert)).hexdigest()
    validate_certificate_payload(cert)
    return cert


def check_certificate_file(path: Path) -> Dict[str, Any]:
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise CayleySteeringError("READ_OR_JSON_ERR", f"Failed to read/parse certificate: {exc}") from exc
    validate_certificate_payload(data)
    expected = build_certificate()
    require_ok(
        hmac.compare_digest(data["certificate_sha256"], expected["certificate_sha256"]),
        "LIVE_RECOMPUTE_MISMATCH",
        "Certificate does not match live pure-Q recomputation",
    )
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Track S131 Pure-Q Rational Cayley Steering Oracle")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--standalone", action="store_true", help="Print canonical JSON certificate to stdout (default)")
    group.add_argument("--write", type=Path, help="Write canonical JSON certificate to path")
    group.add_argument("--check", type=Path, help="Fail-closed verify certificate JSON against live recomputation")
    args = parser.parse_args(argv)
    try:
        if args.check is not None:
            cert = check_certificate_file(args.check)
            print(json.dumps({"status": "PASS", "certificate_sha256": cert["certificate_sha256"]}, sort_keys=True))
            return 0
        cert = build_certificate()
        out_text = json.dumps(cert, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
        if args.write is not None:
            args.write.write_text(out_text, encoding="utf-8")
            print(json.dumps({"status": "WRITTEN", "path": str(args.write), "certificate_sha256": cert["certificate_sha256"]}, sort_keys=True))
            return 0
        sys.stdout.write(out_text)
        return 0
    except CayleySteeringError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
