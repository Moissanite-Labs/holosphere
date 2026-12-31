#!/usr/bin/env python3
"""
Part I Empirical Companion (oracle_class = fp32_numerical) for Track H1:
  Spinor-Barrington Commutator Stability Separation & Depth-3 Nilpotent Refresh.

Explicitly separated from Part E (exact-Q / Z[phi] / Q(s) / dyadic __int128 / Lean v4.36.0).
Uses pure Python stdlib (`math`, `struct`, `json`) with exact IEEE-754 binary32 rounding
via `struct.pack('<f', ...)` to reproduce:
  1. Depth-64 FP32 zero-refresh self-healing of the Hurwitz order-6 2I gate (rho = 1/phi)
     versus exponential blowup of the exact Track S119 C10+ gate (chi_S(phi) = 0, rho = phi).
  2. Quadratic self-healing of the exact c = 0 depth-3 nilpotent refresh map f^3
     (S^3 = 0, S^2 != 0), reporting BOTH genuine IEEE-754 binary32 execution
     (err(eps)/eps^2 ~ 2.147 at eps = 1e-3) and the binary64 reference (err/eps^2 ~ 1.964).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

Quat = Tuple[float, float, float, float]
Mat3 = List[List[float]]


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def q_mul(a: Quat, b: Quat, use_f32: bool = False) -> Quat:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    if use_f32:
        return (f32(w), f32(x), f32(y), f32(z))
    return (w, x, y, z)


def q_conj(a: Quat) -> Quat:
    return (a[0], -a[1], -a[2], -a[3])


def q_norm(a: Quat, use_f32: bool = False) -> Quat:
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3])
    if use_f32:
        nf = f32(n)
        return (f32(a[0] / nf), f32(a[1] / nf), f32(a[2] / nf), f32(a[3] / nf))
    return (a[0] / n, a[1] / n, a[2] / n, a[3] / n)


def q_ad(q: Quat) -> Mat3:
    w, x, y, z = q
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]


def mat3_mul(A: Mat3, B: Mat3) -> Mat3:
    return [
        [sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def mat3_sub(A: Mat3, B: Mat3) -> Mat3:
    return [[A[i][j] - B[i][j] for j in range(3)] for i in range(3)]


def mat3_add(A: Mat3, B: Mat3) -> Mat3:
    return [[A[i][j] + B[i][j] for j in range(3)] for i in range(3)]


def mat3_T(A: Mat3) -> Mat3:
    return [[A[j][i] for j in range(3)] for i in range(3)]


def char_poly_3(M: Mat3) -> Tuple[float, float, float]:
    T = M[0][0] + M[1][1] + M[2][2]
    m01 = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    m02 = M[0][0] * M[2][2] - M[0][2] * M[2][0]
    m12 = M[1][1] * M[2][2] - M[1][2] * M[2][1]
    E = m01 + m02 + m12
    D = (
        M[0][0] * m12
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )
    return (T, E, D)


def gate_S_char_poly(g: Quat, P: Quat, Q: Quat) -> Tuple[float, float, float]:
    a = q_mul(q_mul(P, g), q_conj(P))
    b = q_mul(q_mul(Q, g), q_conj(Q))
    Ra, Rb = q_ad(a), q_ad(b)
    I3 = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    U = mat3_mul(mat3_mul(mat3_mul(Rb, Ra), mat3_sub(mat3_T(Rb), I3)), q_ad(P))
    V = mat3_mul(mat3_mul(Rb, mat3_sub(Ra, I3)), q_ad(Q))
    S = mat3_add(U, V)
    return char_poly_3(S)


def q_gate(u: Quat, v: Quat, P: Quat, Q: Quat, use_f32: bool = False) -> Quat:
    a = q_mul(q_mul(P, u, use_f32), q_conj(P), use_f32)
    b = q_mul(q_mul(Q, v, use_f32), q_conj(Q), use_f32)
    ab = q_mul(a, b, use_f32)
    ainv = q_conj(a)
    binv = q_conj(b)
    out = q_mul(q_mul(ab, ainv, use_f32), binv, use_f32)
    return q_norm(out, use_f32)


def q_dist(a: Quat, b: Quat) -> float:
    # Exact Kahan geodesic angle formula (avoids catastrophic cancellation in acos near 1)
    d_minus = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    d_plus = math.sqrt(sum((x + y) ** 2 for x, y in zip(a, b)))
    return 2.0 * math.atan2(min(d_minus, d_plus), max(d_minus, d_plus))


def q_perturb(g: Quat, axis: Tuple[float, float, float], eps: float, use_f32: bool = False) -> Quat:
    an = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
    u = (axis[0] / an, axis[1] / an, axis[2] / an)
    c = math.cos(eps / 2.0)
    s = math.sin(eps / 2.0)
    dq = (c, s * u[0], s * u[1], s * u[2])
    out = q_mul(g, dq, use_f32=False)
    return q_norm(out, use_f32=use_f32)


def build_2i_float() -> List[Quat]:
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi
    elems: List[Quat] = []
    for s0 in (-1.0, 1.0):
        elems.append((s0, 0.0, 0.0, 0.0))
        elems.append((0.0, s0, 0.0, 0.0))
        elems.append((0.0, 0.0, s0, 0.0))
        elems.append((0.0, 0.0, 0.0, s0))
    for s0 in (-0.5, 0.5):
        for s1 in (-0.5, 0.5):
            for s2 in (-0.5, 0.5):
                for s3 in (-0.5, 0.5):
                    elems.append((s0, s1, s2, s3))
    even_perms = [
        (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2),
        (1, 0, 3, 2), (1, 2, 0, 3), (1, 3, 2, 0),
        (2, 0, 1, 3), (2, 1, 3, 0), (2, 3, 0, 1),
        (3, 0, 2, 1), (3, 1, 0, 2), (3, 2, 1, 0),
    ]
    vals = (0.0, 0.5, inv_phi / 2.0, phi / 2.0)
    for perm in even_perms:
        for sa in (-1.0, 1.0):
            for sb in (-1.0, 1.0):
                for sc in (-1.0, 1.0):
                    v = [0.0, 0.0, 0.0, 0.0]
                    v[perm[0]] = vals[0]
                    v[perm[1]] = sa * vals[1]
                    v[perm[2]] = sb * vals[2]
                    v[perm[3]] = sc * vals[3]
                    elems.append((v[0], v[1], v[2], v[3]))
    return elems


def run_fp32_depth64_experiment() -> Dict[str, Any]:
    s5 = math.sqrt(5.0)
    phi = (1.0 + s5) / 2.0
    inv_phi = 1.0 / phi
    elems = build_2i_float()

    # 1. Hurwitz order-6 2I contracting witness: chi_S(X) = X^2 (X + 1/phi), rho(S) = 1/phi
    g_h: Quat = (0.5, -0.5, -0.5, -0.5)
    P_h: Quat = (-inv_phi / 2.0, 0.0, 0.5, phi / 2.0)
    Q_h: Quat = (0.5, 0.5, -0.5, 0.5)
    if q_dist(q_gate(g_h, g_h, P_h, Q_h), g_h) > 1e-12:
        raise RuntimeError("Hurwitz order-6 closure failed")
    Th, Eh, Dh = gate_S_char_poly(g_h, P_h, Q_h)
    if abs(Th + inv_phi) > 1e-12 or abs(Eh) > 1e-12 or abs(Dh) > 1e-12:
        raise RuntimeError(f"Hurwitz witness char poly mismatch: {(Th, Eh, Dh)}")

    # 2. Exact Track S119 C10+ witness in 2I:
    #    g_s = (phi/2, 1/(2 phi), 1/2, 0) in 2I (even permutation (3,2,1,0) of (0, 1/2, 1/(2phi), phi/2))
    #    Require exact S119 characteristic polynomial (X - phi)(X^2 - (sqrt(5)-1)X + 3 - sqrt(5)):
    #    T = (3*sqrt(5) - 1)/2, E = 5 - sqrt(5), D = sqrt(5) - 1.
    g_s: Quat = (phi / 2.0, inv_phi / 2.0, 0.5, 0.0)
    if not any(max(abs(g_s[i] - e[i]) for i in range(4)) < 1e-12 for e in elems):
        raise RuntimeError("g_s is not in 2I")

    target_T = (3.0 * s5 - 1.0) / 2.0
    target_E = 5.0 - s5
    target_D = s5 - 1.0

    P_s: Quat | None = None
    Q_s: Quat | None = None
    for p in elems:
        a = q_mul(q_mul(p, g_s), q_conj(p))
        for q in elems:
            b = q_mul(q_mul(q, g_s), q_conj(q))
            comm = q_mul(q_mul(q_mul(a, b), q_conj(a)), q_conj(b))
            if max(abs(comm[i] - g_s[i]) for i in range(4)) < 1e-10:
                Ts, Es, Ds = gate_S_char_poly(g_s, p, q)
                if (
                    abs(Ts - target_T) < 1e-10
                    and abs(Es - target_E) < 1e-10
                    and abs(Ds - target_D) < 1e-10
                ):
                    P_s, Q_s = p, q
                    break
        if P_s is not None:
            break
    if P_s is None or Q_s is None:
        raise RuntimeError("Failed to locate exact Track S119 C10+ witness in 2I")

    Ts, Es, Ds = gate_S_char_poly(g_s, P_s, Q_s)
    chi_at_phi = phi ** 3 - Ts * (phi ** 2) + Es * phi - Ds
    if abs(chi_at_phi) > 1e-12:
        raise RuntimeError(f"S119 witness does not have eigenvalue phi: residual={chi_at_phi}")

    # Run depth-64 FP32 self-composition AND(x, x) from 1e-2 perturbation along (1, 2, -1)
    eps0 = 1e-2
    axis = (1.0, 2.0, -1.0)
    P_h32 = q_norm(P_h, use_f32=True)
    Q_h32 = q_norm(Q_h, use_f32=True)
    P_s32 = q_norm(P_s, use_f32=True)
    Q_s32 = q_norm(Q_s, use_f32=True)

    xh = q_perturb(g_h, axis, eps0, use_f32=True)
    xs = q_perturb(g_s, axis, eps0, use_f32=True)
    checkpoints = [0, 1, 2, 4, 8, 12, 16, 32, 64]
    hist_h: Dict[str, float] = {}
    hist_s: Dict[str, float] = {}
    for d in range(65):
        if d in checkpoints:
            hist_h[str(d)] = round(q_dist(xh, g_h), 10)
            hist_s[str(d)] = round(q_dist(xs, g_s), 10)
        xh = q_gate(xh, xh, P_h32, Q_h32, use_f32=True)
        xs = q_gate(xs, xs, P_s32, Q_s32, use_f32=True)

    return {
        "initial_eps": eps0,
        "s119_exact_char_poly_verified": True,
        "s119_T_E_D_rounded": [round(Ts, 10), round(Es, 10), round(Ds, 10)],
        "s119_dominant_root_phi_residual_lt_1e12": abs(chi_at_phi) < 1e-12,
        "hurwitz_ord6_fp32_geodesic_error_by_depth": hist_h,
        "c10plus_s119_fp32_geodesic_error_by_depth": hist_s,
        "hurwitz_depth64_healed_below_1e5": hist_h["64"] < 1e-5,
        "c10plus_depth64_exploded_above_1e1": hist_s["64"] > 1e-1,
    }


def run_depth3_nilpotent_experiment() -> Dict[str, Any]:
    """Verify Theorem H1.4c exact c = 0 depth-3 nilpotent refresh f^3 in both IEEE-754 FP32 and FP64."""
    def quat_from_so3(M: Mat3) -> Quat:
        tr = M[0][0] + M[1][1] + M[2][2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            return (0.25 * s, (M[2][1] - M[1][2]) / s, (M[0][2] - M[2][0]) / s, (M[1][0] - M[0][1]) / s)
        if M[0][0] > M[1][1] and M[0][0] > M[2][2]:
            s = math.sqrt(1.0 + M[0][0] - M[1][1] - M[2][2]) * 2.0
            return ((M[2][1] - M[1][2]) / s, 0.25 * s, (M[0][1] + M[1][0]) / s, (M[0][2] + M[2][0]) / s)
        if M[1][1] > M[2][2]:
            s = math.sqrt(1.0 + M[1][1] - M[0][0] - M[2][2]) * 2.0
            return ((M[0][2] - M[2][0]) / s, (M[0][1] + M[1][0]) / s, 0.25 * s, (M[1][2] + M[2][1]) / s)
        s = math.sqrt(1.0 + M[2][2] - M[0][0] - M[1][1]) * 2.0
        return ((M[1][0] - M[0][1]) / s, (M[0][2] + M[2][0]) / s, (M[1][2] + M[2][1]) / s, 0.25 * s)

    def dir_xy(deg: float) -> Tuple[float, float, float]:
        rad = math.radians(deg)
        return (math.cos(rad), math.sin(rad), 0.0)

    def cols_to_mat(
        c0: Tuple[float, float, float],
        c1: Tuple[float, float, float],
        c2: Tuple[float, float, float],
    ) -> Mat3:
        return [
            [c0[0], c1[0], c2[0]],
            [c0[1], c1[1], c2[1]],
            [c0[2], c1[2], c2[2]],
        ]

    A = dir_xy(-67.5)
    B = dir_xy(67.5)
    RP = cols_to_mat(dir_xy(-157.5), (0.0, 0.0, -1.0), A)
    RQ = cols_to_mat(dir_xy(-22.5), (0.0, 0.0, -1.0), B)
    P64 = q_norm(quat_from_so3(RP), use_f32=False)
    Q64 = q_norm(quat_from_so3(RQ), use_f32=False)
    P32 = q_norm(P64, use_f32=True)
    Q32 = q_norm(Q64, use_f32=True)
    g: Quat = (0.0, 0.0, 0.0, 1.0)
    if q_dist(q_gate(g, g, P64, Q64, use_f32=False), g) > 1e-12:
        raise RuntimeError("c=0 nilpotent witness closure failed")

    def f3(x: Quat, P: Quat, Q: Quat, use_f32: bool) -> Quat:
        x1 = q_gate(x, x, P, Q, use_f32=use_f32)
        x2 = q_gate(x1, x1, P, Q, use_f32=use_f32)
        return q_gate(x2, x2, P, Q, use_f32=use_f32)

    axis = (1.0, -2.0, 3.0)
    scaling_fp32: Dict[str, Dict[str, float]] = {}
    scaling_fp64: Dict[str, Dict[str, float]] = {}
    for eps in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]:
        u32 = q_perturb(g, axis, eps, use_f32=True)
        err3_32 = q_dist(f3(u32, P32, Q32, use_f32=True), g)
        scaling_fp32[f"{eps:.0e}"] = {
            "err_f3": round(err3_32, 12),
            "err_div_eps_sq": round(err3_32 / (eps * eps), 6),
        }
        u64 = q_perturb(g, axis, eps, use_f32=False)
        err3_64 = q_dist(f3(u64, P64, Q64, use_f32=False), g)
        scaling_fp64[f"{eps:.0e}"] = {
            "err_f3": round(err3_64, 12),
            "err_div_eps_sq": round(err3_64 / (eps * eps), 6),
        }

    return {
        "c_value": 0,
        "quadratic_scaling_f3_fp32": scaling_fp32,
        "quadratic_scaling_f3_fp64_reference": scaling_fp64,
        "quadratic_self_healing_fp32_confirmed": (
            scaling_fp32["1e-03"]["err_div_eps_sq"] < 5.0 and scaling_fp32["1e-03"]["err_f3"] < 1e-5
        ),
        "quadratic_self_healing_fp64_confirmed": (
            scaling_fp64["1e-03"]["err_div_eps_sq"] < 5.0 and scaling_fp64["1e-03"]["err_f3"] < 1e-5
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Part I FP32 empirical self-healing companion for Track H1.")
    parser.add_argument("--write", type=str, default="", help="Write JSON output to specified path")
    args = parser.parse_args()

    result = {
        "track": "H1_spinor_barrington_stability",
        "oracle_class": "fp32_numerical",
        "separate_from_exact_part_e": True,
        "experiment_a_fp32_depth64": run_fp32_depth64_experiment(),
        "experiment_b_depth3_nilpotent_f3": run_depth3_nilpotent_experiment(),
    }
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.write:
        Path(args.write).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
