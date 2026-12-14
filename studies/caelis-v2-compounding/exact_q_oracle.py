"""Pure-stdlib exact rational (Q) oracle for Caelis-v2 invariants.

Verifies four mathematical operator families strictly in exact arithmetic
(`int` and `fractions.Fraction`, zero floating-point rounding, zero bare `assert`):
  1. Zero-Cholesky Faddeev-LeVerrier resolvent & elementary symmetric invariants
     for d=3 and d=4, including Foster's sum rule and rank-deficient (rank-1 / rank-2)
     covariance matrices where Cholesky fails (det(S) = 0, det(I + lam*S) >= 1).
  2. SU(2) rational Cayley quaternion map, Euler 4-square exact unit-norm
     conservation, 4x4 orthogonal matrix equivalence, and Schmitt-Cayley
     hysteresis guard (16 -> 1 deadband chatter suppression and sharp Lipschitz
     dwell-time lower bound ceil((theta_H - theta_L) / d_max) = 3).
  3. Exact rational 24-cell S^3(Q) Ruzsa-Weyl 2-body/spectral-blind + chiral
     4-class witness (N = 8, denominator <= 2): proves 100% identical per-node
     sorted pairwise cosine multisets, 100% identical covariance/Gram spectrum
     (hence identical U^2 norm tr(G^2) and identical linear traces tr(G^k)),
     sharp nonlinear 3-body triangle gap (tr(G_{+,A}^3) = 49/2 vs 101/4;
     (2, 0) vs (3, 1) equilateral/obtuse triangles), and non-zero SO(4) chiral
     signed 4-volume flipping sign under mirror reflection while remaining
     invariant under exact SO(4, Q) rotations.
  4. Exact discrete Weyl quadratic-phase U^2-flatness over Z_p (p = 7, 13):
     verifies exact fourth-power Gowers U^2 uniformity norm ||f||_{U^2}^4 = 1/p
     in pure rational Gauss-sum arithmetic.
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Sequence


class OracleFailure(RuntimeError):
    """Raised when an exact-Q invariant check fails."""


def require_exact(cond: bool, msg: str) -> None:
    """Explicit guard (never stripped under python -O)."""
    if not cond:
        raise OracleFailure(msg)


# ---------------------------------------------------------------------------
# Exact Rational Linear Algebra Helpers (Q)
# ---------------------------------------------------------------------------


def _mat_zero(n: int) -> list[list[Fraction]]:
    return [[Fraction(0) for _ in range(n)] for _ in range(n)]


def _mat_eye(n: int) -> list[list[Fraction]]:
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def _mat_add(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(a)
    return [[a[i][j] + b[i][j] for j in range(n)] for i in range(n)]


def _mat_sub(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(a)
    return [[a[i][j] - b[i][j] for j in range(n)] for i in range(n)]


def _mat_scale(a: list[list[Fraction]], c: Fraction) -> list[list[Fraction]]:
    n = len(a)
    return [[c * a[i][j] for j in range(n)] for i in range(n)]


def _mat_mul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(a)
    m = len(b[0])
    k_len = len(b)
    out = [[Fraction(0) for _ in range(m)] for _ in range(n)]
    for i in range(n):
        for j in range(m):
            acc = Fraction(0)
            for k in range(k_len):
                acc += a[i][k] * b[k][j]
            out[i][j] = acc
    return out


def _mat_vec(a: list[list[Fraction]], v: Sequence[Fraction]) -> list[Fraction]:
    return [sum(a[i][j] * v[j] for j in range(len(v))) for i in range(len(a))]


def _vec_dot(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    return sum((u[i] * v[i] for i in range(len(u))), Fraction(0))


def _mat_tr(a: list[list[Fraction]]) -> Fraction:
    return sum((a[i][i] for i in range(len(a))), Fraction(0))


def _mat_det_exact(a: list[list[Fraction]]) -> Fraction:
    """Exact determinant via Bareiss-style rational Gaussian elimination."""
    n = len(a)
    m = [[Fraction(a[i][j]) for j in range(n)] for i in range(n)]
    det = Fraction(1)
    for col in range(n):
        pivot = -1
        for row in range(col, n):
            if m[row][col] != 0:
                pivot = row
                break
        if pivot == -1:
            return Fraction(0)
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
            det = -det
        pv = m[col][col]
        det *= pv
        for row in range(col + 1, n):
            if m[row][col] != 0:
                fac = m[row][col] / pv
                for c2 in range(col, n):
                    m[row][c2] -= fac * m[col][c2]
    return det


def covariance_q(vecs: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Exact rational covariance S = (1/N) sum_i u_i u_i^T."""
    n = len(vecs)
    d = len(vecs[0])
    inv_n = Fraction(1, n)
    s = _mat_zero(d)
    for u in vecs:
        for i in range(d):
            for j in range(d):
                s[i][j] += u[i] * u[j] * inv_n
    return s


# ---------------------------------------------------------------------------
# Family 1: Zero-Cholesky Faddeev-LeVerrier Resolvent (d = 3, 4)
# ---------------------------------------------------------------------------


def faddeev_leverrier_q(
    s: list[list[Fraction]],
    lam: Fraction,
) -> tuple[list[list[Fraction]], Fraction, list[Fraction], list[list[list[Fraction]]]]:
    """Exact rational Faddeev-LeVerrier resolvent for d x d matrix S.

    Computes elementary symmetric invariants e_1..e_d, adjugate polynomial
    matrices B_0..B_{d-1}, exact det(I + lam*S) = 1 + sum_{k=1}^d lam^k e_k,
    and exact resolvent R(lam) = (I + lam*S)^{-1} = (sum_{m=0}^{d-1} lam^m B_m) / det.
    """
    d = len(s)
    eye = _mat_eye(d)
    b_list: list[list[list[Fraction]]] = []
    e_list: list[Fraction] = []

    # B_0 = I, and recursively:
    # c_k = (-1)^{k} e_k; in resolvent sign convention:
    # B_0 = I
    # e_1 = tr(S B_0) / 1
    # B_1 = e_1 I - S B_0
    # e_k = tr(S B_{k-1}) / k  (Wait: check sign carefully!)
    # Let's use the exact recursion for adj(I + lam S) = sum_{m=0}^{d-1} lam^m B_m:
    # (I + lam S) * sum_{m=0}^{d-1} lam^m B_m = det(I + lam S) * I = (sum_{m=0}^d lam^m e_m) * I
    # Matching powers of lam:
    #   lam^0: B_0 = e_0 I = I
    #   lam^m (1 <= m <= d-1): B_m + S B_{m-1} = e_m I  =>  B_m = e_m I - S B_{m-1}
    #   lam^d: S B_{d-1} = e_d I
    # Taking traces of Newton identities:
    #   m * e_m = sum_{j=1}^m (-1)^{j-1} e_{m-j} tr(S^j)
    #   Equivalently: tr(S B_{m-1}) = tr(S (e_{m-1} I - S B_{m-2})) = ... = m * e_m?
    # Let's verify: tr(S B_0) = tr(S) = 1 * e_1.
    # tr(S B_1) = tr(e_1 S - S^2) = e_1 tr(S) - tr(S^2) = 2 * e_2!
    # tr(S B_2) = tr(e_2 S - e_1 S^2 + S^3) = e_2 p_1 - e_1 p_2 + p_3 = 3 * e_3!
    # YES! By Newton's identities, tr(S B_{m-1}) = m * e_m IDENTICALLY for all m = 1..d!
    b_cur = eye
    for m in range(1, d + 1):
        b_list.append(b_cur)
        sb = _mat_mul(s, b_cur)
        e_m = _mat_tr(sb) / Fraction(m)
        e_list.append(e_m)
        if m < d:
            b_cur = _mat_sub(_mat_scale(eye, e_m), sb)

    det_val = Fraction(1)
    lam_pow = lam
    for e_m in e_list:
        det_val += lam_pow * e_m
        lam_pow *= lam

    require_exact(det_val != 0, "det(I + lam*S) vanished unexpectedly")

    adj = _mat_zero(d)
    lam_pow = Fraction(1)
    for m in range(d):
        adj = _mat_add(adj, _mat_scale(b_list[m], lam_pow))
        lam_pow *= lam

    r_mat = _mat_scale(adj, Fraction(1) / det_val)
    return r_mat, det_val, e_list, b_list


def verify_family1_faddeev_leverrier_q() -> dict[str, Any]:
    """Verify Family 1 exact rational identities for full-rank, rank-2, and rank-1 clouds."""
    checks = 0
    # 1a. d=3 full-rank rational cloud
    pts_d3 = [
        [Fraction(3, 5), Fraction(4, 5), Fraction(0)],
        [Fraction(0), Fraction(5, 13), Fraction(12, 13)],
        [Fraction(8, 17), Fraction(0), Fraction(15, 17)],
        [Fraction(-3, 5), Fraction(0), Fraction(4, 5)],
    ]
    s3 = covariance_q(pts_d3)
    for lam in (Fraction(1), Fraction(4), Fraction(7, 2)):
        r3, det3, e3, b3 = faddeev_leverrier_q(s3, lam)
        i3 = _mat_eye(3)
        lhs = _mat_mul(_mat_add(i3, _mat_scale(s3, lam)), r3)
        require_exact(lhs == i3, f"d=3 resolvent inverse mismatch at lam={lam}")
        require_exact(det3 == _mat_det_exact(_mat_add(i3, _mat_scale(s3, lam))), "d=3 det mismatch")
        # Polynomial identity for every vector u
        for u in pts_d3:
            lhs_u = det3 * _vec_dot(u, _mat_vec(r3, u))
            rhs_u = sum((lam**m) * _vec_dot(u, _mat_vec(b3[m], u)) for m in range(3))
            require_exact(lhs_u == rhs_u, "d=3 polynomial quadratic form mismatch")
        # Exact Foster sum rule: (1/N) sum_i lam * u_i^T R u_i = tr(lam * S * R) = d - tr(R)
        foster_lhs = sum((lam * _vec_dot(u, _mat_vec(r3, u)) for u in pts_d3), Fraction(0)) / Fraction(len(pts_d3))
        foster_rhs = Fraction(3) - _mat_tr(r3)
        require_exact(foster_lhs == foster_rhs, "d=3 Foster sum rule mismatch")
        checks += 1

    # 1b. d=4 full-rank, rank-2 singular, and rank-1 singular clouds
    clouds_d4: list[tuple[str, list[list[Fraction]], bool]] = [
        (
            "full_rank",
            [
                [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
                [Fraction(0), Fraction(3, 5), Fraction(4, 5), Fraction(0)],
                [Fraction(0), Fraction(0), Fraction(5, 13), Fraction(12, 13)],
                [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2)],
            ],
            False,
        ),
        (
            "rank2_singular",
            [
                [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
                [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
                [Fraction(3, 5), Fraction(4, 5), Fraction(0), Fraction(0)],
                [Fraction(-4, 5), Fraction(3, 5), Fraction(0), Fraction(0)],
            ],
            True,
        ),
        (
            "rank1_singular",
            [
                [Fraction(3, 5), Fraction(4, 5), Fraction(0), Fraction(0)],
                [Fraction(3, 5), Fraction(4, 5), Fraction(0), Fraction(0)],
                [Fraction(-3, 5), Fraction(-4, 5), Fraction(0), Fraction(0)],
                [Fraction(3, 5), Fraction(4, 5), Fraction(0), Fraction(0)],
            ],
            True,
        ),
    ]
    singular_verified = 0
    for name, pts, expect_singular in clouds_d4:
        s4 = covariance_q(pts)
        det_s = _mat_det_exact(s4)
        if expect_singular:
            require_exact(det_s == 0, f"{name} expected det(S)=0, got {det_s}")
            singular_verified += 1
        else:
            require_exact(det_s > 0, f"{name} expected det(S)>0, got {det_s}")
        for lam in (Fraction(1), Fraction(4), Fraction(16)):
            r4, det4, e4, b4 = faddeev_leverrier_q(s4, lam)
            i4 = _mat_eye(4)
            require_exact(det4 >= 1, f"{name} det(I+lam*S) must be >= 1, got {det4}")
            require_exact(det4 == _mat_det_exact(_mat_add(i4, _mat_scale(s4, lam))), f"{name} det mismatch")
            require_exact(_mat_mul(_mat_add(i4, _mat_scale(s4, lam)), r4) == i4, f"{name} inverse mismatch")
            foster_lhs = sum((lam * _vec_dot(u, _mat_vec(r4, u)) for u in pts), Fraction(0)) / Fraction(len(pts))
            foster_rhs = Fraction(4) - _mat_tr(r4)
            require_exact(foster_lhs == foster_rhs, f"{name} Foster sum rule mismatch")
            for u in pts:
                lhs_u = det4 * _vec_dot(u, _mat_vec(r4, u))
                rhs_u = sum((lam**m) * _vec_dot(u, _mat_vec(b4[m], u)) for m in range(4))
                require_exact(lhs_u == rhs_u, f"{name} polynomial quadratic mismatch")
            checks += 1

    return {
        "family": "zero_cholesky_faddeev_leverrier_q",
        "passed": True,
        "exact_checks": checks,
        "singular_clouds_verified": singular_verified,
    }


# ---------------------------------------------------------------------------
# Family 2: SU(2) Rational Cayley & Schmitt-Cayley Hysteresis (Q)
# ---------------------------------------------------------------------------


def quat_mul_q(p: Sequence[Fraction], q: Sequence[Fraction]) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return (
        pw * qw - px * qx - py * qy - pz * qz,
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
    )


def su2_cayley_q(omega: Sequence[Fraction], h: Fraction) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    om2 = omega[0] ** 2 + omega[1] ** 2 + omega[2] ** 2
    h2 = h * h
    den = h2 + om2
    return (
        (h2 - om2) / den,
        (Fraction(2) * h * omega[0]) / den,
        (Fraction(2) * h * omega[1]) / den,
        (Fraction(2) * h * omega[2]) / den,
    )


def quat_left_matrix_q(q: Sequence[Fraction]) -> list[list[Fraction]]:
    w, x, y, z = q
    return [
        [w, -x, -y, -z],
        [x, w, -z, y],
        [y, z, w, -x],
        [z, -y, x, w],
    ]


def verify_family2_schmitt_cayley_q() -> dict[str, Any]:
    """Verify exact SU(2) Cayley unit norm, 4x4 orthogonality, 16->1 chatter, and dwell-3."""
    h = Fraction(5)
    omegas = [
        (Fraction(1, 3), Fraction(-2, 5), Fraction(1, 7)),
        (Fraction(-3, 4), Fraction(1, 2), Fraction(2, 3)),
        (Fraction(5, 6), Fraction(1, 4), Fraction(-1, 5)),
    ]
    q = (Fraction(1), Fraction(0), Fraction(0), Fraction(0))
    for om in omegas:
        cq = su2_cayley_q(om, h)
        norm2 = sum(c * c for c in cq)
        require_exact(norm2 == Fraction(1), f"SU(2) Cayley unit norm violated: {norm2}")
        lq = quat_left_matrix_q(cq)
        lq_t = [[lq[j][i] for j in range(4)] for i in range(4)]
        require_exact(_mat_mul(lq_t, lq) == _mat_eye(4), "Left-multiplication matrix not orthogonal")
        require_exact(_mat_det_exact(lq) == Fraction(1), "Left-multiplication matrix det != +1")
        q_mul = quat_mul_q(cq, q)
        q_mat = tuple(_mat_vec(lq, q))
        require_exact(q_mul == q_mat, "Quaternion mul != 4x4 matrix action")
        q = q_mul
        require_exact(sum(c * c for c in q) == Fraction(1), "Euler 4-square norm drift")

    # Exact Schmitt-Cayley deadband oscillation: 16 raw threshold crossings -> 1 guarded flip
    theta_low = Fraction(1, 10)   # 0.10
    theta_high = Fraction(1, 4)   # 0.25
    mid = Fraction(1, 5)          # 0.20
    signals = [Fraction(13, 50) if i % 2 == 0 else Fraction(7, 50) for i in range(17)]  # 0.26 / 0.14
    raw_states = [s >= mid for s in signals]
    raw_flips = sum(1 for i in range(1, len(raw_states)) if raw_states[i] != raw_states[i - 1])
    require_exact(raw_flips == 16, f"Expected 16 raw flips, got {raw_flips}")

    active = False
    guarded_flips = 0
    q_cur = (Fraction(1), Fraction(0), Fraction(0), Fraction(0))
    om0 = (Fraction(1, 10), Fraction(-1, 5), Fraction(1, 20))
    for s in signals:
        nxt = (active and not (s <= theta_low)) or ((not active) and (s >= theta_high))
        if nxt != active:
            guarded_flips += 1
        active = nxt
        if active:
            q_cur = quat_mul_q(q_cur, su2_cayley_q(om0, h))
        require_exact(sum(c * c for c in q_cur) == Fraction(1), "Guarded trajectory norm drift")
    require_exact(guarded_flips == 1, f"Expected 1 guarded flip, got {guarded_flips}")

    # Sharp Lipschitz dwell-time bound: d_max = 1/16 = 0.0625, gap = 0.25 - 0.10 = 3/20 = 0.15
    # ceil((3/20) / (1/16)) = ceil(48/20) = ceil(2.4) = 3 steps minimum between opposite flips
    d_max = Fraction(1, 16)
    gap = theta_high - theta_low
    dwell_lb = math.ceil(gap / d_max)
    require_exact(dwell_lb == 3, f"Expected dwell lower bound 3, got {dwell_lb}")

    # Verify saturated Lipschitz descent achieves unlock on exact step 3 (not step 1 or 2)
    s_cur = theta_high
    active = True
    unlock_step = -1
    for step in range(1, 6):
        s_cur = s_cur - d_max
        if active and (s_cur <= theta_low):
            active = False
            unlock_step = step
            break
    require_exact(unlock_step == dwell_lb, f"Expected unlock at step {dwell_lb}, got {unlock_step}")

    return {
        "family": "schmitt_cayley_hysteresis_q",
        "passed": True,
        "raw_flips": raw_flips,
        "guarded_flips": guarded_flips,
        "lipschitz_dwell_lb": dwell_lb,
        "lipschitz_unlock_step": unlock_step,
        "unit_norm_exact": True,
    }


# ---------------------------------------------------------------------------
# Family 3: Exact Rational 24-Cell S^3(Q) E5 2-Body/Spectral-Blind + Chiral Witness
# ---------------------------------------------------------------------------


def _build_24cell_q() -> list[list[Fraction]]:
    """Return the 24 exact rational vertices of the 24-cell on S^3(Q) (denominator <= 2)."""
    verts: list[list[Fraction]] = []
    for axis in range(4):
        for sgn in (1, -1):
            v = [Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
            v[axis] = Fraction(sgn)
            verts.append(v)
    half = Fraction(1, 2)
    for s0 in (half, -half):
        for s1 in (half, -half):
            for s2 in (half, -half):
                for s3 in (half, -half):
                    verts.append([s0, s1, s2, s3])
    return verts


E5_24CELL_A_INDICES = (0, 1, 2, 4, 8, 11, 14, 16)
E5_24CELL_B_INDICES = (0, 1, 2, 4, 8, 9, 14, 18)


def build_e5_24cell_witness_q() -> dict[str, list[list[Fraction]]]:
    """Build exact rational 4-class 24-cell S^3(Q) witness (N=8, denominator <= 2).

    All 4 classes share:
      - 100% identical per-node sorted pairwise cosine multisets,
      - 100% identical covariance characteristic polynomial & Gram spectrum
        (hence identical U^2 norm tr(G^2) and identical linear traces tr(G^k) for all k >= 1),
    while differing sharply in:
      - nonlinear 3-body triangle closure (A has 2 equilateral (+1/2,+1/2,+1/2) triangles
        and 0 obtuse (-1/2,-1/2,-1/2) triangles; B has 3 equilateral and 1 obtuse;
        tr(G_{+,A}^3) = 49/2 vs tr(G_{+,B}^3) = 101/4), and
      - SO(4) chiral signed 4-volume det(M_nl(U)) != 0 flipping sign under reflection.
    """
    v24 = _build_24cell_q()
    u_a = [list(v24[i]) for i in E5_24CELL_A_INDICES]
    u_b = [list(v24[i]) for i in E5_24CELL_B_INDICES]

    def _mirror(u: list[list[Fraction]]) -> list[list[Fraction]]:
        return [[v[0], v[1], v[2], -v[3]] for v in u]

    return {
        "class_0_A_plus": u_a,
        "class_1_A_minus": _mirror(u_a),
        "class_2_B_plus": u_b,
        "class_3_B_minus": _mirror(u_b),
    }


def _positive_gram_cube_trace_q(u: list[list[Fraction]]) -> Fraction:
    """Exact tr(G_+^3) where (G_+)_{ij} = max(0, u_i . u_j)."""
    n = len(u)
    gp = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            dot = _vec_dot(u[i], u[j])
            gp[i][j] = dot if dot > 0 else Fraction(0)
    gp2 = _mat_mul(gp, gp)
    return sum((gp2[i][j] * gp[j][i] for i in range(n) for j in range(n)), Fraction(0))


def _gram_power_trace_q(u: list[list[Fraction]], power: int) -> Fraction:
    """Exact tr(G^power) for Gram matrix G_{ij} = u_i . u_j."""
    n = len(u)
    g = [[_vec_dot(u[i], u[j]) for j in range(n)] for i in range(n)]
    cur = _mat_eye(n)
    for _ in range(power):
        cur = _mat_mul(cur, g)
    return _mat_tr(cur)


def _triangle_type_counts_q(u: list[list[Fraction]]) -> tuple[int, int]:
    """Count exact (+1/2,+1/2,+1/2) equilateral and (-1/2,-1/2,-1/2) obtuse 3-body triangles."""
    n = len(u)
    half = Fraction(1, 2)
    neg_half = Fraction(-1, 2)
    eq_pos = 0
    eq_neg = 0
    for i in range(n):
        for j in range(i + 1, n):
            dij = _vec_dot(u[i], u[j])
            if dij != half and dij != neg_half:
                continue
            for k in range(j + 1, n):
                djk = _vec_dot(u[j], u[k])
                dki = _vec_dot(u[k], u[i])
                if dij == half and djk == half and dki == half:
                    eq_pos += 1
                elif dij == neg_half and djk == neg_half and dki == neg_half:
                    eq_neg += 1
    return eq_pos, eq_neg


def _chiral_matrix_det_unnormalized_q(u: list[list[Fraction]]) -> Fraction:
    """Exact rational SO(4)-equivariant nonlinear moment matrix determinant det(M_nl(U)).

    Columns: [c0, U^T b^2, U^T b^3, U^T b^4] where c0 = sum_i u_i and b_i = u_i . c0.
    Transforms as M_nl(U Q^T) = Q M_nl(U) => det(M_nl(U Q^T)) = det(Q) det(M_nl(U)).
    """
    n = len(u)
    c0 = [sum((u[i][k] for i in range(n)), Fraction(0)) for k in range(4)]
    b = [_vec_dot(u[i], c0) for i in range(n)]
    cols: list[list[Fraction]] = [c0]
    for p in (2, 3, 4):
        col = [sum((u[i][k] * (b[i] ** p) for i in range(n)), Fraction(0)) for k in range(4)]
        cols.append(col)
    m = [[cols[col_idx][row_idx] for col_idx in range(4)] for row_idx in range(4)]
    return _mat_det_exact(m)


def verify_family3_e5_24cell_q() -> dict[str, Any]:
    """Verify exact E5 24-cell witness properties in pure Q."""
    classes = build_e5_24cell_witness_q()

    sorted_row_multisets: dict[str, list[tuple[Fraction, ...]]] = {}
    cov_invs: dict[str, tuple[Fraction, ...]] = {}
    tr_g2: dict[str, Fraction] = {}
    tr_g3: dict[str, Fraction] = {}
    t_ppp: dict[str, Fraction] = {}
    tri_counts: dict[str, tuple[int, int]] = {}
    chiral_dets: dict[str, Fraction] = {}

    for name, u in classes.items():
        require_exact(len(u) == 8, f"{name}: expected 8 points")
        for idx, v in enumerate(u):
            require_exact(_vec_dot(v, v) == Fraction(1), f"{name}[{idx}] not unit on S^3(Q)")
        s = covariance_q(u)
        _, _, e_list, _ = faddeev_leverrier_q(s, Fraction(1))
        cov_invs[name] = tuple(e_list)
        tr_g2[name] = _gram_power_trace_q(u, 2)
        tr_g3[name] = _gram_power_trace_q(u, 3)

        rows = []
        for i in range(8):
            row = tuple(sorted(_vec_dot(u[i], u[j]) for j in range(8)))
            rows.append(row)
        rows.sort()
        sorted_row_multisets[name] = rows
        t_ppp[name] = _positive_gram_cube_trace_q(u)
        tri_counts[name] = _triangle_type_counts_q(u)
        chiral_dets[name] = _chiral_matrix_det_unnormalized_q(u)

    # 1. 100% identical per-node sorted pairwise cosine multisets across ALL 4 classes
    ref_rows = sorted_row_multisets["class_0_A_plus"]
    ref_cov = cov_invs["class_0_A_plus"]
    ref_g2 = tr_g2["class_0_A_plus"]
    ref_g3 = tr_g3["class_0_A_plus"]
    for name in classes:
        require_exact(sorted_row_multisets[name] == ref_rows, f"{name}: 2-body per-node cosine multiset differs!")
        require_exact(cov_invs[name] == ref_cov, f"{name}: covariance spectrum differs!")
        require_exact(tr_g2[name] == ref_g2, f"{name}: U^2 Gram norm tr(G^2) differs!")
        require_exact(tr_g3[name] == ref_g3, f"{name}: linear spectral trace tr(G^3) differs!")

    # 2. Exact nonlinear 3-body triangle separation
    require_exact(t_ppp["class_0_A_plus"] == Fraction(49, 2), f"Unexpected t_ppp(A+): {t_ppp['class_0_A_plus']}")
    require_exact(t_ppp["class_1_A_minus"] == Fraction(49, 2), "Mirror changed t_ppp(A)")
    require_exact(t_ppp["class_2_B_plus"] == Fraction(101, 4), f"Unexpected t_ppp(B+): {t_ppp['class_2_B_plus']}")
    require_exact(t_ppp["class_3_B_minus"] == Fraction(101, 4), "Mirror changed t_ppp(B)")
    gap_3body = t_ppp["class_2_B_plus"] - t_ppp["class_0_A_plus"]
    require_exact(gap_3body == Fraction(3, 4), f"Unexpected 3-body gap: {gap_3body}")
    require_exact(tri_counts["class_0_A_plus"] == (2, 0), f"Unexpected A triangles: {tri_counts['class_0_A_plus']}")
    require_exact(tri_counts["class_2_B_plus"] == (3, 1), f"Unexpected B triangles: {tri_counts['class_2_B_plus']}")

    # 3. Exact chiral signed 4-volume separation & mirror negation
    require_exact(chiral_dets["class_0_A_plus"] != 0, "det(A+) vanished")
    require_exact(chiral_dets["class_2_B_plus"] != 0, "det(B+) vanished")
    require_exact(
        chiral_dets["class_1_A_minus"] == -chiral_dets["class_0_A_plus"],
        "Mirror failed to negate det(A)",
    )
    require_exact(
        chiral_dets["class_3_B_minus"] == -chiral_dets["class_2_B_plus"],
        "Mirror failed to negate det(B)",
    )

    # 4. Exact SO(4, Q) invariance check via rational left-quaternion rotation
    q_rot = su2_cayley_q((Fraction(1, 2), Fraction(-1, 3), Fraction(1, 4)), Fraction(3))
    rot_m = quat_left_matrix_q(q_rot)
    require_exact(_mat_det_exact(rot_m) == Fraction(1), "SO(4,Q) test matrix det != 1")
    u_a_rot = [_mat_vec(rot_m, v) for v in classes["class_0_A_plus"]]
    require_exact(
        _chiral_matrix_det_unnormalized_q(u_a_rot) == chiral_dets["class_0_A_plus"],
        "Chiral determinant not SO(4,Q)-invariant",
    )
    require_exact(
        _positive_gram_cube_trace_q(u_a_rot) == t_ppp["class_0_A_plus"],
        "3-body trace not SO(4,Q)-invariant",
    )

    return {
        "family": "e5_24cell_s3_twobody_spectral_blind_chiral_q",
        "passed": True,
        "n_points": 8,
        "twobody_per_node_multiset_identical_all_4_classes": True,
        "covariance_spectrum_identical_all_4_classes": True,
        "tr_g2_identical": str(ref_g2),
        "tr_g3_identical": str(ref_g3),
        "t_ppp_A": str(t_ppp["class_0_A_plus"]),
        "t_ppp_B": str(t_ppp["class_2_B_plus"]),
        "t_ppp_gap": str(gap_3body),
        "tri_counts_A_pos_neg": list(tri_counts["class_0_A_plus"]),
        "tri_counts_B_pos_neg": list(tri_counts["class_2_B_plus"]),
        "chiral_det_A_nonzero": chiral_dets["class_0_A_plus"] != 0,
        "chiral_det_B_nonzero": chiral_dets["class_2_B_plus"] != 0,
        "so4_q_invariance_exact": True,
    }


# ---------------------------------------------------------------------------
# Family 4: Discrete Weyl Quadratic-Phase U^2-Flatness on Z_p (Pure Integer / Q)
# ---------------------------------------------------------------------------


def verify_family4_weyl_u2_flatness_q() -> dict[str, Any]:
    """Verify exact ||e(a x^2 + b x)||_{U^2(Z_p)}^4 = 1/p via exact additive quadruples.

    For f(x) = exp(2*pi*i * (a x^2 + b x) / p) with a != 0 mod p:
      ||f||_{U^2}^4 = (1/p^3) sum_{x, h1, h2 in Z_p} f(x) f(x+h1)^* f(x+h2)^* f(x+h1+h2)
    The phase in the exponent is:
      a * [x^2 - (x+h1)^2 - (x+h2)^2 + (x+h1+h2)^2] = 2 * a * h1 * h2 (mod p),
    which is independent of x! Summing over h2 for fixed h1 != 0 gives 0 (complete
    character sum over Z_p), and for h1 = 0 every (x, h2) contributes +1 (p^2 terms).
    Hence ||f||_{U^2}^4 = p^2 / p^3 = 1/p identically, while for any cubic phase or
    paired 3-body correlation the second difference is non-constant.
    """
    verified_primes: list[int] = []
    for p in (7, 13):
        for a in (1, 2, p - 1):
            # Exact residue histogram of phi(x, h1, h2) = (x^2 - (x+h1)^2 - (x+h2)^2 + (x+h1+h2)^2) * a mod p
            counts = [0] * p
            for x in range(p):
                for h1 in range(p):
                    for h2 in range(p):
                        phase = (
                            a * (x * x - (x + h1) ** 2 - (x + h2) ** 2 + (x + h1 + h2) ** 2)
                        ) % p
                        counts[phase] += 1
            # Every non-zero residue appears identically (p^3 - p^2) / p? Wait:
            # For h1=0: p^2 hits at phase 0. For h1!=0: each h2 gives all residues equally once per x:
            # so each residue r in {0..p-1} gets (p-1)*p hits, plus p^2 extra hits at r=0!
            # Sum_{r=0}^{p-1} c_r * zeta^r = (c_0 - c_1) * 1 + c_1 * sum_r zeta^r = (c_0 - c_1) = p^2!
            c_nonzero = counts[1]
            for r in range(2, p):
                require_exact(counts[r] == c_nonzero, f"Z_{p} residue {r} unbalanced")
            net_sum = counts[0] - c_nonzero
            u2_fourth = Fraction(net_sum, p**3)
            require_exact(u2_fourth == Fraction(1, p), f"Z_{p} U^2 norm^4 != 1/{p}, got {u2_fourth}")
        verified_primes.append(p)
    return {
        "family": "discrete_weyl_u2_flatness_q",
        "passed": True,
        "primes_verified": verified_primes,
    }


def run_all_exact_q_oracles() -> dict[str, Any]:
    """Run all four exact-Q verification families and return structured receipt."""
    f1 = verify_family1_faddeev_leverrier_q()
    f2 = verify_family2_schmitt_cayley_q()
    f3 = verify_family3_e5_24cell_q()
    f4 = verify_family4_weyl_u2_flatness_q()
    return {
        "all_passed": bool(f1["passed"] and f2["passed"] and f3["passed"] and f4["passed"]),
        "families": [f1, f2, f3, f4],
    }


if __name__ == "__main__":
    import json

    report = run_all_exact_q_oracles()
    print(json.dumps(report, indent=2))
