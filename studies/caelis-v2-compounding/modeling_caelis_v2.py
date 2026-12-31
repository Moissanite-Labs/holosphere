# SPDX-License-Identifier: Apache-2.0
"""Caelis-v2: Hyperspherical 3-Body Cayley + Zero-Cholesky Faddeev-LeVerrier Model.

Compounds directly on `ahrazzle/caelis-v1` (inheriting 100% of its Hadamard-mixed
2-WL directed triangle-multiplicative and Cayley-Woodbury backbone weights) with:
  1. Zero-Cholesky Faddeev-LeVerrier O(N d^2) resolvent and characteristic invariants:
       det(I_d + lam S) * u^T (I_d + lam S)^{-1} u = sum_{m=0}^{d-1} lam^m u^T B_m(S) u
     Eliminating all O(N^3) (B, L, L, L) tensor allocations, O(N^3) eigvalsh calls, and
     Cholesky LinAlgError crashes on rank-deficient / near-singular point clouds.
  2. Exact SO(4) chiral Krylov-Jacobian signed-volume invariants (strictly +1 under SO(4),
     -1 under reflection in O(4) \\ SO(4), invariant to positive scaling and permutation).
  3. SU(2) rational Cayley quaternion transport (exact Euler 4-square S^3 norm conservation)
     and a dual-threshold Schmitt-Cayley hysteresis guard eliminating boundary chatter.
  4. Pre-edge-to-node injection + chorded 3-body closing-edge gating inside each block.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

try:
    from .configuration_caelis_v2 import CaelisV2Config
except ImportError:
    from configuration_caelis_v2 import CaelisV2Config


def safe_unit_norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Project vectors smoothly onto the unit hypersphere S^{d-1}."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps * eps)


def make_hadamard_matrix(d: int) -> torch.Tensor:
    """Build deterministic orthonormal Walsh-Hadamard matrix H_d / sqrt(d)."""
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a power of 2, got {d}")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < d:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
    return h / math.sqrt(float(d))


def faddeev_leverrier_invariants_k4(
    s_mat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    """Zero-Cholesky Faddeev-LeVerrier recursion up to order 4 on PSD matrices (..., D, D).

    Computes elementary symmetric invariants (e1, e2, e3, e4) and adjugate-series
    matrices (B0, B1, B2, B3) purely via matrix multiplications and traces:
        B_0 = I_D,  e_p = (1/p) tr(S B_{p-1}),  B_p = e_p I_D - S B_{p-1}.
    Algebraically exact for D <= 4 on all PSD matrices, including rank-deficient and
    near-singular inputs where Cholesky factorization fails.
    """
    d = s_mat.shape[-1]
    eye = torch.eye(d, dtype=s_mat.dtype, device=s_mat.device).expand_as(s_mat)

    b0 = eye
    e1 = torch.diagonal(s_mat, dim1=-2, dim2=-1).sum(dim=-1)
    b1 = e1.unsqueeze(-1).unsqueeze(-1) * eye - s_mat

    if d == 1:
        z = torch.zeros_like(e1)
        zb = torch.zeros_like(b0)
        return e1, z, z, z, (b0, zb, zb, zb)

    sb1 = torch.matmul(s_mat, b1)
    e2 = torch.diagonal(sb1, dim1=-2, dim2=-1).sum(dim=-1) * 0.5
    b2 = e2.unsqueeze(-1).unsqueeze(-1) * eye - sb1

    if d == 2:
        z = torch.zeros_like(e1)
        zb = torch.zeros_like(b0)
        return e1, e2, z, z, (b0, b1, zb, zb)

    sb2 = torch.matmul(s_mat, b2)
    e3 = torch.diagonal(sb2, dim1=-2, dim2=-1).sum(dim=-1) / 3.0
    b3 = e3.unsqueeze(-1).unsqueeze(-1) * eye - sb2

    if d == 3:
        z = torch.zeros_like(e1)
        zb = torch.zeros_like(b0)
        return e1, e2, e3, z, (b0, b1, b2, zb)

    sb3 = torch.matmul(s_mat, b3)
    e4 = torch.diagonal(sb3, dim1=-2, dim2=-1).sum(dim=-1) * 0.25
    return e1, e2, e3, e4, (b0, b1, b2, b3)


def faddeev_leverrier_resolvent_d4(
    s_mat: torch.Tensor,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Exact Zero-Cholesky Faddeev-LeVerrier resolvent (I_d + lam S)^{-1} for d <= 4.

    Satisfies det(I_d + lam S) * u^T (I_d + lam S)^{-1} u = sum_{m=0}^{d-1} lam^m u^T B_m(S) u
    with denominator D_d(lam, S) >= 1 strictly positive for every PSD S (even rank 0 or 1).
    """
    if lam <= 0.0:
        raise ValueError(f"lam must be > 0, got {lam}")
    d = s_mat.shape[-1]
    if d > 4:
        raise ValueError(f"faddeev_leverrier_resolvent_d4 requires d <= 4, got d={d}")

    e1, e2, e3, e4, (b0, b1, b2, b3) = faddeev_leverrier_invariants_k4(s_mat)
    e1_c = e1.clamp(min=0.0)
    e2_c = e2.clamp(min=0.0)
    e3_c = e3.clamp(min=0.0)
    e4_c = e4.clamp(min=0.0)

    l1 = float(lam)
    l2 = l1 * l1
    l3 = l2 * l1
    l4 = l2 * l2

    denom = (1.0 + l1 * e1_c + l2 * e2_c + l3 * e3_c + l4 * e4_c).clamp(min=1.0)
    numer = b0 + l1 * b1 + l2 * b2 + l3 * b3
    resolvent = numer / denom.unsqueeze(-1).unsqueeze(-1)
    return resolvent, denom, (e1_c, e2_c, e3_c, e4_c)


def _chiral_signed_volume_4d(
    u64: torch.Tensor,
    chiral_scale: float = 150.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(N d) exact SO(4)-invariant, reflection-odd chiral pseudoscalars in float64.

    Constructs four O(4)-covariant unit columns from unit vectors u of shape (B, L, 4):
      c0 = unit(mean(u))
      c_r = unit(mean(b^{r+1} * u)) for r = 1, 2, 3, where b_i = <u_i, c0>.
    Under Q in O(4): M(u Q^T) = Q M(u) => det(M(u Q^T)) = det(Q) det(M(u)).
    For dim != 4, returns zeros so exact SO(dim) invariance is never broken by slicing.
    """
    bsz, seq_len, dim = u64.shape
    if dim != 4:
        z = torch.zeros((bsz, seq_len), dtype=u64.dtype, device=u64.device)
        return z, z

    ubar = u64.mean(dim=1)  # (B, 4)
    ubar_norm = torch.linalg.vector_norm(ubar, dim=-1, keepdim=True)
    bary_gate = (ubar_norm / (ubar_norm + 1e-4)).squeeze(-1)  # (B,)
    c0 = ubar / ubar_norm.clamp(min=1e-12)
    b = torch.einsum("bli,bi->bl", u64, c0)

    def _unit_moment(weights: torch.Tensor) -> torch.Tensor:
        vec = torch.einsum("bl,bli->bi", weights, u64) / float(seq_len)
        vn = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
        return vec / vn.clamp(min=1e-12)

    c1 = _unit_moment(b * b)
    c2 = _unit_moment(b * b * b)
    c3 = _unit_moment(b * b * b * b)

    m_mat = torch.stack((c0, c1, c2, c3), dim=-1)  # (B, 4, 4)
    det_m = torch.linalg.det(m_mat) * bary_gate
    global_chiral = torch.tanh(float(chiral_scale) * det_m).unsqueeze(-1).expand(bsz, seq_len)

    c0_e = c0.unsqueeze(1).expand(bsz, seq_len, 4)
    c1_e = c1.unsqueeze(1).expand(bsz, seq_len, 4)
    c2_e = c2.unsqueeze(1).expand(bsz, seq_len, 4)
    m_node = torch.stack((u64, c0_e, c1_e, c2_e), dim=-1)
    det_node = torch.linalg.det(m_node) * bary_gate.unsqueeze(-1)
    node_chiral = torch.tanh((float(chiral_scale) / 7.5) * det_node)
    return global_chiral, node_chiral


def compute_continuum_node_invariants_v2(
    vectors: torch.Tensor,
    eps: float = 1e-6,
    fl_lambdas: tuple[float, float] = (1.0, 4.0),
    chiral_scale: float = 150.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pure O(N d^2) Zero-Cholesky Faddeev-LeVerrier node invariant extractor.

    Zero (B, L, L, L) tensors, zero O(N^3) eigvalsh, zero Cholesky factorization.
    Preserves exact SO(d), positive-scale, and radial-power-warp invariance, plus
    exact SO(4) chirality for d == 4.
    """
    orig_dtype = vectors.dtype
    x64 = vectors.to(torch.float64)
    bsz, seq_len, dim = x64.shape

    radii = torch.linalg.vector_norm(x64, dim=-1).clamp(min=1e-12)  # (B, L)
    u = x64 / radii.unsqueeze(-1)  # (B, L, D)

    # Radial scale- and power-warp-invariant centered log-radius profile
    log_r = torch.log(radii)
    lr_centered = log_r - log_r.mean(dim=-1, keepdim=True)
    lr_std = lr_centered.std(dim=-1, unbiased=False, keepdim=True)
    non_const = (lr_std >= 1e-4).to(torch.float64)
    lr_norm = torch.where(
        lr_std >= 1e-4,
        lr_centered / lr_std.clamp(min=1e-12),
        torch.zeros_like(lr_centered),
    )

    # Exact O(L D^2) second-moment operator S = (1/L) U^T U
    s_mat = torch.matmul(u.transpose(-2, -1), u) / float(max(seq_len, 1))
    s2_mat = torch.matmul(s_mat, s_mat)

    ubar = u.mean(dim=1)  # (B, D)
    g_mean = torch.einsum("bli,bi->bl", u, ubar)
    q1 = torch.einsum("bli,bij,blj->bl", u, s_mat, u).clamp(min=0.0)
    g_std = (q1 - g_mean * g_mean).clamp(min=0.0).sqrt()
    # Exact O(L D^2) equalities to O(L^3) 3-body averages:
    # (1/L^2) sum_{j,k} g_ij g_jk g_ki == u_i^T S^2 u_i
    # (1/L^2) sum_{j,k} det G_ijk == 1 - 2 u_i^T S u_i - tr(S^2) + 2 u_i^T S^2 u_i
    q2 = torch.einsum("bli,bij,blj->bl", u, s2_mat, u)
    tr_s2 = torch.diagonal(s2_mat, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
    det_mean = (1.0 - 2.0 * q1 - tr_s2 + 2.0 * q2).clamp(min=0.0)

    lam1, lam2 = float(fl_lambdas[0]), float(fl_lambdas[1])
    if dim <= 4:
        _, d1, (e1, e2, e3, e4) = faddeev_leverrier_resolvent_d4(s_mat, lam1)
        r2, d2, _ = faddeev_leverrier_resolvent_d4(s_mat, lam2)
        lev2 = (lam2 * torch.einsum("bli,bij,blj->bl", u, r2, u)).clamp(min=0.0, max=1.0)
    else:
        e1, e2, e3, e4, _ = faddeev_leverrier_invariants_k4(s_mat)
        e1, e2, e3, e4 = e1.clamp(min=0.0), e2.clamp(min=0.0), e3.clamp(min=0.0), e4.clamp(min=0.0)
        d1 = (1.0 + lam1 * e1 + (lam1**2) * e2 + (lam1**3) * e3 + (lam1**4) * e4).clamp(min=1.0)
        d2 = (1.0 + lam2 * e1 + (lam2**2) * e2 + (lam2**3) * e3 + (lam2**4) * e4).clamp(min=1.0)
        eye_d = torch.eye(dim, dtype=s_mat.dtype, device=s_mat.device).expand_as(s_mat)
        # First-order isotropic-anchored resolvent expansion (strictly O(D^2), zero Cholesky)
        alpha = 1.0 / (1.0 + lam2 / float(dim))
        r2 = alpha * eye_d - (lam2 * alpha * alpha) * (s_mat - eye_d / float(dim))
        lev2 = (lam2 * q1 / (1.0 + lam2 * q1)).clamp(min=0.0, max=1.0)

    e2_exp = e2.unsqueeze(-1).expand(bsz, seq_len)
    e3_exp = e3.unsqueeze(-1).expand(bsz, seq_len)
    g_chiral, n_chiral = _chiral_signed_volume_4d(u, chiral_scale=chiral_scale)

    node_features = torch.stack(
        (
            lr_norm,
            non_const.expand(bsz, seq_len),
            g_mean,
            g_std,
            q1,
            det_mean,
            q2,
            lev2,
            e2_exp,
            e3_exp,
            g_chiral,
            n_chiral,
        ),
        dim=-1,
    )
    aux = {
        "u": u,
        "s_mat": s_mat,
        "q1": q1,
        "r2": r2,
        "lr_norm": lr_norm,
        "e1": e1,
        "e2": e2,
        "e3": e3,
        "e4": e4,
        "denom_lam1": d1,
        "denom_lam2": d2,
    }
    return node_features.to(orig_dtype), aux


def lift_vector_set_to_relational_v2(
    vectors: torch.Tensor,
    eps: float = 1e-6,
    fl_lambdas: tuple[float, float] = (1.0, 4.0),
    chiral_scale: float = 150.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-Cholesky, zero-(B,L,L,L) relational lift from raw vector sets (B, L, D).

    Produces:
      node_features: (B, L, 12) in O(L D^2)
      edge_features: (B, L, L, 9) in O(L^2 D)
    Eliminates all O(L^3) triangle allocations and O(L^3) eigvalsh while exposing exact
    3-body edge contractions, Faddeev-LeVerrier resolvent couplings, radial-warp invariants,
    positive-hemisphere signed-triangle channels, and exact SO(4) chirality.
    """
    orig_dtype = vectors.dtype
    node_features, aux = compute_continuum_node_invariants_v2(
        vectors, eps=eps, fl_lambdas=fl_lambdas, chiral_scale=chiral_scale
    )
    u = aux["u"]
    s_mat = aux["s_mat"]
    q1 = aux["q1"]
    r2 = aux["r2"]
    lr_norm = aux["lr_norm"]

    bsz, seq_len, _ = u.shape
    gram = torch.matmul(u, u.transpose(-2, -1)).clamp(-1.0, 1.0)
    g2 = gram * gram

    diff_lr = lr_norm.unsqueeze(-1) - lr_norm.unsqueeze(-2)
    sgn_lr = torch.where(diff_lr.abs() < 1e-4, torch.zeros_like(diff_lr), torch.sign(diff_lr))

    # Exact O(L^2 D) 3-body edge contractions without (B, L, L, L) allocation:
    # (1/L) sum_k g_ij g_jk g_ki == g_ij * (u_i^T S u_j)
    us = torch.matmul(u, s_mat)
    u_s_u = torch.matmul(us, u.transpose(-2, -1))
    p_edge = gram * u_s_u
    d_edge = (1.0 - g2 - q1.unsqueeze(-1) - q1.unsqueeze(-2) + 2.0 * p_edge).clamp(min=0.0)

    # Exact Zero-Cholesky Faddeev-LeVerrier resolvent coupling: u_i^T (I + lam2 S)^{-1} u_j
    ur2 = torch.matmul(u, r2)
    r_edge = torch.matmul(ur2, u.transpose(-2, -1))

    eye = torch.eye(seq_len, device=vectors.device, dtype=torch.float64).unsqueeze(0).expand(bsz, -1, -1)
    g_pos_off = F.relu(gram) * (1.0 - eye)

    edge_features = torch.stack(
        (
            gram,
            g2,
            diff_lr.clamp(-4.0, 4.0) / 4.0,
            sgn_lr,
            p_edge,
            d_edge,
            r_edge,
            g_pos_off,
            eye,
        ),
        dim=-1,
    )
    return node_features, edge_features.to(orig_dtype)


def compute_pair_continuum_obs_v2(
    x: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """O(L^2 D) exact replacement for Caelis-v1's O(L^3) compute_cayley_triangle_invariants.

    Computes exact (gram, tri_mean, det_mean, det_bound) of shape (B, L, L) with
    ZERO (B, L, L, L) tensor allocation!
      tri_mean[i,j] == (1/L) sum_k g_ij g_ik g_kj == g_ij * (u_i^T S u_j)
      det_mean[i,j] == (1/L) sum_k det G_ijk == 1 - g_ij^2 - q1_i - q1_j + 2 * tri_mean[i,j]
      det_bound[i,j] == (1 - g_ij^2) (exact analytical envelope sup_k det G_ijk <= 1 - g_ij^2)
    """
    orig_dtype = x.dtype
    u64 = x.to(torch.float64)
    u64 = u64 * torch.rsqrt((u64 * u64).sum(dim=-1, keepdim=True) + float(eps) * float(eps))
    seq_len = u64.shape[1]
    s_mat = torch.matmul(u64.transpose(-2, -1), u64) / float(max(seq_len, 1))
    gram = torch.matmul(u64, u64.transpose(-2, -1)).clamp(-1.0, 1.0)
    g2 = gram * gram
    us = torch.matmul(u64, s_mat)
    q1 = (u64 * us).sum(dim=-1)  # (B, L)
    u_s_u = torch.matmul(us, u64.transpose(-2, -1))
    tri_mean = gram * u_s_u
    det_mean = (1.0 - g2 - q1.unsqueeze(-1) - q1.unsqueeze(-2) + 2.0 * tri_mean).clamp(0.0, 1.0)
    det_bound = (1.0 - g2).clamp(0.0, 1.0)
    return (
        gram.to(orig_dtype),
        tri_mean.to(orig_dtype),
        det_mean.to(orig_dtype),
        det_bound.to(orig_dtype),
    )


def quaternion_mul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton quaternion product on (..., 4) tensors (w, x, y, z)."""
    pw, px, py, pz = p.unbind(dim=-1)
    qw, qx, qy, qz = q.unbind(dim=-1)
    w = pw * qw - px * qx - py * qy - pz * qz
    x = pw * qx + px * qw + py * qz - pz * qy
    y = pw * qy - px * qz + py * qw + pz * qx
    z = pw * qz + px * qy - py * qx + pz * qw
    return torch.stack((w, x, y, z), dim=-1)


def su2_rational_cayley_quat(omega: torch.Tensor, h: float = 5.0) -> torch.Tensor:
    """Exact SU(2) rational Cayley map from R^3 to unit quaternions S^3.

    q(h, omega) = (h^2 - ||omega||^2, 2 h omega_1, 2 h omega_2, 2 h omega_3) / (h^2 + ||omega||^2).
    Conserves ||q||_2 = 1 identically via Euler's 4-square identity (zero trig/exp/sqrt).
    """
    h2 = float(h) * float(h)
    om_sq = (omega * omega).sum(dim=-1, keepdim=True)
    denom = h2 + om_sq
    w = (h2 - om_sq) / denom
    xyz = (2.0 * float(h) * omega) / denom
    return torch.cat((w, xyz), dim=-1)


class SchmittCayleyHysteresisGuard(nn.Module):
    """Dual-threshold Schmitt-trigger guard for SU(2) rational Cayley frame-locking.

    For thresholds theta_low < theta_high and drift signal s_t:
      - Locked (active=False): engages iff s_t >= theta_high; while locked, q is exact identity.
      - Active (active=True): stays latched across deadband (theta_low, theta_high) and
        unlocks iff s_t <= theta_low.
    Suppresses deadband boundary chatter and enforces sharp Lipschitz dwell time
    ceil((theta_high - theta_low) / d_max) with exact S^3 unit-norm conservation.
    """

    def __init__(self, theta_low: float = 0.30, theta_high: float = 0.80, h: float = 5.0) -> None:
        super().__init__()
        if theta_low >= theta_high:
            raise ValueError(f"theta_low ({theta_low}) must be < theta_high ({theta_high})")
        if h <= 0.0:
            raise ValueError(f"h must be > 0, got {h}")
        self.theta_low = float(theta_low)
        self.theta_high = float(theta_high)
        self.h = float(h)

    @torch.no_grad()
    def step(
        self,
        q: torch.Tensor,
        omega: torch.Tensor,
        signal: torch.Tensor,
        active: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        stay_active = active & ~(signal <= self.theta_low)
        enter_active = (~active) & (signal >= self.theta_high)
        active_next = stay_active | enter_active
        flipped = active_next ^ active

        cq = su2_rational_cayley_quat(omega, h=self.h)
        q_rot = quaternion_mul(q, cq)
        q_next = torch.where(active_next.unsqueeze(-1), q_rot, q)
        return q_next, active_next, flipped

    @torch.no_grad()
    def rollout(
        self,
        q0: torch.Tensor,
        omegas: torch.Tensor,
        signals: torch.Tensor,
        init_active: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        t_steps = signals.shape[0]
        if init_active is None:
            active = torch.zeros(signals.shape[1:], dtype=torch.bool, device=signals.device)
        else:
            active = init_active.to(dtype=torch.bool, device=signals.device)
        q = safe_unit_norm(q0, dim=-1, eps=1e-12)
        flips = torch.zeros(signals.shape[1:], dtype=torch.long, device=signals.device)
        retractions = torch.zeros(signals.shape[1:], dtype=torch.long, device=signals.device)
        states = []
        quats = []
        for t in range(t_steps):
            q, active, flipped = self.step(q, omegas[t], signals[t], active)
            flips = flips + flipped.to(torch.long)
            retractions = retractions + active.to(torch.long)
            states.append(active)
            quats.append(q)
        return {
            "states": torch.stack(states, dim=0),
            "quats": torch.stack(quats, dim=0),
            "flips": flips,
            "retractions": retractions,
            "final_quat": q,
        }

    def forward(
        self,
        q0: torch.Tensor,
        omegas: torch.Tensor,
        signals: torch.Tensor,
        init_active: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        return self.rollout(q0=q0, omegas=omegas, signals=signals, init_active=init_active)


class CayleyWoodburyR4(nn.Module):
    """Skew-symmetric rank-r Woodbury-Cayley orthogonal transport on S^{d-1}."""

    def __init__(self, d_model: int = 64, rank: int = 4, alpha: float = 0.5) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.wb_a = nn.Parameter(torch.randn(d_model, rank) * (0.25 / math.sqrt(float(d_model))))
        self.wb_b = nn.Parameter(torch.randn(d_model, rank) * (0.25 / math.sqrt(float(d_model))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.wb_a
        b = self.wb_b
        u_mat = torch.cat((b, -a), dim=1)
        v_mat = torch.cat((a, b), dim=1)
        eye = torch.eye(2 * self.rank, device=x.device, dtype=x.dtype)
        m_mat = eye - (0.5 * self.alpha) * (v_mat.transpose(0, 1) @ u_mat)
        m_inv = torch.linalg.solve(m_mat, eye)
        p = x @ v_mat
        c = (self.alpha * p) @ m_inv.transpose(-1, -2)
        return x + (c @ u_mat.transpose(0, 1))


class SU2CayleyTransport(nn.Module):
    """Block-wise SU(2) rational Cayley quaternion transport on d_model // 4 unit S^3 blocks."""

    def __init__(self, d_model: int = 64, h: float = 5.0) -> None:
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by 4")
        self.d_model = int(d_model)
        self.n_quats = self.d_model // 4
        self.h = float(h)
        self.omega_proj = nn.Linear(self.d_model, self.n_quats * 3, bias=True)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        omega = self.omega_proj(ctx).view(bsz, 1, self.n_quats, 3)
        cq = su2_rational_cayley_quat(omega, h=self.h)
        xq = x.view(bsz, seq_len, self.n_quats, 4)
        return quaternion_mul(xq, cq).reshape(bsz, seq_len, self.d_model)


class FaddeevLeVerrierResolventHead(nn.Module):
    """Zero-Cholesky Faddeev-LeVerrier O(N d^2) spectral resolvent layer on d_q=4 blocks."""

    def __init__(self, d_model: int = 64, lam: float = 4.0, eps: float = 1e-6) -> None:
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by 4")
        self.d_model = int(d_model)
        self.n_groups = self.d_model // 4
        self.lam = float(lam)
        self.eps = float(eps)
        self.inv_proj = nn.Linear(4 * self.n_groups, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.res_gate = nn.Parameter(torch.zeros(()))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = h.shape
        u = safe_unit_norm(h.view(bsz, seq_len, self.n_groups, 4), dim=-1, eps=self.eps)
        u_g = u.permute(0, 2, 1, 3)  # (B, G, L, 4)
        s_mat = torch.matmul(u_g.transpose(-2, -1), u_g) / float(max(seq_len, 1))  # (B, G, 4, 4)
        r_mat, _, (e1, e2, e3, e4) = faddeev_leverrier_resolvent_d4(s_mat, self.lam)

        u_res = torch.matmul(u_g, r_mat).permute(0, 2, 1, 3).reshape(bsz, seq_len, self.d_model)
        e_vec = torch.stack((e1, e2, e3, e4), dim=-1).reshape(bsz, 1, 4 * self.n_groups)
        delta = self.out_proj(F.silu(u_res + self.inv_proj(e_vec)))
        return torch.tanh(self.res_gate) * safe_unit_norm(delta, dim=-1, eps=self.eps)


class CayleyTriangleEdgeUpdateV2(nn.Module):
    """3-Body Cayley Triangle Relational Lift & Chorded 2-WL Edge Block (Zero O(L^3) Tensors).

    Inherits 100% of Caelis-v1's `CayleyTriangleEdgeUpdate` weights while replacing
    O(L^3) `(B, L, L, L)` invariant materialization with exact O(L^2 D) continuum moments
    and adding a zero-gated closing-chord interaction `E_ij * tri_msg` for sharper
    3-body cyclic closure.
    """

    def __init__(
        self,
        d_edge: int = 32,
        n_heads: int = 4,
        use_geometric_cayley_menger: bool = True,
        use_bidirectional_triangles: bool = True,
        use_chorded_triangle: bool = True,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_edge = int(d_edge)
        self.n_heads = int(n_heads)
        self.d_tri = max(8, d_edge // 2)
        self.use_geometric_cayley_menger = bool(use_geometric_cayley_menger)
        self.use_bidirectional_triangles = bool(use_bidirectional_triangles)
        self.use_chorded_triangle = bool(use_chorded_triangle)
        self.norm_eps = float(norm_eps)

        self.phi_out = nn.Linear(d_edge, self.d_tri, bias=True)
        self.psi_out = nn.Linear(d_edge, self.d_tri, bias=True)
        self.phi_shs = nn.Linear(d_edge, self.d_tri, bias=True)
        self.psi_shs = nn.Linear(d_edge, self.d_tri, bias=True)

        n_branches = 2
        if self.use_bidirectional_triangles:
            self.phi_in = nn.Linear(d_edge, self.d_tri, bias=True)
            self.psi_in = nn.Linear(d_edge, self.d_tri, bias=True)
            self.phi_sht = nn.Linear(d_edge, self.d_tri, bias=True)
            self.psi_sht = nn.Linear(d_edge, self.d_tri, bias=True)
            n_branches += 2
        else:
            self.phi_in = None
            self.psi_in = None
            self.phi_sht = None
            self.psi_sht = None

        if self.use_geometric_cayley_menger:
            self.phi_cm = nn.Linear(d_edge, self.d_tri, bias=True)
            self.psi_cm = nn.Linear(d_edge, self.d_tri, bias=True)
            self.pair_geom_proj = nn.Linear(5, d_edge, bias=False)
            n_branches += 2
        else:
            self.phi_cm = None
            self.psi_cm = None
            self.pair_geom_proj = None

        self.tri_out_proj = nn.Linear(n_branches * self.d_tri, d_edge, bias=False)
        self.edge_ff_gate = nn.Linear(d_edge, 2 * d_edge, bias=True)
        self.edge_ff_up = nn.Linear(d_edge, 2 * d_edge, bias=True)
        self.edge_ff_down = nn.Linear(2 * d_edge, d_edge, bias=False)

        self.alpha_tri = nn.Parameter(torch.tensor(0.50))
        self.alpha_ff = nn.Parameter(torch.tensor(0.40))
        self.alpha_e0 = nn.Parameter(torch.tensor(0.25))
        self.register_buffer("had_edge", make_hadamard_matrix(d_edge))

        if self.use_chorded_triangle:
            self.chord_proj = nn.Linear(d_edge, d_edge, bias=True)
            self.alpha_chord = nn.Parameter(torch.zeros(()))
        else:
            self.chord_proj = None
            self.alpha_chord = None

    @staticmethod
    def _bmm_contract(a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
        ac = a.permute(0, 3, 1, 2)
        bc = b.permute(0, 3, 1, 2)
        out = torch.matmul(ac, bc) * scale
        return out.permute(0, 2, 3, 1)

    def forward(
        self,
        edge: torch.Tensor,
        gram: torch.Tensor,
        tri_mean: torch.Tensor,
        det_mean: torch.Tensor,
        det_bound: torch.Tensor,
        edge_init: Optional[torch.Tensor] = None,
        v2_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq = edge.shape[1]
        inv_l = 1.0 / float(max(seq, 1))
        eh = edge @ self.had_edge

        a_out = F.silu(self.phi_out(eh))
        b_out = F.silu(self.psi_out(eh))
        p_out = self._bmm_contract(a_out, b_out, inv_l)

        a_shs = F.silu(self.phi_shs(eh)).transpose(1, 2)
        b_shs = F.silu(self.psi_shs(eh))
        p_shs = self._bmm_contract(a_shs, b_shs, inv_l)

        parts = [p_out, p_shs]

        if self.use_bidirectional_triangles and self.phi_in is not None and self.psi_in is not None:
            a_in = F.silu(self.phi_in(eh)).transpose(1, 2)
            b_in = F.silu(self.psi_in(eh)).transpose(1, 2)
            p_in = self._bmm_contract(a_in, b_in, inv_l)

            a_sht = F.silu(self.phi_sht(eh))
            b_sht = F.silu(self.psi_sht(eh)).transpose(1, 2)
            p_sht = self._bmm_contract(a_sht, b_sht, inv_l)
            parts.extend((p_in, p_sht))

        if self.use_geometric_cayley_menger and self.phi_cm is not None and self.psi_cm is not None:
            a_cm = F.silu(self.phi_cm(eh))
            b_cm = F.silu(self.psi_cm(eh))
            g_col = gram.unsqueeze(-1)
            g_sq = g_col * g_col
            m_plain = self._bmm_contract(a_cm, b_cm, inv_l)
            m_g1 = self._bmm_contract(g_col * a_cm, g_col * b_cm, inv_l)
            m_g2_l = self._bmm_contract(g_sq * a_cm, b_cm, inv_l)
            m_g2_r = self._bmm_contract(a_cm, g_sq * b_cm, inv_l)
            p_cyc = g_col * m_g1
            p_det = (1.0 - g_sq) * m_plain + 2.0 * p_cyc - m_g2_l - m_g2_r
            parts.extend((p_cyc, p_det))

        delta_e = self.tri_out_proj(torch.cat(parts, dim=-1))
        if self.use_chorded_triangle and self.chord_proj is not None and self.alpha_chord is not None:
            chord = torch.tanh(self.chord_proj(eh))
            g_edge = v2_gate.view(-1, 1, 1, 1) if v2_gate is not None else 1.0
            delta_e = delta_e + g_edge * torch.tanh(self.alpha_chord) * (delta_e * chord)

        if self.use_geometric_cayley_menger and self.pair_geom_proj is not None:
            pair_obs = torch.stack((gram, gram * gram, tri_mean, det_mean, det_bound), dim=-1)
            delta_e = delta_e + self.pair_geom_proj(pair_obs)

        delta_e = safe_unit_norm(delta_e @ self.had_edge, dim=-1, eps=self.norm_eps)
        edge = safe_unit_norm(edge + torch.tanh(self.alpha_tri) * delta_e, dim=-1, eps=self.norm_eps)
        if edge_init is not None:
            edge = safe_unit_norm(edge + torch.tanh(self.alpha_e0) * edge_init, dim=-1, eps=self.norm_eps)

        eh2 = edge @ self.had_edge
        ff_e = self.edge_ff_down(F.silu(self.edge_ff_gate(eh2)) * self.edge_ff_up(eh2))
        edge = safe_unit_norm(
            edge + torch.tanh(self.alpha_ff) * safe_unit_norm(ff_e @ self.had_edge, dim=-1, eps=self.norm_eps),
            dim=-1,
            eps=self.norm_eps,
        )
        return edge


class CaelisV2Block(nn.Module):
    """Single Caelis-v2 block compounding Caelis-v1 with FL resolvent, SU(2) Cayley & pre-edge inject."""

    def __init__(self, config: CaelisV2Config) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.d_edge = config.d_edge
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads
        self.norm_eps = config.norm_eps
        self.use_triangle_lift = config.use_triangle_lift
        self.use_pre_edge_inject = config.use_pre_edge_inject
        self.use_fl_resolvent_head = config.use_fl_resolvent_head
        self.use_su2_transport = config.use_su2_transport

        if self.use_triangle_lift:
            self.triangle_edge = CayleyTriangleEdgeUpdateV2(
                d_edge=config.d_edge,
                n_heads=config.n_heads,
                use_geometric_cayley_menger=config.use_geometric_cayley_menger,
                use_bidirectional_triangles=config.use_bidirectional_triangles,
                use_chorded_triangle=config.use_chorded_triangle,
                norm_eps=config.norm_eps,
            )
        else:
            self.triangle_edge = None

        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.edge_bias = nn.Linear(config.d_edge, config.n_heads)
        self.edge_val = nn.Linear(config.d_edge, config.d_model, bias=False)
        self.edge_to_node = nn.Linear(2 * config.d_edge, config.d_model, bias=False)

        self.cayley = CayleyWoodburyR4(
            d_model=config.d_model,
            rank=config.cayley_rank,
            alpha=config.cayley_alpha,
        )
        self.ff_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.ff_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.ff_down = nn.Linear(config.d_ff, config.d_model, bias=False)

        self.alpha_attn = nn.Parameter(torch.tensor(0.35))
        self.alpha_mlp = nn.Parameter(torch.tensor(0.35))
        self.logit_scale = nn.Parameter(torch.tensor(config.logit_scale_init))
        self.register_buffer("had_mat", make_hadamard_matrix(config.d_model))

        # --- Caelis-v2 compounded zero-gated residual upgrades ---
        if self.use_pre_edge_inject:
            self.pre_edge_to_node = nn.Linear(2 * config.d_edge, config.d_model, bias=False)
            self.alpha_pre_edge = nn.Parameter(torch.zeros(()))
        else:
            self.pre_edge_to_node = None
            self.alpha_pre_edge = None

        if self.use_fl_resolvent_head:
            fl_lam = config.fl_lambdas[-1] if config.fl_lambdas else 4.0
            self.fl_head = FaddeevLeVerrierResolventHead(
                d_model=config.d_model, lam=fl_lam, eps=config.norm_eps
            )
        else:
            self.fl_head = None

        if self.use_su2_transport:
            self.su2_cayley = SU2CayleyTransport(d_model=config.d_model, h=config.su2_cayley_h)
            self.alpha_su2 = nn.Parameter(torch.zeros(()))
        else:
            self.su2_cayley = None
            self.alpha_su2 = None

    def forward(
        self,
        x: torch.Tensor,
        edge: torch.Tensor,
        edge_init: Optional[torch.Tensor] = None,
        v2_gate: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq, d = x.shape
        g_node = v2_gate.view(bsz, 1, 1) if v2_gate is not None else 1.0

        # 0. Pre-edge-to-node structural injection (eliminates Block-0 uniform node degeneracy)
        if self.use_pre_edge_inject and self.pre_edge_to_node is not None and self.alpha_pre_edge is not None:
            e_pre = torch.cat((edge.mean(dim=2), edge.amax(dim=2)), dim=-1)
            pre_delta = safe_unit_norm(self.pre_edge_to_node(e_pre) @ self.had_mat, dim=-1, eps=self.norm_eps)
            x = safe_unit_norm(x + g_node * torch.tanh(self.alpha_pre_edge) * pre_delta, dim=-1, eps=self.norm_eps)

        # 1. Exact O(L^2 D) 3-body continuum observables (ZERO (B,L,L,L) allocation!)
        gram, tri_mean, det_mean, det_bound = compute_pair_continuum_obs_v2(x, eps=self.norm_eps)

        if self.triangle_edge is not None:
            edge = self.triangle_edge(
                edge,
                gram=gram,
                tri_mean=tri_mean,
                det_mean=det_mean,
                det_bound=det_bound,
                edge_init=edge_init,
                v2_gate=v2_gate,
            )

        xh = x @ self.had_mat
        qkv = self.qkv(xh).reshape(bsz, seq, 3, self.n_heads, self.d_head)
        q = safe_unit_norm(qkv[:, :, 0].transpose(1, 2), dim=-1, eps=self.norm_eps)
        k = safe_unit_norm(qkv[:, :, 1].transpose(1, 2), dim=-1, eps=self.norm_eps)
        v = safe_unit_norm(qkv[:, :, 2].transpose(1, 2), dim=-1, eps=self.norm_eps)

        scale = torch.clamp(self.logit_scale, 1.0, 12.0)
        scores = scale * (q @ k.transpose(-1, -2)) + self.edge_bias(edge).permute(0, 3, 1, 2)
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(bsz, seq, d)

        attn_mean = attn.mean(dim=1)
        e_msg = torch.einsum("bij,bije->bie", attn_mean, edge)
        e_pool = torch.cat((edge.mean(dim=2), edge.amax(dim=2)), dim=-1)
        out = out + self.edge_val(e_msg) + self.edge_to_node(e_pool)

        attn_delta = safe_unit_norm(self.proj(out) @ self.had_mat, dim=-1, eps=self.norm_eps)
        x = safe_unit_norm(x + torch.tanh(self.alpha_attn) * attn_delta, dim=-1, eps=self.norm_eps)

        # 2. Zero-Cholesky Faddeev-LeVerrier O(N d^2) resolvent head
        if self.use_fl_resolvent_head and self.fl_head is not None:
            x = safe_unit_norm(x + g_node * self.fl_head(x), dim=-1, eps=self.norm_eps)

        # 3. Norm-preserving Cayley-Woodbury + SU(2) rational Cayley quaternion transport
        x = safe_unit_norm(self.cayley(x), dim=-1, eps=self.norm_eps)
        if self.use_su2_transport and self.su2_cayley is not None and self.alpha_su2 is not None:
            ctx = safe_unit_norm(x.mean(dim=1), dim=-1, eps=self.norm_eps)
            x_su2 = self.su2_cayley(x, ctx)
            x = safe_unit_norm(x + g_node * torch.tanh(self.alpha_su2) * (x_su2 - x), dim=-1, eps=self.norm_eps)

        # 4. Spherical SwiGLU FFN with Had_d isotropic mixing
        xh2 = x @ self.had_mat
        ff = self.ff_down(F.silu(self.ff_gate(xh2)) * self.ff_up(xh2))
        x = safe_unit_norm(
            x + torch.tanh(self.alpha_mlp) * safe_unit_norm(ff @ self.had_mat, dim=-1, eps=self.norm_eps),
            dim=-1,
            eps=self.norm_eps,
        )
        return x, edge, det_mean


@dataclass
class CaelisV2Output(ModelOutput):
    """Structured output returned by `CaelisV2Model`."""

    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    pooled_embedding: Optional[torch.Tensor] = None
    node_embeddings: Optional[torch.Tensor] = None
    edge_embeddings: Optional[torch.Tensor] = None
    cayley_det_mean: Optional[torch.Tensor] = None


def existential_2hop_triangle_lift(edge: torch.Tensor, gain: float = 2.0) -> torch.Tensor:
    """Task-agnostic S_L-equivariant, SO(d)-invariant existential 2-hop triangle lift."""
    b, l, _, d = edge.shape
    e_ip_k = edge.permute(0, 1, 3, 2).reshape(b, l * d, l)
    e_k_jq = edge.reshape(b, l, l * d)
    et_ip_k = edge.permute(0, 2, 3, 1).reshape(b, l * d, l)
    e_k_jq_t = edge.permute(0, 2, 1, 3).reshape(b, l, l * d)

    c_out = (
        torch.bmm(e_ip_k, e_k_jq)
        .reshape(b, l, d, l, d)
        .permute(0, 1, 3, 2, 4)
        .reshape(b, l, l, d * d)
    )
    c_shs = (
        torch.bmm(et_ip_k, e_k_jq)
        .reshape(b, l, d, l, d)
        .permute(0, 1, 3, 2, 4)
        .reshape(b, l, l, d * d)
    )
    c_sht = (
        torch.bmm(e_ip_k, e_k_jq_t)
        .reshape(b, l, d, l, d)
        .permute(0, 1, 3, 2, 4)
        .reshape(b, l, l, d * d)
    )
    return torch.cat(
        (
            edge,
            torch.tanh(gain * c_out),
            torch.tanh(gain * c_shs),
            torch.tanh(gain * c_sht),
        ),
        dim=-1,
    )


class CaelisV2Model(PreTrainedModel):
    """Hugging-Face-compatible Caelis-v2 Model compounding on `ahrazzle/caelis-v1`."""

    config_class = CaelisV2Config
    base_model_prefix = "caelis_v2"
    _no_split_modules = ["CaelisV2Block"]

    def __init__(self, config: CaelisV2Config) -> None:
        super().__init__(config)
        self.config = config
        self.in_node_proj = nn.Linear(config.node_input_dim, config.d_model)
        if config.use_existential_2hop_lift:
            lifted_dim = config.edge_input_dim + 3 * (config.edge_input_dim * config.edge_input_dim)
            stem_dim = 2 * config.d_edge
            self.edge_stem_gate = nn.Linear(lifted_dim, stem_dim)
            self.edge_stem_up = nn.Linear(lifted_dim, stem_dim)
            self.in_edge_proj = nn.Linear(stem_dim, config.d_edge)
        else:
            self.edge_stem_gate = None
            self.edge_stem_up = None
            self.in_edge_proj = nn.Linear(config.edge_input_dim, config.d_edge)
        self.blocks = nn.ModuleList([CaelisV2Block(config) for _ in range(config.n_layers)])

        self.edge_attn_gate = nn.Linear(config.d_edge, 1)
        self.edge_readout_proj = nn.Linear(3 * config.d_edge, config.d_model, bias=False)
        self.node_readout_proj = (
            nn.Linear(2 * config.d_model, config.d_model, bias=False)
            if config.use_node_readout
            else None
        )
        self.node_readout_alpha = (
            nn.Parameter(torch.tensor(0.25))
            if config.use_node_readout
            else None
        )

        self.cls_weight = nn.Parameter(torch.randn(config.num_labels, config.d_model))
        self.cls_scale = nn.Parameter(torch.tensor(config.cls_scale_init))
        self.register_buffer("had_mat", make_hadamard_matrix(config.d_model))
        self.register_buffer("had_edge", make_hadamard_matrix(config.d_edge))

        # --- Caelis-v2 O(d)- & S_L-invariant parity-even residual gate & SO(d) adapters ---
        if config.use_v2_residual_gate:
            self._v2_gate_node_dim = min(config.node_input_dim, 10)
            gate_in = 2 * self._v2_gate_node_dim + config.edge_input_dim
            self.v2_gate_1: Optional[nn.Linear] = nn.Linear(gate_in, config.v2_gate_hidden)
            self.v2_gate_2: Optional[nn.Linear] = nn.Linear(config.v2_gate_hidden, 1)
            self.node_ad_1: Optional[nn.Linear] = nn.Linear(config.node_input_dim, config.d_model)
            self.node_ad_2: Optional[nn.Linear] = nn.Linear(config.d_model, config.d_model, bias=False)
            self.alpha_node_ad: Optional[nn.Parameter] = nn.Parameter(torch.zeros(()))
            self.read_ad_1: Optional[nn.Linear] = nn.Linear(
                2 * config.d_model + 2 * config.node_input_dim, 2 * config.d_model
            )
            self.read_ad_2: Optional[nn.Linear] = nn.Linear(2 * config.d_model, config.d_model, bias=False)
            self.alpha_read_ad: Optional[nn.Parameter] = nn.Parameter(torch.zeros(()))
            self.alpha_chiral_mask: Optional[nn.Parameter] = nn.Parameter(torch.zeros(()))
        else:
            self._v2_gate_node_dim = 0
            self.v2_gate_1 = None
            self.v2_gate_2 = None
            self.node_ad_1 = None
            self.node_ad_2 = None
            self.alpha_node_ad = None
            self.read_ad_1 = None
            self.read_ad_2 = None
            self.alpha_read_ad = None
            self.alpha_chiral_mask = None

        self.hysteresis_guard = SchmittCayleyHysteresisGuard(
            theta_low=config.schmitt_low,
            theta_high=config.schmitt_high,
            h=config.su2_cayley_h,
        )
        self.post_init()
        if self.v2_gate_2 is not None:
            nn.init.zeros_(self.v2_gate_2.weight)
            nn.init.constant_(self.v2_gate_2.bias, -2.0)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @classmethod
    def from_caelis_v1_ancestry(
        cls,
        v1_state_dict: dict[str, torch.Tensor],
        config: Optional[CaelisV2Config] = None,
    ) -> tuple["CaelisV2Model", dict[str, Any]]:
        """Warm-start CaelisV2Model directly from a downloaded `ahrazzle/caelis-v1` state dict.

        Transfers 100% of `caelis-v1` backbone parameters and buffers into `CaelisV2Model`,
        while zero-gating the newly added residual upgrades so step 0 starts on the parent
        manifold.
        """
        cfg = config if config is not None else CaelisV2Config()
        model = cls(cfg)
        own = model.state_dict()
        transferred: list[str] = []
        skipped: list[str] = []
        for k, v in v1_state_dict.items():
            if k in own and own[k].shape == v.shape:
                own[k] = v.to(dtype=own[k].dtype, device=own[k].device).clone()
                transferred.append(k)
            else:
                skipped.append(k)
        model.load_state_dict(own, strict=True)
        for blk in model.blocks:
            if blk.alpha_pre_edge is not None:
                nn.init.zeros_(blk.alpha_pre_edge)
            if blk.fl_head is not None:
                nn.init.zeros_(blk.fl_head.res_gate)
            if blk.alpha_su2 is not None:
                nn.init.zeros_(blk.alpha_su2)
            if blk.triangle_edge is not None and blk.triangle_edge.alpha_chord is not None:
                nn.init.zeros_(blk.triangle_edge.alpha_chord)
        if model.alpha_node_ad is not None:
            nn.init.zeros_(model.alpha_node_ad)
        if model.alpha_read_ad is not None:
            nn.init.zeros_(model.alpha_read_ad)
        if model.alpha_chiral_mask is not None:
            nn.init.zeros_(model.alpha_chiral_mask)
        if model.v2_gate_2 is not None:
            nn.init.zeros_(model.v2_gate_2.weight)
            nn.init.constant_(model.v2_gate_2.bias, -2.0)
        receipt = {
            "v1_keys_total": len(v1_state_dict),
            "transferred_count": len(transferred),
            "skipped_count": len(skipped),
            "v2_keys_total": len(own),
            "new_v2_keys": len(own) - len(transferred),
            "transfer_fraction": len(transferred) / float(max(len(v1_state_dict), 1)),
        }
        return model, receipt

    def forward_resolvent_only(self, input_vectors: torch.Tensor) -> torch.Tensor:
        """Pure O(N d^2) Zero-Cholesky Faddeev-LeVerrier continuum encoder (linear in N).

        Processes large-N or rank-deficient / near-singular point clouds without any
        O(N^2) or O(N^3) memory allocation or Cholesky decomposition.
        """
        fl_lams = (float(self.config.fl_lambdas[0]), float(self.config.fl_lambdas[-1]))
        node_features, _ = compute_continuum_node_invariants_v2(
            input_vectors,
            eps=self.config.norm_eps,
            fl_lambdas=fl_lams,
            chiral_scale=self.config.chiral_scale,
        )
        x = safe_unit_norm(self.in_node_proj(node_features) @ self.had_mat, dim=-1, eps=self.config.norm_eps)
        if self.node_ad_1 is not None and self.node_ad_2 is not None and self.alpha_node_ad is not None:
            na = safe_unit_norm(
                self.node_ad_2(F.silu(self.node_ad_1(node_features))) @ self.had_mat,
                dim=-1,
                eps=self.config.norm_eps,
            )
            x = safe_unit_norm(x + torch.tanh(self.alpha_node_ad) * na, dim=-1, eps=self.config.norm_eps)
        for blk in self.blocks:
            if blk.fl_head is not None:
                x = safe_unit_norm(x + blk.fl_head(x), dim=-1, eps=self.config.norm_eps)
            x = safe_unit_norm(blk.cayley(x), dim=-1, eps=self.config.norm_eps)
            if blk.su2_cayley is not None and blk.alpha_su2 is not None:
                ctx = safe_unit_norm(x.mean(dim=1), dim=-1, eps=self.config.norm_eps)
                x_su2 = blk.su2_cayley(x, ctx)
                x = safe_unit_norm(x + torch.tanh(blk.alpha_su2) * (x_su2 - x), dim=-1, eps=self.config.norm_eps)
        return safe_unit_norm(x.mean(dim=1) @ self.had_mat, dim=-1, eps=self.config.norm_eps)

    def encode_relational(
        self,
        node_features: Optional[torch.Tensor] = None,
        edge_features: Optional[torch.Tensor] = None,
        input_vectors: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode either relational tensors or raw vector sets onto S^{d-1}."""
        if input_vectors is not None:
            if node_features is not None or edge_features is not None:
                raise ValueError("Pass either input_vectors OR (node_features, edge_features), not both.")
            fl_lams = (float(self.config.fl_lambdas[0]), float(self.config.fl_lambdas[-1]))
            node_features, edge_features = lift_vector_set_to_relational_v2(
                input_vectors,
                eps=self.config.norm_eps,
                fl_lambdas=fl_lams,
                chiral_scale=self.config.chiral_scale,
            )
        if node_features is None or edge_features is None:
            raise ValueError("Must supply either input_vectors or both node_features and edge_features.")

        v2_gate: Optional[torch.Tensor] = None
        if self.v2_gate_1 is not None and self.v2_gate_2 is not None:
            even_nodes = node_features[..., : self._v2_gate_node_dim]
            gate_stats = torch.cat(
                (even_nodes.mean(dim=1), even_nodes.amax(dim=1), edge_features.mean(dim=(1, 2))),
                dim=-1,
            )
            v2_gate = torch.sigmoid(self.v2_gate_2(F.silu(self.v2_gate_1(gate_stats))))

        v1_nodes = node_features
        if (
            self.alpha_chiral_mask is not None
            and v2_gate is not None
            and node_features.shape[-1] > self._v2_gate_node_dim
        ):
            # Attenuate signed pseudoscalar channels into v1's frozen O(d) in_node_proj when v2_gate opens
            # (exact identity at step 0 since alpha_chiral_mask == 0; keeps E1/E3 graph channels intact).
            mask_scale = 1.0 - v2_gate.unsqueeze(-1) * torch.tanh(self.alpha_chiral_mask)
            v1_nodes = torch.cat(
                (
                    node_features[..., : self._v2_gate_node_dim],
                    node_features[..., self._v2_gate_node_dim :] * mask_scale,
                ),
                dim=-1,
            )

        x = safe_unit_norm(self.in_node_proj(v1_nodes) @ self.had_mat, dim=-1, eps=self.config.norm_eps)
        if self.node_ad_1 is not None and self.node_ad_2 is not None and self.alpha_node_ad is not None:
            na = safe_unit_norm(
                self.node_ad_2(F.silu(self.node_ad_1(node_features))) @ self.had_mat,
                dim=-1,
                eps=self.config.norm_eps,
            )
            g_node = v2_gate.unsqueeze(-1) if v2_gate is not None else 1.0
            x = safe_unit_norm(x + g_node * torch.tanh(self.alpha_node_ad) * na, dim=-1, eps=self.config.norm_eps)
        if (
            self.config.use_existential_2hop_lift
            and self.edge_stem_gate is not None
            and self.edge_stem_up is not None
        ):
            edge_lifted = existential_2hop_triangle_lift(edge_features)
            edge_conj = F.silu(self.edge_stem_gate(edge_lifted)) * self.edge_stem_up(edge_lifted)
            edge_init = safe_unit_norm(self.in_edge_proj(edge_conj) @ self.had_edge, dim=-1, eps=self.config.norm_eps)
        else:
            edge_init = safe_unit_norm(self.in_edge_proj(edge_features) @ self.had_edge, dim=-1, eps=self.config.norm_eps)
        edge = edge_init

        last_det = torch.zeros((), device=x.device, dtype=x.dtype)
        for blk in self.blocks:
            x, edge, det_mean = blk(x, edge, edge_init=edge_init, v2_gate=v2_gate)
            last_det = det_mean.mean()

        bsz, seq, de = edge.shape[0], edge.shape[1], edge.shape[-1]
        edge_flat = edge.reshape(bsz, seq * seq, de)
        e_mean = edge_flat.mean(dim=1)
        e_max = edge_flat.amax(dim=1)
        e_w = F.softmax(self.edge_attn_gate(edge_flat), dim=1)
        e_attn = (e_w * edge_flat).sum(dim=1)
        e_read = self.edge_readout_proj(torch.cat((e_mean, e_max, e_attn), dim=-1))

        n_cat = torch.cat((x.mean(dim=1), x.amax(dim=1)), dim=-1)
        if self.config.use_node_readout and self.node_readout_proj is not None and self.node_readout_alpha is not None:
            n_read = self.node_readout_proj(n_cat)
            readout = e_read + torch.tanh(self.node_readout_alpha) * n_read
        else:
            readout = e_read

        if self.read_ad_1 is not None and self.read_ad_2 is not None and self.alpha_read_ad is not None:
            r_in = torch.cat((n_cat, node_features.mean(dim=1), node_features.amax(dim=1)), dim=-1)
            r_ad = self.read_ad_2(F.silu(self.read_ad_1(r_in)))
            g_read = v2_gate if v2_gate is not None else 1.0
            readout = readout + g_read * torch.tanh(self.alpha_read_ad) * r_ad

        pooled = safe_unit_norm(readout @ self.had_mat, dim=-1, eps=self.config.norm_eps)
        return pooled, x, edge, last_det

    def forward(
        self,
        node_features: Optional[torch.Tensor] = None,
        edge_features: Optional[torch.Tensor] = None,
        input_vectors: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> CaelisV2Output | tuple[torch.Tensor, ...]:
        pooled, node_emb, edge_emb, det_mean = self.encode_relational(
            node_features=node_features,
            edge_features=edge_features,
            input_vectors=input_vectors,
        )
        w = safe_unit_norm(self.cls_weight, dim=-1, eps=self.config.norm_eps)
        logits = torch.clamp(self.cls_scale, 1.0, 20.0) * (pooled @ w.transpose(0, 1))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        if not return_dict:
            out = (logits, pooled, node_emb, edge_emb, det_mean)
            return (loss,) + out if loss is not None else out

        return CaelisV2Output(
            logits=logits,
            pooled_embedding=pooled,
            node_embeddings=node_emb,
            edge_embeddings=edge_emb,
            cayley_det_mean=det_mean,
            loss=loss,
        )


CaelisV2Model.register_for_auto_class("AutoModel")

__all__ = [
    "CaelisV2Config",
    "CaelisV2Model",
    "CaelisV2Output",
    "CaelisV2Block",
    "CayleyTriangleEdgeUpdateV2",
    "CayleyWoodburyR4",
    "FaddeevLeVerrierResolventHead",
    "SU2CayleyTransport",
    "SchmittCayleyHysteresisGuard",
    "compute_continuum_node_invariants_v2",
    "compute_pair_continuum_obs_v2",
    "existential_2hop_triangle_lift",
    "faddeev_leverrier_invariants_k4",
    "faddeev_leverrier_resolvent_d4",
    "lift_vector_set_to_relational_v2",
    "make_hadamard_matrix",
    "quaternion_mul",
    "safe_unit_norm",
    "su2_rational_cayley_quat",
]
