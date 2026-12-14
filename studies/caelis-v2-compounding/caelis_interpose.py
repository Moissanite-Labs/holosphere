"""Cross-domain geometric interposition utilities for Caelis-v2.

Replaces O(N^3) Gram eigendecomposition and (B, L, L, L) tensor materialization
with Zero-Cholesky O(N d^2) Faddeev-LeVerrier continuum invariants, exact O(N^2 d)
pair contractions, and SO(4) chiral signed 4-volume features.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .modeling_caelis_v2 import (
        CaelisV2Model,
        SchmittCayleyHysteresisGuard,
        faddeev_leverrier_resolvent_d4,
        lift_vector_set_to_relational_v2,
    )
except ImportError:
    from modeling_caelis_v2 import (
        CaelisV2Model,
        SchmittCayleyHysteresisGuard,
        faddeev_leverrier_resolvent_d4,
        lift_vector_set_to_relational_v2,
    )


def _sample_so_d(dim: int, rng: np.random.Generator) -> np.ndarray:
    m = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(m)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q.astype(np.float64)


@torch.no_grad()
def interpose_vectors_v2(
    model: CaelisV2Model,
    vectors: torch.Tensor,
    mode: str = "relational",
) -> dict[str, torch.Tensor]:
    """Encode a batch of vector sets `(B, N, D)` via Caelis-v2.

    Args:
        model: Loaded `CaelisV2Model` instance.
        vectors: Raw vector sets of shape `(B, N, D)` or `(N, D)`.
        mode: `"relational"` for full 3-body Cayley + FL encoding or
            `"resolvent_only"` for pure O(N d^2) linear-in-N encoding.
    """
    was_2d = vectors.ndim == 2
    pts = vectors.unsqueeze(0) if was_2d else vectors
    model.eval()
    if mode == "resolvent_only":
        emb = model.forward_resolvent_only(pts)
        out = {"pooled_embedding": emb.squeeze(0) if was_2d else emb}
        return out
    if mode != "relational":
        raise ValueError(f"Unknown interposition mode: {mode!r}")
    res = model(input_vectors=pts)
    return {
        "logits": res.logits.squeeze(0) if was_2d else res.logits,
        "pooled_embedding": res.pooled_embedding.squeeze(0) if was_2d else res.pooled_embedding,
        "cayley_det_mean": res.cayley_det_mean,
    }


@torch.no_grad()
def verify_so_d_invariance_v2(
    model: CaelisV2Model,
    dims: tuple[int, ...] = (4, 8),
    n_trials: int = 32,
    seq_len: int = 12,
    seed: int = 202612,
    device: Optional[torch.device] = None,
) -> dict[str, dict[str, float]]:
    """Measure exact SO(d) x R_{>0} x S_N orbit drift on raw vector sets."""
    rng = np.random.default_rng(seed)
    dev = device if device is not None else next(model.parameters()).device
    model.eval()
    summary: dict[str, dict[str, float]] = {}

    for dim in dims:
        max_logit_diff = 0.0
        max_emb_diff = 0.0
        max_prob_tv = 0.0
        for _ in range(n_trials):
            x = rng.standard_normal((1, seq_len, dim))
            q = _sample_so_d(dim, rng)
            scale = float(10.0 ** rng.uniform(-2.5, 2.5))
            perm = rng.permutation(seq_len)
            x_rot = (x @ q.T)[:, perm, :] * scale

            t1 = torch.from_numpy(x.astype(np.float32)).to(dev)
            t2 = torch.from_numpy(x_rot.astype(np.float32)).to(dev)
            o1 = model(input_vectors=t1)
            o2 = model(input_vectors=t2)
            p1 = F.softmax(o1.logits, dim=-1)
            p2 = F.softmax(o2.logits, dim=-1)

            max_logit_diff = max(max_logit_diff, float((o1.logits - o2.logits).abs().max().item()))
            max_emb_diff = max(
                max_emb_diff,
                float((o1.pooled_embedding - o2.pooled_embedding).abs().max().item()),
            )
            max_prob_tv = max(max_prob_tv, float((0.5 * (p1 - p2).abs().sum(dim=-1)).max().item()))

        summary[f"SO({dim})"] = {
            "n_trials": n_trials,
            "seq_len": seq_len,
            "max_logit_diff": max_logit_diff,
            "max_embedding_diff": max_emb_diff,
            "max_prob_tv": max_prob_tv,
        }
    return summary


@torch.no_grad()
def verify_near_singular_stability(
    model: CaelisV2Model,
    n_trials_per_regime: int = 50,
    seq_len: int = 16,
    seed: int = 202612,
    device: Optional[torch.device] = None,
) -> dict[str, Any]:
    """Compare raw Cholesky failure vs Zero-Cholesky FL stability on singular clouds."""
    rng = np.random.default_rng(seed)
    dev = device if device is not None else next(model.parameters()).device
    model.eval()

    regimes = ("rank1", "rank2", "duplicate_pair", "near_singular_1e-10")
    results: dict[str, dict[str, Any]] = {}
    for regime in regimes:
        chol_failures = 0
        fl_failures = 0
        max_fl_res = 0.0
        all_finite = True

        for _ in range(n_trials_per_regime):
            if regime == "rank1":
                axis = int(rng.integers(0, 4))
                pts = np.zeros((seq_len, 4), dtype=np.float64)
                pts[:, axis] = rng.choice([-1.0, 1.0], size=seq_len)
            elif regime == "rank2":
                axes = rng.choice(4, size=2, replace=False)
                th = rng.uniform(0.0, 2.0 * np.pi, size=seq_len)
                pts = np.zeros((seq_len, 4), dtype=np.float64)
                pts[:, axes[0]] = np.cos(th)
                pts[:, axes[1]] = np.sin(th)
            elif regime == "duplicate_pair":
                th0 = float(rng.uniform(0.0, 2.0 * np.pi))
                pts = np.zeros((seq_len, 4), dtype=np.float64)
                pts[:, 0] = np.cos(th0)
                pts[:, 1] = np.sin(th0)
            else:
                v1 = rng.standard_normal(4)
                v1 /= max(float(np.linalg.norm(v1)), 1e-12)
                pts = np.tile(v1[None, :], (seq_len, 1)) + 1e-10 * rng.standard_normal((seq_len, 4))

            pts_64 = torch.from_numpy(pts).unsqueeze(0).to(dtype=torch.float64)
            u_64 = pts_64 / pts_64.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            s_64 = torch.einsum("bni,bnj->bij", u_64, u_64) / float(seq_len)

            try:
                _ = torch.linalg.cholesky(s_64)
            except RuntimeError:
                chol_failures += 1

            try:
                r_mat, _, _ = faddeev_leverrier_resolvent_d4(s_64, lam=4.0)
                eye = torch.eye(4, dtype=torch.float64).unsqueeze(0)
                res = float((((eye + 4.0 * s_64) @ r_mat) - eye).abs().max().item())
                max_fl_res = max(max_fl_res, res)
                if not np.isfinite(res):
                    fl_failures += 1
                    all_finite = False
            except RuntimeError:
                fl_failures += 1
                all_finite = False

            pts_32 = pts_64.to(device=dev, dtype=torch.float32)
            out_rel = model(input_vectors=pts_32).logits
            out_lin = model.forward_resolvent_only(pts_32)
            if not (bool(torch.isfinite(out_rel).all().item()) and bool(torch.isfinite(out_lin).all().item())):
                all_finite = False

        results[regime] = {
            "n_trials": n_trials_per_regime,
            "cholesky_failure_rate": chol_failures / float(n_trials_per_regime),
            "fl_failure_rate": fl_failures / float(n_trials_per_regime),
            "max_fl_resolvent_residual": max_fl_res,
            "model_outputs_all_finite": all_finite,
        }
    return results


@torch.no_grad()
def run_schmitt_cayley_chatter_bench(
    n_random_seeds: int = 100,
    steps: int = 64,
    theta_low: float = 0.10,
    theta_high: float = 0.25,
    h: float = 5.0,
) -> dict[str, Any]:
    """Benchmark Schmitt-Cayley chatter suppression & unit-norm conservation."""
    guard = SchmittCayleyHysteresisGuard(theta_low=theta_low, theta_high=theta_high, h=h)
    mid = 0.5 * (theta_low + theta_high)

    # 1. Deterministic deadband square wave (16 crossings -> 1 flip)
    det_sig = torch.tensor([0.26 if i % 2 == 0 else 0.14 for i in range(17)], dtype=torch.float64)
    det_raw = int(((det_sig >= 0.20).long()[1:] != (det_sig >= 0.20).long()[:-1]).sum().item())
    det_om = torch.tensor([[0.1, -0.2, 0.05]], dtype=torch.float64).expand(17, 3)
    q0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    det_out = guard(q0, det_om, det_sig)
    det_norm_err = float((det_out["quats"].norm(dim=-1) - 1.0).abs().max().item())

    # 2. Multi-seed noisy drift around the deadband
    rng = np.random.default_rng(202612)
    raw_flips_list: list[int] = []
    guarded_flips_list: list[int] = []
    max_norm_err = det_norm_err
    for _ in range(n_random_seeds):
        t = np.linspace(0.0, 2.0 * np.pi, steps)
        drift = mid + 0.09 * np.sin(t) + rng.normal(0.0, 0.045, size=steps)
        sig = torch.from_numpy(drift).to(dtype=torch.float64)
        raw_f = int(((sig >= mid).long()[1:] != (sig >= mid).long()[:-1]).sum().item())
        om = torch.from_numpy(rng.normal(0.0, 0.15, size=(steps, 3))).to(dtype=torch.float64)
        out = guard(q0, om, sig)
        raw_flips_list.append(raw_f)
        guarded_flips_list.append(int(out["flips"].item()))
        max_norm_err = max(max_norm_err, float((out["quats"].norm(dim=-1) - 1.0).abs().max().item()))

    mean_raw = float(np.mean(raw_flips_list))
    mean_guarded = float(np.mean(guarded_flips_list))
    reduction_ratio = mean_raw / max(mean_guarded, 1e-12)
    return {
        "deterministic_raw_flips": det_raw,
        "deterministic_guarded_flips": int(det_out["flips"].item()),
        "deterministic_norm_err": det_norm_err,
        "noisy_seeds": n_random_seeds,
        "noisy_steps": steps,
        "noisy_mean_raw_flips": mean_raw,
        "noisy_mean_guarded_flips": mean_guarded,
        "chatter_reduction_factor": reduction_ratio,
        "max_quaternion_norm_err": max_norm_err,
    }


__all__ = [
    "interpose_vectors_v2",
    "lift_vector_set_to_relational_v2",
    "run_schmitt_cayley_chatter_bench",
    "verify_near_singular_stability",
    "verify_so_d_invariance_v2",
]
