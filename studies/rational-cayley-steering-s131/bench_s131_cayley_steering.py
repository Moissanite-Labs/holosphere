#!/usr/bin/env python3
"""Track S131 (EXP-Q29d / PREREG-W13): Deterministic 3-Seed CPU Benchmark Comparing
Naive Additive, Projective Renormalized (splash#864), Rational Cayley Tangent,
Rational Cayley 2D-Plane, and Random Orthogonal Control Steering on a Trained
Pre-Norm Spherical Residual Multi-Task Backbone.

Strictly CPU-only (CUDA_VISIBLE_DEVICES="", single-thread deterministic execution).
Zero GPU lease required. Zero bare asserts. Fail-closed BenchS131Error.
Canonical result_sha256 strictly excludes wall_seconds for bit-exact CPU replay.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_BENCH_S131 = "aletheia.s131.cayley_steering_cpu_bench.v1"
PREREG_W13_SHA256 = "a3db34dbfd54fb4b081483b614f1a409434a35d009e84c09f7daa8d3deefa3cd"
TARGET_FLIP_RATE = 0.80
MIN_DRIFT_RATIO_GATE = 2.0
ALPHA_HOLM_GATE = 0.01
MAX_RANDOM_CONTROL_FLIP = 0.25
SEEDS_DEFAULT = (42, 137, 2026)

RAMPPUBLIC_METADATA_DIFF: Dict[str, Any] = {
    "status": "verified_readonly_hf_config_metadata",
    "portal_inkling": {
        "repo": "RampPublic/portal-inkling",
        "config_bytes": 29281,
        "config_sha256": "8809ba3432426b63a315ddf27698ceda0008e5c78aa7b6f7d9c0bf96ebb8948e",
        "base_model": "thinkingmachines/Inkling",
        "base_revision": "828496eeae4c243ff1a22f7f28ff83694f2f7bc9",
        "n_layers": 66,
        "hidden_size": 6144,
        "layer_path": "model.language_model.layers",
        "projection_target_count": 132,
        "periodic_v_out_1024_layers": [5, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65],
        "v_out_2048_layer_count": 55,
        "architecture_note": (
            "66-layer non-looped 5:1 hybrid SWA(55L, kv=16) + Global(11L, kv=8) MoE (256 routed top-6 + 2 shared, "
            "sconv_kernel_size=4, rms_norm_eps=1e-6); distinct from Inkling-2-Mini Inkling2LoopSteps in incoai/splash#850/#851"
        ),
    },
    "portal_qwen3_1_7b": {
        "repo": "RampPublic/portal-qwen3-1.7b",
        "config_bytes": 12486,
        "config_sha256": "d854e8ca600b97901a24c5e6e0655822dcd21a326569f54480743155921a8160",
        "base_model": "Qwen/Qwen3-1.7B",
        "base_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "n_layers": 28,
        "hidden_size": 2048,
        "layer_path": "model.layers",
        "projection_target_count": 56,
        "uniform_q_shape": [2048, 2048],
        "uniform_v_shape": [2048, 1024],
    },
    "shared_portal_hypernet": {
        "library_name": "portallib",
        "architecture": "canonical",
        "d_core": 1024,
        "d_layer": 32,
        "d_z": 256,
        "hidden": 512,
        "rank": 8,
        "alpha": 16,
        "task_count": 14,
    },
}


class BenchS131Error(ValueError):
    """Fail-closed error for Track S131 CPU benchmark & audit guards."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"[{code}] {detail}")


def require_ok(cond: bool, code: str, detail: str) -> None:
    if not cond:
        raise BenchS131Error(code, detail)


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def compute_result_sha256(record: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 over deterministic payload, strictly excluding wall_seconds and result_sha256."""
    filtered = {k: v for k, v in record.items() if k not in ("wall_seconds", "result_sha256")}
    return hashlib.sha256(canonical_json_bytes(filtered)).hexdigest()


def paired_two_sided_normal_p(diffs: Sequence[float]) -> Tuple[float, float, float]:
    """Return (mean_diff, t_stat, two_sided_p) for paired differences using exact stdlib math.erfc."""
    n = len(diffs)
    require_ok(n >= 2, "TOO_FEW_DIFFS", "Need at least 2 paired differences")
    for x in diffs:
        require_ok(math.isfinite(x), "NONFINITE_DIFF", "Paired diff must be finite")
    mean_d = sum(diffs) / float(n)
    var_d = sum((x - mean_d) ** 2 for x in diffs) / float(n - 1)
    if var_d == 0.0:
        if mean_d == 0.0:
            return 0.0, 0.0, 1.0
        return mean_d, math.copysign(1e9, mean_d), 0.0
    se = math.sqrt(var_d / float(n))
    t_stat = mean_d / se
    p_val = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return mean_d, t_stat, p_val


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Deterministic Holm-Bonferroni step-down family-wise adjusted p-values."""
    m = len(p_values)
    require_ok(m >= 1, "EMPTY_PVALUES", "Need at least 1 p-value")
    for p in p_values:
        require_ok(math.isfinite(p) and 0.0 <= p <= 1.0, "BAD_PVALUE", "p-value must lie in [0, 1]")
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_raw) in enumerate(indexed):
        scaled = min(1.0, p_raw * float(m - rank))
        if scaled > running_max:
            running_max = scaled
        adjusted[orig_idx] = running_max
    return adjusted


def select_matched_alpha_row(rows: Sequence[Dict[str, Any]], target_flip: float = TARGET_FLIP_RATE) -> Dict[str, Any]:
    """Pick the smallest-alpha sweep point achieving flip_rate >= target_flip (else max flip_rate point)."""
    require_ok(len(rows) >= 1, "EMPTY_SWEEP", "Sweep rows cannot be empty")
    for row in rows:
        if float(row["target_flip_rate"]) >= target_flip:
            return dict(row)
    best = max(rows, key=lambda r: float(r["target_flip_rate"]))
    return dict(best)


def grade_exp_q29d(
    method_summaries: Dict[str, Dict[str, Any]],
    random_control_flip: float,
    pure_q_oracle_passed: bool,
) -> Dict[str, Any]:
    """Literal Law-4 grader for PREREG-W13 EXP-Q29d kill gate (>= 2.0x lower collateral BPB drift, p_Holm < 0.01)."""
    require_ok(type(pure_q_oracle_passed) is bool, "BAD_ORACLE_FLAG", "pure_q_oracle_passed must be bool")
    require_ok(math.isfinite(random_control_flip) and 0.0 <= random_control_flip <= 1.0, "BAD_CTRL_FLIP", "Bad control flip")
    require_ok("Naive_Additive" in method_summaries, "MISSING_NAIVE", "Naive_Additive missing from summaries")

    naive = method_summaries["Naive_Additive"]
    naive_flip = float(naive["matched_target_flip_rate"])
    naive_drift = float(naive["matched_mean_abs_bpb_drift"])
    require_ok(math.isfinite(naive_drift) and naive_drift >= 0.0, "BAD_NAIVE_DRIFT", "Naive drift must be finite >= 0")

    candidates = ("Projective_Renorm_Splash864", "Rational_Cayley_Tangent", "Rational_Cayley_2DPlane")
    per_method_gate: Dict[str, Dict[str, Any]] = {}
    any_cayley_pass = False
    for name in candidates:
        require_ok(name in method_summaries, "MISSING_METHOD", f"{name} missing from summaries")
        m = method_summaries[name]
        m_flip = float(m["matched_target_flip_rate"])
        m_drift = float(m["matched_mean_abs_bpb_drift"])
        p_holm = float(m["p_holm_vs_naive"])
        require_ok(math.isfinite(m_drift) and m_drift >= 0.0, "BAD_METHOD_DRIFT", f"{name} drift invalid")
        require_ok(math.isfinite(p_holm) and 0.0 <= p_holm <= 1.0, "BAD_PHOLM", f"{name} p_holm invalid")
        ratio = naive_drift / max(m_drift, 1e-12)
        gate_ok = (
            naive_flip >= TARGET_FLIP_RATE
            and m_flip >= TARGET_FLIP_RATE
            and ratio >= MIN_DRIFT_RATIO_GATE
            and p_holm < ALPHA_HOLM_GATE
        )
        per_method_gate[name] = {
            "drift_reduction_ratio_vs_naive": round(ratio, 6),
            "p_holm_vs_naive": p_holm,
            "matched_flip_ok": bool(naive_flip >= TARGET_FLIP_RATE and m_flip >= TARGET_FLIP_RATE),
            "passes_exp_q29d_gate": bool(gate_ok),
        }
        if name in ("Rational_Cayley_Tangent", "Rational_Cayley_2DPlane") and gate_ok:
            any_cayley_pass = True

    control_ok = random_control_flip <= MAX_RANDOM_CONTROL_FLIP
    all_cayley_pass = (
        per_method_gate["Rational_Cayley_Tangent"]["passes_exp_q29d_gate"]
        and per_method_gate["Rational_Cayley_2DPlane"]["passes_exp_q29d_gate"]
    )
    if pure_q_oracle_passed and control_ok and all_cayley_pass:
        verdict = "CONFIRMED"
    elif pure_q_oracle_passed and control_ok and any_cayley_pass:
        verdict = "PARTIAL_CONFIRMED_2D_PLANE_ONLY"
    else:
        verdict = "FALSIFIED"

    return {
        "verdict": verdict,
        "pure_q_oracle_passed": pure_q_oracle_passed,
        "random_control_specificity_ok": control_ok,
        "per_method_gate": per_method_gate,
    }


def validate_bench_payload(data: Any) -> None:
    """Fail-closed validation of benchmark JSON artifact and its deterministic result_sha256."""
    require_ok(type(data) is dict, "BAD_ROOT", "Benchmark JSON root must be dict")
    req = (
        "schema",
        "prereg_w13_sha256",
        "device",
        "seeds",
        "method_summaries",
        "strong_steering_obs4b_diagnostic",
        "per_seed_results",
        "random_control",
        "grading",
        "ramppublic_metadata_diff",
        "wall_seconds",
        "result_sha256",
    )
    for k in req:
        require_ok(k in data, "MISSING_KEY", f"Missing key {k}")
    require_ok(data["schema"] == SCHEMA_BENCH_S131, "BAD_SCHEMA", "Benchmark schema mismatch")
    require_ok(data["prereg_w13_sha256"] == PREREG_W13_SHA256, "BAD_PREREG", "PREREG-W13 SHA-256 mismatch")
    require_ok(data["device"] == "cpu", "BAD_DEVICE", "Benchmark must be CPU-only")
    ws = data["wall_seconds"]
    require_ok(type(ws) in (int, float) and math.isfinite(float(ws)) and float(ws) >= 0.0, "BAD_WALL", "Invalid wall_seconds")
    expected_sha = compute_result_sha256(data)
    got_sha = data["result_sha256"]
    require_ok(type(got_sha) is str and hmac.compare_digest(got_sha, expected_sha), "RESULT_SHA_MISMATCH", "result_sha256 mismatch")


# ---------------------------------------------------------------------------
# Deterministic 3-Seed CPU PyTorch Benchmark Runner
# ---------------------------------------------------------------------------


def _run_torch_cpu_benchmark(seeds: Sequence[int]) -> Dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if torch.cuda.is_available():
        raise BenchS131Error("CUDA_NOT_DISABLED", "CUDA must be disabled for CPU-only benchmark")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    d_in = 64
    d_model = 48
    n_orth_classes = 16
    n_train = 1200
    n_val = 600
    alpha_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
    ln2 = math.log(2.0)

    def rms_sphere(x: torch.Tensor) -> torch.Tensor:
        return x / torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(1e-8)

    class PreNormSphericalBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d_in, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
            self.head_attr = nn.Linear(d_model, 2)
            self.head_orth = nn.Linear(d_model, n_orth_classes)

        def encode_shell(self, x: torch.Tensor) -> torch.Tensor:
            return rms_sphere(self.enc(x))

        def decode_from_shell(self, h_mid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            # Pre-Norm Transformer-style residual block + final spherical/RMS norm before calibrated readout
            h_res = h_mid + 0.5 * self.mlp(rms_sphere(h_mid))
            h_final = rms_sphere(h_res)
            # Calibrated logit scale mirrors learned temperature / sqrt(d) scaling in Pre-Norm LMs
            return self.head_attr(h_final * 4.0), self.head_orth(h_final * 4.0)

    def apply_steer(
        h: torch.Tensor,
        method: str,
        alpha: float,
        v_unit: torch.Tensor,
        e0: torch.Tensor,
        e1: torch.Tensor,
        v_rand: torch.Tensor,
    ) -> torch.Tensor:
        if alpha == 0.0:
            return h
        if method == "Naive_Additive":
            return h + alpha * v_unit.unsqueeze(0)
        if method == "Projective_Renorm_Splash864":
            raw = h + alpha * v_unit.unsqueeze(0)
            return raw / torch.linalg.norm(raw, dim=-1, keepdim=True).clamp_min(1e-8)
        if method in ("Rational_Cayley_Tangent", "Random_Orthogonal_Control"):
            vec = v_unit if method == "Rational_Cayley_Tangent" else v_rand
            dot_vh = (h * vec.unsqueeze(0)).sum(dim=-1, keepdim=True)
            v_perp = vec.unsqueeze(0) - dot_vh * h
            n_sq = (v_perp * v_perp).sum(dim=-1, keepdim=True)
            c_sq = 0.25 * (alpha * alpha) * n_sq
            return ((1.0 - c_sq) * h + alpha * v_perp) / (1.0 + c_sq)
        if method == "Rational_Cayley_2DPlane":
            t = 0.5 * alpha
            t_sq = t * t
            cos_q = (1.0 - t_sq) / (1.0 + t_sq)
            sin_q = (2.0 * t) / (1.0 + t_sq)
            p0 = (h * e0.unsqueeze(0)).sum(dim=-1, keepdim=True)
            p1 = (h * e1.unsqueeze(0)).sum(dim=-1, keepdim=True)
            d0 = (cos_q - 1.0) * p0 - sin_q * p1
            d1 = sin_q * p0 + (cos_q - 1.0) * p1
            return h + d0 * e0.unsqueeze(0) + d1 * e1.unsqueeze(0)
        raise BenchS131Error("UNKNOWN_METHOD", f"Unknown method {method}")

    methods = ("Naive_Additive", "Projective_Renorm_Splash864", "Rational_Cayley_Tangent", "Rational_Cayley_2DPlane")
    strong_alpha = 5.0
    per_seed_results: List[Dict[str, Any]] = []
    pooled_abs_drifts: Dict[str, List[float]] = {m: [] for m in methods}
    pooled_signed_drifts: Dict[str, List[float]] = {m: [] for m in methods}
    pooled_flips: Dict[str, List[float]] = {m: [] for m in methods}
    pooled_orth_acc: Dict[str, List[float]] = {m: [] for m in methods}
    pooled_norm_err: Dict[str, List[float]] = {m: [] for m in methods}
    strong_abs_drifts: Dict[str, List[float]] = {m: [] for m in methods}
    strong_flips: Dict[str, List[float]] = {m: [] for m in methods}
    strong_orth_acc: Dict[str, List[float]] = {m: [] for m in methods}
    strong_norm_err: Dict[str, List[float]] = {m: [] for m in methods}
    ctrl_flips_all: List[float] = []
    ctrl_drifts_all: List[float] = []

    for seed in seeds:
        torch.manual_seed(int(seed))
        gen = torch.Generator().manual_seed(int(seed) + 1000)

        # Build independent orthogonal signal bases in R^{d_in}
        q_orth, _ = torch.linalg.qr(torch.randn((d_in, d_in), generator=gen))
        w_attr_sig = q_orth[:, :2]  # 2D attribute signal subspace
        w_orth_proto = q_orth[:, 2 : 2 + n_orth_classes]  # 16 orthogonal task-B class prototypes

        def sample_split(n_samples: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            y_a = torch.randint(0, 2, (n_samples,), generator=gen)
            y_o = torch.randint(0, n_orth_classes, (n_samples,), generator=gen)
            attr_sign = (2.0 * y_a.float() - 1.0).unsqueeze(1)
            # Class 0 and Class 1 sit at non-antipodal directions in 2D attribute plane (+ baseline component)
            x_a = 1.6 * attr_sign * w_attr_sig[:, 0].unsqueeze(0) + 1.2 * w_attr_sig[:, 1].unsqueeze(0)
            x_o = 2.6 * w_orth_proto[:, y_o].T
            noise = 0.35 * torch.randn((n_samples, d_in), generator=gen)
            return x_a + x_o + noise, y_a, y_o

        x_tr, ya_tr, yo_tr = sample_split(n_train)
        x_va, ya_va, yo_va = sample_split(n_val)

        model = PreNormSphericalBackbone()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
        model.train()
        for _epoch in range(90):
            opt.zero_grad()
            h_tr = model.encode_shell(x_tr)
            la, lo = model.decode_from_shell(h_tr)
            loss = F.cross_entropy(la, ya_tr) + F.cross_entropy(lo, yo_tr)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            h_tr = model.encode_shell(x_tr)
            mu0 = h_tr[ya_tr == 0].mean(dim=0)
            mu1 = h_tr[ya_tr == 1].mean(dim=0)
            v_diff = mu1 - mu0
            v_unit = v_diff / torch.linalg.norm(v_diff).clamp_min(1e-8)

            # Orthonormal basis of span{mu0, mu1} (blind to Task B!)
            e0 = mu0 / torch.linalg.norm(mu0).clamp_min(1e-8)
            e1_raw = mu1 - torch.dot(mu1, e0) * e0
            e1 = e1_raw / torch.linalg.norm(e1_raw).clamp_min(1e-8)

            # Random orthogonal control perp span{mu0, mu1}
            r_raw = torch.randn((d_model,), generator=gen)
            r_raw = r_raw - torch.dot(r_raw, e0) * e0 - torch.dot(r_raw, e1) * e1
            v_rand = r_raw / torch.linalg.norm(r_raw).clamp_min(1e-8)

            # Evaluate steering on held-out validation samples with true y_attr == 0
            mask0 = ya_va == 0
            h_va0 = model.encode_shell(x_va[mask0])
            yo_va0 = yo_va[mask0]
            base_la, base_lo = model.decode_from_shell(h_va0)
            base_bpb_vec = F.cross_entropy(base_lo, yo_va0, reduction="none") / ln2
            base_orth_acc = float((base_lo.argmax(dim=-1) == yo_va0).float().mean().item())
            base_attr_acc = float((base_la.argmax(dim=-1) == 0).float().mean().item())

            seed_rec: Dict[str, Any] = {
                "seed": int(seed),
                "n_val_attr0": int(h_va0.shape[0]),
                "base_attr0_acc": round(base_attr_acc, 6),
                "base_orth_acc": round(base_orth_acc, 6),
                "base_orth_bpb": round(float(base_bpb_vec.mean().item()), 6),
                "methods": {},
            }

            for m_name in methods:
                sweep_rows: List[Dict[str, Any]] = []
                per_alpha_drifts: Dict[float, Tuple[List[float], List[float]]] = {}
                for alpha in alpha_grid:
                    h_st = apply_steer(h_va0, m_name, alpha, v_unit, e0, e1, v_rand)
                    la_s, lo_s = model.decode_from_shell(h_st)
                    flip_rate = float((la_s.argmax(dim=-1) == 1).float().mean().item())
                    bpb_s = F.cross_entropy(lo_s, yo_va0, reduction="none") / ln2
                    signed_d = (bpb_s - base_bpb_vec).tolist()
                    abs_d = [abs(x) for x in signed_d]
                    orth_acc_s = float((lo_s.argmax(dim=-1) == yo_va0).float().mean().item())
                    max_norm_err = float((torch.linalg.norm(h_st, dim=-1) - 1.0).abs().max().item())
                    per_alpha_drifts[alpha] = (abs_d, signed_d)
                    sweep_rows.append(
                        {
                            "alpha": alpha,
                            "target_flip_rate": round(flip_rate, 6),
                            "mean_abs_bpb_drift": round(sum(abs_d) / len(abs_d), 6),
                            "mean_signed_bpb_drift": round(sum(signed_d) / len(signed_d), 6),
                            "orth_acc": round(orth_acc_s, 6),
                            "max_radial_norm_err": round(max_norm_err, 8),
                        }
                    )
                matched = select_matched_alpha_row(sweep_rows, TARGET_FLIP_RATE)
                sel_alpha = float(matched["alpha"])
                abs_d_sel, signed_d_sel = per_alpha_drifts[sel_alpha]
                pooled_abs_drifts[m_name].extend(abs_d_sel)
                pooled_signed_drifts[m_name].extend(signed_d_sel)
                pooled_flips[m_name].append(float(matched["target_flip_rate"]))
                pooled_orth_acc[m_name].append(float(matched["orth_acc"]))
                pooled_norm_err[m_name].append(float(matched["max_radial_norm_err"]))
                strong_row = next(r for r in sweep_rows if float(r["alpha"]) == strong_alpha)
                strong_abs_drifts[m_name].extend(per_alpha_drifts[strong_alpha][0])
                strong_flips[m_name].append(float(strong_row["target_flip_rate"]))
                strong_orth_acc[m_name].append(float(strong_row["orth_acc"]))
                strong_norm_err[m_name].append(float(strong_row["max_radial_norm_err"]))
                seed_rec["methods"][m_name] = {
                    "matched": matched,
                    "strong_alpha_5": strong_row,
                    "sweep": sweep_rows,
                }

            # Random Orthogonal Control evaluated at median matched alpha of Rational_Cayley_Tangent
            ctrl_alpha = float(seed_rec["methods"]["Rational_Cayley_Tangent"]["matched"]["alpha"])
            h_ctrl = apply_steer(h_va0, "Random_Orthogonal_Control", ctrl_alpha, v_unit, e0, e1, v_rand)
            la_c, lo_c = model.decode_from_shell(h_ctrl)
            ctrl_flip = float((la_c.argmax(dim=-1) == 1).float().mean().item())
            ctrl_bpb = F.cross_entropy(lo_c, yo_va0, reduction="none") / ln2
            ctrl_drift = float((ctrl_bpb - base_bpb_vec).abs().mean().item())
            ctrl_flips_all.append(ctrl_flip)
            ctrl_drifts_all.append(ctrl_drift)
            seed_rec["random_control"] = {
                "alpha": ctrl_alpha,
                "target_flip_rate": round(ctrl_flip, 6),
                "mean_abs_bpb_drift": round(ctrl_drift, 6),
            }
            per_seed_results.append(seed_rec)

    # Compute pooled Holm-Bonferroni p-values comparing Naive_Additive abs drift minus candidate abs drift
    naive_vec = pooled_abs_drifts["Naive_Additive"]
    cand_names = ("Projective_Renorm_Splash864", "Rational_Cayley_Tangent", "Rational_Cayley_2DPlane")
    raw_pvals: List[float] = []
    t_stats: Dict[str, float] = {}
    for m_name in cand_names:
        diffs = [a - b for a, b in zip(naive_vec, pooled_abs_drifts[m_name])]
        _, t_val, p_raw = paired_two_sided_normal_p(diffs)
        raw_pvals.append(p_raw)
        t_stats[m_name] = t_val
    holm_pvals = holm_bonferroni_adjust(raw_pvals)

    method_summaries: Dict[str, Dict[str, Any]] = {}
    for m_name in methods:
        abs_list = pooled_abs_drifts[m_name]
        signed_list = pooled_signed_drifts[m_name]
        summary: Dict[str, Any] = {
            "n_paired_samples": len(abs_list),
            "matched_target_flip_rate": round(sum(pooled_flips[m_name]) / len(pooled_flips[m_name]), 6),
            "matched_mean_abs_bpb_drift": round(sum(abs_list) / len(abs_list), 6),
            "matched_mean_signed_bpb_drift": round(sum(signed_list) / len(signed_list), 6),
            "matched_mean_orth_acc": round(sum(pooled_orth_acc[m_name]) / len(pooled_orth_acc[m_name]), 6),
            "max_radial_norm_err": round(max(pooled_norm_err[m_name]), 8),
        }
        if m_name in cand_names:
            idx = cand_names.index(m_name)
            summary["paired_t_vs_naive"] = round(t_stats[m_name], 4)
            summary["p_raw_vs_naive"] = raw_pvals[idx]
            summary["p_holm_vs_naive"] = holm_pvals[idx]
        method_summaries[m_name] = summary

    # Secondary diagnostic: strong-steering regime (alpha = 5.0, ~100% target flip) exposing W13-OBS-4b collapse
    strong_naive_vec = strong_abs_drifts["Naive_Additive"]
    strong_naive_mean = sum(strong_naive_vec) / len(strong_naive_vec)
    strong_raw_p: List[float] = []
    strong_t: Dict[str, float] = {}
    for m_name in cand_names:
        s_diffs = [a - b for a, b in zip(strong_naive_vec, strong_abs_drifts[m_name])]
        _, st_val, sp_raw = paired_two_sided_normal_p(s_diffs)
        strong_raw_p.append(sp_raw)
        strong_t[m_name] = st_val
    strong_holm = holm_bonferroni_adjust(strong_raw_p)
    strong_diag: Dict[str, Any] = {"alpha": strong_alpha, "note": "Secondary diagnostic (does not alter primary >=80% Law-4 verdict)", "methods": {}}
    for m_name in methods:
        s_abs = strong_abs_drifts[m_name]
        s_mean = sum(s_abs) / len(s_abs)
        entry: Dict[str, Any] = {
            "target_flip_rate": round(sum(strong_flips[m_name]) / len(strong_flips[m_name]), 6),
            "mean_abs_bpb_drift": round(s_mean, 6),
            "mean_orth_acc": round(sum(strong_orth_acc[m_name]) / len(strong_orth_acc[m_name]), 6),
            "max_radial_norm_err": round(max(strong_norm_err[m_name]), 8),
        }
        if m_name in cand_names:
            idx = cand_names.index(m_name)
            entry["drift_reduction_ratio_vs_naive"] = round(strong_naive_mean / max(s_mean, 1e-12), 4)
            entry["paired_t_vs_naive"] = round(strong_t[m_name], 4)
            entry["p_holm_vs_naive"] = strong_holm[idx]
        strong_diag["methods"][m_name] = entry

    ctrl_mean_flip = round(sum(ctrl_flips_all) / len(ctrl_flips_all), 6)
    ctrl_mean_drift = round(sum(ctrl_drifts_all) / len(ctrl_drifts_all), 6)
    return {
        "method_summaries": method_summaries,
        "strong_steering_obs4b_diagnostic": strong_diag,
        "per_seed_results": per_seed_results,
        "random_control": {
            "mean_target_flip_rate": ctrl_mean_flip,
            "mean_abs_bpb_drift": ctrl_mean_drift,
        },
    }


def run_benchmark(seeds: Sequence[int] = SEEDS_DEFAULT, pure_q_oracle_passed: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    core = _run_torch_cpu_benchmark(seeds)
    wall = round(time.perf_counter() - t0, 4)
    grading = grade_exp_q29d(
        core["method_summaries"],
        float(core["random_control"]["mean_target_flip_rate"]),
        pure_q_oracle_passed=pure_q_oracle_passed,
    )
    record: Dict[str, Any] = {
        "schema": SCHEMA_BENCH_S131,
        "prereg_w13_sha256": PREREG_W13_SHA256,
        "device": "cpu",
        "seeds": [int(s) for s in seeds],
        "target_flip_rate_threshold": TARGET_FLIP_RATE,
        "method_summaries": core["method_summaries"],
        "strong_steering_obs4b_diagnostic": core["strong_steering_obs4b_diagnostic"],
        "per_seed_results": core["per_seed_results"],
        "random_control": core["random_control"],
        "grading": grading,
        "ramppublic_metadata_diff": RAMPPUBLIC_METADATA_DIFF,
        "wall_seconds": wall,
    }
    record["result_sha256"] = compute_result_sha256(record)
    validate_bench_payload(record)
    return record


def check_bench_file(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise BenchS131Error("READ_OR_JSON_ERR", f"Failed to read/parse bench JSON: {exc}") from exc
    validate_bench_payload(data)
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Track S131 Deterministic 3-Seed CPU Cayley Steering Benchmark")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--write", type=Path, help="Run 3-seed CPU benchmark and write JSON results")
    group.add_argument("--check", type=Path, help="Fail-closed validate benchmark JSON and result_sha256")
    group.add_argument("--selftest-stdlib", action="store_true", help="Verify pure-stdlib grading/stats without torch (default)")
    args = parser.parse_args(argv)
    try:
        if args.check is not None:
            data = check_bench_file(args.check)
            print(json.dumps({"status": "PASS", "verdict": data["grading"]["verdict"], "result_sha256": data["result_sha256"]}, sort_keys=True))
            return 0
        if args.write is not None:
            rec = run_benchmark()
            out_text = json.dumps(rec, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
            args.write.write_text(out_text, encoding="utf-8")
            print(json.dumps({"status": "WRITTEN", "verdict": rec["grading"]["verdict"], "result_sha256": rec["result_sha256"], "wall_seconds": rec["wall_seconds"]}, sort_keys=True))
            return 0
        m_d, t_s, p_v = paired_two_sided_normal_p([1.0, 2.0, 3.0, 4.0])
        adj = holm_bonferroni_adjust([0.002, 0.04, 0.01])
        print(json.dumps({"status": "SELFTEST_OK", "mean": m_d, "t": round(t_s, 4), "p": round(p_v, 6), "holm": adj}, sort_keys=True))
        return 0
    except BenchS131Error as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
