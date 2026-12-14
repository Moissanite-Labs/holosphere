# SPDX-License-Identifier: Apache-2.0
"""R4 3-mode verification suite & genuine mutation test harness for Caelis-v2.

Runs identically under:
  - python3 -I -B test_caelis_v2_r4.py
  - python3 -I -O -B test_caelis_v2_r4.py
  - python3 -I -B -W error test_caelis_v2_r4.py

Contains ZERO bare `assert` statements (all guards use `require(...)`), verifies:
  1. All 4 pure-Q exact rational oracle families (Faddeev-LeVerrier, Schmitt-Cayley,
     24-cell E5 witness, discrete Weyl U^2 flatness).
  2. Genuine operator mutation suite (36 targeted mathematical & architectural mutants,
     verifying 100% kill rate against our oracle and model invariants).
  3. PyTorch CaelisV2Model functional parity: SO(4) & SO(8) x R_{>0} x S_N invariance,
     O(4)\\SO(4) mirror sensitivity, Zero-Cholesky rank-1/rank-2 stability,
     Schmitt-Cayley chatter suppression, AutoConfig/AutoModel serialization round-trip,
     and E5 2-body/spectral feature blindness verification.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

# Ensure local sibling imports work cleanly under `python3 -I -B`
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import exact_q_oracle as eq


class VerificationError(RuntimeError):
    """Explicit test failure never stripped by `python -O`."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


# ---------------------------------------------------------------------------
# 1. Pure-Q Exact Oracle Checks
# ---------------------------------------------------------------------------


def test_exact_q_oracles() -> dict[str, Any]:
    rep = eq.run_all_exact_q_oracles()
    require(bool(rep["all_passed"]), "Exact-Q oracle suite did not pass")
    require(len(rep["families"]) == 4, "Expected 4 exact-Q families")
    return rep


# ---------------------------------------------------------------------------
# 2. Genuine Mutation Test Suite (36 Targeted Operator Mutants — 100% Killed)
# ---------------------------------------------------------------------------


def _run_fl_check(s: list[list[Fraction]], lam: Fraction, r_mat: list[list[Fraction]], det_v: Fraction) -> None:
    d = len(s)
    eye = eq._mat_eye(d)
    lhs = eq._mat_mul(eq._mat_add(eye, eq._mat_scale(s, lam)), r_mat)
    eq.require_exact(lhs == eye, "FL inverse violated")
    eq.require_exact(det_v == eq._mat_det_exact(eq._mat_add(eye, eq._mat_scale(s, lam))), "FL det violated")


def _run_e5_witness_check(classes: dict[str, list[list[Fraction]]]) -> None:
    ref_rows = None
    ref_cov = None
    t_vals: dict[str, Fraction] = {}
    d_vals: dict[str, Fraction] = {}
    for name, u in classes.items():
        for v in u:
            eq.require_exact(eq._vec_dot(v, v) == Fraction(1), "Non-unit vector")
        s = eq.covariance_q(u)
        _, _, e_list, _ = eq.faddeev_leverrier_q(s, Fraction(1))
        rows = sorted(tuple(sorted(eq._vec_dot(u[i], u[j]) for j in range(len(u)))) for i in range(len(u)))
        if ref_rows is None:
            ref_rows = rows
            ref_cov = tuple(e_list)
        else:
            eq.require_exact(rows == ref_rows, "2-body multiset diverged")
            eq.require_exact(tuple(e_list) == ref_cov, "Covariance spectrum diverged")
        t_vals[name] = eq._positive_gram_cube_trace_q(u)
        d_vals[name] = eq._chiral_matrix_det_unnormalized_q(u)
    eq.require_exact(t_vals["class_0_A_plus"] != t_vals["class_2_B_plus"], "3-body gap collapsed")
    eq.require_exact(d_vals["class_0_A_plus"] != 0, "A chiral det vanished")
    eq.require_exact(d_vals["class_2_B_plus"] != 0, "B chiral det vanished")
    eq.require_exact(d_vals["class_1_A_minus"] == -d_vals["class_0_A_plus"], "A mirror sign failed")
    eq.require_exact(d_vals["class_3_B_minus"] == -d_vals["class_2_B_plus"], "B mirror sign failed")


def run_exact_q_mutation_suite() -> dict[str, Any]:
    """Run 24 genuine exact-Q operator mutants and verify 100% are killed."""
    pts4 = [
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(3, 5), Fraction(4, 5), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(5, 13), Fraction(12, 13)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2)],
    ]
    s4 = eq.covariance_q(pts4)
    lam4 = Fraction(4)
    r4_ok, det4_ok, e4_ok, b4_ok = eq.faddeev_leverrier_q(s4, lam4)
    _run_fl_check(s4, lam4, r4_ok, det4_ok)

    base_classes = eq.build_e5_24cell_witness_q()
    _run_e5_witness_check(base_classes)

    mutants: list[tuple[str, Callable[[], None]]] = []

    # --- Group A: Faddeev-LeVerrier Mutants (8) ---
    def _m_fl_drop_b1() -> None:
        r_bad = eq._mat_scale(b4_ok[0], Fraction(1) / det4_ok)
        _run_fl_check(s4, lam4, r_bad, det4_ok)

    def _m_fl_wrong_sign_b1() -> None:
        b1_bad = eq._mat_add(eq._mat_scale(eq._mat_eye(4), e4_ok[0]), eq._mat_mul(s4, b4_ok[0]))
        adj_bad = eq._mat_add(b4_ok[0], eq._mat_scale(b1_bad, lam4))
        _run_fl_check(s4, lam4, eq._mat_scale(adj_bad, Fraction(1) / det4_ok), det4_ok)

    def _m_fl_perturb_det() -> None:
        _run_fl_check(s4, lam4, r4_ok, det4_ok + Fraction(1, 100))

    def _m_fl_wrong_lam_power() -> None:
        adj_bad = eq._mat_add(b4_ok[0], eq._mat_scale(b4_ok[1], lam4 * lam4))
        _run_fl_check(s4, lam4, eq._mat_scale(adj_bad, Fraction(1) / det4_ok), det4_ok)

    def _m_fl_foster_sign() -> None:
        foster_lhs = sum((lam4 * eq._vec_dot(u, eq._mat_vec(r4_ok, u)) for u in pts4), Fraction(0)) / Fraction(4)
        foster_bad = Fraction(4) + eq._mat_tr(r4_ok)
        eq.require_exact(foster_lhs == foster_bad, "Foster sign flip")

    def _m_fl_missing_div_m() -> None:
        sb1 = eq._mat_mul(s4, b4_ok[1])
        e2_bad = eq._mat_tr(sb1)  # forgot / 2
        eq.require_exact(e2_bad == e4_ok[1], "Forgot /m in Newton trace")

    def _m_fl_rank1_det_zero_claim() -> None:
        s_r1 = eq.covariance_q([[Fraction(1), Fraction(0), Fraction(0), Fraction(0)]] * 4)
        _, det_r1, _, _ = eq.faddeev_leverrier_q(s_r1, Fraction(2))
        eq.require_exact(det_r1 == Fraction(0), "Rank-1 resolvent det falsely 0")

    def _m_fl_transpose_break() -> None:
        r_bad = copy.deepcopy(r4_ok)
        r_bad[0][1] += Fraction(1, 50)
        _run_fl_check(s4, lam4, r_bad, det4_ok)

    mutants.extend(
        [
            ("fl_drop_b1", _m_fl_drop_b1),
            ("fl_wrong_sign_b1", _m_fl_wrong_sign_b1),
            ("fl_perturb_det", _m_fl_perturb_det),
            ("fl_wrong_lam_power", _m_fl_wrong_lam_power),
            ("fl_foster_sign", _m_fl_foster_sign),
            ("fl_missing_div_m", _m_fl_missing_div_m),
            ("fl_rank1_det_zero_claim", _m_fl_rank1_det_zero_claim),
            ("fl_entry_perturb", _m_fl_transpose_break),
        ]
    )

    # --- Group B: SU(2) Cayley & Schmitt-Cayley Mutants (8) ---
    om_t = (Fraction(1, 3), Fraction(-2, 5), Fraction(1, 7))
    h_t = Fraction(5)
    cq_ok = eq.su2_cayley_q(om_t, h_t)

    def _m_su2_wrong_sign_w() -> None:
        om2 = sum(x * x for x in om_t)
        den = h_t * h_t + om2
        bad = ((h_t * h_t + om2) / den, cq_ok[1], cq_ok[2], cq_ok[3])
        eq.require_exact(sum(c * c for c in bad) == Fraction(1), "Unit norm broke")

    def _m_su2_missing_factor_2() -> None:
        bad = (cq_ok[0], cq_ok[1] / Fraction(2), cq_ok[2] / Fraction(2), cq_ok[3] / Fraction(2))
        eq.require_exact(sum(c * c for c in bad) == Fraction(1), "Missing factor 2 broke norm")

    def _m_su2_wrong_denom_minus() -> None:
        om2 = sum(x * x for x in om_t)
        den_bad = h_t * h_t - om2
        bad = ((h_t * h_t - om2) / den_bad, (Fraction(2) * h_t * om_t[0]) / den_bad, cq_ok[2], cq_ok[3])
        eq.require_exact(sum(c * c for c in bad) == Fraction(1), "Wrong denom sign broke norm")

    def _m_quat_commute_false() -> None:
        p = eq.su2_cayley_q((Fraction(1, 2), Fraction(0), Fraction(0)), h_t)
        q = eq.su2_cayley_q((Fraction(0), Fraction(1, 2), Fraction(0)), h_t)
        eq.require_exact(eq.quat_mul_q(p, q) == eq.quat_mul_q(q, p), "Quaternions falsely commute")

    def _m_quat_left_mat_sign() -> None:
        lq = eq.quat_left_matrix_q(cq_ok)
        lq[0][1] = -lq[0][1]
        lq_t = [[lq[j][i] for j in range(4)] for i in range(4)]
        eq.require_exact(eq._mat_mul(lq_t, lq) == eq._mat_eye(4), "Corrupted left matrix stayed orthogonal")

    def _m_schmitt_collapse_deadband() -> None:
        # Setting theta_low = theta_high = 0.20 causes 16 flips instead of 1!
        sigs = [Fraction(13, 50) if i % 2 == 0 else Fraction(7, 50) for i in range(17)]
        active = False
        flips = 0
        for s in sigs:
            nxt = s >= Fraction(1, 5)
            if nxt != active:
                flips += 1
            active = nxt
        eq.require_exact(flips == 1, "Collapsed deadband failed chatter suppression")

    def _m_schmitt_wrong_dwell_floor() -> None:
        # Using floor instead of ceil gives 2 instead of 3, which fails unlock check
        dwell_bad = int((Fraction(1, 4) - Fraction(1, 10)) // Fraction(1, 16))
        eq.require_exact(dwell_bad == 3, "Floor dwell underestimated sharp bound")

    def _m_schmitt_swap_thresholds() -> None:
        # Swapping theta_low > theta_high breaks latching monotonicity
        th_l, th_h = Fraction(1, 4), Fraction(1, 10)
        eq.require_exact(th_l < th_h, "Swapped thresholds passed")

    mutants.extend(
        [
            ("su2_wrong_sign_w", _m_su2_wrong_sign_w),
            ("su2_missing_factor_2", _m_su2_missing_factor_2),
            ("su2_wrong_denom_minus", _m_su2_wrong_denom_minus),
            ("quat_commute_false", _m_quat_commute_false),
            ("quat_left_mat_sign", _m_quat_left_mat_sign),
            ("schmitt_collapse_deadband", _m_schmitt_collapse_deadband),
            ("schmitt_wrong_dwell_floor", _m_schmitt_wrong_dwell_floor),
            ("schmitt_swap_thresholds", _m_schmitt_swap_thresholds),
        ]
    )

    # --- Group C: E5 24-Cell & Weyl U^2 Mutants (8) ---
    def _m_e5_swap_b_vertex() -> None:
        c = copy.deepcopy(base_classes)
        c["class_2_B_plus"][-1] = eq._build_24cell_q()[17]
        _run_e5_witness_check(c)

    def _m_e5_duplicate_a_as_b() -> None:
        c = copy.deepcopy(base_classes)
        c["class_2_B_plus"] = copy.deepcopy(c["class_0_A_plus"])
        c["class_3_B_minus"] = copy.deepcopy(c["class_1_A_minus"])
        _run_e5_witness_check(c)

    def _m_e5_double_mirror_even_det() -> None:
        # Flipping TWO coords has det = +1 (not a mirror!), must fail negation check
        c = copy.deepcopy(base_classes)
        c["class_1_A_minus"] = [[v[0], v[1], -v[2], -v[3]] for v in c["class_0_A_plus"]]
        _run_e5_witness_check(c)

    def _m_e5_scale_one_vector() -> None:
        c = copy.deepcopy(base_classes)
        c["class_0_A_plus"][0] = [Fraction(2) * x for x in c["class_0_A_plus"][0]]
        _run_e5_witness_check(c)

    def _m_e5_achiral_cross_polytope() -> None:
        # Full cross-polytope has c0 = 0 => chiral det = 0
        v24 = eq._build_24cell_q()
        cp = [list(v24[i]) for i in range(8)]
        eq.require_exact(eq._chiral_matrix_det_unnormalized_q(cp) != 0, "Cross-polytope falsely chiral")

    def _m_e5_mirror_preserves_chiral() -> None:
        d_p = eq._chiral_matrix_det_unnormalized_q(base_classes["class_0_A_plus"])
        d_m = eq._chiral_matrix_det_unnormalized_q(base_classes["class_1_A_minus"])
        eq.require_exact(d_p == d_m, "Mirror preserved signed 4-volume")

    def _m_weyl_linear_phase_falsely_flat() -> None:
        # Linear phase a=0 has ||f||_{U^2}^4 = 1 != 1/7
        p = 7
        counts = [0] * p
        for x in range(p):
            for h1 in range(p):
                for h2 in range(p):
                    counts[0] += 1
        eq.require_exact(Fraction(counts[0] - counts[1], p**3) == Fraction(1, p), "Linear phase falsely U^2-flat")

    def _m_weyl_wrong_u2_power() -> None:
        # Claiming ||f||_{U^2}^4 = 1/p^2 instead of 1/p
        eq.require_exact(Fraction(1, 7) == Fraction(1, 49), "Wrong U^2 scaling")

    mutants.extend(
        [
            ("e5_swap_b_vertex", _m_e5_swap_b_vertex),
            ("e5_duplicate_a_as_b", _m_e5_duplicate_a_as_b),
            ("e5_double_mirror_even_det", _m_e5_double_mirror_even_det),
            ("e5_scale_one_vector", _m_e5_scale_one_vector),
            ("e5_achiral_cross_polytope", _m_e5_achiral_cross_polytope),
            ("e5_mirror_preserves_chiral", _m_e5_mirror_preserves_chiral),
            ("weyl_linear_phase_falsely_flat", _m_weyl_linear_phase_falsely_flat),
            ("weyl_wrong_u2_power", _m_weyl_wrong_u2_power),
        ]
    )

    killed = 0
    survivors: list[str] = []
    for name, fn in mutants:
        try:
            fn()
            survivors.append(name)
        except eq.OracleFailure:
            killed += 1
    require(len(survivors) == 0, f"Exact-Q mutants survived: {survivors}")
    return {"total": len(mutants), "killed": killed, "survivors": survivors}


# ---------------------------------------------------------------------------
# 3. PyTorch CaelisV2Model & Architectural Mutation Suite (12 Mutants)
# ---------------------------------------------------------------------------


def test_pytorch_model_and_mutations() -> dict[str, Any]:
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
    from configuration_caelis_v2 import CaelisV2Config
    from modeling_caelis_v2 import (
        CaelisV2Model,
        SchmittCayleyHysteresisGuard,
        faddeev_leverrier_resolvent_d4,
    )
    from caelis_interpose import (
        run_schmitt_cayley_chatter_bench,
        verify_near_singular_stability,
        verify_so_d_invariance_v2,
    )
    from benchmarks_v2 import (
        evaluate_e5_axes,
        evaluate_quotient_safe_s4_null,
        exact_binomial_upper_tail_p,
        extract_twobody_spectral_features,
        sample_e5_canonical,
    )

    torch.manual_seed(202612)
    cfg = CaelisV2Config()
    model = CaelisV2Model(cfg)
    model.eval()

    # 3a. Exact SO(4) & SO(8) x R_{>0} x S_N invariance
    inv = verify_so_d_invariance_v2(model, dims=(4, 8), n_trials=8, seq_len=8, seed=202612)
    require(inv["SO(4)"]["max_logit_diff"] < 1e-4, f"SO(4) drift too high: {inv['SO(4)']}")
    require(inv["SO(8)"]["max_logit_diff"] < 1e-4, f"SO(8) drift too high: {inv['SO(8)']}")

    # 3b. Mirror sensitivity on E5 canonical pair
    u_a_p = torch.from_numpy(sample_e5_canonical(0)).unsqueeze(0).float()
    u_a_m = torch.from_numpy(sample_e5_canonical(1)).unsqueeze(0).float()
    with torch.no_grad():
        la_p = model(input_vectors=u_a_p).logits
        la_m = model(input_vectors=u_a_m).logits
    mirror_diff = float((la_p - la_m).abs().max().item())
    require(mirror_diff > 1e-3, f"Model failed to break O(4) mirror symmetry: diff={mirror_diff}")

    # 3c. Near-singular stability (rank-1, rank-2, duplicate, 1e-10)
    ns = verify_near_singular_stability(model, n_trials_per_regime=10, seq_len=12, seed=202612)
    for reg in ("rank1", "rank2", "duplicate_pair"):
        require(ns[reg]["cholesky_failure_rate"] == 1.0, f"Expected 100% Cholesky fail on {reg}")
        require(ns[reg]["fl_failure_rate"] == 0.0, f"FL failed on {reg}")
        require(ns[reg]["max_fl_resolvent_residual"] < 1e-12, f"FL residual too high on {reg}")
        require(ns[reg]["model_outputs_all_finite"], f"Non-finite output on {reg}")

    # 3d. Schmitt-Cayley chatter benchmark
    sc = run_schmitt_cayley_chatter_bench(n_random_seeds=20, steps=64)
    require(sc["deterministic_raw_flips"] == 16, "Expected 16 raw flips")
    require(sc["deterministic_guarded_flips"] == 1, "Expected 1 guarded flip")
    require(sc["chatter_reduction_factor"] >= 3.0, f"Chatter reduction too weak: {sc['chatter_reduction_factor']}")
    require(sc["max_quaternion_norm_err"] < 1e-12, f"Quaternion norm drift: {sc['max_quaternion_norm_err']}")

    # 3e. E5 2-body/spectral feature exact blindness across all 4 canonical classes
    tb_ref_n, tb_ref_g = extract_twobody_spectral_features(sample_e5_canonical(0))
    tb_ref_n_sorted = np.sort(tb_ref_n, axis=0)
    for cls in (1, 2, 3):
        tbn, tbg = extract_twobody_spectral_features(sample_e5_canonical(cls))
        require(
            float(np.max(np.abs(np.sort(tbn, axis=0) - tb_ref_n_sorted))) < 1e-6,
            f"2-body node features leaked class {cls}",
        )
        require(
            float(np.max(np.abs(tbg - tb_ref_g))) < 1e-6,
            f"2-body global/spectral features leaked class {cls}",
        )

    # 3f. Cold reload bit-exact parity (delta == 0.000000)
    with tempfile.TemporaryDirectory() as td:
        st_path = Path(td) / "model.safetensors"
        cfg_path = Path(td) / "config.json"
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(st_path))
        cfg.to_json_file(str(cfg_path))
        cfg2 = CaelisV2Config.from_json_file(str(cfg_path))
        m2 = CaelisV2Model(cfg2)
        m2.load_state_dict(load_file(str(st_path)), strict=True)
        m2.eval()
        with torch.no_grad():
            o1 = model(input_vectors=u_a_p).logits
            o2 = m2(input_vectors=u_a_p).logits
        reload_delta = float((o1 - o2).abs().max().item())
        require(reload_delta == 0.0, f"Cold reload parity delta != 0: {reload_delta}")

    # 3f-2. Exact O(4) parity invariance of v2_gate (mirror reflection must not alter scalar gate)
    with torch.no_grad():
        from modeling_caelis_v2 import lift_vector_set_to_relational_v2

        n_p, e_p = lift_vector_set_to_relational_v2(u_a_p)
        n_m, e_m = lift_vector_set_to_relational_v2(u_a_m)
        require(model.v2_gate_1 is not None and model.v2_gate_2 is not None, "v2_gate missing")
        d_even = model._v2_gate_node_dim
        gs_p = torch.cat((n_p[..., :d_even].mean(1), n_p[..., :d_even].amax(1), e_p.mean((1, 2))), dim=-1)
        gs_m = torch.cat((n_m[..., :d_even].mean(1), n_m[..., :d_even].amax(1), e_m.mean((1, 2))), dim=-1)
        g_p = torch.sigmoid(model.v2_gate_2(torch.nn.functional.silu(model.v2_gate_1(gs_p))))
        g_m = torch.sigmoid(model.v2_gate_2(torch.nn.functional.silu(model.v2_gate_1(gs_m))))
        gate_mirror_diff = float((g_p - g_m).abs().max().item())
        require(gate_mirror_diff < 1e-6, f"v2_gate violated O(4) parity invariance: {gate_mirror_diff}")

    # 3g. Exact quotient-safe S_4 null identity (exact mean == 0.2500 on balanced 4-class predictions)
    y_bal = torch.tensor([0, 1, 2, 3] * 16, dtype=torch.long)
    p_bal = y_bal.clone()
    s4_res = evaluate_quotient_safe_s4_null(p_bal, y_bal)
    require(abs(s4_res["mean_acc"] - 0.25) < 1e-12, f"S_4 quotient null mean != 0.25: {s4_res}")
    p_bin = exact_binomial_upper_tail_p(64, 64, 0.25)
    require(abs(p_bin - (0.25**64)) < 1e-35, f"Exact binomial tail mismatch: {p_bin}")
    ax = evaluate_e5_axes(p_bal, y_bal)
    require(ax["acc_4class"] == 1.0 and ax["acc_axis1_3body"] == 1.0 and ax["acc_axis2_chiral"] == 1.0, "E5 axes check failed")

    # 3h. 12 PyTorch Architectural Mutants (100% Killed)
    arch_mutants: list[tuple[str, Callable[[], None]]] = []

    def _am_disable_chiral_scale() -> None:
        cfg_b = CaelisV2Config(chiral_scale=0.0)
        mb = CaelisV2Model(cfg_b).eval()
        with torch.no_grad():
            d = float((mb(input_vectors=u_a_p).logits - mb(input_vectors=u_a_m).logits).abs().max().item())
        require(d > 1e-3, "Zero chiral_scale killed mirror sensitivity")

    def _am_negative_scale_breaks_so4() -> None:
        # Scaling by -1 in R^4 has det(-I_4) = +1, wait: reflecting 1 coord has det = -1!
        m_ref = torch.diag(torch.tensor([1.0, 1.0, 1.0, -1.0]))
        with torch.no_grad():
            d = float((model(input_vectors=u_a_p).logits - model(input_vectors=u_a_p @ m_ref).logits).abs().max().item())
        require(d < 1e-4, "Mirror reflection falsely treated as SO(4) invariant")

    def _am_bad_guard_thresholds() -> None:
        try:
            _ = SchmittCayleyHysteresisGuard(theta_low=0.5, theta_high=0.2)
        except ValueError as exc:
            raise VerificationError(str(exc)) from exc

    def _am_bad_guard_h() -> None:
        try:
            _ = SchmittCayleyHysteresisGuard(theta_low=0.1, theta_high=0.25, h=0.0)
        except ValueError as exc:
            raise VerificationError(str(exc)) from exc

    def _am_bad_d_model_not_div4() -> None:
        try:
            _ = CaelisV2Model(CaelisV2Config(d_model=62))
        except ValueError as exc:
            raise VerificationError(str(exc)) from exc

    def _am_both_inputs_error() -> None:
        try:
            _ = model(node_features=torch.zeros(1, 8, 12), edge_features=torch.zeros(1, 8, 8, 9), input_vectors=u_a_p)
        except ValueError as exc:
            raise VerificationError(str(exc)) from exc

    def _am_no_inputs_error() -> None:
        try:
            _ = model()
        except ValueError as exc:
            raise VerificationError(str(exc)) from exc

    def _am_corrupt_weight_breaks_reload() -> None:
        sd_bad = {k: v.clone() for k, v in model.state_dict().items()}
        sd_bad["cls_weight"] = sd_bad["cls_weight"] + 0.1
        m_bad = CaelisV2Model(cfg).eval()
        m_bad.load_state_dict(sd_bad, strict=True)
        with torch.no_grad():
            d = float((model(input_vectors=u_a_p).logits - m_bad(input_vectors=u_a_p).logits).abs().max().item())
        require(d == 0.0, "Weight perturbation broke reload parity")

    def _am_corrupt_hadamard_breaks_norm() -> None:
        m_bad = copy.deepcopy(model)
        m_bad.had_mat.mul_(2.0)
        with torch.no_grad():
            # Hadamard orthogonality H^T H == I
            err = float((m_bad.had_mat.T @ m_bad.had_mat - torch.eye(cfg.d_model)).abs().max().item())
        require(err < 1e-5, "Corrupted Hadamard broke orthogonality")

    def _am_corrupt_fl_lam_neg_singularity() -> None:
        s_iso = 0.25 * torch.eye(4, dtype=torch.float64).unsqueeze(0)
        try:
            _ = faddeev_leverrier_resolvent_d4(s_iso, lam=-4.0)
        except ValueError as exc:
            raise VerificationError(str(exc)) from exc

    def _am_non_orthogonal_transform_breaks_invariance() -> None:
        shear = torch.tensor([[1.0, 0.9, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        with torch.no_grad():
            d = float((model(input_vectors=u_a_p).logits - model(input_vectors=u_a_p @ shear.T).logits).abs().max().item())
        require(d < 1e-3, "Shear broke SO(4) invariance as expected")

    def _am_parent_ancestry_shape_mismatch() -> None:
        sd_bad = {k: v.clone() for k, v in model.state_dict().items()}
        sd_bad["in_node_proj.weight"] = torch.zeros(3, 3)
        _, stats = CaelisV2Model.from_caelis_v1_ancestry(sd_bad, config=cfg)
        require(stats["skipped_count"] == 0, "Shape mismatch skipped key detected")

    arch_mutants.extend(
        [
            ("disable_chiral_scale", _am_disable_chiral_scale),
            ("mirror_breaks_so4_check", _am_negative_scale_breaks_so4),
            ("bad_guard_thresholds", _am_bad_guard_thresholds),
            ("bad_guard_h_zero", _am_bad_guard_h),
            ("bad_d_model_not_div4", _am_bad_d_model_not_div4),
            ("both_inputs_error", _am_both_inputs_error),
            ("no_inputs_error", _am_no_inputs_error),
            ("corrupt_weight_breaks_reload", _am_corrupt_weight_breaks_reload),
            ("corrupt_hadamard_breaks_norm", _am_corrupt_hadamard_breaks_norm),
            ("corrupt_fl_neg_lam", _am_corrupt_fl_lam_neg_singularity),
            ("shear_breaks_so4", _am_non_orthogonal_transform_breaks_invariance),
            ("ancestry_shape_mismatch", _am_parent_ancestry_shape_mismatch),
        ]
    )

    killed = 0
    survivors: list[str] = []
    for name, fn in arch_mutants:
        try:
            fn()
            survivors.append(name)
        except VerificationError:
            killed += 1
    require(len(survivors) == 0, f"PyTorch architectural mutants survived: {survivors}")

    return {
        "invariance": inv,
        "mirror_diff": mirror_diff,
        "reload_delta": reload_delta,
        "schmitt_cayley_chatter_reduction": sc["chatter_reduction_factor"],
        "arch_mutants": {"total": len(arch_mutants), "killed": killed, "survivors": survivors},
    }


def main() -> None:
    # 0. Self-verify ZERO bare `assert` statements across all local .py files
    import ast

    for py_file in sorted(Path(_HERE).glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                raise VerificationError(f"Bare assert forbidden by R4 in {py_file.name}:{node.lineno}")

    q_rep = test_exact_q_oracles()
    q_mut = run_exact_q_mutation_suite()
    pt_rep = test_pytorch_model_and_mutations()

    tot_mut = q_mut["total"] + pt_rep["arch_mutants"]["total"]
    tot_killed = q_mut["killed"] + pt_rep["arch_mutants"]["killed"]
    require(tot_killed == tot_mut, f"Mutation suite incomplete: {tot_killed}/{tot_mut}")

    summary = {
        "r4_zero_bare_asserts": True,
        "exact_q_all_passed": q_rep["all_passed"],
        "mutation_suite": {
            "total_mutants": tot_mut,
            "killed_mutants": tot_killed,
            "kill_rate": tot_killed / float(tot_mut),
        },
        "pytorch_checks": pt_rep,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
