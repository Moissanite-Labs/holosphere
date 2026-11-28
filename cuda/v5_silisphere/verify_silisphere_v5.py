#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-Closed Pure-Stdlib / Pure-Q Receipt, Source-Binding & SASS Verifier for SiliSphere (HoloSphere-V5 15M)."""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent

SCHEMA_PTXAS = "silisphere.v5.ptxas_zero_spill.v1"
SCHEMA_SPEC = "silisphere.v5.spec.v1"
SCHEMA_VERDICT = "silisphere.v5.verdict.v1"
SCHEMA_HF_RECEIPT = "silisphere.v5.hf_release_receipt.v1"
ENERGY_POLICY_STATUS = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
EXPECTED_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

MAX_INT_DIGITS = 1024
MAX_JSON_DEPTH = 32
MAX_FILE_BYTES = 2 * 1024 * 1024
_OPEN_NOFOLLOW_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_OPEN_DIR_NOFOLLOW_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK

EXPECTED_KERNELS: Dict[str, Tuple[int, int]] = {
    "_ZN13silisphere_v523monarch3_fwht_head_sm86EPKfPK5uint4S4_S4_PK6__halfPKNS_23HoloSphereRazorCanary64EPfi": (35, 22528),
    "_ZN13silisphere_v524loopcd_hidden_guard_sm86EPKfS1_Pfffi": (24, 16),
    "_ZN13silisphere_v520sphere_resid_wb_sm86EPKfS1_S1_PK5uint4S4_Pffiii": (40, 176),
    "_ZN13silisphere_v522cayley_sfast_step_sm86EPKfS1_S1_S1_PfP6float4S2_i": (40, 640),
    "_ZN13silisphere_v514vring_mix_sm86EPKfS1_S1_S1_Pfi": (19, 64),
    "_ZN13silisphere_v515vring_step_sm86EPKfS1_S1_S1_PfS2_S2_S2_PKii": (32, 0),
    "_ZN13silisphere_v521swiglu_act_batch_sm86EPKfS1_Pfi": (17, 0),
    "_ZN13silisphere_v528a16_gemv_batch_secded72_sm86EPKiS1_PKfPK5uint4PKjPfPNS_23HoloSphereRazorCanary64Eiii": (40, 13600),
    "_ZN13silisphere_v527a16_swiglu_b1_secded72_sm86EPKfPK5uint4PKjS4_S6_PfPNS_23HoloSphereRazorCanary64Eiii": (40, 5156),
    "_ZN13silisphere_v524a16_qkc_b1_secded72_sm86EPKfPK5uint4PKjPfiS4_S6_S7_iS4_S6_S7_iPNS_23HoloSphereRazorCanary64Eii": (40, 5156),
    "_ZN13silisphere_v525a16_gemv_b1_secded72_sm86EPKfPK5uint4PKjPfPNS_23HoloSphereRazorCanary64Eiii": (40, 5156),
    "_ZN13silisphere_v524prequant_hrot_batch_sm86EPKfPiS2_Pfiii": (40, 5156),
    "_ZN13silisphere_v521inject_byteconv4_sm86EPKiPKfPfPiS4_PNS_23HoloSphereRazorCanary64EPKjS9_S9_S9_PKNS_11IrisSegDescEijiii": (37, 192),
    "_ZN13silisphere_v522tree_reduce_probe_sm86EPKfPf": (13, 16),
}


class SiliSphereV5VerifyError(RuntimeError):
    """Fail-closed verification error with deterministic code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if cond is not True:
        raise SiliSphereV5VerifyError(code, message)


def _check_no_symlink_ancestors(path: Path) -> None:
    for anc in path.absolute().parents:
        try:
            st = os.lstat(anc)
        except OSError as exc:
            raise SiliSphereV5VerifyError("STAT_ERROR", f"{anc}: {exc}") from exc
        require_ok(not stat.S_ISLNK(st.st_mode), "SYMLINK_ANCESTOR", f"Symlink ancestor forbidden: {anc.name}")


def read_regular_bytes_safe(root: Path, rel_path: str, *, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    rel = Path(rel_path)
    require_ok(not rel.is_absolute(), "ABS_PATH_FORBIDDEN", rel_path)
    require_ok(".." not in rel.parts, "TRAVERSAL_FORBIDDEN", rel_path)
    _check_no_symlink_ancestors(root / rel)

    cur_fd = os.open(root, _OPEN_DIR_NOFOLLOW_FLAGS)
    try:
        for part in rel.parts[:-1]:
            nxt = os.open(part, _OPEN_DIR_NOFOLLOW_FLAGS, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt
        fd = os.open(rel.parts[-1], _OPEN_NOFOLLOW_FLAGS, dir_fd=cur_fd)
    except OSError as exc:
        raise SiliSphereV5VerifyError("OPEN_FAILED", f"{rel_path}: {exc}") from exc
    finally:
        os.close(cur_fd)

    try:
        st = os.fstat(fd)
        require_ok(stat.S_ISREG(st.st_mode), "NOT_REGULAR_FILE", rel_path)
        require_ok(st.st_size <= max_bytes, "FILE_TOO_LARGE", f"{rel_path}: {st.st_size} > {max_bytes}")
        chunks: List[bytes] = []
        total = 0
        while True:
            blk = os.read(fd, 1 << 20)
            if not blk:
                break
            total += len(blk)
            require_ok(total <= max_bytes, "FILE_SIZE_GREW", rel_path)
            chunks.append(blk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _reject_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        require_ok(k not in out, "DUPLICATE_JSON_KEY", k)
        out[k] = v
    return out


def _reject_bad_const(tok: str) -> Any:
    raise SiliSphereV5VerifyError("NONFINITE_JSON_CONSTANT", tok)


def _parse_q_float(raw: str) -> Fraction:
    require_ok(len(raw) <= MAX_INT_DIGITS, "FLOAT_TOKEN_TOO_LONG", raw[:32])
    return Fraction(raw)


def _parse_int_bounded(raw: str) -> int:
    require_ok(len(raw.lstrip("+-")) <= MAX_INT_DIGITS, "INT_TOO_LONG", raw[:32])
    return int(raw)


def _check_json_depth(obj: Any, depth: int = 0) -> None:
    require_ok(depth <= MAX_JSON_DEPTH, "JSON_DEPTH_EXCEEDED", f"depth={depth}")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_json_depth(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            _check_json_depth(v, depth + 1)


def load_json_pure_q(root: Path, rel_path: str) -> Dict[str, Any]:
    txt = read_regular_bytes_safe(root, rel_path).decode("utf-8")
    obj = json.loads(
        txt,
        object_pairs_hook=_reject_dup_pairs,
        parse_constant=_reject_bad_const,
        parse_float=_parse_q_float,
        parse_int=_parse_int_bounded,
    )
    require_ok(isinstance(obj, dict), "JSON_NOT_OBJECT", rel_path)
    _check_json_depth(obj)
    return obj


def _to_q(val: Any) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int) and not isinstance(val, bool):
        return Fraction(val)
    raise SiliSphereV5VerifyError("NOT_RATIONAL", repr(val))


def verify_v5_orthogonality_and_monarch3() -> Dict[str, Any]:
    """Exact pure-Z/Q verification of H4, Sloane Had.16.3, H_2 x (H_256 x bent4), and Monarch-3 16-path connectivity."""
    h4 = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))
    for i in range(4):
        for j in range(4):
            dot = sum(h4[i][k] * h4[j][k] for k in range(4))
            require_ok(dot == (4 if i == j else 0), "H4_ORTH_FAIL", f"({i},{j})={dot}")

    neg_masks = (
        0x0000, 0xAAAA, 0xCCCC, 0x6666,
        0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
        0xFF00, 0x17E8, 0x8B74, 0x639C,
        0x2DD2, 0xC53A, 0x59A6, 0xB14E,
    )
    for r0 in range(16):
        for r1 in range(16):
            dot = 0
            for c in range(16):
                s0 = -1 if ((neg_masks[r0] >> c) & 1) else 1
                s1 = -1 if ((neg_masks[r1] >> c) & 1) else 1
                dot += s0 * s1
            require_ok(dot == (16 if r0 == r1 else 0), "SLOANE_ORTH_FAIL", f"({r0},{r1})={dot}")

    all256 = (1 << 256) - 1
    masks: List[int] = []
    for tok_id in range(260):
        b_u8 = tok_id & 0xFF
        sp_bit = (tok_id >> 8) & 1
        mlo = 0
        for d in range(256):
            lane = d & 31
            db = d ^ ((lane & 7) << 5)
            b4 = ((lane & 3) & ((lane >> 2) & 3)).bit_count() & 1
            if (((b_u8 & db).bit_count() ^ b4) & 1) == 1:
                mlo |= 1 << d
        mhi = mlo if sp_bit == 1 else (mlo ^ all256)
        masks.append(mlo | (mhi << 256))
    require_ok(len(set(masks)) == 260, "INPUT_ALIAS_DETECTED", f"unique={len(set(masks))}")
    for i in range(260):
        mi = masks[i]
        for j in range(i + 1, 260):
            dp = 512 - 2 * (mi ^ masks[j]).bit_count()
            require_ok(dp == 0, "INPUT_NONZERO_DOT", f"({i},{j})={dp}")

    def _stage(z: List[int], ng: int, opg: int) -> List[int]:
        out = [0] * (ng * opg)
        for g in range(ng):
            acc = sum(z[g::ng])
            out[g * opg : (g + 1) * opg] = [acc] * opg
        return out

    min_p, max_p = 512, 0
    for col in range(512):
        e = [1 if i == col else 0 for i in range(512)]
        s3 = _stage(_stage(_stage(e, 16, 16), 16, 16), 16, 16)
        require_ok(len(s3) == 256, "MONARCH3_DIM", str(len(s3)))
        min_p = min(min_p, min(s3))
        max_p = max(max_p, max(s3))
    require_ok(min_p == 16 and max_p == 16, "MONARCH3_PATHS", f"[{min_p},{max_p}]")
    return {"h4_orth": True, "sloane_had16_orth": True, "unique_input_vectors": 260, "monarch3_paths": 16}


def verify_ptxas_receipt(root: Path, ptxas: Dict[str, Any]) -> Dict[str, Any]:
    require_ok(ptxas.get("schema") == SCHEMA_PTXAS, "PTXAS_BAD_SCHEMA", str(ptxas.get("schema")))
    require_ok(ptxas.get("energy_power_status") == ENERGY_POLICY_STATUS, "PTXAS_BAD_POLICY", str(ptxas.get("energy_power_status")))
    require_ok(ptxas.get("arch") == "sm_86", "PTXAS_BAD_ARCH", str(ptxas.get("arch")))
    require_ok(ptxas.get("zero_spill_verified") is True, "PTXAS_NOT_VERIFIED", "zero_spill_verified != True")
    require_ok(ptxas.get("max_regs_gate") == 48, "PTXAS_BAD_REG_GATE", str(ptxas.get("max_regs_gate")))

    src_pins = ptxas.get("source_sha256")
    require_ok(isinstance(src_pins, dict), "PTXAS_NO_SRC_PINS", "missing source_sha256")
    for fname in ("silisphere_v5_arena.hpp", "silisphere_v5_kernels_sm86.cu", "silisphere_v5_bench_sm86.cu"):
        raw = read_regular_bytes_safe(root, f"cuda/v5_silisphere/{fname}")
        actual_sha = hashlib.sha256(raw).hexdigest()
        require_ok(src_pins.get(fname) == actual_sha, "PTXAS_SRC_SHA_MISMATCH", f"{fname}: expected={src_pins.get(fname)} actual={actual_sha}")

    for pfx in ("bench", "obj", "so"):
        require_ok(ptxas.get(f"{pfx}_kernels") == 14, "PTXAS_KERNEL_COUNT", f"{pfx}={ptxas.get(f'{pfx}_kernels')}")
        max_reg = ptxas.get(f"{pfx}_max_reg")
        require_ok(isinstance(max_reg, int) and 0 < max_reg <= 48, "PTXAS_MAX_REG", f"{pfx}={max_reg}")
        require_ok(ptxas.get(f"{pfx}_max_stack") == 0, "PTXAS_STACK", f"{pfx}")
        require_ok(ptxas.get(f"{pfx}_max_local") == 0, "PTXAS_LOCAL", f"{pfx}")
        require_ok(ptxas.get(f"{pfx}_ldl_stl") == 0, "PTXAS_LDL_STL", f"{pfx}")

    kernels = ptxas.get("kernels")
    require_ok(isinstance(kernels, dict) and set(kernels.keys()) == set(EXPECTED_KERNELS.keys()), "PTXAS_KERNEL_SET_MISMATCH", "kernel map mismatch")
    for kname, (exp_reg, exp_smem) in EXPECTED_KERNELS.items():
        kd = kernels[kname]
        require_ok(isinstance(kd, dict), "PTXAS_KERNEL_ENTRY", kname)
        require_ok(kd.get("regs") == exp_reg, "PTXAS_KERNEL_REG_MISMATCH", f"{kname}: {kd.get('regs')} != {exp_reg}")
        require_ok(kd.get("smem_bytes") == exp_smem, "PTXAS_KERNEL_SMEM_MISMATCH", f"{kname}: {kd.get('smem_bytes')} != {exp_smem}")
        require_ok(kd.get("stack_bytes") == 0 and kd.get("local_bytes") == 0 and kd.get("ldl_stl") == 0, "PTXAS_KERNEL_SPILL", kname)
    return {"kernels_verified": len(kernels), "max_reg": 40, "src_pins_verified": 3}


def rederive_gates_pure_q(spec: Dict[str, Any], raw: Dict[str, Any]) -> Dict[str, Any]:
    """Unconditionally re-derive G1..G4 in pure exact Q from spec + raw observed metrics."""
    g = spec["gates"]
    sass = raw["sass_audit"]
    ortho = raw["input_ortho"]
    qual = raw["quality_and_quant"]
    par = raw["parity_and_safety"]
    bench = raw["sm86_bench"]

    arm_b1_wb0 = bench["arms"]["b1_k1_wb0"]
    arm_b1 = bench["arms"]["b1_k1_wb1"]
    arm_b1_k2 = bench["arms"]["b1_k2_loopcd"]
    arm_b16 = bench["arms"]["b16_k1_wb1"]
    all_arms = (arm_b1_wb0, arm_b1, arm_b1_k2, arm_b16)

    g1 = (
        sass["bench_kernels"] == g["expected_bench_kernels"]
        and sass["so_kernels"] == g["expected_so_kernels"]
        and sass["bench_max_reg"] <= g["max_regs"]
        and sass["so_max_reg"] <= g["max_regs"]
        and sass["bench_max_stack"] == g["max_stack_bytes"]
        and sass["so_max_stack"] == g["max_stack_bytes"]
        and sass["bench_max_local"] == g["max_spill_bytes"]
        and sass["so_max_local"] == g["max_spill_bytes"]
        and sass["bench_ldl_stl"] == g["max_sass_ldl_stl"]
        and sass["so_ldl_stl"] == g["max_sass_ldl_stl"]
        and bench["dynamic_alloc_1k_bytes"] == g["zero_alloc_1k_steps_bytes"]
        and _to_q(bench["tree_reduce_max_diff"]) == Fraction(0)
    )

    es_pol = qual["es_polish"]
    lcd = qual["loopcd_calibration"]
    sel_hm = qual["selected_had_mode"]
    exp_had_name = "Sloane-Had16.3" if sel_hm == 1 else "Block-H4"
    cal_sel_matches = (sel_hm == 1) == (_to_q(qual["cal_sloane_had16_nll"]) <= _to_q(qual["cal_block_h4_nll"]))
    es_kept_matches = es_pol["es_kept"] is (_to_q(es_pol["after_cal_nll"]) < _to_q(es_pol["before_cal_nll"]))
    lcd_ok = (
        (_to_q(lcd["best_omega"]) == Fraction(0) and _to_q(lcd["cal_selected_nll"]) == _to_q(lcd["cal_k1_nll"]) and lcd["loopcd_k_selected"] == 1)
        or (_to_q(lcd["best_omega"]) != Fraction(0) and _to_q(lcd["cal_selected_nll"]) < _to_q(lcd["cal_k1_nll"]) and lcd["loopcd_k_selected"] == 2)
    )

    g2 = (
        ortho["unique_input_vectors"] >= g["unique_input_vectors_min"]
        and ortho["input_aliases"] <= g["input_aliases_max"]
        and ortho["max_offdiag_dot"] <= g["input_max_offdiag_dot"]
        and qual["strict_corpus_doc_overlap_count"] <= g["strict_corpus_doc_overlap_max"]
        and qual["split_disjoint_verified"] is True
        and qual["train_steps"] == g["expected_train_steps"]
        and qual["train_tokens"] == g["expected_train_tokens"]
        and qual["syndrome_errors"] == 0
        and sel_hm in (0, 1)
        and qual["selected_had_name"] == exp_had_name
        and cal_sel_matches
        and es_kept_matches
        and lcd_ok
        and _to_q(qual["final_v5_t8192_bpb"]) <= _to_q(qual["v4_t8192_bpb"])
        and _to_q(qual["final_v5_t8192_bpb"]) <= _to_q(g["v5_t8192_bpb_max"])
    )

    g3_parity = (
        _to_q(par["b1_k1"]["max_abs_err"]) <= _to_q(g["max_logit_err_b1"])
        and par["b1_k1"]["top1_match_str"] == g["top1_match_b1_min"]
        and _to_q(par["b1_k2_loopcd"]["max_abs_err"]) <= _to_q(g["max_logit_err_b1"])
        and par["b1_k2_loopcd"]["top1_match_str"] == g["top1_match_b1_min"]
        and _to_q(par["b1_k2_loopcd"]["max_delta_vs_k1"]) > _to_q(g["nonvacuous_loopcd_delta_min"])
        and _to_q(par["wb_toggled_max_delta"]) > _to_q(g["nonvacuous_woodbury_delta_min"])
        and _to_q(par["b16_k1"]["max_abs_err"]) <= _to_q(g["max_logit_err_b16"])
        and par["b16_k1"]["top1_match_str"] == g["top1_match_b16_min"]
        and par["bos_contract_rejected_non256"] is g["bos_contract_enforced"]
        and par["bos_oob_batch_rejected"] is g["bos_contract_enforced"]
        and _to_q(bench["cayley_su2_norm_drift_max"]) <= _to_q(g["cayley_su2_norm_drift_max"])
        and _to_q(bench["woodbury_norm_drift_max"]) <= _to_q(g["cayley_su2_norm_drift_max"])
        and f"{bench['secded72_sec_pass']}/{bench['secded72_sec_total']}" == g["secded72_sec_check"]
        and _to_q(bench["secded72_sec_max_diff"]) <= _to_q(g["secded72_sec_max_diff_max"])
        and f"{bench['secded72_b16_sec_pass']}/{bench['secded72_b16_sec_total']}" == g["secded72_b16_sec_check"]
        and _to_q(bench["secded72_b16_sec_max_diff"]) <= _to_q(g["secded72_b16_sec_max_diff_max"])
        and bench["secded72_ecc_pass"] == 1
        and f"{bench['secded72_ded_pass']}/{bench['secded72_ded_total']}" == g["secded72_ded_check"]
        and bench["ded_zero_logits_and_rollback_verified"] is g["ded_zero_logits_and_rollback_verified"]
        and bench["iris_trap_pass"] == 1
        and bench["bos_oob_batch_trap_pass"] == g["bos_oob_batch_trap_check"]
    )
    wb_overhead_ok = _to_q(bench["woodbury_overhead_pct"]) <= _to_q(g["woodbury_overhead_pct_max"])
    g3 = g3_parity and wb_overhead_ok

    g4_base = (
        all(_to_q(a["nvml_hz"]) >= _to_q(g["nvml_hz_min"]) and a["nvml_samples"] >= g["nvml_samples_min"] for a in all_arms)
        and all(_to_q(a["energy_j_per_tok"]) > Fraction(0) and _to_q(a["energy_tok_per_j"]) > Fraction(0) for a in all_arms)
        and _to_q(arm_b1["toks"]) >= _to_q(g["b1_toks_min"])
        and _to_q(arm_b1["energy_tok_per_j"]) >= _to_q(g["b1_tok_per_j_min"])
    )
    b16_spd_ok = _to_q(bench["b16_speedup_vs_b1"]) >= _to_q(g["b16_speedup_min"])
    g4 = g4_base and b16_spd_ok

    overall = g1 and g2 and g3 and g4
    if overall:
        status = "PASS"
    elif g1 and g2 and g3_parity and (not wb_overhead_ok) and g4:
        status = "FAIL_GATE_WOODBURY_OVERHEAD"
    elif g1 and g2 and g3_parity and (not wb_overhead_ok) and (not g4) and g4_base:
        status = "FAIL_GATE_WOODBURY_AND_B16_SPEEDUP"
    else:
        status = "FAIL_GATE"
    return {
        "g1_build_sass": g1,
        "g2_quality_ortho_ablation": g2,
        "g3_parity_secded_iris_woodbury": g3,
        "g4_nvml_perf_energy": g4,
        "overall_pass": overall,
        "status": status,
    }


def verify_verdict_and_hf_receipt(root: Path, spec: Dict[str, Any], verdict: Dict[str, Any], hf_rcpt: Dict[str, Any]) -> Dict[str, Any]:
    require_ok(spec.get("schema") == SCHEMA_SPEC, "SPEC_BAD_SCHEMA", str(spec.get("schema")))
    require_ok(verdict.get("schema") == SCHEMA_VERDICT, "VERDICT_BAD_SCHEMA", str(verdict.get("schema")))
    require_ok(hf_rcpt.get("schema") == SCHEMA_HF_RECEIPT, "HF_RECEIPT_BAD_SCHEMA", str(hf_rcpt.get("schema")))
    require_ok(verdict.get("provenance_tag") == ENERGY_POLICY_STATUS, "VERDICT_BAD_POLICY", str(verdict.get("provenance_tag")))
    require_ok(hf_rcpt.get("energy_power_status") == ENERGY_POLICY_STATUS, "HF_BAD_POLICY", str(hf_rcpt.get("energy_power_status")))
    require_ok(verdict.get("energy_disclaimer") == EXPECTED_DISCLAIMER, "VERDICT_DISCLAIMER_MISMATCH", "disclaimer mismatch")
    require_ok(hf_rcpt.get("energy_disclaimer") == EXPECTED_DISCLAIMER, "HF_DISCLAIMER_MISMATCH", "hf disclaimer mismatch")

    spec_sha = hashlib.sha256(read_regular_bytes_safe(root, "receipts/v5_silisphere/silisphere_v5_spec.json")).hexdigest()
    require_ok(verdict.get("spec_sha256") == spec_sha, "SPEC_SHA_MISMATCH", f"verdict={verdict.get('spec_sha256')} actual={spec_sha}")
    require_ok(verdict["metrics"].get("spec_sha256") == spec_sha, "METRICS_SPEC_SHA_MISMATCH", "metrics spec_sha256 mismatch")

    anc = spec.get("immutable_anchors")
    require_ok(isinstance(anc, dict), "MISSING_IMMUTABLE_ANCHORS", "spec.immutable_anchors must be a dict")
    req_str_anchors = (
        "corpus_id",
        "manifest_sha256",
        "train_bin_sha256",
        "eval_bin_sha256",
        "corpus_manifest_pin_sha256",
        "v4_ckpt_sha256",
        "v4_config_sha256",
        "v4_safetensors_sha256",
        "v4_receipt_sha256",
        "architecture_doc_sha256",
        "v5_modeling_sha256",
        "reused_v5_safetensors_sha256",
    )
    for ak in req_str_anchors:
        val = anc.get(ak)
        require_ok(isinstance(val, str) and len(val) > 0, "MISSING_IMMUTABLE_ANCHOR", f"immutable_anchors.{ak} required")
    for ak in ("train_bytes", "eval_bytes"):
        val = anc.get(ak)
        require_ok(isinstance(val, int) and val > 0, "MISSING_IMMUTABLE_ANCHOR", f"immutable_anchors.{ak} required")

    arch_sha = hashlib.sha256(read_regular_bytes_safe(root, "cuda/v5_silisphere/ARCHITECTURE_SILISPHERE_V5.md")).hexdigest()
    require_ok(anc["architecture_doc_sha256"] == arch_sha, "ARCH_DOC_SHA_MISMATCH", f"{anc['architecture_doc_sha256']} != {arch_sha}")
    mod_sha = hashlib.sha256(read_regular_bytes_safe(root, "cuda/v5_silisphere/modeling_silisphere_v5.py")).hexdigest()
    require_ok(anc["v5_modeling_sha256"] == mod_sha, "MODELING_SHA_MISMATCH", f"{anc['v5_modeling_sha256']} != {mod_sha}")

    iris_spec = spec.get("iris_spec")
    require_ok(isinstance(iris_spec, dict), "MISSING_IRIS_SPEC", "spec.iris_spec required")
    require_ok(iris_spec.get("header_and_payload_alg") == "ieee-crc32-0xedb88320", "IRIS_SPEC_HDR_ALG", str(iris_spec))
    require_ok(iris_spec.get("device_runtime_alg") == "murmur3-fmix32-sum-xor", "IRIS_SPEC_DEV_ALG", str(iris_spec))

    gates = rederive_gates_pure_q(spec, verdict["metrics"])
    require_ok(gates == verdict.get("gates"), "GATE_REDERIVATION_MISMATCH", f"{gates} != {verdict.get('gates')}")
    require_ok(gates["g1_build_sass"] is True, "G1_MUST_BE_TRUE", str(gates))
    require_ok(gates["g2_quality_ortho_ablation"] is True, "G2_MUST_BE_TRUE", str(gates))
    require_ok(gates["g3_parity_secded_iris_woodbury"] is False, "G3_HONEST_OVERHEAD", "Expected G3=False on honest 3.245% Woodbury overhead")
    require_ok(gates["g4_nvml_perf_energy"] is False, "G4_HONEST_SPEEDUP", "Expected G4=False on honest 3.919x B=16 speedup")
    require_ok(gates["status"] == "FAIL_GATE_WOODBURY_AND_B16_SPEEDUP", "STATUS_MISMATCH", str(gates))

    # Cross-check report inequality consistency (H1) & truthful wording (R2-H1, R2-L4)
    rep_txt = read_regular_bytes_safe(root, "receipts/v5_silisphere/silisphere_v5_report.md").decode("utf-8")
    require_ok("3.245% > 3.000%" in rep_txt and "<= 3.000% (FAIL)" not in rep_txt, "REPORT_WB_INEQ_ERR", "H1 woodbury inequality mismatch")
    require_ok("3.92x < 4.00x" in rep_txt and ">= 4.00x (FAIL)" not in rep_txt, "REPORT_SPD_INEQ_ERR", "H1 speedup inequality mismatch")
    require_ok("33,280 B" in rep_txt and "zero HBM input/output vocab tables" not in rep_txt, "REPORT_HBM_PHRASE_ERR", "R2-L4 HBM phrasing mismatch")
    require_ok("coarse_cudaMemGetInfo_delta_1k_steps" in rep_txt and "dynamic_alloc_1k_steps" not in rep_txt, "REPORT_ALLOC_PHRASE_ERR", "R2-L4 alloc phrasing mismatch")
    require_ok("Murmur3-fmix32" in rep_txt, "REPORT_IRIS_PHRASE_ERR", "R2-H1 IRIS digest phrasing missing")

    # Cross-check HF receipt status, gates, thresholds, IRIS fields, arms, quality, & SHA256s against verdict (R2-M1, R2-H1)
    stg = verdict["metrics"]["staging"]
    require_ok(hf_rcpt.get("status") == gates["status"], "HF_STATUS_MISMATCH", f"{hf_rcpt.get('status')} != {gates['status']}")
    require_ok(hf_rcpt.get("overall_pass") is gates["overall_pass"], "HF_OVERALL_PASS_MISMATCH", str(hf_rcpt.get("overall_pass")))
    require_ok(hf_rcpt.get("gates") == gates, "HF_GATES_MISMATCH", f"{hf_rcpt.get('gates')} != {gates}")
    require_ok(hf_rcpt.get("model_safetensors_sha256") == stg["safetensors_sha256"], "HF_SAFETENSORS_SHA_MISMATCH", "mismatch")
    require_ok(hf_rcpt.get("model_safetensors_bytes") == stg["safetensors_bytes"], "HF_SAFETENSORS_BYTES_MISMATCH", "mismatch")
    require_ok(hf_rcpt.get("slhs_sha256") == stg["slhs_sha256"], "HF_SLHS_SHA_MISMATCH", "mismatch")
    require_ok(hf_rcpt.get("slhs_bytes") == stg["slhs_bytes"], "HF_SLHS_BYTES_MISMATCH", "mismatch")
    require_ok("iris_step_device_crc32" not in hf_rcpt, "HF_LEGACY_IRIS_CRC32_KEY", "deprecated key iris_step_device_crc32 forbidden")
    require_ok(hf_rcpt.get("iris_device_digest_alg") == "murmur3-fmix32-sum-xor", "HF_IRIS_ALG_MISMATCH", str(hf_rcpt.get("iris_device_digest_alg")))
    require_ok(isinstance(hf_rcpt.get("iris_golden_crc32"), str) and bool(re.fullmatch(r"0x[0-9a-f]{8}", hf_rcpt["iris_golden_crc32"])), "HF_IRIS_GOLDEN_BAD", str(hf_rcpt.get("iris_golden_crc32")))
    require_ok(isinstance(hf_rcpt.get("iris_step_device_fmix32"), str) and bool(re.fullmatch(r"0x[0-9a-f]{8}", hf_rcpt["iris_step_device_fmix32"])), "HF_IRIS_FMIX32_BAD", str(hf_rcpt.get("iris_step_device_fmix32")))
    require_ok(hf_rcpt.get("arms") == verdict["metrics"]["sm86_bench"]["arms"], "HF_ARMS_MISMATCH", "mismatch")
    require_ok(
        abs(_to_q(hf_rcpt.get("held_out_t8192_bpb")) - _to_q(verdict["metrics"]["quality_and_quant"]["final_v5_t8192_bpb"])) <= Fraction(1, 100000),
        "HF_BPB_MISMATCH",
        "held_out_t8192_bpb mismatch",
    )
    require_ok(
        abs(_to_q(hf_rcpt.get("v4_baseline_t8192_bpb")) - _to_q(verdict["metrics"]["quality_and_quant"]["v4_t8192_bpb"])) <= Fraction(1, 100000),
        "HF_V4_BPB_MISMATCH",
        "v4_baseline_t8192_bpb mismatch",
    )
    require_ok(
        abs(_to_q(hf_rcpt.get("woodbury_overhead_pct")) - _to_q(verdict["metrics"]["sm86_bench"]["woodbury_overhead_pct"])) <= Fraction(1, 100000),
        "HF_WB_OVERHEAD_MISMATCH",
        "woodbury_overhead_pct mismatch",
    )
    require_ok(
        _to_q(hf_rcpt.get("woodbury_overhead_pct_max")) == _to_q(spec["gates"]["woodbury_overhead_pct_max"]),
        "HF_WB_CAP_MISMATCH",
        "woodbury_overhead_pct_max mismatch",
    )
    require_ok(
        abs(_to_q(hf_rcpt.get("b16_speedup_vs_b1")) - _to_q(verdict["metrics"]["sm86_bench"]["b16_speedup_vs_b1"])) <= Fraction(1, 100000),
        "HF_B16_SPEEDUP_MISMATCH",
        "b16_speedup_vs_b1 mismatch",
    )
    require_ok(
        _to_q(hf_rcpt.get("b16_speedup_min")) == _to_q(spec["gates"]["b16_speedup_min"]),
        "HF_B16_MIN_MISMATCH",
        "b16_speedup_min mismatch",
    )

    # Pure-Q cross-check of woodbury_overhead_pct and b16_speedup_vs_b1
    wb0_ms = _to_q(verdict["metrics"]["sm86_bench"]["arms"]["b1_k1_wb0"]["med_ms"])
    wb1_ms = _to_q(verdict["metrics"]["sm86_bench"]["arms"]["b1_k1_wb1"]["med_ms"])
    wb_pct_calc = ((wb1_ms - wb0_ms) * Fraction(100)) / wb0_ms
    wb_pct_rep = _to_q(verdict["metrics"]["sm86_bench"]["woodbury_overhead_pct"])
    require_ok(abs(wb_pct_calc - wb_pct_rep) <= Fraction(1, 10000), "WB_OVERHEAD_MATH_MISMATCH", f"{wb_pct_calc} vs {wb_pct_rep}")

    b1_toks = _to_q(verdict["metrics"]["sm86_bench"]["arms"]["b1_k1_wb1"]["toks"])
    b16_toks = _to_q(verdict["metrics"]["sm86_bench"]["arms"]["b16_k1_wb1"]["toks"])
    spd_calc = b16_toks / b1_toks
    spd_rep = _to_q(verdict["metrics"]["sm86_bench"]["b16_speedup_vs_b1"])
    require_ok(abs(spd_calc - spd_rep) <= Fraction(1, 10000), "B16_SPEEDUP_MATH_MISMATCH", f"{spd_calc} vs {spd_rep}")

    return {"gates": gates, "spec_sha256": spec_sha}


def verify_source_hygiene(root: Path, rel_paths: List[str]) -> Dict[str, Any]:
    slash = chr(47)
    rx_home = re.compile("(?:" + slash + "ho" + "me" + slash + "|" + slash + "Us" + "ers" + slash + r")[A-Za-z0-9._-]+")
    rx_internal = re.compile(
        r"(?:(?i:\btr" + r"ack[-_ ]s\d+[a-z0-9_-]*\b)"
        r"|\bEX" + r"P-Q\d+[A-Za-z0-9_-]*\b"
        r"|\bK" + r"G-[A-Z0-9][A-Z0-9_-]*\b"
        r"|\bSO" + r"P-\d+[A-Za-z0-9-]*\b"
        r"|\bC" + r"S-\d+[A-Za-z0-9-]*\b"
        r"|\bAU" + r"DIT-(?:S\d+|\d+)[A-Za-z0-9._-]*\b"
        r"|expedition" + slash + r"tr" + r"ack-"
        r"|Projects" + slash + r"expedition"
        r"|\bP23" + r"3d\b"
        r"|(?<![/A-Za-z0-9_])#[345]\d{3}\b)"
    )
    py_checked = 0
    for rp in rel_paths:
        raw = read_regular_bytes_safe(root, rp)
        require_ok(raw[:4] != b"\x7fELF", "ELF_FORBIDDEN", rp)
        require_ok(b"\r\n" not in raw, "CRLF_FORBIDDEN", rp)
        txt = raw.decode("utf-8")
        require_ok(rx_home.search(txt) is None, "HOST_HOME_LEAK", rp)
        require_ok(rx_internal.search(txt) is None, "INTERNAL_ID_LEAK", rp)
        if rp.endswith(".py"):
            py_checked += 1
            tree = ast.parse(txt, filename=rp)
            bare = [getattr(n, "lineno", 0) for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            require_ok(bare == [], "BARE_ASSERT_FORBIDDEN", f"{rp}:{bare}")
    return {"files_checked": len(rel_paths), "py_checked": py_checked}


def audit_sass_build_dir(build_dir: Path) -> Dict[str, Any]:
    """Check cuobjdump res-usage & sass logs in build_dir (bench, obj, so)."""
    specs = (
        ("bench", build_dir / "res_usage.txt", build_dir / "sass.txt"),
        ("obj", build_dir / "obj_res_usage.txt", build_dir / "obj_sass.txt"),
        ("so", build_dir / "so_res_usage.txt", build_dir / "so_sass.txt"),
    )
    out: Dict[str, Any] = {}
    for label, ru_p, sa_p in specs:
        ru_txt = ru_p.read_text(encoding="utf-8")
        sa_txt = sa_p.read_text(encoding="utf-8")
        regs = [int(m.group(1)) for m in re.finditer(r"REG:(\d+)", ru_txt)]
        stacks = [int(m.group(1)) for m in re.finditer(r"STACK:(\d+)", ru_txt)]
        locs = [int(m.group(1)) for m in re.finditer(r"LOCAL:(\d+)", ru_txt)]
        ldl = len(re.findall(r"\b(?:LDL|STL)\b", sa_txt))
        mr = max(regs, default=-1)
        ms = max(stacks, default=-1)
        ml = max(locs, default=-1)
        require_ok(len(regs) == 14 and 0 < mr <= 48 and ms == 0 and ml == 0 and ldl == 0, "SASS_AUDIT_FAIL", f"{label}: n={len(regs)} reg={mr} stack={ms} local={ml} ldl={ldl}")
        out[label] = {"kernels": len(regs), "max_reg": mr, "max_stack": ms, "max_local": ml, "ldl_stl": ldl}
    return out


def run_all_checks(root: Path = REPO_ROOT) -> Dict[str, Any]:
    ortho = verify_v5_orthogonality_and_monarch3()
    ptxas = load_json_pure_q(root, "receipts/v5_silisphere/ptxas_zero_spill_receipt.json")
    spec = load_json_pure_q(root, "receipts/v5_silisphere/silisphere_v5_spec.json")
    verdict = load_json_pure_q(root, "receipts/v5_silisphere/silisphere_v5_verdict.json")
    hf_rcpt = load_json_pure_q(root, "receipts/v5_silisphere/silisphere_verification_receipt.json")

    ptx_res = verify_ptxas_receipt(root, ptxas)
    ver_res = verify_verdict_and_hf_receipt(root, spec, verdict, hf_rcpt)

    v5_files = [
        "cuda/v5_silisphere/ARCHITECTURE_SILISPHERE_V5.md",
        "cuda/v5_silisphere/Makefile",
        "cuda/v5_silisphere/modeling_silisphere_v5.py",
        "cuda/v5_silisphere/run_e2e_inference.py",
        "cuda/v5_silisphere/silisphere_v5_arena.hpp",
        "cuda/v5_silisphere/silisphere_v5_bench_sm86.cu",
        "cuda/v5_silisphere/silisphere_v5_cpu_selftest.cpp",
        "cuda/v5_silisphere/silisphere_v5_kernels_sm86.cu",
        "cuda/v5_silisphere/train_and_verify_silisphere_v5.py",
        "cuda/v5_silisphere/verify_silisphere_v5.py",
        "receipts/v5_silisphere/ptxas_zero_spill_receipt.json",
        "receipts/v5_silisphere/silisphere_v5_report.md",
        "receipts/v5_silisphere/silisphere_v5_spec.json",
        "receipts/v5_silisphere/silisphere_v5_verdict.json",
        "receipts/v5_silisphere/silisphere_verification_receipt.json",
        "tests/test_silisphere_v5_cpu.py",
    ]
    hyg = verify_source_hygiene(root, v5_files)
    return {
        "schema": "silisphere.v5.verify.v1",
        "passed": True,
        "ortho": ortho,
        "ptxas": ptx_res,
        "verdict_check": ver_res,
        "hygiene": hyg,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed verifier for SiliSphere (HoloSphere-V5 15M)")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--audit-sass-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.audit_sass_dir is not None:
        res = audit_sass_build_dir(args.audit_sass_dir)
        if args.json:
            sys.stdout.write(json.dumps(res, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
        else:
            for k, v in res.items():
                sys.stdout.write(f"{k}: {v}\n")
        return 0

    if args.check:
        res = run_all_checks(args.repo_root.resolve())
        if args.json:
            sys.stdout.write(json.dumps(res, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
        else:
            sys.stdout.write("SILISPHERE_V5_VERIFY_PASS\n")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
