#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-Closed Pure-Stdlib / Pure-Q Receipt, Exact Algebra & SASS Verifier for SiliSphere-2.0 (HoloSphere-V6 15M)."""

from __future__ import annotations

import argparse
import ast
import copy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent

SCHEMA_PTXAS = "silisphere.v6.ptxas_zero_spill.v1"
SCHEMA_SPEC = "silisphere.v6.spec.v1"
SCHEMA_VERDICT = "silisphere.v6.verdict.v1"
SCHEMA_HF_RECEIPT = "silisphere.v6.hf_release_receipt.v1"
SCHEMA_OUTER_RECEIPT = "silisphere.v6.outer_seal_receipt.v1"
ENERGY_POLICY_STATUS = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
EXPECTED_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

D16_SIGN_MASK = 26970
SLOANE_HAD16_3_STRINGS: Tuple[str, ...] = (
    "++++++++++++++++",
    "+-+-+-+-+-+-+-+-",
    "++--++--++--++--",
    "+--++--++--++--+",
    "++++----++++----",
    "+-+--+-++-+--+-+",
    "++----++++----++",
    "+--+-++-+--+-++-",
    "++++++++--------",
    "+++-+------+-+++",
    "++-+---+--+-+++-",
    "++---++---+++--+",
    "+-++-+---+--+-++",
    "+-+---++-+-+++--",
    "+--++-+--++--+-+",
    "+---++-+-+++--+-",
)

MAX_INT_DIGITS = 1024
MAX_JSON_DEPTH = 32
MAX_FILE_BYTES = 2 * 1024 * 1024
_OPEN_NOFOLLOW_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_OPEN_DIR_NOFOLLOW_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK


class SiliSphereV2VerifyError(RuntimeError):
    """Fail-closed verification error with deterministic code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if cond is not True:
        raise SiliSphereV2VerifyError(code, message)


def _check_no_symlink_ancestors(path: Path) -> None:
    for anc in path.absolute().parents:
        try:
            st = os.lstat(anc)
        except OSError as exc:
            raise SiliSphereV2VerifyError("STAT_ERROR", f"{anc}: {exc}") from exc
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
        raise SiliSphereV2VerifyError("OPEN_FAILED", f"{rel_path}: {exc}") from exc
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


def _check_json_depth_and_ints(obj: Any, depth: int = 0) -> None:
    require_ok(depth <= MAX_JSON_DEPTH, "JSON_DEPTH_EXCEEDED", str(depth))
    if isinstance(obj, dict):
        for v in obj.values():
            _check_json_depth_and_ints(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            _check_json_depth_and_ints(v, depth + 1)
    elif isinstance(obj, int) and not isinstance(obj, bool):
        require_ok(len(str(abs(obj))) <= MAX_INT_DIGITS, "JSON_INT_TOO_LARGE", str(len(str(abs(obj)))))
    elif isinstance(obj, float):
        require_ok(math.isfinite(obj), "NON_FINITE_FLOAT", str(obj))


def parse_json_strict(raw: bytes, label: str) -> Any:
    require_ok(not raw.startswith(b"\xef\xbb\xbf"), "UTF8_BOM_FORBIDDEN", label)
    require_ok(b"\r" not in raw, "CRLF_FORBIDDEN", label)
    text = raw.decode("utf-8")

    def _bad_const(tok: str) -> Any:
        raise SiliSphereV2VerifyError("INVALID_JSON_CONSTANT", f"{label}: {tok}")

    obj = json.loads(text, object_pairs_hook=_reject_dup_pairs, parse_constant=_bad_const)
    _check_json_depth_and_ints(obj)
    return obj


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def prove_had16_3_d_h16_exact_q(d16_mask: int = D16_SIGN_MASK) -> Dict[str, Any]:
    h16_3 = [[1 if ch == "+" else -1 for ch in row] for row in SLOANE_HAD16_3_STRINGS]
    h16 = [[-1 if ((i & j).bit_count() & 1) else 1 for j in range(16)] for i in range(16)]
    d = [-1 if ((int(d16_mask) >> i) & 1) else 1 for i in range(16)]
    for i in range(16):
        for j in range(16):
            require_ok(sum(h16_3[i][k] * h16_3[j][k] for k in range(16)) == (16 if i == j else 0), "H16_3_ORTH", f"{i},{j}")
            require_ok(sum(h16[i][k] * h16[j][k] for k in range(16)) == (16 if i == j else 0), "H16_ORTH", f"{i},{j}")
    m_mat = [[sum(h16_3[r][k] * d[k] * h16[k][c] for k in range(16)) for c in range(16)] for r in range(16)]
    for i in range(16):
        for j in range(16):
            require_ok(sum(m_mat[i][k] * m_mat[j][k] for k in range(16)) == (256 if i == j else 0), "Q_ORTH", f"{i},{j}")
    max_abs_m = max(abs(m_mat[r][c]) for r in range(16) for c in range(16))
    ek_crest_sq = Fraction(max_abs_m * max_abs_m, 16)
    require_ok(ek_crest_sq == Fraction(4, 1), "BAD_EK_CREST", str(ek_crest_sq))
    max_walsh_entry = max(
        abs(sum(m_mat[r][c] * h16[k][c] for c in range(16))) // 16
        for k in range(16)
        for r in range(16)
    )
    require_ok(max_walsh_entry == 1, "BAD_WALSH_CREST", str(max_walsh_entry))
    return {
        "had16_3_ortho_exact": True,
        "h16_ortho_exact": True,
        "q_had16_3_d_h16_ortho_exact": True,
        "d16_sign_mask": int(d16_mask),
        "ek_max_crest_sq_num": int(ek_crest_sq.numerator),
        "ek_max_crest_sq_den": int(ek_crest_sq.denominator),
        "walsh_max_crest_sq": 1,
    }


def _qmul_q(a: Tuple[Fraction, Fraction, Fraction, Fraction], b: Tuple[Fraction, Fraction, Fraction, Fraction]) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    return (
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


def _qconj_q(a: Tuple[Fraction, Fraction, Fraction, Fraction]) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    return (a[0], -a[1], -a[2], -a[3])


def _qnorm2_q(a: Tuple[Fraction, Fraction, Fraction, Fraction]) -> Fraction:
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]


def prove_two_sided_quat_hopf_exact_q() -> Dict[str, Any]:
    p_l = (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2))
    p_r = (Fraction(1, 3), Fraction(2, 3), Fraction(2, 3), Fraction(0, 1))
    x_q = (Fraction(3, 7), Fraction(-2, 5), Fraction(5, 11), Fraction(1, 3))
    require_ok(_qnorm2_q(p_l) == 1 and _qnorm2_q(p_r) == 1, "UNIT_QUAT_FAIL", "norm2 != 1")
    y = _qmul_q(_qmul_q(p_l, x_q), p_r)
    require_ok(_qnorm2_q(y) == _qnorm2_q(x_q), "SO4_ISOMETRY_FAIL", "norm2 changed")
    x_rec = _qmul_q(_qmul_q(_qconj_q(p_l), y), _qconj_q(p_r))
    require_ok(x_rec == x_q, "TWO_SIDED_INV_FAIL", f"{x_rec} != {x_q}")
    x_bad = _qmul_q(_qmul_q(_qconj_q(p_l), y), p_r)
    require_ok(x_bad != x_q, "SIGN_SWAP_TRAP_DEGENERATE", "expected mismatch")

    def _hopf(q: Tuple[Fraction, Fraction, Fraction, Fraction]) -> Tuple[Fraction, Fraction, Fraction]:
        return (
            2 * (q[0] * q[2] + q[1] * q[3]),
            2 * (q[1] * q[2] - q[0] * q[3]),
            q[0] * q[0] + q[1] * q[1] - q[2] * q[2] - q[3] * q[3],
        )

    h0 = _hopf(p_l)
    require_ok(h0[0] * h0[0] + h0[1] * h0[1] + h0[2] * h0[2] == 1, "HOPF_NORM_FAIL", str(h0))
    s1 = (Fraction(3, 5), Fraction(4, 5), Fraction(0, 1), Fraction(0, 1))
    h1 = _hopf(_qmul_q(s1, p_l))
    require_ok(h1 == h0, "HOPF_LEFT_FIBER_FAIL", f"{h1} != {h0}")
    return {
        "two_sided_pL_q_pR_inverse_exact": True,
        "so4_isometry_exact": True,
        "sign_swap_trap_detected": True,
        "hopf_s3_to_s2_norm_exact": True,
        "hopf_left_s1_fiber_invariant": True,
    }


def prove_mesanet_2dca_exact_q() -> Dict[str, Any]:
    eta_q = Fraction(3, 20)
    gamma_cap = Fraction(399, 400) * (Fraction(1, 1) - Fraction(1, 400) * eta_q * eta_q)
    gamma_0 = Fraction(23, 25)
    require_ok(gamma_0 <= gamma_cap, "GAMMA_EXCEEDS_CAP", f"{gamma_0} > {gamma_cap}")
    kappa_max = Fraction(1, 1) + 4 * Fraction(1, 1) / (Fraction(1, 1) - Fraction(399, 400))
    require_ok(kappa_max == Fraction(1601, 1), "KAPPA_CAP_MISMATCH", str(kappa_max))
    fl = Fraction(1, 20)
    raw_p = (Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(1, 8))
    require_ok(sum(raw_p) == 1, "RAW_PROBS_SUM", str(raw_p))
    rem = Fraction(1, 1) - 4 * fl
    w = tuple(fl + rem * p for p in raw_p)
    require_ok(sum(w) == 1 and all(wi >= fl for wi in w), "DCA_FLOOR_FAIL", str(w))
    return {
        "mesanet_gamma_cap_num": int(gamma_cap.numerator),
        "mesanet_gamma_cap_den": int(gamma_cap.denominator),
        "mesanet_kappa_ceiling": int(kappa_max),
        "dca_k": 2,
        "dca_slots": 4,
        "dca_floor_num": 1,
        "dca_floor_den": 20,
        "dca_non_bypass_exact": True,
    }


def prove_h2_h256_bent4_260_exact_q() -> Dict[str, Any]:
    masks: List[int] = []
    all256 = (1 << 256) - 1
    for tok_id in range(260):
        b_u8 = tok_id & 0xFF
        sp_bit = (tok_id >> 8) & 1
        mlo = 0
        for d in range(256):
            lane = d & 31
            db = d ^ ((lane & 7) << 5)
            b4 = ((lane & 3) & ((lane >> 2) & 3)).bit_count() & 1
            if (((b_u8 & db).bit_count() ^ b4) & 1) == 1:
                mlo |= (1 << d)
        mhi = mlo if sp_bit == 1 else (mlo ^ all256)
        masks.append(mlo | (mhi << 256))
    require_ok(len(set(masks)) == 260, "H2_H256_ALIAS_COLLISION", str(len(set(masks))))
    max_off = 0
    for i in range(260):
        mi = masks[i]
        for j in range(i + 1, 260):
            dp = abs(512 - 2 * (mi ^ masks[j]).bit_count())
            if dp > max_off:
                max_off = dp
    require_ok(max_off == 0, "H2_H256_NONORTHO", str(max_off))
    return {"unique_input_vectors": 260, "input_aliases": 0, "max_offdiag_dot": 0}


def prove_secded72_exact_q() -> Dict[str, Any]:
    klo = (0x56AAAD5B, 0x9B33366D, 0xE3C3C78E, 0x03FC07F0, 0x03FFF800, 0xFC000000, 0x00000000)
    khi = (0xAB555555, 0xCD999999, 0xF1E1E1E1, 0x01FE01FE, 0x01FFFE00, 0x01FFFFFF, 0xFE000000)

    def _enc(w0: int, w1: int) -> int:
        p7 = 0
        for k in range(7):
            par = ((w0 & klo[k]) ^ (w1 & khi[k])).bit_count() & 1
            p7 |= (par << k)
        pall = ((w0 ^ w1).bit_count() ^ p7.bit_count()) & 1
        return p7 | (pall << 7)

    def _chk(w0: int, w1: int, ecc: int) -> Tuple[int, int, int]:
        p_in = ecc & 0x7F
        syn7 = 0
        for k in range(7):
            par = (((w0 & klo[k]) ^ (w1 & khi[k])).bit_count() ^ ((p_in >> k) & 1)) & 1
            syn7 |= (par << k)
        p_all = ((w0 ^ w1).bit_count() ^ (ecc & 0xFF).bit_count()) & 1
        if syn7 == 0 and p_all == 0:
            return 0, w0, w1
        if p_all == 1:
            if syn7 > 71:
                return 2, w0, w1
            if syn7 != 0 and (syn7 & (syn7 - 1)) != 0:
                d_idx = syn7 - 1
                for thr in (64, 32, 16, 8, 4, 2, 1):
                    if syn7 > thr:
                        d_idx -= 1
                if d_idx < 32:
                    w0 ^= (1 << d_idx)
                elif d_idx < 64:
                    w1 ^= (1 << (d_idx - 32))
            return 1, w0, w1
        return 2, w0, w1

    w0, w1 = 0xCAFEBABE, 0x12345678
    ecc = _enc(w0, w1)
    require_ok(_chk(w0, w1, ecc)[0] == 0, "SEC_CLEAN_FAIL", "clean failed")
    data_healed = 0
    for b in range(64):
        cw0 = w0 ^ (1 << b) if b < 32 else w0
        cw1 = w1 ^ (1 << (b - 32)) if b >= 32 else w1
        st, hw0, hw1 = _chk(cw0, cw1, ecc)
        require_ok(st == 1 and hw0 == w0 and hw1 == w1, "SEC_DATA_FAIL", str(b))
        data_healed += 1
    ecc_healed = 0
    for b in range(8):
        st, hw0, hw1 = _chk(w0, w1, ecc ^ (1 << b))
        require_ok(st == 1 and hw0 == w0 and hw1 == w1, "SEC_ECC_FAIL", str(b))
        ecc_healed += 1
    ded_pairs = 0
    for b0, b1 in ((0, 1), (3, 19), (5, 49), (35, 61)):
        cw0 = w0 ^ ((1 << b0) if b0 < 32 else 0) ^ ((1 << b1) if b1 < 32 else 0)
        cw1 = w1 ^ ((1 << (b0 - 32)) if b0 >= 32 else 0) ^ ((1 << (b1 - 32)) if b1 >= 32 else 0)
        require_ok(_chk(cw0, cw1, ecc)[0] == 2, "DED_FAIL", f"{b0},{b1}")
        ded_pairs += 1
    st_mbe1, hw0_mbe1, hw1_mbe1 = _chk(w0, w1, ecc ^ 0x49)
    require_ok(st_mbe1 == 2 and hw0_mbe1 == w0 and hw1_mbe1 == w1, "ODD_MBE_ECC_FAIL", str(st_mbe1))
    st_mbe2, _, _ = _chk(w0 ^ 0x81, w1 ^ (1 << 30), ecc)
    require_ok(st_mbe2 == 2, "ODD_MBE_DATA_FAIL", str(st_mbe2))
    return {
        "data_sec_healed": data_healed,
        "ecc_sec_healed": ecc_healed,
        "ded_pairs_detected": ded_pairs,
        "odd_mbe_syn_gt_71_rejected": True,
    }


def verify_receipts(repo_root: Path) -> Dict[str, Any]:
    spec_raw = read_regular_bytes_safe(repo_root, "receipts/v6_silisphere/silisphere_v2_spec.json")
    spec = parse_json_strict(spec_raw, "silisphere_v2_spec.json")
    require_ok(spec.get("schema") == SCHEMA_SPEC, "SPEC_BAD_SCHEMA", str(spec.get("schema")))
    spec_sha = hashlib.sha256(spec_raw).hexdigest()

    ptxas = parse_json_strict(
        read_regular_bytes_safe(repo_root, "receipts/v6_silisphere/ptxas_zero_spill_receipt.json"),
        "ptxas_zero_spill_receipt.json",
    )
    require_ok(ptxas.get("schema") == SCHEMA_PTXAS, "PTXAS_BAD_SCHEMA", str(ptxas.get("schema")))
    require_ok(ptxas.get("zero_spill_verified") is True, "PTXAS_ZERO_SPILL_FALSE", "zero_spill_verified")
    for k in ("bench", "obj", "so"):
        t = ptxas.get(k, {})
        require_ok(t.get("pass") is True, "PTXAS_TARGET_FAIL", k)
        require_ok(int(t.get("ptx_entries", 0)) == 17 and int(t.get("cuobj_entries", 0)) == 17, "PTXAS_COUNT", k)
        require_ok(int(t.get("cuobj_max_reg", 999)) <= 40, "PTXAS_REG_CAP", k)
        require_ok(int(t.get("max_spill_bytes", -1)) == 0 and int(t.get("ldl_stl", -1)) == 0, "PTXAS_SPILL", k)
    te = ptxas.get("train_ext", {})
    require_ok(te.get("pass") is True and int(te.get("ptx_entries", 0)) == 4 and int(te.get("cuobj_max_reg", 999)) <= 128, "PTXAS_TRAIN_EXT", str(te))

    verdict = parse_json_strict(
        read_regular_bytes_safe(repo_root, "receipts/v6_silisphere/silisphere_v2_verdict.json"),
        "silisphere_v2_verdict.json",
    )
    require_ok(verdict.get("schema") == SCHEMA_VERDICT, "VERDICT_BAD_SCHEMA", str(verdict.get("schema")))
    require_ok(verdict.get("spec_sha256") == spec_sha, "VERDICT_SPEC_SHA_MISMATCH", str(verdict.get("spec_sha256")))
    require_ok(verdict.get("energy_power_status") == ENERGY_POLICY_STATUS, "VERDICT_ENERGY_TAG", str(verdict.get("energy_power_status")))
    require_ok(verdict.get("energy_disclaimer") == EXPECTED_DISCLAIMER, "VERDICT_DISCLAIMER", "mismatch")

    gates = verdict.get("gates", {})
    require_ok(gates.get("gate_1_quality_ortho_and_v3_v6_cosine") is True, "GATE1_FAIL", str(gates))
    require_ok(gates.get("gate_2_parity_secded_iris_and_sass") is True, "GATE2_FAIL", str(gates))
    require_ok(gates.get("gate_3_woodbury_and_b16_imma_speedup") is True, "GATE3_FAIL", str(gates))
    require_ok(gates.get("gate_4_throughput_vram_and_100hz_nvml") is False, "GATE4_HONEST_FALSE", str(gates))
    require_ok(gates.get("gate_5_hygiene_r5_staging_and_dryrun") is True, "GATE5_FAIL", str(gates))
    require_ok(verdict.get("overall_pass") is False and verdict.get("decision") == "KILL_FALSIFIED", "HONEST_OVERALL_FAIL", str(verdict.get("decision")))

    hf_rcpt = parse_json_strict(
        read_regular_bytes_safe(repo_root, "receipts/v6_silisphere/verification_receipt.json"),
        "verification_receipt.json",
    )
    outer_rcpt = parse_json_strict(
        read_regular_bytes_safe(repo_root, "receipts/v6_silisphere/silisphere_verification_receipt.json"),
        "silisphere_verification_receipt.json",
    )
    require_ok(hf_rcpt.get("schema") == SCHEMA_HF_RECEIPT, "HF_RECEIPT_SCHEMA", str(hf_rcpt.get("schema")))
    require_ok(outer_rcpt.get("schema") == SCHEMA_OUTER_RECEIPT, "OUTER_RECEIPT_SCHEMA", str(outer_rcpt.get("schema")))
    require_ok(hf_rcpt.get("overall_pass") is False and hf_rcpt.get("status") == "FAIL", "HF_RECEIPT_HONEST_FAIL", str(hf_rcpt.get("status")))
    fmap = outer_rcpt.get("file_sha256", {})
    require_ok("config.json" in fmap and "SHA256SUMS" in fmap, "OUTER_FILE_MAP", "missing required entries")

    for py_rel in ("cuda/v6_silisphere/modeling_silisphere_v2.py", "cuda/v6_silisphere/run_silisphere2_inference.py"):
        py_txt = read_regular_bytes_safe(repo_root, py_rel).decode("utf-8")
        tree = ast.parse(py_txt, filename=py_rel)
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        require_ok(not asserts, "BARE_ASSERT_FORBIDDEN", f"{py_rel}: {asserts}")

    return {
        "spec_sha256": spec_sha,
        "ptxas_inference_kernels": 17,
        "ptxas_train_ext_kernels": 4,
        "ptxas_max_reg": 40,
        "gates_passed": 4,
        "gates_total": 5,
        "overall_pass": False,
        "decision": verdict["decision"],
    }


def audit_sass_dir(build_dir: Path) -> Dict[str, Any]:
    targets = [
        ("bench", build_dir / "ptxas_bench.log", build_dir / "bench_res.txt", build_dir / "bench.sass", 40),
        ("obj", build_dir / "ptxas_obj.log", build_dir / "obj_res.txt", build_dir / "obj.sass", 40),
        ("so", build_dir / "ptxas_so.log", build_dir / "so_res.txt", build_dir / "so.sass", 40),
        ("train_ext", build_dir / "ptxas_train.log", build_dir / "train_res.txt", build_dir / "train.sass", 128),
    ]
    summary: Dict[str, Any] = {}
    for label, ptx_p, res_p, sa_p, reg_cap in targets:
        ptx = ptx_p.read_text(encoding="utf-8")
        p_regs = [int(m.group(1)) for m in re.finditer(r"Used\s+(\d+)\s+registers", ptx)]
        p_st = list(re.finditer(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads", ptx))
        res = res_p.read_text(encoding="utf-8")
        r_regs = [int(m.group(1)) for m in re.finditer(r"REG:(\d+)", res)]
        r_st = [int(m.group(1)) for m in re.finditer(r"STACK:(\d+)", res)]
        r_loc = [int(m.group(1)) for m in re.finditer(r"LOCAL:(\d+)", res)]
        sass = sa_p.read_text(encoding="utf-8")
        ldl = len(re.findall(r"\b(?:LDL|STL)(?:\.[A-Z0-9]+)?\b", sass))
        ptx_ok = bool(p_regs) and len(p_st) == len(p_regs) and max(p_regs, default=999) <= reg_cap and all(int(m.group(i)) == 0 for m in p_st for i in (1, 2, 3))
        res_ok = bool(r_regs) and len(r_st) == len(r_regs) and len(r_loc) == len(r_regs) and max(r_regs, default=999) <= reg_cap and max(r_st, default=-1) == 0 and max(r_loc, default=-1) == 0
        t_ok = ptx_ok and res_ok and ldl == 0
        require_ok(t_ok, "SASS_AUDIT_FAIL", label)
        summary[label] = {
            "ptx_entries": len(p_regs),
            "cuobj_entries": len(r_regs),
            "ptx_max_reg": max(p_regs, default=-1),
            "cuobj_max_reg": max(r_regs, default=-1),
            "max_reg_cap": reg_cap,
            "max_stack_bytes": max(r_st, default=-1),
            "max_local_bytes": max(r_loc, default=-1),
            "ldl_stl": ldl,
            "pass": t_ok,
        }
    (build_dir / "sass_audit.json").write_bytes(_canonical_json_bytes(summary))
    return summary


def run_all_checks(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    qh = prove_had16_3_d_h16_exact_q(D16_SIGN_MASK)
    qq = prove_two_sided_quat_hopf_exact_q()
    qm = prove_mesanet_2dca_exact_q()
    qi = prove_h2_h256_bent4_260_exact_q()
    qs = prove_secded72_exact_q()
    rc = verify_receipts(repo_root)
    return {
        "schema": "silisphere.v6.verify_check.v1",
        "passed": True,
        "had16_3_d_h16": qh,
        "two_sided_quat_hopf": qq,
        "mesanet_2dca": qm,
        "h2_h256_bent4": qi,
        "secded72": qs,
        "receipts": rc,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SiliSphere-2.0 (HoloSphere-V6 15M) CPU Verifier")
    parser.add_argument("--check", action="store_true", help="Verify pure-Q algebra and committed V6 receipts")
    parser.add_argument("--audit-sass-dir", type=Path, default=None, help="Verify compiled SASS outputs in build dir")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.audit_sass_dir is not None:
        out = audit_sass_dir(args.audit_sass_dir)
    else:
        out = run_all_checks(REPO_ROOT)
    if args.json:
        sys.stdout.write(json.dumps(out, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
