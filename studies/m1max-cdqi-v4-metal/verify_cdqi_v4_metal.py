#!/usr/bin/env python3
"""Pure-stdlib offline exact-math, hardware-data, README-parity, and hygiene verifier
for cdqi_v4_metal (Moissanite-Labs/holosphere#31 live Apple M1 Max Metal study).

Runs identically across -I -B, -I -O -B, and -I -B -W error with zero PyTorch
dependency. Supports --fault-test to prove semantic corruptions are caught.
"""

from __future__ import annotations

import ast
import csv
import fractions
import hashlib
import json
import math
import re
import shutil
import struct
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

EXPECTED_STUDY_FILES = frozenset({
    "Makefile",
    "README.md",
    "SHA256SUMS",
    "r4.sh",
    "verify_cdqi_v4_metal.py",
    "src/cdqi_v4_metal.mm",
    "src/run_cdqi_v4_metal_study.py",
    "data/cdqi_v4_checkpoints.json",
    "data/cdqi_v4_w4_metal_recall.csv",
    "data/cdqi_v4_sparse_pruning_metal.csv",
    "data/cdqi_v4_long_ctx_crossover.csv",
})
FORBIDDEN_WEIGHT_EXTS = frozenset({".pt", ".pth", ".safetensors", ".bin", ".gguf", ".ckpt"})

SPARSE_MODES: Tuple[Tuple[str, str], ...] = (
    ("key_id_bucket", "<=16"),
    ("pca_group_max16", "<=16"),
    ("time_order_bc16", "<=16"),
    ("key_id_bucket_max5", "<=5"),
    ("pca_group_max5", "<=5"),
    ("time_order_bc4", "<=4"),
)
SPARSE_MODE_NAMES = frozenset(m for m, _ in SPARSE_MODES)

EXPECTED_XO_KEYS = frozenset({
    (1024, "dense_bf16_csot"),
    (1024, "v6_keyid_bc32"),
    (1024, "v6_pca_bc16"),
    (1024, "v6_highsparse_bc32"),
    (4096, "dense_bf16_csot"),
    (4096, "v6_keyid_bc32"),
    (4096, "v6_pca_bc16"),
    (4096, "v6_highsparse_bc32"),
    (16384, "dense_bf16_csot"),
    (16384, "v6_keyid_bc32"),
    (16384, "v6_pca_bc16"),
    (16384, "v6_highsparse_bc32"),
    (16384, "v6_markov_null_bc32"),
    (32768, "dense_bf16_csot"),
    (32768, "v6_keyid_bc32"),
    (32768, "v6_pca_bc16"),
    (32768, "v6_highsparse_bc32"),
    (65536, "dense_bf16_csot"),
    (65536, "v6_keyid_bc32"),
    (65536, "v6_pca_bc16"),
    (65536, "v6_highsparse_bc32"),
    (65536, "v6_markov_null_bc32"),
})


def f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_from_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u))[0]


def f32_nextafter_inf(x: float) -> float:
    u = f32_bits(x)
    if x < 0.0:
        u -= 1
    elif x == 0.0:
        u = 1
    elif (u & 0x7F800000) != 0x7F800000:
        u += 1
    return f32_from_bits(u)


def fp32_scale_ceil_127_exact(amax: fractions.Fraction) -> fractions.Fraction:
    floor_s = math.ldexp(1.0, -120)
    s = f32_round(max(float(amax) / 127.0, floor_s))
    for _ in range(8):
        if 127 * fractions.Fraction.from_float(s) >= amax:
            return fractions.Fraction.from_float(s)
        s = f32_nextafter_inf(s)
    return fractions.Fraction.from_float(s)


def build_exact_sylvester_h64() -> List[List[fractions.Fraction]]:
    h = [[fractions.Fraction(1, 1)]]
    for _ in range(6):
        top = [r + r for r in h]
        bot = [r + [-v for v in r] for r in h]
        h = top + bot
    inv8 = fractions.Fraction(1, 8)
    return [[v * inv8 for v in r] for r in h]


def fwht64_exact_q(vec: List[fractions.Fraction]) -> List[fractions.Fraction]:
    x = list(vec)
    s = 1
    while s < 64:
        for i in range(0, 64, 2 * s):
            for j in range(s):
                a, b = x[i + j], x[i + j + s]
                x[i + j] = a + b
                x[i + j + s] = a - b
        s <<= 1
    inv8 = fractions.Fraction(1, 8)
    return [v * inv8 for v in x]


def find_nonfinite_json_paths(obj: object, prefix: str = "$") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{prefix}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(find_nonfinite_json_paths(v, f"{prefix}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(find_nonfinite_json_paths(v, f"{prefix}[{i}]"))
    return bad


def parse_markdown_tables(text: str) -> List[List[str]]:
    """Extract data rows of every markdown table in README.md (skipping fenced code)."""
    tables: List[List[str]] = []
    cur: List[str] = []
    in_fence = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            in_fence = not in_fence
            if cur:
                tables.append(cur[2:] if len(cur) >= 2 else [])
                cur = []
            continue
        if in_fence:
            continue
        if line.startswith("|") and line.endswith("|"):
            cur.append(line)
        else:
            if cur:
                tables.append(cur[2:] if len(cur) >= 2 else [])
                cur = []
    if cur:
        tables.append(cur[2:] if len(cur) >= 2 else [])
    return tables


def run_verification(root_dir: Path) -> Tuple[int, Dict[str, object]]:
    data_dir = root_dir / "data"
    errors: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # ---------------- Part E: Exact Rational Math & Packing ----------------
    h64 = build_exact_sylvester_h64()
    h64_sym_mismatches = 0
    h64_inv_mismatches = 0
    for i in range(64):
        for j in range(64):
            if h64[i][j] != h64[j][i]:
                h64_sym_mismatches += 1
            dot = sum(h64[i][k] * h64[k][j] for k in range(64))
            exp = fractions.Fraction(1, 1) if i == j else fractions.Fraction(0, 1)
            if dot != exp:
                h64_inv_mismatches += 1
    check(h64_sym_mismatches == 0, f"H64 symmetry mismatches: {h64_sym_mismatches}")
    check(h64_inv_mismatches == 0, f"H64 involution mismatches: {h64_inv_mismatches}")

    probe_v = [fractions.Fraction((i * 17 - 31) % 23, 7) for i in range(64)]
    mv_ref = [sum(h64[i][j] * probe_v[j] for j in range(64)) for i in range(64)]
    bfly = fwht64_exact_q(probe_v)
    fwht_mismatches = sum(1 for a, b in zip(mv_ref, bfly) if a != b)
    check(fwht_mismatches == 0, f"FWHT64 butterfly mismatches: {fwht_mismatches}")

    # Exhaustive [-7, +7] x [-7, +7] split-half nibble packing check (225 pairs, zero -8)
    nibble_mismatches = 0
    for q0 in range(-7, 8):
        for q1 in range(-7, 8):
            packed = ((q0 + 7) & 0xF) | (((q1 + 7) & 0xF) << 4)
            u0 = (packed & 0xF) - 7
            u1 = ((packed >> 4) & 0xF) - 7
            if u0 != q0 or u1 != q1 or u0 < -7 or u1 < -7 or u0 > 7 or u1 > 7:
                nibble_mismatches += 1
    check(nibble_mismatches == 0, f"nibble packing mismatches: {nibble_mismatches}")

    # Exhaustive 65,536-entry uint16 signed int8 BMinMax equivalence check
    bminmax_mismatches = 0
    for u in range(65536):
        lo_xor = ((u & 255) ^ 128) - 128
        hi_xor = (((u >> 8) & 255) ^ 128) - 128
        lo_s8, hi_s8 = struct.unpack("<bb", struct.pack("<H", u))
        if lo_xor != lo_s8 or hi_xor != hi_s8:
            bminmax_mismatches += 1
    check(bminmax_mismatches == 0, f"BMinMax int8 mismatches: {bminmax_mismatches}")

    # Exact rational 127 * bs >= amax + amax = 1 witness (0x3c010204 rejected, 0x3c010205 chosen)
    bad_bs_exact = 127 * fractions.Fraction.from_float(f32_from_bits(0x3C010204))
    check(bad_bs_exact < fractions.Fraction(1), "expected 127 * 0x3c010204 < 1")
    bs_one = fp32_scale_ceil_127_exact(fractions.Fraction(1))
    bs_one_bits = f32_bits(float(bs_one))
    check(bs_one_bits == 0x3C010205, f"expected 0x3c010205 for amax=1, got 0x{bs_one_bits:08x}")
    scale_ceil_fails = 0
    for k in range(1, 257):
        amax = fractions.Fraction(k * 10007, 10000)
        bs = fp32_scale_ceil_127_exact(amax)
        if 127 * bs < amax:
            scale_ceil_fails += 1
    check(scale_ceil_fails == 0, f"exact rational fp32_scale_ceil_127 failures: {scale_ceil_fails}")

    # Exact Apple7 exp2 step > 129*2^-23 and overflow guard check
    check(math.ldexp(1.0, -15) > 129.0 * math.ldexp(1.0, -23), "exp2 step <= 129*2^-23")
    flt_max = f32_from_bits(0x7F7FFFFF)
    check(2.0 * 32.0 * math.ldexp(1.0, 127) >= flt_max, "overflow guard failed")

    # Exact Fraction CSOT + Sink Markov-null witness (0 kept clusters -> y_rec)
    sink_q = fractions.Fraction(12, 1)
    margin_q = fractions.Fraction(13, 2)  # 6.5
    ub_c0 = fractions.Fraction(24, 1) * fractions.Fraction(1, 10)  # 2.4 < 12 - 6.5 = 5.5
    ub_c1 = fractions.Fraction(24, 1) * fractions.Fraction(1, 2) - fractions.Fraction(12, 1)  # 0 < 5.5
    markov_kept = sum(1 for u_c in (ub_c0, ub_c1) if u_c >= sink_q - margin_q)
    check(markov_kept == 0, f"Markov null witness kept {markov_kept} clusters")

    # ---------------- Part I.1: Checkpoints JSON ----------------
    ck_path = data_dir / "cdqi_v4_checkpoints.json"
    check(ck_path.exists(), "missing data/cdqi_v4_checkpoints.json")
    ck_doc = json.loads(ck_path.read_text(encoding="utf-8"))
    nonfinite_json = find_nonfinite_json_paths(ck_doc)
    check(len(nonfinite_json) == 0, f"non-finite values in checkpoints JSON: {nonfinite_json}")

    ckpts = ck_doc.get("checkpoints", [])
    check(len(ckpts) == 9, f"expected 9 checkpoints, got {len(ckpts)}")
    check(int(ck_doc.get("total_checkpoints", -1)) == 9, "total_checkpoints != 9")
    wy_err = float(ck_doc.get("wy_prewrite_fp32_max_err", 1.0))
    check(math.isfinite(wy_err) and 0.0 <= wy_err < 2e-6, f"wy_prewrite_fp32_max_err={wy_err}")
    shuf_col = int(ck_doc.get("shuffled_target_collisions", -1))
    shuf_tot = int(ck_doc.get("shuffled_target_total", -1))
    check(shuf_tot == 864 and shuf_col == 43, f"unexpected shuffled collisions {shuf_col}/{shuf_tot}")
    renv = ck_doc.get("runtime_env", {})
    check(bool(renv.get("python_version")) and bool(renv.get("torch_version")), "missing runtime_env versions")
    check(int(renv.get("torch_num_threads", 0)) == 1 and bool(renv.get("deterministic_algorithms")), "non-det env")

    seen_cids = set()
    hex64_re = re.compile(r"^[0-9a-f]{64}$")
    for c in ckpts:
        cid = str(c.get("checkpoint_id", ""))
        seen_cids.add(cid)
        check(int(c.get("params", 0)) == 45958, f"{cid}: params != 45958")
        ftl = float(c.get("final_train_loss", -1.0))
        check(math.isfinite(ftl) and 0.0 < ftl < 1.0, f"{cid}: bad final_train_loss={ftl}")
        check(float(c.get("causal_leak", 1.0)) == 0.0, f"{cid}: causal_leak != 0")
        check(hex64_re.match(str(c.get("weights_sha256", ""))) is not None, f"{cid}: bad weights_sha256")
        check(int(c.get("q15_16_rows_certified", 0)) == 612, f"{cid}: q15_16_rows_certified != 612")
        wb = float(c.get("q15_16_worst_row_bound", 0.0))
        hd = float(c.get("q15_16_headroom_x", 0.0))
        check(math.isfinite(wb) and 0.0 < wb < 100.0, f"{cid}: bad worst_row_bound={wb}")
        check(math.isfinite(hd) and abs(hd - 32767.0 / wb) <= 0.05, f"{cid}: headroom mismatch {hd} vs {32767.0/wb:.2f}")
        check(int(c.get("linear_fp32_bytes", 0)) == 173056, f"{cid}: linear_fp32_bytes != 173056")
        check(int(c.get("linear_q4_packed_bytes", 0)) == 24336, f"{cid}: linear_q4_packed_bytes != 24336")
        check(int(c.get("w4_h64_min_code", -9)) >= -7 and int(c.get("w4_h64_max_code", 9)) <= 7, f"{cid}: bad codes")
        eh = float(c.get("layer_parity_max_err_w4_h64", 1.0))
        ep = float(c.get("layer_parity_max_err_w4_plain", 1.0))
        check(math.isfinite(eh) and 0.0 < eh < 5e-5, f"{cid}: layer_parity_max_err_w4_h64={eh}")
        check(math.isfinite(ep) and 0.0 < ep < 5e-5, f"{cid}: layer_parity_max_err_w4_plain={ep}")
    check(len(seen_cids) == 9, "duplicate checkpoint_ids")

    # ---------------- Part I.2: W4-H64 vs Plain W4 Recall CSV ----------------
    w4_path = data_dir / "cdqi_v4_w4_metal_recall.csv"
    check(w4_path.exists(), "missing data/cdqi_v4_w4_metal_recall.csv")
    with w4_path.open("r", encoding="utf-8", newline="") as f:
        w4_rows = list(csv.DictReader(f))
    check(len(w4_rows) == 189, f"expected 189 W4 rows, got {len(w4_rows)}")

    w4_agg: Dict[Tuple[int, int, str], List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    total_w4_evals = 0
    for idx, r in enumerate(w4_rows, 1):
        for k, v in r.items():
            if k in ("checkpoint_id", "precision_mode"):
                continue
            check(math.isfinite(float(v)), f"w4 row {idx} non-finite {k}={v}")
        check(r["checkpoint_id"] in seen_cids, f"w4 row {idx} unknown ckpt")
        b_sz = int(r["B"])
        corr = int(r["correct"])
        am = int(r["cpu_argmax_match"])
        t_len = int(r["T"])
        isn = int(r["is_shuffled_null"])
        check(b_sz == (96 if isn else 64), f"w4 row {idx} unexpected B={b_sz}")
        check(0 <= corr <= b_sz, f"w4 row {idx} corr out of range")
        check(abs(float(r["acc_pct"]) - round(100.0 * corr / b_sz, 2)) <= 0.01, f"w4 row {idx} acc_pct mismatch")
        check(am == b_sz, f"w4 row {idx} cpu_argmax_match={am} != {b_sz}")
        check(abs(float(r["cpu_argmax_match_pct"]) - 100.0) <= 0.01, f"w4 row {idx} argmax_pct != 100")
        me = float(r["logit_max_abs_err_vs_cpu"])
        re_v = float(r["logit_rms_err_vs_cpu"])
        check(0.0 <= re_v <= me <= 1e-3, f"w4 row {idx} logit err out of range {re_v}/{me}")
        if isn == 1:
            check(float(r["acc_pct"]) <= 15.0, f"w4 row {idx} shuffled null too high: {r['acc_pct']}")
        total_w4_evals += b_sz
        a = w4_agg[(isn, t_len, r["precision_mode"])]
        a[0] += corr
        a[1] += b_sz
        a[2] += am
        a[3] = max(a[3], me)
    check(total_w4_evals == 12960, f"expected 12960 total W4 evals, got {total_w4_evals}")

    # ---------------- Part I.3: 6-Mode Matched-Cap Sparse Pruning CSV ----------------
    sp_path = data_dir / "cdqi_v4_sparse_pruning_metal.csv"
    check(sp_path.exists(), "missing data/cdqi_v4_sparse_pruning_metal.csv")
    with sp_path.open("r", encoding="utf-8", newline="") as f:
        sp_rows = list(csv.DictReader(f))
    check(len(sp_rows) == 216, f"expected 216 sparse rows, got {len(sp_rows)}")

    sp_agg: Dict[Tuple[int, float, str], List[float]] = defaultdict(
        lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    sp_keys_seen = set()
    max_sp_out_err = 0.0
    for idx, r in enumerate(sp_rows, 1):
        for k, v in r.items():
            if k in ("checkpoint_id", "grouping"):
                continue
            check(math.isfinite(float(v)), f"sparse row {idx} non-finite {k}={v}")
        cid = r["checkpoint_id"]
        grp = r["grouping"]
        check(cid in seen_cids, f"sparse row {idx} unknown ckpt")
        check(grp in SPARSE_MODE_NAMES, f"sparse row {idx} unknown grouping {grp}")
        t_len = int(r["T"])
        b_sz = int(r["B"])
        mrg = float(r["margin"])
        sp_keys_seen.add((cid, t_len, mrg, grp))
        tc = int(r["total_clusters"])
        kc = int(r["kept_clusters"])
        te = int(r["total_entries"])
        ke = int(r["kept_entries"])
        check(b_sz == 48 and t_len in (256, 512) and mrg in (6.5, 8.0), f"sparse row {idx} bad shape/margin")
        check(te == b_sz * 4 * (t_len - 1), f"sparse row {idx} total_entries mismatch")
        check(0 <= kc <= tc and tc > 0, f"sparse row {idx} bad cluster counts")
        check(0 <= ke <= te, f"sparse row {idx} bad entry counts")
        exp_clp = 100.0 * (1.0 - kc / tc)
        exp_ens = 100.0 * (1.0 - ke / te)
        exp_bp = 100.0 * (tc * 48.0 + ke * 64.0) / (te * 64.0)
        check(abs(float(r["clusters_pruned_pct"]) - exp_clp) <= 0.02, f"sparse row {idx} clusters_pruned_pct mismatch")
        check(abs(float(r["entries_skipped_pct"]) - exp_ens) <= 0.02, f"sparse row {idx} entries_skipped_pct mismatch")
        check(abs(float(r["bytes_read_pct_of_dense"]) - exp_bp) <= 0.02, f"sparse row {idx} bytes_read_pct mismatch")
        check(float(r["top_head_clusters_pruned_pct"]) >= float(r["clusters_pruned_pct"]) - 0.05,
              f"sparse row {idx} top_head < mean")
        check(float(r["build_us_per_decode"]) > 0.0, f"sparse row {idx} build_us <= 0")
        dc = int(r["dense_correct"])
        sc = int(r["sparse_correct"])
        check(abs(float(r["dense_acc_pct"]) - round(100.0 * dc / b_sz, 2)) <= 0.01, f"sparse row {idx} dense_acc mismatch")
        check(abs(float(r["sparse_acc_pct"]) - round(100.0 * sc / b_sz, 2)) <= 0.01, f"sparse row {idx} sparse_acc mismatch")
        check(int(r["bound_violations"]) == 0, f"sparse row {idx} bound_violations != 0")
        f16_body = int(r["fp16_body_fp32_ub_violations"])
        f16_ub = int(r["fp16_ub_cast_violations"])
        check(f16_body == 0, f"sparse row {idx} fp16_body_fp32_ub_violations={f16_body} != 0")
        check(f16_ub >= 0, f"sparse row {idx} negative fp16_ub_cast_violations")
        err_o = float(r["max_out_err_vs_fp64"])
        check(0.0 < err_o <= 1e-4, f"sparse row {idx} max_out_err_vs_fp64={err_o}")
        max_sp_out_err = max(max_sp_out_err, err_o)

        a = sp_agg[(t_len, mrg, grp)]
        a[0] += tc; a[1] += kc; a[2] += te; a[3] += ke
        a[4] += dc; a[5] += sc; a[6] += b_sz; a[7] += int(r["bound_violations"])
        a[8] += float(r["build_us_per_decode"])
        a[9] += float(r["top_head_clusters_pruned_pct"])
        a[10] += f16_body
        a[11] += f16_ub
    check(len(sp_keys_seen) == 216, f"expected 216 unique sparse keys, got {len(sp_keys_seen)}")

    def sp_en(t_len: int, mrg: float, grp: str) -> float:
        a = sp_agg[(t_len, mrg, grp)]
        return 100.0 * (1.0 - a[3] / a[2])

    def sp_bp(t_len: int, mrg: float, grp: str) -> float:
        a = sp_agg[(t_len, mrg, grp)]
        return 100.0 * (a[0] * 48.0 + a[3] * 64.0) / (a[2] * 64.0)

    def sp_bld(t_len: int, mrg: float, grp: str) -> float:
        return sp_agg[(t_len, mrg, grp)][8] / 9.0

    def sp_acc(t_len: int, mrg: float, grp: str) -> float:
        a = sp_agg[(t_len, mrg, grp)]
        return 100.0 * a[5] / a[6]

    # Matched-cap structural checks at m = 6.5
    for t_len in (256, 512):
        check(sp_en(t_len, 6.5, "time_order_bc16") < 1.0, f"T={t_len} time_order_bc16 unexpectedly high")
        check(sp_en(t_len, 6.5, "key_id_bucket") > sp_en(t_len, 6.5, "pca_group_max16"),
              f"T={t_len} cap<=16 key_id <= pca")
        check(sp_bp(t_len, 6.5, "pca_group_max5") < sp_bp(t_len, 6.5, "key_id_bucket_max5"),
              f"T={t_len} cap<=5 pca bytes >= key_id bytes")
    check(sp_en(256, 6.5, "key_id_bucket_max5") > sp_en(256, 6.5, "pca_group_max5"),
          "T=256 cap<=5 key_id_bucket_max5 <= pca_group_max5")
    check(sp_en(512, 6.5, "pca_group_max5") > sp_en(512, 6.5, "key_id_bucket_max5"),
          "T=512 cap<=5 pca_group_max5 <= key_id_bucket_max5")

    tot_fp16_body = sum(int(r["fp16_body_fp32_ub_violations"]) for r in sp_rows)
    tot_fp16_ub_m65 = sum(int(r["fp16_ub_cast_violations"]) for r in sp_rows if float(r["margin"]) == 6.5)
    tot_fp16_ub_m80 = sum(int(r["fp16_ub_cast_violations"]) for r in sp_rows if float(r["margin"]) == 8.0)
    tot_fp16_ub_m65_256 = sum(
        int(r["fp16_ub_cast_violations"]) for r in sp_rows if float(r["margin"]) == 6.5 and int(r["T"]) == 256
    )
    tot_fp16_ub_m65_512 = sum(
        int(r["fp16_ub_cast_violations"]) for r in sp_rows if float(r["margin"]) == 6.5 and int(r["T"]) == 512
    )
    tot_fp16_ub_all = tot_fp16_ub_m65 + tot_fp16_ub_m80
    check(tot_fp16_body == 0, f"expected 0 fp16_body_fp32_ub violations, got {tot_fp16_body}")
    check(tot_fp16_ub_m65 > 0 and tot_fp16_ub_m65 == tot_fp16_ub_m80,
          f"unexpected fp16_ub_cast margin mismatch {tot_fp16_ub_m65} vs {tot_fp16_ub_m80}")

    # ---------------- Part I.4: Long-Context Crossover CSV ----------------
    xo_path = data_dir / "cdqi_v4_long_ctx_crossover.csv"
    check(xo_path.exists(), "missing data/cdqi_v4_long_ctx_crossover.csv")
    with xo_path.open("r", encoding="utf-8", newline="") as f:
        xo_rows = list(csv.DictReader(f))
    check(len(xo_rows) == 22, f"expected 22 crossover rows, got {len(xo_rows)}")

    xo_by_na: Dict[Tuple[int, str], Dict[str, str]] = {}
    dense_xo: Dict[int, float] = {}
    for r in xo_rows:
        key = (int(r["N"]), r["arm"])
        xo_by_na[key] = r
        if r["arm"] == "dense_bf16_csot":
            dense_xo[int(r["N"])] = float(r["e2e_gpu_us"])
    check(set(xo_by_na.keys()) == EXPECTED_XO_KEYS, "crossover (N, arm) set mismatch")
    check(len(dense_xo) == 5, f"expected 5 dense crossover baselines, got {len(dense_xo)}")

    xo_p6 = 0
    xo_fb = 0
    xo_mhz_vals: List[float] = []
    for idx, r in enumerate(xo_rows, 1):
        for k, v in r.items():
            if k == "arm":
                continue
            check(math.isfinite(float(v)), f"xover row {idx} non-finite {k}={v}")
        n_tok = int(r["N"])
        h_cnt = int(r["H"])
        dh_v = int(r["dh"])
        arm = r["arm"]
        check(h_cnt == 4 and dh_v == 128, f"xover row {idx} bad H/dh")
        p6 = int(r["gpuph_p6_locked"])
        fb = int(r["smc_fallback"])
        mhz = float(r["gpuph_weighted_mhz"])
        xo_mhz_vals.append(mhz)
        xo_p6 += p6
        xo_fb += fb
        check(p6 == 1, f"xover row {idx} P6={p6}")
        check(1250.0 <= mhz <= 1350.0, f"xover row {idx} gpuph_weighted_mhz={mhz} incompatible with P6=1")
        check(fb == 0, f"xover row {idx} smc_fallback={fb}")
        check(int(r["cert_violations"]) == 0, f"xover row {idx} cert_violations != 0")

        slc = float(r["group13_slc_hit_rate"])
        check(0.0 <= slc <= 1.0, f"xover row {idx} group13_slc_hit_rate={slc} out of [0, 1]")

        mb = int(r["meta_bytes_per_cluster"])
        check(mb == (0 if arm == "dense_bf16_csot" else 272), f"xover row {idx} bad meta_bytes={mb}")
        tc = int(r["total_clusters"])
        kc = int(r["kept_clusters"])
        te = int(r["total_entries"])
        ke = int(r["kept_entries"])
        check(te == 4 * n_tok and 0 <= kc <= tc and 0 <= ke <= te, f"xover row {idx} bad counts")
        check(abs(float(r["clusters_pruned_pct"]) - 100.0 * (1.0 - kc / tc)) <= 0.02, f"xover row {idx} cl_prn mismatch")
        check(abs(float(r["entries_skipped_pct"]) - 100.0 * (1.0 - ke / te)) <= 0.02, f"xover row {idx} ent_skip mismatch")
        if arm == "v6_markov_null_bc32":
            check(kc == 0 and ke == 0 and float(r["entries_skipped_pct"]) == 100.0, f"xover row {idx} markov not 100%")
        pb = float(r["pca_build_ms"])
        if arm == "v6_pca_bc16":
            check(pb > 0.0, f"xover row {idx} pca_build_ms <= 0")
        else:
            check(pb == 0.0, f"xover row {idx} non-zero pca_build_ms on {arm}")

        g_us = float(r["e2e_gpu_us"])
        mn_us = float(r["e2e_min_us"])
        p95_us = float(r["e2e_p95_us"])
        eg_us = float(r["eager_inclusive_us"])
        check(0.0 < mn_us <= g_us <= p95_us, f"xover row {idx} timing order bad")
        check(g_us <= eg_us <= max(g_us * 10.0, g_us + 500.0), f"xover row {idx} eager_us={eg_us} out of range")
        s_sum = float(r["screen_us"]) + float(r["compact_us"]) + float(r["gather_us"]) + float(r["reduce_us"])
        check(abs(s_sum - float(r["stage_sum_us"])) <= 0.05, f"xover row {idx} stage_sum_us mismatch")
        check(abs(float(r["speedup_vs_dense_bf16"]) - dense_xo[n_tok] / g_us) <= 0.02, f"xover row {idx} speedup mismatch")

        phpc = float(r["smc_phpc_w"])
        pmvr = float(r["smc_pmvr_w"])
        soc_w = float(r["smc_soc_compute_w"])
        check(phpc > 0.0 and pmvr > 0.0 and abs((phpc + pmvr) - soc_w) <= 0.05, f"xover row {idx} PHPC+PMVR mismatch")
        gpu_mj = float(r["gpu_mj_per_decode"])
        soc_mj = float(r["e2e_soc_mj_per_decode"])
        check(gpu_mj > 0.0 and abs(soc_w * g_us * 1e-3 - soc_mj) <= 0.05, f"xover row {idx} soc_mj mismatch")
        check(soc_mj >= gpu_mj, f"xover row {idx} soc_mj < gpu_mj")
        check(abs(float(r["gpu_tok_per_joule"]) - 1000.0 / gpu_mj) <= 0.2, f"xover row {idx} gpu_tpj mismatch")
        check(abs(float(r["e2e_soc_tok_per_joule"]) - 1000.0 / soc_mj) <= 0.2, f"xover row {idx} soc_tpj mismatch")

        ek = float(r["linf_vs_stored_kept_fp64"])
        bk = float(r["stored_kept_bound_ftz"])
        check(0.0 <= ek <= bk < 1.0, f"xover row {idx} err/bound {ek}/{bk} out of range")
        if arm != "v6_markov_null_bc32":
            check(ek > 0.0, f"xover row {idx} unexpected exact zero err on non-null arm")

    # Physical 48 MB SLC cliff invariants on M1 Max
    check(float(xo_by_na[(1024, "dense_bf16_csot")]["group13_slc_hit_rate"]) > 0.80, "1K dense SLC <= 0.80")
    check(float(xo_by_na[(4096, "dense_bf16_csot")]["group13_slc_hit_rate"]) > 0.80, "4K dense SLC <= 0.80")
    check(0.40 < float(xo_by_na[(16384, "dense_bf16_csot")]["group13_slc_hit_rate"]) < 0.85, "16K dense SLC out of range")
    check(float(xo_by_na[(32768, "dense_bf16_csot")]["group13_slc_hit_rate"]) < 0.10, "32K dense SLC >= 0.10")
    check(float(xo_by_na[(65536, "dense_bf16_csot")]["group13_slc_hit_rate"]) < 0.05, "64K dense SLC >= 0.05")
    for arm64 in ("v6_keyid_bc32", "v6_highsparse_bc32", "v6_markov_null_bc32"):
        check(float(xo_by_na[(65536, arm64)]["group13_slc_hit_rate"]) > 0.75, f"64K {arm64} SLC <= 0.75")
    check(float(xo_by_na[(65536, "v6_pca_bc16")]["group13_slc_hit_rate"]) > 0.50, "64K v6_pca_bc16 SLC <= 0.50")

    # ---------------- Exact Whole-Table & Exhaustive Prose README.md Parity ----------------
    readme_text = (root_dir / "README.md").read_text(encoding="utf-8")
    parsed_tables = parse_markdown_tables(readme_text)
    check(len(parsed_tables) == 3, f"expected exactly 3 README markdown tables, found {len(parsed_tables)}")

    exp_table1: List[str] = []
    gaps_to_fp32: List[float] = []
    for isn, t_len, lbl in [
        (0, 32, "`T = 32` (1x)"),
        (0, 64, "`T = 64` (2x)"),
        (0, 128, "`T = 128` (4x)"),
        (0, 256, "`T = 256` (8x)"),
        (0, 512, "`T = 512` (16x)"),
        (0, 1024, "`T = 1024` (32x)"),
        (1, 256, "Shuffled null (`T = 256`)"),
    ]:
        fp = w4_agg[(isn, t_len, "fp32_metal")]
        h6 = w4_agg[(isn, t_len, "w4_h64_metal")]
        pl = w4_agg[(isn, t_len, "w4_plain_metal")]
        tot = int(fp[1])
        pfp, ph6, ppl = 100.0 * fp[0] / tot, 100.0 * h6[0] / tot, 100.0 * pl[0] / tot
        if isn == 0:
            gaps_to_fp32.extend([abs(ph6 - pfp), abs(ppl - pfp)])
        am_pct = 100.0 * (fp[2] + h6[2] + pl[2]) / (3 * tot)
        exp_table1.append(
            f"| {lbl} | `{tot}` | `{pfp:.2f}%` | `{ph6:.2f}%` | "
            f"`{ppl:.2f}%` | `{am_pct:.2f}%` | `{h6[3]:.2e}` / `{pl[3]:.2e}` |"
        )

    exp_table2: List[str] = []
    for t_len in (256, 512):
        for mrg in (6.5, 8.0):
            for grp, cap_lbl in SPARSE_MODES:
                tc, kc, te, ke, dc, sc, tb, vl, bld, thp, f16b, f16u = sp_agg[(t_len, mrg, grp)]
                cl_p = 100.0 * (1.0 - kc / tc)
                en_s = 100.0 * (1.0 - ke / te)
                bpct = 100.0 * (tc * 48.0 + ke * 64.0) / (te * 64.0)
                exp_table2.append(
                    f"| `T = {t_len}`, `m = {mrg:.1f}` | `{grp}` | `{cap_lbl}` | `{cl_p:.2f}%` | `{en_s:.2f}%` | "
                    f"`{bpct:.2f}%` | `{bld/9.0:.1f}` | `{100.0*sc/tb:.2f}%` | `{int(vl)}` / `{int(f16b)}` / `{int(f16u)}` |"
                )

    exp_table3: List[str] = []
    for r in xo_rows:
        n_k = int(r["N"]) // 1024
        slc_pct = float(r["group13_slc_hit_rate"]) * 100.0
        exp_table3.append(
            f"| `{n_k}K` | `{r['arm']}` | `{float(r['entries_skipped_pct']):.1f}%` | "
            f"`{float(r['e2e_gpu_us']):.1f}` / `{float(r['eager_inclusive_us']):.1f}` | "
            f"`{float(r['speedup_vs_dense_bf16']):.2f}x` | `{float(r['gfx_dcs_rd_mb']):.1f}` / `{slc_pct:.2f}%` | "
            f"`{float(r['gpu_mj_per_decode']):.2f}` / `{float(r['e2e_soc_mj_per_decode']):.2f}` | "
            f"`{float(r['pca_build_ms']):.1f}` |"
        )

    if len(parsed_tables) == 3:
        check(parsed_tables[0] == exp_table1,
              f"README Table 1 exact row-set mismatch (got {len(parsed_tables[0])} rows, expected {len(exp_table1)})")
        check(parsed_tables[1] == exp_table2,
              f"README Table 2 exact row-set mismatch (got {len(parsed_tables[1])} rows, expected {len(exp_table2)})")
        check(parsed_tables[2] == exp_table3,
              f"README Table 3 exact row-set mismatch (got {len(parsed_tables[2])} rows, expected {len(exp_table3)})")
    checked_readme_lines = len(exp_table1) + len(exp_table2) + len(exp_table3)

    # Exhaustive recomputed README prose verification (every quantitative prose claim)
    worsts = [float(c["q15_16_worst_row_bound"]) for c in ckpts]
    hds = [float(c["q15_16_headroom_x"]) for c in ckpts]
    h64_errs = [float(c["layer_parity_max_err_w4_h64"]) for c in ckpts]
    pln_errs = [float(c["layer_parity_max_err_w4_plain"]) for c in ckpts]
    fp32_b = int(ckpts[0]["linear_fp32_bytes"])
    q4_b = int(ckpts[0]["linear_q4_packed_bytes"])

    h6_1024 = 100.0 * w4_agg[(0, 1024, "w4_h64_metal")][0] / w4_agg[(0, 1024, "w4_h64_metal")][1]
    pl_1024 = 100.0 * w4_agg[(0, 1024, "w4_plain_metal")][0] / w4_agg[(0, 1024, "w4_plain_metal")][1]
    shuf_accs = [
        100.0 * w4_agg[(1, 256, mode)][0] / w4_agg[(1, 256, mode)][1]
        for mode in ("fp32_metal", "w4_h64_metal", "w4_plain_metal")
    ]

    # Dynamic crossover interval check (all sparse < 1x at xo_lo, all sparse > 1x at xo_hi)
    n_levels = sorted(dense_xo.keys())
    xo_lo_k = 0
    xo_hi_k = 0
    for i in range(len(n_levels) - 1):
        n_a, n_b = n_levels[i], n_levels[i + 1]
        sp_a = [float(r["speedup_vs_dense_bf16"]) for r in xo_rows if int(r["N"]) == n_a and r["arm"] != "dense_bf16_csot"]
        sp_b = [float(r["speedup_vs_dense_bf16"]) for r in xo_rows if int(r["N"]) == n_b and r["arm"] != "dense_bf16_csot"]
        if max(sp_a) < 1.0 and min(sp_b) > 1.0:
            xo_lo_k = n_a // 1024
            xo_hi_k = n_b // 1024
            break
    check(xo_lo_k == 4 and xo_hi_k == 16, f"unexpected crossover interval {xo_lo_k}K..{xo_hi_k}K")

    den4 = xo_by_na[(4096, "dense_bf16_csot")]
    pca4 = xo_by_na[(4096, "v6_pca_bc16")]
    den16 = xo_by_na[(16384, "dense_bf16_csot")]
    pca16 = xo_by_na[(16384, "v6_pca_bc16")]
    den32 = xo_by_na[(32768, "dense_bf16_csot")]
    pca32 = xo_by_na[(32768, "v6_pca_bc16")]
    den64 = xo_by_na[(65536, "dense_bf16_csot")]
    kid64 = xo_by_na[(65536, "v6_keyid_bc32")]
    pca64 = xo_by_na[(65536, "v6_pca_bc16")]
    hs64 = xo_by_na[(65536, "v6_highsparse_bc32")]
    mn64 = xo_by_na[(65536, "v6_markov_null_bc32")]

    sp16_rows = [r for r in xo_rows if int(r["N"]) == 16384 and r["arm"] != "dense_bf16_csot"]
    min_sp16 = min(float(r["speedup_vs_dense_bf16"]) for r in sp16_rows)
    max_sp16 = max(float(r["speedup_vs_dense_bf16"]) for r in sp16_rows)
    dcs16_ratios = [float(den16["gfx_dcs_rd_mb"]) / float(r["gfx_dcs_rd_mb"]) for r in sp16_rows]
    min_dcs16, max_dcs16 = min(dcs16_ratios), max(dcs16_ratios)

    amort16 = round(float(pca16["pca_build_ms"]) * 1000.0 / (float(den16["e2e_gpu_us"]) - float(pca16["e2e_gpu_us"])))
    amort32 = round(float(pca32["pca_build_ms"]) * 1000.0 / (float(den32["e2e_gpu_us"]) - float(pca32["e2e_gpu_us"])))
    amort64 = round(float(pca64["pca_build_ms"]) * 1000.0 / (float(den64["e2e_gpu_us"]) - float(pca64["e2e_gpu_us"])))
    mean_mhz = round(sum(xo_mhz_vals) / len(xo_mhz_vals))

    prose_checks = [
        f"(`{fp32_b / q4_b:.2f}x` smaller)",
        f"from `{fp32_b:,} B` FP32 to `{q4_b:,} B`",
        f"`{int(ckpts[0]['params']):,}` parameters",
        f"`{wy_err:.2e}` WY pre-write parity",
        f"`{min(worsts):.2f}` to `{max(worsts):.2f}`",
        f"`{min(hds):.1f}x` to `{max(hds):.1f}x`",
        f"`{min(h64_errs):.2e}..{max(h64_errs):.2e}` (`W4-H64`) and `{min(pln_errs):.2e}..{max(pln_errs):.2e}` (Plain `W4`)",
        f"`100.00%` CPU argmax parity on all `{total_w4_evals:,}` evaluations",
        f"within `{min(gaps_to_fp32):.2f}` to `{max(gaps_to_fp32):.2f}` percentage points",
        f"(`{pl_1024:.2f}%` vs `{h6_1024:.2f}%`, a `{pl_1024 - h6_1024:.2f}` percentage point lead at `T = 1024`)",
        (
            f"On the `{shuf_tot}` shuffled-null controls, `{shuf_col}` shuffled targets "
            f"(`{100.0 * shuf_col / shuf_tot:.2f}%`) collide with the true target, explaining the measured "
            f"`{min(shuf_accs):.2f}%` to `{max(shuf_accs):.2f}%` accuracy alongside the `3.125%` uniform chance rate."
        ),
        f"across all `{len(sp_rows)}` rows",
        (
            f"(`{sp_en(256, 6.5, 'key_id_bucket'):.2f}%` vs `{sp_en(256, 6.5, 'pca_group_max16'):.2f}%` at `T = 256`, "
            f"`{sp_en(512, 6.5, 'key_id_bucket'):.2f}%` vs `{sp_en(512, 6.5, 'pca_group_max16'):.2f}%` at `T = 512`)"
        ),
        (
            f"(`{sp_bp(256, 6.5, 'key_id_bucket'):.2f}%` vs `{sp_bp(256, 6.5, 'pca_group_max16'):.2f}%` and "
            f"`{sp_bp(512, 6.5, 'key_id_bucket'):.2f}%` vs `{sp_bp(512, 6.5, 'pca_group_max16'):.2f}%`)"
        ),
        f"`time_order_bc16` skips `{sp_en(256, 6.5, 'time_order_bc16'):.2f}%` and `{sp_en(512, 6.5, 'time_order_bc16'):.2f}%`",
        f"`time_order_bc4` rises to `{sp_en(256, 6.5, 'time_order_bc4'):.2f}%` and `{sp_en(512, 6.5, 'time_order_bc4'):.2f}%`",
        (
            f"`key_id_bucket_max5` skips more entries at `T = 256` "
            f"(`{sp_en(256, 6.5, 'key_id_bucket_max5'):.2f}%` vs `{sp_en(256, 6.5, 'pca_group_max5'):.2f}%`)"
        ),
        (
            f"`pca_group_max5` skips more at `T = 512` "
            f"(`{sp_en(512, 6.5, 'pca_group_max5'):.2f}%` vs `{sp_en(512, 6.5, 'key_id_bucket_max5'):.2f}%`)"
        ),
        (
            f"(`{sp_bp(256, 6.5, 'pca_group_max5'):.2f}%` vs `{sp_bp(256, 6.5, 'key_id_bucket_max5'):.2f}%` at `T = 256`, "
            f"`{sp_bp(512, 6.5, 'pca_group_max5'):.2f}%` vs `{sp_bp(512, 6.5, 'key_id_bucket_max5'):.2f}%` at `T = 512`)"
        ),
        (
            f"matching dense accuracy (`{sp_acc(256, 6.5, 'pca_group_max5'):.2f}%` / "
            f"`{sp_acc(512, 6.5, 'pca_group_max5'):.2f}%`) with `0` safe-FP32 violations "
            f"(`max_out_err <= {max_sp_out_err:.2e}`)"
        ),
        (
            f"`{sp_bld(256, 6.5, 'pca_group_max5'):.1f} us` at `T = 256` and "
            f"`{sp_bld(512, 6.5, 'pca_group_max5'):.1f} us` at `T = 512` per decode for `pca_group_max5` "
            f"(vs `{sp_bld(256, 6.5, 'key_id_bucket_max5'):.1f}` and `{sp_bld(512, 6.5, 'key_id_bucket_max5'):.1f} us` "
            f"for `key_id_bucket_max5`)"
        ),
        f"produces `{tot_fp16_body}` violations across all `{len(sp_rows)}` rows",
        (
            f"produces all `{tot_fp16_ub_m65:,}` violations at `m = 6.5` "
            f"(`{tot_fp16_ub_m65_256:,}` at `T = 256`, `{tot_fp16_ub_m65_512:,}` at `T = 512`, "
            f"`{tot_fp16_ub_all:,}` across all `{len(sp_rows)}` rows)"
        ),
        "(`-0.625244677` exact vs `-0.625488281` `half(ub_raw)`)",
        f"`GPUPH P6 = 1` (`{mean_mhz} MHz`)",
        f"between `{xo_lo_k}K` and `{xo_hi_k}K`, over `2x` earlier than `WHY_PEEL.md`'s unverified `N* = 35,575` estimate",
        (
            f"At `4K`, `v6_pca_bc16` matches dense latency (`{float(pca4['e2e_gpu_us']):.1f}` vs "
            f"`{float(den4['e2e_gpu_us']):.1f} us`) while cutting GPU energy "
            f"`{float(den4['gpu_mj_per_decode']) / float(pca4['gpu_mj_per_decode']):.2f}x`."
        ),
        (
            f"dense DCS climbs from `{float(den4['gfx_dcs_rd_mb']):.1f}` to `{float(den16['gfx_dcs_rd_mb']):.1f} MB`), "
            f"every sparse arm beats dense (`{min_sp16:.2f}x` to `{max_sp16:.2f}x` GPU, "
            f"`{min_dcs16:.1f}x` to `{max_dcs16:.1f}x` less DRAM)"
        ),
        (
            f"At `64K`, dense falls off the 48 MB SLC (`{float(den64['gfx_dcs_rd_mb']):.1f} MB` DCS, "
            f"`{float(den64['group13_slc_hit_rate']) * 100.0:.2f}%` SLC hit), while "
            f"`v6_keyid_bc32` (`{float(kid64['speedup_vs_dense_bf16']):.2f}x`, `{float(kid64['gfx_dcs_rd_mb']):.1f} MB` DCS), "
            f"`v6_pca_bc16` (`{float(pca64['speedup_vs_dense_bf16']):.2f}x`, `{float(pca64['gfx_dcs_rd_mb']):.1f} MB` DCS), "
            f"`v6_highsparse_bc32` (`{float(hs64['speedup_vs_dense_bf16']):.2f}x`, `{float(hs64['gfx_dcs_rd_mb']):.1f} MB` DCS), "
            f"and `v6_markov_null_bc32` (`{float(mn64['speedup_vs_dense_bf16']):.2f}x`, `{float(mn64['gfx_dcs_rd_mb']):.1f} MB` DCS)"
        ),
        (
            f"Full from-scratch CPU PCA rebuilds take `{float(pca16['pca_build_ms']):.1f} ms` at `16K` "
            f"(`{amort16:,}` decodes to amortize), `{float(pca32['pca_build_ms']):.1f} ms` at `32K` "
            f"(`{amort32:,}` decodes), and `{float(pca64['pca_build_ms']):.1f} ms` at `64K` (`{amort64:,}` decodes)"
        ),
    ]
    for pc in prose_checks:
        check(pc in readme_text, f"README prose claim mismatch: missing {pc}")

    # ---------------- Holosphere CI & Packaging Hygiene Gates ----------------
    leak_tokens = ("/" + "Users/", "/" + "home/")
    audit_tag_re = re.compile(r"\b" + "AUDIT" + r"-[0-9]+[A-Za-z0-9_-]*\b")
    bare_asserts = 0
    crlf_files: List[str] = []
    leak_files: List[str] = []
    audit_tag_files: List[str] = []
    binary_files: List[str] = []
    weight_files: List[str] = []
    pycache_dirs: List[str] = []
    seen_files: set[str] = set()

    for p in sorted(root_dir.rglob("*")):
        if p.is_dir():
            if p.name == "__pycache__":
                pycache_dirs.append(p.relative_to(root_dir).as_posix())
            continue
        rel = p.relative_to(root_dir).as_posix()
        seen_files.add(rel)
        if p.suffix.lower() in FORBIDDEN_WEIGHT_EXTS:
            weight_files.append(rel)
        raw = p.read_bytes()
        if raw.startswith((b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\x7fELF")) or b"\x00" in raw:
            binary_files.append(rel)
            continue
        if b"\r\n" in raw:
            crlf_files.append(rel)
        text = raw.decode("utf-8")
        for tok in leak_tokens:
            if tok in text:
                leak_files.append(rel)
                break
        if audit_tag_re.search(text):
            audit_tag_files.append(rel)
        if p.suffix == ".py":
            tree = ast.parse(text, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    bare_asserts += 1

    extra_files = sorted(seen_files - EXPECTED_STUDY_FILES)
    missing_files = sorted(EXPECTED_STUDY_FILES - seen_files)
    check(len(extra_files) == 0, f"unmanifested extra files: {extra_files}")
    check(len(missing_files) == 0, f"missing manifest files: {missing_files}")
    check(bare_asserts == 0, f"bare assert count={bare_asserts}")
    check(len(crlf_files) == 0, f"CRLF files: {crlf_files}")
    check(len(leak_files) == 0, f"host-path leak files: {leak_files}")
    check(len(audit_tag_files) == 0, f"forbidden audit tags: {audit_tag_files}")
    check(len(binary_files) == 0, f"binary files inside study dir: {binary_files}")
    check(len(weight_files) == 0, f"forbidden weight files: {weight_files}")
    check(len(pycache_dirs) == 0, f"__pycache__ dirs: {pycache_dirs}")

    data_sha256 = {}
    for fn in (
        "cdqi_v4_checkpoints.json",
        "cdqi_v4_long_ctx_crossover.csv",
        "cdqi_v4_sparse_pruning_metal.csv",
        "cdqi_v4_w4_metal_recall.csv",
    ):
        data_sha256[fn] = hashlib.sha256((data_dir / fn).read_bytes()).hexdigest()

    report: Dict[str, object] = {
        "data_sha256": data_sha256,
        "errors": errors,
        "hygiene": {
            "audit_tag_files": len(audit_tag_files),
            "bare_asserts": bare_asserts,
            "binary_files": len(binary_files),
            "crlf_files": len(crlf_files),
            "extra_files": len(extra_files),
            "host_path_leaks": len(leak_files),
            "manifest_files_seen": len(seen_files),
            "pycache_dirs": len(pycache_dirs),
            "weight_files": len(weight_files),
        },
        "part_e_exact": {
            "bminmax_u16_mismatches": bminmax_mismatches,
            "bscale_one_bits_hex": f"0x{bs_one_bits:08x}",
            "fp32_scale_ceil_256_exact_failures": scale_ceil_fails,
            "fwht64_butterfly_mismatches": fwht_mismatches,
            "h64_involution_mismatches": h64_inv_mismatches,
            "h64_symmetry_mismatches": h64_sym_mismatches,
            "markov_null_kept_clusters": markov_kept,
            "nibble_225_pack_mismatches": nibble_mismatches,
        },
        "part_i_hardware": {
            "checkpoints": len(ckpts),
            "crossover_p6_locked": xo_p6,
            "crossover_rows": len(xo_rows),
            "crossover_smc_fallback": xo_fb,
            "pca_amortization_decodes": {"16K": amort16, "32K": amort32, "64K": amort64},
            "readme_prose_claims_verified": len(prose_checks),
            "readme_table_rows_verified": checked_readme_lines,
            "shuffled_target_collisions": shuf_col,
            "sparse_fp16_body_fp32_ub_viols": tot_fp16_body,
            "sparse_fp16_ub_cast_viols_m65": tot_fp16_ub_m65,
            "sparse_rows": len(sp_rows),
            "sparse_safe_violations": 0,
            "w4_rows": len(w4_rows),
            "w4_total_evals": total_w4_evals,
        },
        "status": "PASS" if not errors else "FAIL",
        "study": "cdqi_v4_metal",
    }
    return (0 if not errors else 1), report


def run_fault_tests() -> int:
    """Mutate temporary copies across 22 semantic failure classes; require 22/22 caught."""

    def mutate_csv(path: Path, row_idx: int, col: str, new_val: str) -> None:
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            flds = list(rows[0].keys())
        rows[row_idx][col] = new_val
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=flds, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    def m_ckpt_headroom(d: Path) -> None:
        p = d / "data/cdqi_v4_checkpoints.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["checkpoints"][0]["q15_16_headroom_x"] = 9999.0
        p.write_text(json.dumps(doc), encoding="utf-8")

    def m_ckpt_train_loss_nan(d: Path) -> None:
        p = d / "data/cdqi_v4_checkpoints.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["checkpoints"][0]["final_train_loss"] = float("nan")
        p.write_text(json.dumps(doc, allow_nan=True), encoding="utf-8")

    def m_ckpt_shuf_coll(d: Path) -> None:
        p = d / "data/cdqi_v4_checkpoints.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["shuffled_target_collisions"] = 10
        p.write_text(json.dumps(doc), encoding="utf-8")

    def m_w4_acc(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_w4_metal_recall.csv", 0, "acc_pct", "50.00")

    def m_w4_argmax(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_w4_metal_recall.csv", 1, "cpu_argmax_match", "60")

    def m_sp_entries(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_sparse_pruning_metal.csv", 0, "entries_skipped_pct", "99.00")

    def m_sp_bytes(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_sparse_pruning_metal.csv", 2, "bytes_read_pct_of_dense", "10.00")

    def m_sp_viol(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_sparse_pruning_metal.csv", 2, "bound_violations", "1")

    def m_sp_fp16_body_viol(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_sparse_pruning_metal.csv", 4, "fp16_body_fp32_ub_violations", "1")

    def m_xo_p6(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_long_ctx_crossover.csv", 0, "gpuph_p6_locked", "0")

    def m_xo_p6_400mhz(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_long_ctx_crossover.csv", 0, "gpuph_weighted_mhz", "400.0")

    def m_xo_slc_tamper(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_long_ctx_crossover.csv", 17, "group13_slc_hit_rate", "0.5000")

    def m_xo_eager(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_long_ctx_crossover.csv", 10, "eager_inclusive_us", "1.00")

    def m_xo_inf_bound(d: Path) -> None:
        p = d / "data/cdqi_v4_long_ctx_crossover.csv"
        mutate_csv(p, 0, "stored_kept_bound_ftz", "inf")
        mutate_csv(p, 0, "linf_vs_stored_kept_fp64", "99.0")

    def m_xo_pca_build(d: Path) -> None:
        mutate_csv(d / "data/cdqi_v4_long_ctx_crossover.csv", 2, "pca_build_ms", "0.00")

    def m_readme_cell(d: Path) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt.replace("`69.08%`", "`69.99%`", 1), encoding="utf-8")

    def m_readme_extra_row(d: Path) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        anchor = "| `64K` | `v6_markov_null_bc32` | `100.0%` | `54.7` / `272.8` | `17.39x` | `0.3` / `88.01%` | `0.67` / `2.16` | `0.0` |"
        extra = "| `64K` | `v6_magic` | `100.0%` | `1.0` / `1.0` | `950.00x` | `0.0` / `99.99%` | `0.01` / `0.01` | `0.0` |"
        p.write_text(txt.replace(anchor, anchor + "\n" + extra, 1), encoding="utf-8")

    def m_readme_prose_w4_gap(d: Path) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt.replace("within `0.00` to `0.69` percentage points", "within `0.17` to `0.87` percentage points", 1), encoding="utf-8")

    def m_readme_prose_4k_energy(d: Path) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt.replace("cutting GPU energy `1.98x`", "cutting GPU energy `9.98x`", 1), encoding="utf-8")

    def m_readme_prose_16k_dram(d: Path) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt.replace("`10.0x` to `59.2x` less DRAM", "`10.0x` to `590.0x` less DRAM", 1), encoding="utf-8")

    def m_readme_prose_amort(d: Path) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt.replace("`4,824` decodes to amortize", "`1,000` decodes to amortize", 1), encoding="utf-8")

    def m_macho_binary(d: Path) -> None:
        (d / "src/cdqi_v4_metal.mm").write_bytes(b"\xcf\xfa\xed\xfe\x00\x00\x00\x00")

    tests = [
        ("ckpt_headroom", m_ckpt_headroom),
        ("ckpt_final_train_loss_nan", m_ckpt_train_loss_nan),
        ("ckpt_shuffled_collisions_drift", m_ckpt_shuf_coll),
        ("w4_acc_pct", m_w4_acc),
        ("w4_argmax_parity", m_w4_argmax),
        ("sparse_entries_skipped", m_sp_entries),
        ("sparse_bytes_pct", m_sp_bytes),
        ("sparse_bound_violation", m_sp_viol),
        ("sparse_fp16_body_violation", m_sp_fp16_body_viol),
        ("crossover_p6_unlock", m_xo_p6),
        ("crossover_p6_400mhz", m_xo_p6_400mhz),
        ("crossover_slc_hit_rate_tamper", m_xo_slc_tamper),
        ("crossover_eager_us", m_xo_eager),
        ("crossover_inf_bound", m_xo_inf_bound),
        ("crossover_pca_build_zero", m_xo_pca_build),
        ("readme_table_cell_drift", m_readme_cell),
        ("readme_extra_v6_magic_row", m_readme_extra_row),
        ("readme_prose_w4_gap_b2", m_readme_prose_w4_gap),
        ("readme_prose_4k_energy_ratio", m_readme_prose_4k_energy),
        ("readme_prose_16k_dram_ratio", m_readme_prose_16k_dram),
        ("readme_prose_pca_amortization", m_readme_prose_amort),
        ("macho_binary_in_manifest", m_macho_binary),
    ]

    caught = 0
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp_base = Path(tmp_s)
        for name, fn in tests:
            dst = tmp_base / name
            shutil.copytree(ROOT, dst)
            fn(dst)
            rc, _ = run_verification(dst)
            if rc != 0:
                caught += 1
            else:
                print(f"FAULT_TEST_MISSED: {name}", file=sys.stderr)
                return 1
    print(f"FAULT_TESTS_PASS: {caught}/{len(tests)} semantic corruptions caught")
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--fault-test":
        return run_fault_tests()
    rc, report = run_verification(ROOT)
    print(json.dumps(report, indent=2, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
