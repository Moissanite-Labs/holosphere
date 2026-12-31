#!/usr/bin/env python3
"""Hardened portable offline verifier for CDQI v4 Live 16-Core ANE Study.

Pure Python 3 stdlib (zero external packages; runs offline on Linux or macOS).
Zero bare assert statements, zero host-path leaks (dynamic prefix construction),
LF-only hygiene (rejects CRLF and bare CR), strict binary/Mach-O/ELF/NUL rejection
(even inside SHA256SUMS), strict forbidden weight/model-file (.pt/.onnx/.mlmodel/etc.)
& audit-tag rejection, strict manifest completeness, recursive JSON finite check,
exact pinning of reference_commit and all 9 ARM64 weights_sha256 digests, full
recomputation of all 81 exact rational Q15.16 and binary16 L1 layer bounds across 9
checkpoints, all 216 live ANE vs CPU FP16 CBNorm64 overflow proof rows (including
max_z_abs & nonzero RMSE bounds), all 60 live ANE projection & 2^p gain rows, all 162
live ANE recall rows (11,232 evaluations), exact RoPE quadratic cross-consistency,
all 24 GPU-gated finite Tick-2+ normalized bursts (0 non-finite, 0 rejected SMC reads,
PSTR/PSVR/rail-sum math) and all 31 aggregate columns of the 8 energy summary rows,
full byte-exact README.md canonical reconstruction from data/, and a 36-case
--fault-test negative self-test.

Byte-identical JSON output across:
  - python3 -I -B
  - python3 -I -O -B
  - python3 -I -B -W error
"""

from __future__ import annotations

import argparse
import ast
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent

EXPECTED_REF_COMMIT = "d9a421b6058ba7f1f1b33c7c08d874090f42d7a2"
EXPECTED_CKPTS = [
    ("ckpt0_canonical", 20261226, 777, "3aba2b044fa623027433ec9ce2011146d0ce0a3943108708eb6e49d6f77ef2dd"),
    ("ckpt1_s1", 20261227, 1777, "e0e5e8415591f66123291b7897c3ef716bccb9edee7c33d93dda855cbfad87b6"),
    ("ckpt2_s2", 20261228, 2777, "c10a929af64ddbd0d18ca5a1a1f29d2c33319fab2370fabcd43a50d53e2ee672"),
    ("ckpt3_s3", 20261229, 3777, "fddae23c89fa1b9a59524d43897540fa4a2498e8e721526e3094acded9ca0eba"),
    ("ckpt4_s4", 20261230, 4777, "816a34fe2a20d01701855f7ef88523ca698e36b795c978c711f89dc2b907af87"),
    ("ckpt5_s5", 20261231, 5777, "d28bd5b40ac4083c50b9079c287b28e913d0455160bbda534da64b874374576e"),
    ("ckpt6_s6", 20261232, 6777, "b060b890380e768dda5326d9ffd499219dc34aedf56aae0cb19e3016aa0e1f49"),
    ("ckpt7_s7", 20261233, 7777, "9b0d70bf288726785161b365e6a7e5e0bc7f970afaa1356aa126e33887434192"),
    ("ckpt8_s8", 20261234, 8777, "00672b8828bdc5f5e24d77f7b55f2ff180a1feb3d64a051f1272b0fe326f7c3f"),
]
EXPECTED_LAYERS = [
    ("wq", 64, 64, 0),
    ("wk", 64, 64, 0),
    ("wv", 64, 64, 0),
    ("wo", 64, 64, 0),
    ("w_beta", 4, 64, 1),
    ("w_gate", 128, 64, 0),
    ("w_up", 128, 64, 0),
    ("w_down", 64, 128, 0),
    ("head", 32, 64, 0),
]
LAYER_NAMES = [x[0] for x in EXPECTED_LAYERS]
EXPECTED_CB_VARIANTS = {
    "naive_fp16": 24,
    "product_prescaled_fp16": 36,
    "separate_gate_up_prescaled_fp16": 51,
}
EXPECTED_CB_REGIMES = ["real_t256", "spec_16", "stress_64", "stress_436"]
EXPECTED_WEIGHT_FMTS = ["fp16", "lut4_w4_plain", "lut4_w4_h64"]
EXPECTED_EVAL_TAGS = [
    ("T32", 32, 64, 0),
    ("T64", 64, 64, 0),
    ("T128", 128, 64, 0),
    ("T256", 256, 64, 0),
    ("T512", 512, 64, 0),
    ("T256_null", 256, 96, 1),
]
EXPECTED_RECALL_OPS = {
    "fp16": (9, 107),
    "lut4_w4_plain": (9, 111),
    "lut4_w4_h64": (10, 116),
}
EXPECTED_1L_NORM_OPS = 106
EXPECTED_16L_NORM_OPS = 1696

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
BINARY_MAGICS = (
    b"\xcf\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xce",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\x7fELF",
)
FORBIDDEN_SUFFIXES = (
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".gguf",
    ".ckpt",
    ".npz",
    ".pyc",
    ".onnx",
    ".mlmodel",
    ".tflite",
    ".pb",
    ".h5",
    ".hdf5",
    ".pkl",
    ".pickle",
    ".npy",
    ".dylib",
    ".so",
    ".o",
    ".a",
)
FORBIDDEN_DIR_PARTS = {"__pycache__", ".mlmodelc", ".mlpackage"}


def _add(checks: list[dict[str, Any]], name: str, ok: bool, detail: str) -> None:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _finite_float(val: Any) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"invalid float: {val!r}")
    s = str(val).strip()
    if not s:
        raise ValueError("empty float")
    x = float(s)
    if not math.isfinite(x):
        raise ValueError(f"non-finite float: {val!r}")
    return x


def _exact_int(val: Any) -> int:
    if val is None or isinstance(val, bool):
        raise ValueError(f"invalid int: {val!r}")
    if isinstance(val, float):
        raise ValueError(f"float passed as int: {val!r}")
    s = str(val).strip()
    if not s:
        raise ValueError("empty int")
    return int(s)


def _check_json_finite(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_json_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_json_finite(v, f"{path}[{i}]"))
    return bad


def verify_hygiene_and_manifest(root: Path, checks: list[dict[str, Any]]) -> None:
    u_word = "Us" + "ers"
    h_word = "ho" + "me"
    host_pat = re.compile(r"/(?:" + u_word + r"|" + h_word + r")(?:/[A-Za-z0-9_.-]+|/)")
    audit_pat = re.compile(r"\b" + "AUDIT" + r"-[A-Za-z0-9_]+\b")

    all_paths = sorted(p for p in root.rglob("*") if p.is_file())
    all_files = [
        p.relative_to(root).as_posix()
        for p in all_paths
        if p.relative_to(root).as_posix() != "SHA256SUMS"
    ]

    host_hits: list[str] = []
    assert_hits: list[str] = []
    cr_hits: list[str] = []
    binary_hits: list[str] = []
    forbidden_hits: list[str] = []

    for p in all_paths:
        rel = p.relative_to(root).as_posix()
        if any(part in FORBIDDEN_DIR_PARTS or part.endswith((".mlmodelc", ".mlpackage")) for part in p.relative_to(root).parts):
            forbidden_hits.append(rel)
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            forbidden_hits.append(rel)

        raw = p.read_bytes()
        is_bin = (
            any(raw.startswith(m) for m in BINARY_MAGICS)
            or b"\x00" in raw
            or (raw.startswith(b"MZ") and b"PE\x00\x00" in raw[:4096])
        )
        if not is_bin:
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError:
                is_bin = True
                txt = ""
        else:
            txt = ""
        if is_bin:
            binary_hits.append(rel)
            continue
        if b"\r" in raw:
            cr_hits.append(rel)

        for idx, line in enumerate(txt.splitlines(), 1):
            if host_pat.search(line):
                host_hits.append(f"{rel}:{idx}")
            if p.suffix.lower() in (".md", ".py", ".sh", ".mm", ".h") and audit_pat.search(line):
                forbidden_hits.append(f"audit_tag:{rel}:{idx}")

        if p.suffix.lower() == ".py":
            try:
                tree = ast.parse(txt, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assert):
                        assert_hits.append(f"{rel}:{getattr(node, 'lineno', 0)}")
            except SyntaxError as exc:
                assert_hits.append(f"syntax:{rel}:{exc.lineno}")

    _add(checks, "hygiene_zero_host_paths", len(host_hits) == 0, f"checked={len(all_paths)}, hits={host_hits[:5]}")
    _add(checks, "hygiene_zero_bare_asserts", len(assert_hits) == 0, f"hits={assert_hits[:5]}")
    _add(checks, "hygiene_lf_only", len(cr_hits) == 0, f"cr={cr_hits[:5]}")
    _add(checks, "hygiene_no_binaries", len(binary_hits) == 0, f"checked={len(all_paths)}, binaries={binary_hits[:5]}")
    _add(checks, "hygiene_no_forbidden_weights_or_tags", len(forbidden_hits) == 0, f"hits={forbidden_hits[:5]}")

    sums_p = root / "SHA256SUMS"
    if not sums_p.is_file():
        _add(checks, "sha256sums_verified", False, "SHA256SUMS missing")
        _add(checks, "hygiene_no_unmanifested_files", False, "SHA256SUMS missing")
        return

    lines = [ln.strip() for ln in sums_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad: list[str] = []
    manifest_files: list[str] = []
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) != 2 or not SHA256_RE.match(parts[0]):
            bad.append(f"malformed:{ln[:24]}")
            continue
        digest, rel = parts[0], parts[1].lstrip("*")
        manifest_files.append(rel)
        fp = root / rel
        if not fp.is_file() or hashlib.sha256(fp.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    dup_manifest = len(manifest_files) != len(set(manifest_files))
    extra_files = sorted(set(all_files) - set(manifest_files))
    missing_files = sorted(set(manifest_files) - set(all_files))
    _add(
        checks,
        "sha256sums_verified",
        len(lines) > 0 and len(bad) == 0 and not dup_manifest,
        f"files={len(lines)}, bad={bad[:5]}, dups={dup_manifest}",
    )
    _add(
        checks,
        "hygiene_no_unmanifested_files",
        len(extra_files) == 0 and len(missing_files) == 0,
        f"extra={extra_files[:5]}, missing={missing_files[:5]}",
    )


def render_canonical_readme(
    summary: dict[str, Any],
    lb_by_layer: dict[str, list[dict[str, Any]]],
    cb_pool: dict[tuple[str, str, str], dict[str, Any]],
    pr_index: dict[tuple[str, str, str, int], dict[str, Any]],
    rc_pool: dict[tuple[str, str], dict[str, Any]],
    rc_wlt: tuple[int, int, int, dict[str, tuple[int, int]]],
    ag_map: dict[tuple[int, str], dict[str, str]],
    rail_sum_gt_pstr: tuple[int, int],
) -> str:
    """Reconstruct the complete canonical README.md verbatim from data/."""
    wd_qs = [x["q"] for x in lb_by_layer["w_down"]]
    wd_hs = [x["headroom"] for x in lb_by_layer["w_down"]]
    n436_cpu = cb_pool[("stress_436", "naive_fp16", "cpuOnly")]
    n436_ane = cb_pool[("stress_436", "naive_fp16", "cpuAndNE")]
    p436_ane = cb_pool[("stress_436", "product_prescaled_fp16", "cpuAndNE")]
    s436_ane = cb_pool[("stress_436", "separate_gate_up_prescaled_fp16", "cpuAndNE")]
    rope = summary["rope_baseline_ane_contrast"]
    rt = rope["safe_live_ane_trace"]
    idle = summary["idle_smc_baseline"]
    snull = summary["shuffled_null_eval"]
    a32, c32 = ag_map[(32, "cpuAndNE")], ag_map[(32, "cpuOnly")]
    a256, c256 = ag_map[(256, "cpuAndNE")], ag_map[(256, "cpuOnly")]
    a512, c512 = ag_map[(512, "cpuAndNE")], ag_map[(512, "cpuOnly")]

    sb_f0, sb_f10 = pr_index[("w_down", "fp16", "small_bulk_0p01", 0)], pr_index[("w_down", "fp16", "small_bulk_0p01", 10)]
    sb_p0, sb_p10 = pr_index[("w_down", "lut4_w4_plain", "small_bulk_0p01", 0)], pr_index[("w_down", "lut4_w4_plain", "small_bulk_0p01", 10)]
    sb_h0, sb_h10 = pr_index[("w_down", "lut4_w4_h64", "small_bulk_0p01", 0)], pr_index[("w_down", "lut4_w4_h64", "small_bulk_0p01", 10)]
    ez_reds = [100.0 * (1.0 - x10["ez"] / x0["ez"]) for x0, x10 in ((sb_f0, sb_f10), (sb_p0, sb_p10), (sb_h0, sb_h10))]
    sq0s = [sb_f0["sqnr"], sb_p0["sqnr"], sb_h0["sqnr"]]
    sq10s = [sb_f10["sqnr"], sb_p10["sqnr"], sb_h10["sqnr"]]

    p_max_drop = max(statistics.mean(rc_pool[(t, "fp16")]["cpu"]) - statistics.mean(rc_pool[(t, "lut4_w4_plain")]["ane"]) for t, _, _, nl in EXPECTED_EVAL_TAGS if nl == 0)
    h_max_drop = max(statistics.mean(rc_pool[(t, "fp16")]["cpu"]) - statistics.mean(rc_pool[(t, "lut4_w4_h64")]["ane"]) for t, _, _, nl in EXPECTED_EVAL_TAGS if nl == 0)
    wins, losses, ties, tag_counts = rc_wlt
    t512_p, t512_h = tag_counts["T512"]
    min_dcs_cb = min(e["min_dcs"] for (_, _, u), e in cb_pool.items() if u == "cpuAndNE")
    cliff = summary["unanchored_1layer_dispatch_cliff"]
    cliff_max_out = max(float(x["output_max_abs"]) for x in cliff)
    agg_max_out = max(float(r["output_max_abs_max"]) for r in ag_map.values())
    ck0 = summary["checkpoints"][0]
    ck8 = summary["checkpoints"][8]
    env = summary["runtime_env"]

    t1 = [
        "| Layer | Shape | Canonical Q15.16 Bound | 9-Seed Q15.16 Range | Min Headroom | 9-Seed Exact FP16 L1 |",
        "| --- | --- | ---: | --- | ---: | --- |",
    ]
    for ln in LAYER_NAMES:
        sub = lb_by_layer[ln]
        c0 = [x for x in sub if x["checkpoint_id"] == "ckpt0_canonical"][0]
        qs = [x["q"] for x in sub]
        hs = [x["headroom"] for x in sub]
        l1s = [x["l1"] for x in sub]
        t1.append(f"| `{ln}` | `{c0['rows']}x{c0['cols']}` | {c0['q']:.4f} | {min(qs):.4f} to {max(qs):.4f} | {min(hs):.2f}x | {min(l1s):.4f} to {max(l1s):.4f} |")

    t2 = [
        "| Regime | Variant | Units | ANE/CPU Ops | NaN | Inf | Silent Zero | Distorted (>0.5) | Max Err vs FP64 | Max `w_down` |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for reg in EXPECTED_CB_REGIMES:
        for var in ("naive_fp16", "product_prescaled_fp16", "separate_gate_up_prescaled_fp16"):
            for u in ("cpuOnly", "cpuAndNE"):
                e = cb_pool[(reg, var, u)]
                t2.append(f"| `{reg}` | `{var}` | `{u}` | `{e['ao']}/{e['co']}` | {e['nan']} | {e['inf']} | {e['sz']} | {e['dist']} | {e['merr']:.5f} | {e['mwd']:.3f} |")

    t3 = [
        "| Layer | Shape | FP16 Ops | FP16 RMSE | Plain W4 Ops | Plain W4 RMSE (`W` / `W_hat`) | W4-H64 Ops | W4-H64 RMSE (`W` / `W_hat`) |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for ln in LAYER_NAMES:
        f = pr_index[(ln, "fp16", "real_t256", 0)]
        p = pr_index[(ln, "lut4_w4_plain", "real_t256", 0)]
        h = pr_index[(ln, "lut4_w4_h64", "real_t256", 0)]
        t3.append(f"| `{ln}` | `{f['rows']}x{f['cols']}` | `{f['ao']}/{f['co']}` | {f['ro']:.5f} | `{p['ao']}/{p['co']}` | {p['ro']:.5f} / {p['rw']:.5f} | `{h['ao']}/{h['co']}` | {h['ro']:.5f} / {h['rw']:.5f} |")

    t4 = [
        "| Regime | Weight Format | `p` | Max Pre-Unscale | V022 EZ Prods/Tok | RMSE vs `W` | RMSE vs `W_hat` | Emulated Q15.16 SQNR (dB) | Overflows |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for reg in ("real_t256", "small_bulk_0p01"):
        for fmt in EXPECTED_WEIGHT_FMTS:
            for pg in (0, 4, 10):
                e = pr_index[("w_down", fmt, reg, pg)]
                t4.append(f"| `{reg}` | `{fmt}` | {pg} | {e['mpre']:.3f} | {e['ez']:.2f} | {e['ro']:.3e} | {e['rw']:.3e} | {e['sqnr']:.2f} | {e['ovf']} |")

    t5 = [
        "| Eval Regime | Examples | CPU FP32 | ANE FP16 (Parity) | ANE Plain W4 (Parity) | ANE W4-H64 (Parity) |",
        "| --- | ---: | ---: | --- | --- | --- |",
    ]
    for tag, _, _, _ in EXPECTED_EVAL_TAGS:
        sf = rc_pool[(tag, "fp16")]
        sp = rc_pool[(tag, "lut4_w4_plain")]
        sh = rc_pool[(tag, "lut4_w4_h64")]
        t5.append(
            f"| `{tag}` | {sf['n']} | {statistics.mean(sf['cpu']):.2f}% "
            f"| {statistics.mean(sf['ane']):.2f}% ({statistics.mean(sf['par']):.2f}%) "
            f"| {statistics.mean(sp['ane']):.2f}% ({statistics.mean(sp['par']):.2f}%) "
            f"| {statistics.mean(sh['ane']):.2f}% ({statistics.mean(sh['par']):.2f}%) |"
        )

    t6 = [
        "| Sequence Length `S` | ANE/CPU Ops | Median Latency (us) | ANE0 DCS Read (KiB/iter) | Non-Finite | Max Output `|x|` |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in cliff:
        t6.append(
            f"| {int(r['seq_len'])} | `{int(r['ane_ops'])}/{int(r['cpu_ops'])}` | {float(r['p50_us']):.2f} "
            f"| {float(r['ane0_dcs_rd_kib']):.1f} | {int(r['output_nonfinite_count'])} | {float(r['output_max_abs']):.4f} |"
        )

    t7 = [
        "| `S` | Units | ANE/CPU Ops | Median p50 (us) | Throughput (tok/s) | ANE0 DCS (KiB) | PSTR (uJ/tok) | Delta PSTR (uJ/tok) | PSVR (uJ/tok) | GPU Range (W) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for sv in (1, 32, 256, 512):
        for u in ("cpuAndNE", "cpuOnly"):
            r = ag_map[(sv, u)]
            t7.append(
                f"| {sv} | `{u}` | `{int(r['ane_ops'])}/{int(r['cpu_ops'])}` | {float(r['p50_us_median']):.2f} "
                f"| {float(r['tok_per_s_median']):,.1f} | {float(r['ane0_dcs_rd_kib_median']):.1f} "
                f"| {float(r['pstr_uj_per_tok_median']):.2f} | {float(r['delta_pstr_uj_per_tok_median']):.2f} "
                f"| {float(r['psvr_uj_per_tok_median']):.2f} | {float(r['gpu_avg_watts_min']):.4f} to {float(r['gpu_avg_watts_max']):.4f} |"
            )

    lines = [
        "# CDQI v4 on the Apple M1 Max 16-Core Neural Engine",
        "",
        f"This study measures how CDQI v4, a bounded {int(ck0['params']):,}-parameter sequence model with fixed-point linear bounds, runs on a live Apple M1 Max 16-core Neural Engine (ANE H13). It pairs on the exact same 9 frozen ARM64 checkpoints with the M1 Max Metal study for {summary['reference_pr']} (`{summary['reference_commit']}`).",
        "",
        "Hardware researchers and kernel engineers can use these live measurements and the offline verifier to check fixed-point margins, half-precision overflow modes, native 4-bit lookup-table inference, and ANE dispatch scaling.",
        "",
        "## Plain-Language Summary of Key Findings",
        "",
        f"- **Exact Q15.16 headroom (`5,508` rows):** In Q15.16 (a signed fixed-point format with 15 integer bits and 16 fractional bits, capped at plus or minus 32,767), every linear row across all 9 trained seeds (`612` rows per checkpoint) stays more than 1,000x below overflow. The largest exact bound sits on `w_down` between `{min(wd_qs):.4f}` and `{max(wd_qs):.4f}` (`{min(wd_hs):,.2f}x` to `{max(wd_hs):,.2f}x` headroom).",
        f"- **Three-way FP16 `CBNorm64` split on ANE vs CPU:** Under `norm = 436` (`2,304` blocks across 9 checkpoints), naive CPU FP16 fails on `100%` of blocks (`{n436_cpu['nan']}` NaNs and `{n436_cpu['sz']:,}` silent zeros). Naive live ANE hides overflow at `norm = 16` and `64` via extended accumulation, then returns `{n436_ane['dist']}/2,304` silently distorted finite blocks at `norm = 436` (`max_err = {n436_ane['merr']:.5f}`).",
        f"- **Silent zeros vs separate prescaling:** Product-prescaled FP16 turns the `{n436_cpu['nan']}` CPU NaNs at `norm = 436` into `{p436_ane['sz']}/2,304` silent zeros on ANE (`0 * Inf -> 0`). Prescaling the gate and up branches separately before multiplying yields `0/2,304` NaNs, Infs, silent zeros, and distorted blocks on both CPU and live ANE (`max_err = {s436_ane['merr']:.5f}` on ANE).",
        f"- **RoPE `ReLU^2` contrast (live ANE through `norm = 256`, FP64 beyond):** On the matched RoPE baseline (`{int(summary['rope_baseline_params']):,}` parameters, aligned channel `{int(rope['aligned_channel_j_star'])}`, `{int(rope['live_ane_ops'])}/{int(rope['live_cpu_ops'])}` ANE ops including `4` anchor ops), live ANE `w_down` grows quadratically from `{float(rt[0]['live_ane_wdown_max']):.2f}` (`norm = 11.8`) to `{float(rt[2]['live_ane_wdown_max']):,.1f}` (`norm = 64`) and `{float(rt[4]['live_ane_wdown_max']):,.1f}` (`norm = 256`, `ReLU^2 = {float(rt[4]['fp64_relu2_max']):,.2f}`). Analytical FP64 values cross binary16 `65,504` at `norm = {float(rope['fp16_relu2_overflow_norm_threshold']):.2f}` and reach `{float(rope['fp64_relu2_max_at_436']):,.2f}` (`w_down = {float(rope['fp64_wdown_max_at_436']):,.2f}`) at `norm = 436` (not run live on ANE at `436`), versus `{s436_ane['mwd']:.3f}` for separate-prescaled CDQI v4 (`{round(float(rope['fp64_wdown_max_at_436']) / s436_ane['mwd']):,}x` smaller).",
        f"- **End-to-end live ANE recall (`11,232` evals):** Native FP16 ANE matches CPU FP32 argmax on `100.00%` of all `2,880` real recall examples (`T = 32` to `512`, `0` CPU ops, `0` non-finite logits). Native 4-bit lookup-table weights (`constexpr_lut_to_dense`) stay within `{p_max_drop:.2f}` percentage points of CPU FP32 for `Plain W4` and within `{h_max_drop:.2f}` percentage points for `W4-H64`. In this sample, `W4-H64` leads `Plain W4` by `1` to `5` examples per length (`T512` is `{t512_h}` vs `{t512_p}` of `576`, `{wins}` wins, `{losses}` losses, and `{ties}` ties across `45` checkpoint-length pairs), which sits within sampling noise (the paired Metal study ties at `2,837` correct each over `T32` to `T512`).",
        f"- **Normalized unanchored ANE dispatch and energy scaling:** For the normalized CDQI v4 linear-plus-`CBNorm64`-plus-gated-residual block (`{EXPECTED_1L_NORM_OPS}` ops/layer, `0` non-finite outputs everywhere), CoreML keeps 1 layer on CPU through `S = 256` and flips to ANE (`{EXPECTED_1L_NORM_OPS}/0`) at `S = 512`. Stacked 16 layers (`{EXPECTED_16L_NORM_OPS:,}` ops) stay on CPU at `S = 1`, dispatch prematurely to ANE at `S = 32` (`{float(a32['p50_us_median']) / float(c32['p50_us_median']):.2f}x` slower than CPU and `{float(a32['pstr_uj_per_tok_median']) / float(c32['pstr_uj_per_tok_median']):.2f}x` higher `PSTR` energy), cross over on energy at `S = 256` (`{float(c256['p50_us_median']) / float(a256['p50_us_median']):.2f}x` latency yet `{float(c256['pstr_uj_per_tok_median']) / float(a256['pstr_uj_per_tok_median']):.2f}x` lower `PSTR` and `{float(c256['psvr_uj_per_tok_median']) / float(a256['psvr_uj_per_tok_median']):.2f}x` lower `PSVR`), and win on both latency and energy at `S = 512` (`{float(c512['p50_us_median']) / float(a512['p50_us_median']):.2f}x` faster, `{float(a512['tok_per_s_median']) / float(c512['tok_per_s_median']):.2f}x` higher throughput, `{float(c512['pstr_uj_per_tok_median']) / float(a512['pstr_uj_per_tok_median']):.2f}x` lower system-total `PSTR` energy, `{float(c512['psvr_uj_per_tok_median']) / float(a512['psvr_uj_per_tok_median']):.2f}x` lower `PSVR` energy).",
        "",
        "## Evidence Split and Execution Boundaries",
        "",
        "This study separates exact mathematical certificates from live hardware measurements:",
        "",
        "- **Part E (Exact Mathematical Bounds and Emulation):** Exact rational `Q15.16` row bounds (`Fraction` arithmetic, ceiling square root) over all `612` rows in each of `9` frozen ARM64 checkpoints (`5,508` rows total), exact binary16 `||w_i||_1` row norms, exact `r_NA = K / 2^17` rounding drift, and exact signed `Q15.16` integer emulation (`cdqi_v4_q15_16_layer_bounds.csv` and `cdqi_v4_ane_projections_and_2p.csv`).",
        f"- **Part I (Live 16-Core ANE Hardware Measurements):** Native CoreML `MLProgram` runs compiled for iOS 18 targets on Apple M1 Max (`MacBookPro18,2`, macOS `27.2.1`, `64 GiB` unified memory, `coremltools {env['coremltools_version']}`), verified by `MLComputePlan` (`cpu_ops == 0`) plus live `IOReport` `ANE0 DCS` byte counters and `Tick-2+` `AppleSMC` power rails (`PSTR`, `PSVR`, `PHPC`, `PMVR`).",
        "",
        "For micro-accuracy and recall graphs (Tables 2 through 5), each MIL graph includes a parallel `4 x 1024 x 1024` FP16 anchor branch so CoreML does not fold tiny `d = 64` layers onto CPU.",
        "",
        f"That anchor adds `4` ANE ops and `8.00 MiB` of the `>= {min_dcs_cb:.2f} MiB` `ANE0 DCS` reads in those tables. Placement therefore rests on `MLComputePlan` (`cpu_ops == 0`), the live ANE hardware divergence signatures, and the unanchored `ANE0 DCS` counters in Tables 6 and 7.",
        "",
        "Unanchored dispatch and latency/energy runs (Tables 6 and 7) use no anchor branch. Each layer runs the normalized CDQI v4 block (`norm1`, `wq`/`wk`/`wv`/`wo` with a local `q+k+v` proxy, `out_ball1`, `g1`, `norm2`, separate-prescaled SwiGLU `CBNorm64`, `w_down`, `out_ball2`, and `g2`).",
        "",
        "Outer and recurrent ops (`key_emb`, `val_emb`, `in_norm`, `w_beta`, 4-tap delay, WY recurrence, CSOT/RMD softmax, `final_norm`, and `head`) remain excluded from the unanchored timing graphs.",
        "",
        "In end-to-end recall (Table 5), all linear layers and post-mixer normalizers run live on 16-core ANE (`cpu_ops == 0`). Stage A runs `wq`, `wk`, `wv`, and `w_beta` (`9` to `10` ANE ops including `4` anchor ops).",
        "",
        "Stage B runs `wo`, `out_ball1`, `norm2`, separate-prescaled SwiGLU `CBNorm64`, `w_down`, `out_ball2`, `final_norm`, both gated residuals, and `head` (`107` to `116` ANE ops including `4` anchor ops).",
        "",
        "Host CPU FP64 runs the remaining recall ops: `key_emb`, `val_emb`, `in_norm`, `norm1`, the 4-tap delay mixer, `q`/`k`/`v` normalization, `beta` sigmoid, chunk-16 HouseholderDelta WY, readout `y_rec` normalization, and CSOT/RMD/sink softmax.",
        "",
        f"During checkpoint export, the PyTorch FP32 WY implementation matched sequential recurrence within `max_err = {float(summary['wy_prewrite_fp32_max_err']):.2e}`.",
        "",
        "## Part E: Exact Q15.16 Rational Certification (9 Checkpoints)",
        "",
        f"All 9 deterministic checkpoints (`{int(ck0['params']):,}` parameters, `{float(ck0['causal_leak']):.1f}` causal leak, `torch {env['torch_version']}` ARM64 single-thread) certify `612/612` linear rows exactly in rational arithmetic (`data/cdqi_v4_q15_16_layer_bounds.csv`, `81` rows). All `9/9` checkpoints match the paired M1 Max Metal study bit-for-bit on `weights_sha256` (`ckpt0_canonical = {ck0['weights_sha256'][:12]}...` through `ckpt8_s8 = {ck8['weights_sha256'][:12]}...`).",
        "",
        *t1,
        "",
        "## Part I: Live 16-Core ANE vs CPU FP16 CBNorm64 Overflow Proof",
        "",
        f"Each row pools all `9` frozen checkpoints (`2,304` 64-channel blocks per row, `216` runs in `data/cdqi_v4_cbnorm64_live_ane.csv`). Every `cpuAndNE` run has `cpu_ops == 0` (`4` anchor ops included and `8.00 MiB` of the `>= {min_dcs_cb:.2f} MiB` `ANE0 DCS` reads).",
        "",
        "`Max Err vs FP64` covers non-failed (finite, non-silent-zero) blocks only, which is why `stress_436` `naive_fp16` `cpuOnly` reports `0.00000` at `2,304/2,304` failed blocks.",
        "",
        *t2,
        "",
        f"Separate gate and up prescaling eliminates all three failure modes on both hardware targets, cutting live ANE error at `norm = 436` by `{n436_ane['merr'] / s436_ane['merr']:.1f}x` compared with `naive_fp16` (`{s436_ane['merr']:.5f}` vs `{n436_ane['merr']:.5f}`).",
        "",
        "## Part I + Part E: All 9 Linear Layers and Astra Adaptive 2^p Gain on ANE",
        "",
        "All 9 layers (`612/612` rows) on canonical `ckpt0` run with `0` CPU ops and `0` non-finite outputs across FP16, native 4-bit `Plain W4`, and native 4-bit `W4-H64` (`data/cdqi_v4_ane_projections_and_2p.csv`, `60` rows; op counts include `4` anchor ops). Splitting `w_down` (`64 x 128`) into two 64-channel LUT4 convolutions (Split-K) keeps all `10/0` (`Plain W4`) and `12/0` (`W4-H64`) ops on ANE.",
        "",
        *t3,
        "",
        "Scaling inputs by `2^p` before ANE execution and dividing by `2^p` afterward recovers precision lost to ANE early-zero truncation (V022, where small products with exponent sum below `-16` flush to zero). For `W4-H64`, `V022 EZ Prods/Tok` sums both the `H_64` rotation convolution and the rotated LUT4 convolution.",
        "",
        "Because `w_down` sits more than `1,000x` below `32,767`, `p = 10` (`1,024x` gain) executes with `0` non-finite outputs and `0` Q15.16 overflows in both regimes.",
        "",
        f"On `small_bulk_0p01`, raising `p` from `0` to `10` cuts live ANE error vs `W_hat` by `{sb_f0['rw'] / sb_f10['rw']:.2f}x` (`FP16`), `{sb_p0['rw'] / sb_p10['rw']:.2f}x` (`Plain W4`), and `{sb_h0['rw'] / sb_h10['rw']:.2f}x` (`W4-H64`). It eliminates `{min(ez_reds):.1f}%` to `{max(ez_reds):.1f}%` of V022 early-zero products and lifts emulated Q15.16 SQNR from `{min(sq0s):.2f}` to `{max(sq0s):.2f} dB` up to `{min(sq10s):.2f}` to `{max(sq10s):.2f} dB`.",
        "",
        f"Against original unquantized `W`, `p = 0` to `10` cuts `FP16` error by `{sb_f0['ro'] / sb_f10['ro']:.2f}x`, whereas 4-bit `Plain W4` and `W4-H64` stay flat at `{sb_p0['ro'] / sb_p10['ro']:.2f}x` and `{sb_h0['ro'] / sb_h10['ro']:.2f}x` because 4-bit weight quantization dominates total error.",
        "",
        *t4,
        "",
        "## Part I: End-to-End Live 16-Core ANE Recall (9 Checkpoints)",
        "",
        f"Every row pools all `9` frozen checkpoints (`data/cdqi_v4_ane_recall.csv`, `162` rows, `11,232` live ANE evaluations with `0` CPU ops in Stage A/B and `0` non-finite logits).",
        "",
        f"On `T256_null`, `{int(snull['true_label_collisions'])}/{int(snull['total_examples'])}` (`{float(snull['true_label_collision_pct']):.2f}%`) shuffled targets collide with their unshuffled true labels in this seed draw, accounting for the `{float(snull['cpu_fp32_shuffled_acc_pct']):.2f}%` (`{int(snull['cpu_fp32_shuffled_hits'])}/{int(snull['total_examples'])}`) CPU FP32 accuracy versus `{float(snull['uniform_chance_pct']):.3f}%` uniform chance (`1/32`).",
        "",
        *t5,
        "",
        "## Part I: Unanchored Planner Dispatch Cliff and Tick-2+ Energy Scaling",
        "",
        f"Without a synthetic anchor branch, CoreML's planner keeps a standalone 1-layer normalized `d = 64` CDQI v4 block (`{EXPECTED_1L_NORM_OPS}` ops) on CPU through `S = 256` and switches to ANE at `S = 512` (`data/cdqi_v4_ane_summary.json`, `0` non-finite outputs, `max |x| <= {cliff_max_out:.4f}`).",
        "",
        *t6,
        "",
        f"Stacking 16 unanchored normalized `d = 64` layers (`{EXPECTED_16L_NORM_OPS:,}` ops) shifts dispatch down to `S = 32`. All `24` bursts (`3` randomized rounds per `(S, units)` in `data/cdqi_v4_ane_latency_energy_bursts.csv` and `data/cdqi_v4_ane_latency_energy.csv`) passed with `0` non-finite outputs (`max |x| <= {agg_max_out:.4f}`), `0` rejected SMC reads, and `0.0 < gpu_avg_watts < 1.5 W`.",
        "",
        f"Quiet idle SMC telemetry measured system-total `PSTR = {float(idle['smc_pstr_w']):.2f} W`, `PSVR = {float(idle['smc_psvr_w']):.2f} W`, and `PHPC+PMVR = {float(idle['smc_soc_phpc_pmvr_w']):.2f} W` across `{int(idle['smc_valid_samples'])}` samples (`{int(idle['smc_ticks_seen'])}` ticks, `{int(idle['smc_rejected_reads'])}` rejected reads).",
        "",
        f"Because the uncalibrated `PHPC+PMVR` rail sum exceeds system-total `PSTR` on `{rail_sum_gt_pstr[0]}/{rail_sum_gt_pstr[1]}` bursts, Table 7 reports system-total `PSTR` and `PSVR` directly (with `PHPC+PMVR` kept in the CSVs strictly as a rail sum). Table 7 measures timing and energy of the 16-layer stack rather than 16-layer numerical accuracy.",
        "",
        *t7,
        "",
        f"At `S = 32`, CoreML dispatches 16 layers to ANE prematurely, making `cpuAndNE` `{float(a32['p50_us_median']) / float(c32['p50_us_median']):.2f}x` slower than CPU and `{float(a32['pstr_uj_per_tok_median']) / float(c32['pstr_uj_per_tok_median']):.2f}x` higher in `PSTR` energy per token due to fixed graph dispatch overhead.",
        "",
        f"At `S = 256`, ANE crosses over on energy across all 3 rounds before median latency (`{float(c256['p50_us_median']) / float(a256['p50_us_median']):.2f}x` 3-round median latency, `{float(c256['pstr_uj_per_tok_median']) / float(a256['pstr_uj_per_tok_median']):.2f}x` lower `PSTR`, `{float(c256['delta_pstr_uj_per_tok_median']) / float(a256['delta_pstr_uj_per_tok_median']):.2f}x` lower delta `PSTR`, `{float(c256['psvr_uj_per_tok_median']) / float(a256['psvr_uj_per_tok_median']):.2f}x` lower `PSVR`).",
        "",
        f"At `S = 512`, ANE wins on both speed and energy: `{float(c512['p50_us_median']) / float(a512['p50_us_median']):.2f}x` lower latency, `{float(a512['tok_per_s_median']) / float(c512['tok_per_s_median']):.2f}x` higher throughput, `{float(c512['pstr_uj_per_tok_median']) / float(a512['pstr_uj_per_tok_median']):.2f}x` lower `PSTR`, `{float(c512['delta_pstr_uj_per_tok_median']) / float(a512['delta_pstr_uj_per_tok_median']):.2f}x` lower delta `PSTR`, `{float(c512['psvr_uj_per_tok_median']) / float(a512['psvr_uj_per_tok_median']):.2f}x` lower `PSVR`, and `{float(c512['delta_psvr_uj_per_tok_median']) / float(a512['delta_psvr_uj_per_tok_median']):.2f}x` lower delta `PSVR`.",
        "",
        "## Build, Reproduce, and Offline Verification",
        "",
        "The native Objective-C++ runner compiles into `../bin/cdqi_v4_ane_runner` so zero binaries sit inside this study folder. Passing `SENSE_DIR=/nonexistent` builds standalone without live telemetry. `make selftest` runs a CPU-only binary16 arithmetic selftest (it loads no CoreML model).",
        "",
        "```sh",
        "# Offline verification (pure Python 3 stdlib, Linux or macOS)",
        "./r4.sh",
        "",
        "# Build native CoreML runner and run CPU-only binary16 arithmetic selftest (macOS)",
        "make build",
        "make selftest",
        "",
        "# Standalone zero-telemetry build",
        "make SENSE_DIR=/nonexistent build",
        "```",
        "",
        "## Scope Limitations and Falsification Boundaries",
        "",
        "- **Arithmetic boundary:** Apple's M1 Max ANE executes binary16 activations and native 4-bit LUT weights rather than native signed `Q15.16` integer arithmetic. All `Q15.16` bounds and SQNR numbers are exact rational proofs and integer emulations, while ANE results measure live FP16 and `constexpr_lut_to_dense` hardware behavior.",
        f"- **Model scale and training scope:** Measurements cover the 1-layer `d = 64` synthetic direct-KV recall task (`{int(ck0['params']):,}` parameters, 280 training steps on ARM64 PyTorch `{env['torch_version']}`) up to `T = 512` on ANE, plus stacked 16-layer unanchored normalized timing graphs (which omit embeddings, `w_beta`, delay, WY, CSOT/RMD softmax, and `head`). Larger hidden dimensions or multi-billion-parameter language models are not tested here.",
        "- **Host platform scope:** Live ANE latency, `IOReport`, and `AppleSMC` readings come from one M1 Max host (`MacBookPro18,2`, macOS `27.2.1`, AC power). Floating-point training on x86-64 yields slightly different checkpoint weights than ARM64.",
        "- **Falsification triggers:** Any verified run showing non-zero `cpu_ops` on anchored ANE runs, any non-finite output on unanchored normalized timing runs, any NaN, Inf, silent zero, or distorted block (`>0.5`) in separate-prescaled FP16 `CBNorm64`, any Q15.16 row bound exceeding `32,767`, or any byte mismatch between `README.md` and `data/` falsifies the claims above.",
    ]
    return "\n".join(lines) + "\n"


def verify_datasets_and_readme(root: Path, checks: list[dict[str, Any]]) -> None:
    data = root / "data"
    sum_p = data / "cdqi_v4_ane_summary.json"
    lb_p = data / "cdqi_v4_q15_16_layer_bounds.csv"
    cb_p = data / "cdqi_v4_cbnorm64_live_ane.csv"
    pr_p = data / "cdqi_v4_ane_projections_and_2p.csv"
    rc_p = data / "cdqi_v4_ane_recall.csv"
    bu_p = data / "cdqi_v4_ane_latency_energy_bursts.csv"
    ag_p = data / "cdqi_v4_ane_latency_energy.csv"
    rd_p = root / "README.md"

    for nm, p in [
        ("summary", sum_p), ("layer_bounds", lb_p), ("cbnorm64", cb_p),
        ("projections", pr_p), ("recall", rc_p), ("bursts", bu_p), ("agg", ag_p), ("readme", rd_p),
    ]:
        if not p.is_file():
            _add(checks, f"file_present_{nm}", False, f"missing {p.name}")
            return

    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    nonfin_json = _check_json_finite(summary)
    lb_rows = _read_csv(lb_p)
    cb_rows = _read_csv(cb_p)
    pr_rows = _read_csv(pr_p)
    rc_rows = _read_csv(rc_p)
    bu_rows = _read_csv(bu_p)
    ag_rows = _read_csv(ag_p)

    # 1. Exact Q15.16 rational layer bounds (81 rows)
    lb_bad: list[str] = []
    lb_worst_by_ckpt: dict[str, tuple[Fraction, str, int]] = {}
    lb_by_layer: dict[str, list[dict[str, Any]]] = {l: [] for l in LAYER_NAMES}
    try:
        if len(lb_rows) != 81:
            lb_bad.append(f"rows={len(lb_rows)}!=81")
        layer_spec = {n: (r, c, b) for n, r, c, b in EXPECTED_LAYERS}
        ckpt_spec = {cid: (isd, dsd, sha) for cid, isd, dsd, sha in EXPECTED_CKPTS}
        seen_pairs: set[tuple[str, str]] = set()
        rows_sum_by_ckpt: dict[str, int] = {cid: 0 for cid, _, _, _ in EXPECTED_CKPTS}
        for r in lb_rows:
            cid = r["checkpoint_id"]
            ln = r["layer"]
            if cid not in ckpt_spec or ln not in layer_spec:
                lb_bad.append(f"bad_key:{cid}/{ln}")
                continue
            seen_pairs.add((cid, ln))
            exp_r, exp_c, exp_b = layer_spec[ln]
            exp_isd, exp_dsd, _ = ckpt_spec[cid]
            if (
                _exact_int(r["init_seed"]) != exp_isd
                or _exact_int(r["data_seed"]) != exp_dsd
                or _exact_int(r["rows"]) != exp_r
                or _exact_int(r["cols"]) != exp_c
                or _exact_int(r["has_bias"]) != exp_b
            ):
                lb_bad.append(f"schema:{cid}/{ln}")
            rows_sum_by_ckpt[cid] += exp_r
            wq_row = _exact_int(r["worst_q15_row"])
            wl1_row = _exact_int(r["worst_f16_l1_row"])
            q_frac = Fraction(_exact_int(r["worst_q15_bound_num"]), _exact_int(r["worst_q15_bound_den"]))
            l1_frac = Fraction(_exact_int(r["worst_f16_l1_num"]), _exact_int(r["worst_f16_l1_den"]))
            rna_frac = Fraction(_exact_int(r["rna_drift_num"]), _exact_int(r["rna_drift_den"]))
            q_val = _finite_float(r["worst_q15_bound"])
            head_val = _finite_float(r["q15_headroom_x"])
            l1_val = _finite_float(r["worst_f16_l1"])
            if not (
                0 <= wq_row < exp_r
                and 0 <= wl1_row < exp_r
                and Fraction(0, 1) < q_frac < Fraction(32767, 1)
                and abs(float(q_frac) - q_val) <= 1e-5
                and abs(round(32767.0 / float(q_frac), 2) - head_val) <= 0.011
                and Fraction(0, 1) < l1_frac < Fraction(32767, 1)
                and abs(float(l1_frac) - l1_val) <= 1e-5
                and rna_frac == Fraction(exp_c, 1 << 17)
            ):
                lb_bad.append(f"bound:{cid}/{ln}")
            cur = lb_worst_by_ckpt.get(cid)
            if cur is None or q_frac > cur[0]:
                lb_worst_by_ckpt[cid] = (q_frac, ln, wq_row)
            lb_by_layer[ln].append({
                "checkpoint_id": cid,
                "rows": exp_r,
                "cols": exp_c,
                "q": float(q_frac),
                "headroom": head_val,
                "l1": float(l1_frac),
            })
        if len(seen_pairs) != 81 or any(v != 612 for v in rows_sum_by_ckpt.values()):
            lb_bad.append("coverage!=81_or_612")
    except Exception as exc:
        lb_bad.append(f"exc:{exc}")
    _add(
        checks,
        "part_e_q15_16_layer_bounds",
        len(lb_bad) == 0,
        f"rows={len(lb_rows)}, bad={lb_bad[:5]}",
    )

    # 2. Summary JSON, pinned 9 checkpoints, idle SMC, RoPE contrast, 1L normalized cliff, shuffled null
    sum_bad: list[str] = []
    idle_soc_w = 0.0
    idle_psvr_w = 0.0
    idle_pstr_w = 0.0
    try:
        expected_top_keys = {
            "study", "reference_pr", "reference_commit", "runtime_env",
            "wy_prewrite_fp32_max_err", "total_checkpoints", "rope_baseline_params",
            "checkpoints", "idle_smc_baseline", "rope_baseline_ane_contrast",
            "unanchored_1layer_dispatch_cliff", "shuffled_null_eval",
        }
        if set(summary.keys()) != expected_top_keys:
            sum_bad.append("unexpected_top_keys")
        if nonfin_json:
            sum_bad.append(f"nonfin:{nonfin_json[:3]}")
        if summary.get("study") != "cdqi_v4_apple_m1max_16c_ane":
            sum_bad.append("study_id")
        if summary.get("reference_pr") != "Moissanite-Labs/holosphere#31":
            sum_bad.append("reference_pr")
        if summary.get("reference_commit") != EXPECTED_REF_COMMIT:
            sum_bad.append("reference_commit_pin")
        env = summary["runtime_env"]
        if not (
            _exact_int(env["torch_num_threads"]) == 1
            and env["deterministic_algorithms"] is True
            and env["machine"] == "arm64"
            and all(isinstance(env.get(k), str) and len(env[k]) > 0 for k in ("python_version", "torch_version", "numpy_version", "platform", "coremltools_version"))
        ):
            sum_bad.append("runtime_env")
        wy_err = _finite_float(summary["wy_prewrite_fp32_max_err"])
        if not (0.0 < wy_err < 2e-6):
            sum_bad.append(f"wy_err={wy_err}")
        if _exact_int(summary["total_checkpoints"]) != 9 or _exact_int(summary["rope_baseline_params"]) != 45312:
            sum_bad.append("counts")

        ckpts = summary["checkpoints"]
        if len(ckpts) != 9:
            sum_bad.append(f"ckpts={len(ckpts)}")
        for c, (exp_cid, exp_isd, exp_dsd, exp_sha) in zip(ckpts, EXPECTED_CKPTS):
            sha = str(c["weights_sha256"])
            loss = _finite_float(c["final_train_loss"])
            q_frac = Fraction(_exact_int(c["q15_16_worst_row_bound_num"]), _exact_int(c["q15_16_worst_row_bound_den"]))
            lb_w = lb_worst_by_ckpt.get(exp_cid)
            if not (
                c["checkpoint_id"] == exp_cid
                and _exact_int(c["init_seed"]) == exp_isd
                and _exact_int(c["data_seed"]) == exp_dsd
                and sha == exp_sha
                and _exact_int(c["params"]) == 45958
                and _finite_float(c["causal_leak"]) == 0.0
                and 0.001 < loss < 0.05
                and _exact_int(c["q15_16_rows_certified"]) == 612
                and lb_w is not None
                and q_frac == lb_w[0]
                and c["q15_16_worst_layer"] == lb_w[1]
                and _exact_int(c["q15_16_worst_row_idx"]) == lb_w[2]
                and abs(round(float(q_frac), 4) - _finite_float(c["q15_16_worst_row_bound"])) <= 1e-4
                and abs(round(32767.0 / float(q_frac), 2) - _finite_float(c["q15_16_headroom_x"])) <= 0.011
            ):
                sum_bad.append(f"ckpt:{exp_cid}")
            c_acc_map = c["cpu_fp32_acc_pct"]
            if set(c_acc_map.keys()) != {t[0] for t in EXPECTED_EVAL_TAGS}:
                sum_bad.append(f"ckpt_acc_keys:{exp_cid}")
            for tag, _, _, is_null in EXPECTED_EVAL_TAGS:
                av = _finite_float(c_acc_map[tag])
                if is_null:
                    if not (0.0 <= av <= 15.0):
                        sum_bad.append(f"null_acc:{exp_cid}:{av}")
                else:
                    if not (85.0 <= av <= 100.0):
                        sum_bad.append(f"acc:{exp_cid}:{tag}:{av}")

        idle = summary["idle_smc_baseline"]
        idle_phpc = _finite_float(idle["smc_phpc_w"])
        idle_pmvr = _finite_float(idle["smc_pmvr_w"])
        idle_soc_w = _finite_float(idle["smc_soc_phpc_pmvr_w"])
        idle_psvr_w = _finite_float(idle["smc_psvr_w"])
        idle_pstr_w = _finite_float(idle["smc_pstr_w"])
        idle_tdie = _finite_float(idle["hid_tdie0_c"])
        if not (
            _exact_int(idle["have_m1max_sense"]) == 1
            and _exact_int(idle["smc_valid"]) == 1
            and _exact_int(idle["smc_valid_samples"]) >= 2
            and _exact_int(idle["smc_ticks_seen"]) >= 2
            and _exact_int(idle["smc_rejected_reads"]) == 0
            and abs((idle_phpc + idle_pmvr) - idle_soc_w) < 1e-3
            and 0.0 < idle_psvr_w < 5.5
            and 0.0 < idle_soc_w < 16.0
            and idle_pstr_w > idle_psvr_w
            and 15.0 < idle_tdie < 95.0
        ):
            sum_bad.append("idle_smc_baseline")

        rope = summary["rope_baseline_ane_contrast"]
        rtrace = rope["safe_live_ane_trace"]
        if not (
            _exact_int(rope["aligned_channel_j_star"]) == 146
            and _exact_int(rope["live_ane_ops"]) == 8
            and _exact_int(rope["live_cpu_ops"]) == 0
            and len(rtrace) == 5
        ):
            sum_bad.append("rope_header")
        else:
            exp_norms = [11.8, 16.0, 64.0, 128.0, 256.0]
            base_r = _finite_float(rtrace[4]["fp64_relu2_max"]) / (256.0 ** 2)
            base_wd = _finite_float(rtrace[4]["fp64_wdown_max"]) / (256.0 ** 2)
            exp_thresh = math.sqrt(65504.0 / base_r)
            exp_r2_436 = base_r * (436.0 ** 2)
            exp_wd_436 = base_wd * (436.0 ** 2)
            if not (
                abs(_finite_float(rope["fp16_relu2_overflow_norm_threshold"]) - exp_thresh) < 0.05
                and abs(_finite_float(rope["fp64_relu2_max_at_436"]) - exp_r2_436) < 2.0
                and abs(_finite_float(rope["fp64_wdown_max_at_436"]) - exp_wd_436) < 2.0
                and _finite_float(rope["fp64_relu2_max_at_436"]) > 65504.0
                and _finite_float(rope["fp64_wdown_max_at_436"]) > 32767.0
            ):
                sum_bad.append("rope_quadratic_cross_consistency")
            for pt, en in zip(rtrace, exp_norms):
                nv = _finite_float(pt["norm"])
                r2 = _finite_float(pt["fp64_relu2_max"])
                wd64 = _finite_float(pt["fp64_wdown_max"])
                wdane = _finite_float(pt["live_ane_wdown_max"])
                if not (
                    abs(nv - en) < 1e-6
                    and abs(r2 / (nv * nv) - base_r) < 1e-2
                    and abs(wd64 / (nv * nv) - base_wd) < 1e-2
                    and wd64 > 0.0
                    and abs(wdane - wd64) / wd64 < 0.01
                ):
                    sum_bad.append(f"rope_pt:{en}")

        cliff = summary["unanchored_1layer_dispatch_cliff"]
        exp_cliff_s = [1, 32, 256, 512, 1024, 2048]
        if len(cliff) != 6 or [_exact_int(x["seq_len"]) for x in cliff] != exp_cliff_s:
            sum_bad.append("cliff_lens")
        else:
            for x in cliff:
                sv = _exact_int(x["seq_len"])
                ao = _exact_int(x["ane_ops"])
                co = _exact_int(x["cpu_ops"])
                p50 = _finite_float(x["p50_us"])
                dcs = _finite_float(x["ane0_dcs_rd_kib"])
                onf = _exact_int(x["output_nonfinite_count"])
                omx = _finite_float(x["output_max_abs"])
                if not (onf == 0 and 0.5 < omx < 20.0):
                    sum_bad.append(f"cliff_finite:{sv}")
                if sv < 512:
                    if not (ao == 0 and co == EXPECTED_1L_NORM_OPS and 10.0 < p50 < 1000.0 and 0.0 <= dcs < 10.0):
                        sum_bad.append(f"cliff_cpu:{sv}")
                else:
                    if not (ao == EXPECTED_1L_NORM_OPS and co == 0 and 50.0 < p50 < 3000.0 and dcs > 100.0):
                        sum_bad.append(f"cliff_ane:{sv}")

        snull = summary["shuffled_null_eval"]
        n_tot = _exact_int(snull["total_examples"])
        n_col = _exact_int(snull["true_label_collisions"])
        n_hit = _exact_int(snull["cpu_fp32_shuffled_hits"])
        if not (
            n_tot == 864
            and abs(_finite_float(snull["uniform_chance_pct"]) - 3.125) < 1e-9
            and 0 < n_col < 100
            and abs(_finite_float(snull["true_label_collision_pct"]) - round(100.0 * n_col / n_tot, 2)) < 1e-6
            and 0 < n_hit < 100
            and abs(_finite_float(snull["cpu_fp32_shuffled_acc_pct"]) - round(100.0 * n_hit / n_tot, 2)) < 1e-6
        ):
            sum_bad.append("shuffled_null")
    except Exception as exc:
        sum_bad.append(f"exc:{exc}")
    _add(
        checks,
        "summary_json_and_checkpoints",
        len(sum_bad) == 0,
        f"nonfin={len(nonfin_json)}, bad={sum_bad[:5]}",
    )

    # 3. CBNorm64 live 16c ANE vs CPU FP16 overflow proof (216 rows)
    cb_bad: list[str] = []
    cb_pool: dict[tuple[str, str, str], dict[str, Any]] = {}
    try:
        if len(cb_rows) != 216:
            cb_bad.append(f"rows={len(cb_rows)}!=216")
        seen_cb: set[tuple[str, str, str, str]] = set()
        for r in cb_rows:
            cid = r["checkpoint_id"]
            var = r["variant"]
            reg = r["norm_regime"]
            u = r["units"]
            if var not in EXPECTED_CB_VARIANTS or reg not in EXPECTED_CB_REGIMES or u not in ("cpuOnly", "cpuAndNE"):
                cb_bad.append(f"key:{cid}/{var}/{reg}/{u}")
                continue
            seen_cb.add((cid, var, reg, u))
            exp_ops = EXPECTED_CB_VARIANTS[var]
            ao = _exact_int(r["ane_ops"])
            co = _exact_int(r["cpu_ops"])
            dcs = _finite_float(r["ane0_dcs_rd_mib"])
            btot = _exact_int(r["blocks_total"])
            nb = _exact_int(r["nan_blocks"])
            ib = _exact_int(r["inf_blocks"])
            sz = _exact_int(r["silent_zero_blocks"])
            db = _exact_int(r["distorted_blocks_gt0p5"])
            merr = _finite_float(r["max_abs_err_vs_fp64"])
            rmse = _finite_float(r["rmse_vs_fp64"])
            mz = _finite_float(r["max_z_abs"])
            mwd = _finite_float(r["w_down_max_abs"])
            inm = _finite_float(r["input_norm_max"])
            if u == "cpuAndNE":
                if not (ao == exp_ops and co == 0 and dcs >= 5.0):
                    cb_bad.append(f"ane_ops:{cid}/{var}/{reg}")
            else:
                if not (ao == 0 and co == exp_ops and 0.0 <= dcs < 0.5):
                    cb_bad.append(f"cpu_ops:{cid}/{var}/{reg}")
            all_failed = (nb + ib + sz) == btot
            err_ok = (merr == 0.0 and rmse == 0.0 and mz == 0.0 and mwd == 0.0) if all_failed else (0.0 < rmse <= merr + 1e-12 and 0.5 < mz <= 16.0 and 0.5 < mwd <= 35.0)
            inm_ok = (
                (1.0 < inm < 20.0) if reg == "real_t256"
                else (abs(inm - 16.0) < 1e-3) if reg == "spec_16"
                else (abs(inm - 64.0) < 1e-3) if reg == "stress_64"
                else (abs(inm - 436.0) < 1e-3)
            )
            if not (
                btot == 256
                and min(nb, ib, sz, db) >= 0
                and (nb + ib + sz + db) <= btot
                and err_ok
                and inm_ok
            ):
                cb_bad.append(f"vals:{cid}/{var}/{reg}/{u}")
            gk = (reg, var, u)
            acc = cb_pool.setdefault(gk, {"ao": ao, "co": co, "nan": 0, "inf": 0, "sz": 0, "dist": 0, "merr": 0.0, "mwd": 0.0, "tot": 0, "min_dcs": dcs})
            acc["nan"] += nb
            acc["inf"] += ib
            acc["sz"] += sz
            acc["dist"] += db
            acc["merr"] = max(acc["merr"], merr)
            acc["mwd"] = max(acc["mwd"], mwd)
            acc["tot"] += btot
            acc["min_dcs"] = min(acc["min_dcs"], dcs)

        if len(seen_cb) != 216:
            cb_bad.append(f"unique={len(seen_cb)}!=216")
        for reg in EXPECTED_CB_REGIMES:
            for u in ("cpuOnly", "cpuAndNE"):
                sp = cb_pool[(reg, "separate_gate_up_prescaled_fp16", u)]
                if not (sp["nan"] == 0 and sp["inf"] == 0 and sp["sz"] == 0 and sp["dist"] == 0 and 0.0 < sp["merr"] < 0.1):
                    cb_bad.append(f"sep_fail:{reg}/{u}")
        if cb_pool[("spec_16", "naive_fp16", "cpuOnly")]["sz"] < 1:
            cb_bad.append("spec16_cpu_no_sz")
        if cb_pool[("stress_64", "naive_fp16", "cpuOnly")]["sz"] < 1500:
            cb_bad.append("stress64_cpu_sz_low")
        if (
            cb_pool[("stress_64", "naive_fp16", "cpuAndNE")]["sz"] != 0
            or cb_pool[("stress_64", "naive_fp16", "cpuAndNE")]["nan"] != 0
        ):
            cb_bad.append("stress64_ane_unexpected_fail")
        n436_cpu = cb_pool[("stress_436", "naive_fp16", "cpuOnly")]
        n436_ane = cb_pool[("stress_436", "naive_fp16", "cpuAndNE")]
        p436_cpu = cb_pool[("stress_436", "product_prescaled_fp16", "cpuOnly")]
        p436_ane = cb_pool[("stress_436", "product_prescaled_fp16", "cpuAndNE")]
        if not (
            n436_cpu["nan"] + n436_cpu["sz"] == 2304
            and n436_cpu["nan"] == p436_cpu["nan"]
            and n436_ane["nan"] == 0
            and n436_ane["sz"] == 0
            and n436_ane["dist"] > 0
            and n436_ane["merr"] > 1.0
            and p436_cpu["nan"] > 0
            and p436_cpu["sz"] == 0
            and p436_ane["nan"] == 0
            and p436_ane["sz"] == p436_cpu["nan"]
        ):
            cb_bad.append("stress436_three_way_split")
    except Exception as exc:
        cb_bad.append(f"exc:{exc}")
    _add(
        checks,
        "part_i_cbnorm64_live_ane",
        len(cb_bad) == 0,
        f"rows={len(cb_rows)}, bad={cb_bad[:5]}",
    )

    # 4. All 9 layers + Astra 2^p gain sweep (60 rows)
    pr_bad: list[str] = []
    pr_index: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    try:
        if len(pr_rows) != 60:
            pr_bad.append(f"rows={len(pr_rows)}!=60")
        layer_spec = {n: (r, c) for n, r, c, _ in EXPECTED_LAYERS}
        for r in pr_rows:
            ln = r["layer"]
            fmt = r["weight_fmt"]
            reg = r["regime"]
            pg = _exact_int(r["p_gain"])
            pcap = _exact_int(r["p_cap"])
            if ln not in layer_spec or fmt not in EXPECTED_WEIGHT_FMTS or reg not in ("real_t256", "small_bulk_0p01"):
                pr_bad.append(f"key:{ln}/{fmt}/{reg}")
                continue
            exp_r, exp_c = layer_spec[ln]
            b_cert = _finite_float(r["b_p_cert"])
            x_inf = _finite_float(r["x_inf"])
            rna = _finite_float(r["rna_drift"])
            ao = _exact_int(r["ane_ops"])
            co = _exact_int(r["cpu_ops"])
            dcs = _finite_float(r["ane0_dcs_rd_mib"])
            nonfin = _exact_int(r["nonfinite_count"])
            mpre = _finite_float(r["max_ane_pre_unscale"])
            ez = _finite_float(r["v022_ez_prods_per_tok"])
            ro = _finite_float(r["rmse_vs_orig_w_fp64"])
            lo = _finite_float(r["linf_vs_orig_w_fp64"])
            rw = _finite_float(r["rmse_vs_w_hat_fp64"])
            lw = _finite_float(r["linf_vs_w_hat_fp64"])
            sqnr = _finite_float(r["q15_16_emul_sqnr_db"])
            ovf = _exact_int(r["q15_16_emul_overflows"])
            c0_q15 = [x["q"] for x in lb_by_layer[ln] if x["checkpoint_id"] == "ckpt0_canonical"][0]
            l2_cert_ok = ((1 << pg) * c0_q15 * (1.0 if fmt == "fp16" else 1.05) + rna) < 32767.0
            l1_cert_ok = (reg == "real_t256" and pg >= 8) or (((1 << pg) * b_cert + rna) < 32767.0)
            if not (
                _exact_int(r["rows"]) == exp_r
                and _exact_int(r["cols"]) == exp_c
                and pcap == 10
                and 0 <= pg <= pcap
                and b_cert > 0.0
                and x_inf > 0.0
                and abs(rna - exp_c / 131072.0) < 1e-12
                and l2_cert_ok
                and l1_cert_ok
                and (1 << pg) * x_inf <= 65504.0
                and co == 0
                and ao >= 6
                and dcs >= 5.0
                and nonfin == 0
                and 0.0 < mpre <= (1 << pg) * b_cert + 1e-2
                and mpre < 32767.0
                and ez >= 0.0
                and 0.0 < ro <= lo + 1e-12
                and lo < 5.0
                and 0.0 < rw <= lw + 1e-12
                and lw < 1.0
                and sqnr > 60.0
                and ovf == 0
            ):
                pr_bad.append(f"row:{ln}/{fmt}/{reg}/p{pg}")
            pr_index[(ln, fmt, reg, pg)] = {
                "rows": exp_r, "cols": exp_c, "ao": ao, "co": co,
                "mpre": mpre, "ez": ez, "ro": ro, "rw": rw, "sqnr": sqnr, "ovf": ovf,
            }
        for ln in LAYER_NAMES:
            for fmt in EXPECTED_WEIGHT_FMTS:
                if (ln, fmt, "real_t256", 0) not in pr_index:
                    pr_bad.append(f"missing_p0:{ln}/{fmt}")
        for reg in ("real_t256", "small_bulk_0p01"):
            for fmt in EXPECTED_WEIGHT_FMTS:
                sqnrs = []
                for pg in (0, 2, 4, 6, 8, 10):
                    if ("w_down", fmt, reg, pg) not in pr_index:
                        pr_bad.append(f"missing_2p:{fmt}/{reg}/p{pg}")
                    else:
                        sqnrs.append(pr_index[("w_down", fmt, reg, pg)]["sqnr"])
                if len(sqnrs) == 6 and any(sqnrs[i + 1] < sqnrs[i] - 1e-9 for i in range(5)):
                    pr_bad.append(f"nonmono_sqnr:{fmt}/{reg}")
            if reg == "small_bulk_0p01":
                for fmt in EXPECTED_WEIGHT_FMTS:
                    r0 = pr_index[("w_down", fmt, reg, 0)]
                    r10 = pr_index[("w_down", fmt, reg, 10)]
                    if not (r0["rw"] / r10["rw"] > 5.0 and r10["ez"] < 0.05 * r0["ez"]):
                        pr_bad.append(f"small_bulk_gain:{fmt}")
    except Exception as exc:
        pr_bad.append(f"exc:{exc}")
    _add(
        checks,
        "part_i_e_projections_and_2p",
        len(pr_bad) == 0,
        f"rows={len(pr_rows)}, bad={pr_bad[:5]}",
    )

    # 5. End-to-end live 16c ANE recall (162 rows, 11,232 evals)
    rc_bad: list[str] = []
    rc_pool: dict[tuple[str, str], dict[str, Any]] = {}
    wins = losses = ties = 0
    tag_counts: dict[str, tuple[int, int]] = {}
    try:
        if len(rc_rows) != 162:
            rc_bad.append(f"rows={len(rc_rows)}!=162")
        tag_spec = {t: (sl, ne, nl) for t, sl, ne, nl in EXPECTED_EVAL_TAGS}
        ckpt_acc_ref = {c["checkpoint_id"]: c["cpu_fp32_acc_pct"] for c in summary["checkpoints"]}
        seen_rc: set[tuple[str, str, str]] = set()
        rc_cell: dict[tuple[str, str, str], float] = {}
        total_evals = 0
        for r in rc_rows:
            cid = r["checkpoint_id"]
            tag = r["eval_tag"]
            fmt = r["weight_fmt"]
            if cid not in ckpt_acc_ref or tag not in tag_spec or fmt not in EXPECTED_WEIGHT_FMTS:
                rc_bad.append(f"key:{cid}/{tag}/{fmt}")
                continue
            seen_rc.add((cid, tag, fmt))
            exp_sl, exp_ne, exp_nl = tag_spec[tag]
            exp_sa, exp_sb = EXPECTED_RECALL_OPS[fmt]
            total_evals += _exact_int(r["n_examples"])
            c_acc = _finite_float(r["cpu_fp32_acc_pct"])
            a_acc = _finite_float(r["ane_acc_pct"])
            par = _finite_float(r["cpu_argmax_parity_pct"])
            mle = _finite_float(r["max_logit_err"])
            rle = _finite_float(r["rmse_logit_err"])
            if not (
                _exact_int(r["seq_len"]) == exp_sl
                and _exact_int(r["n_examples"]) == exp_ne
                and _exact_int(r["is_shuffled_null"]) == exp_nl
                and _exact_int(r["stageA_ane_ops"]) == exp_sa
                and _exact_int(r["stageB_ane_ops"]) == exp_sb
                and _exact_int(r["total_cpu_ops"]) == 0
                and _exact_int(r["nonfinite_logits"]) == 0
                and abs(c_acc - _finite_float(ckpt_acc_ref[cid][tag])) < 1e-3
                and 0.0 <= a_acc <= 100.0
                and 0.0 <= par <= 100.0
                and 0.0 < rle <= mle + 1e-12
                and mle < 25.0
            ):
                rc_bad.append(f"row:{cid}/{tag}/{fmt}")
            rc_cell[(cid, tag, fmt)] = a_acc
            gk = (tag, fmt)
            ent = rc_pool.setdefault(gk, {"n": 0, "cpu": [], "ane": [], "par": []})
            ent["n"] += exp_ne
            ent["cpu"].append(c_acc)
            ent["ane"].append(a_acc)
            ent["par"].append(par)

        if len(seen_rc) != 162 or total_evals != 11232:
            rc_bad.append(f"coverage:{len(seen_rc)}/{total_evals}")
        for tag, _, _, is_null in EXPECTED_EVAL_TAGS:
            f_m = statistics.mean(rc_pool[(tag, "fp16")]["ane"])
            f_p = statistics.mean(rc_pool[(tag, "fp16")]["par"])
            c_m = statistics.mean(rc_pool[(tag, "fp16")]["cpu"])
            p_m = statistics.mean(rc_pool[(tag, "lut4_w4_plain")]["ane"])
            h_m = statistics.mean(rc_pool[(tag, "lut4_w4_h64")]["ane"])
            if is_null:
                if abs(round(c_m, 2) - _finite_float(summary["shuffled_null_eval"]["cpu_fp32_shuffled_acc_pct"])) > 0.02:
                    rc_bad.append("null_summary_mismatch")
                if max(c_m, f_m, p_m, h_m) > 10.0:
                    rc_bad.append("null_too_high")
            else:
                if not (abs(f_p - 100.0) < 1e-9 and abs(f_m - c_m) < 1e-9 and (c_m - p_m) <= 1.0 and (c_m - h_m) <= 1.0):
                    rc_bad.append(f"recall_inv:{tag}")
                pc = sum(round(rc_cell[(cid, tag, "lut4_w4_plain")] * 64 / 100.0) for cid, _, _, _ in EXPECTED_CKPTS)
                hc = sum(round(rc_cell[(cid, tag, "lut4_w4_h64")] * 64 / 100.0) for cid, _, _, _ in EXPECTED_CKPTS)
                tag_counts[tag] = (pc, hc)
                for cid, _, _, _ in EXPECTED_CKPTS:
                    pv = rc_cell[(cid, tag, "lut4_w4_plain")]
                    hv = rc_cell[(cid, tag, "lut4_w4_h64")]
                    if hv > pv + 1e-9:
                        wins += 1
                    elif hv < pv - 1e-9:
                        losses += 1
                    else:
                        ties += 1
    except Exception as exc:
        rc_bad.append(f"exc:{exc}")
    _add(
        checks,
        "part_i_end2end_ane_recall",
        len(rc_bad) == 0,
        f"rows={len(rc_rows)}, bad={rc_bad[:5]}",
    )

    # 6. 24 GPU-gated finite normalized Tick-2+ bursts + all 31 columns of 8 aggregate rows
    en_bad: list[str] = []
    ag_map: dict[tuple[int, str], dict[str, str]] = {}
    try:
        if len(bu_rows) != 24 or len(ag_rows) != 8:
            en_bad.append(f"counts={len(bu_rows)}/{len(ag_rows)}")
        by_arm: dict[tuple[int, str], list[dict[str, float]]] = {}
        seen_b: set[tuple[int, str, int]] = set()
        for r in bu_rows:
            sv = _exact_int(r["seq_len"])
            u = r["units"]
            rnd = _exact_int(r["round"])
            if sv not in (1, 32, 256, 512) or u not in ("cpuAndNE", "cpuOnly") or rnd not in (1, 2, 3):
                en_bad.append(f"bkey:{sv}/{u}/{rnd}")
                continue
            seen_b.add((sv, u, rnd))
            ao = _exact_int(r["ane_ops"])
            co = _exact_int(r["cpu_ops"])
            iters = _exact_int(r["completed_iters"])
            bs = _finite_float(r["burst_s"])
            onf = _exact_int(r["output_nonfinite_count"])
            omx = _finite_float(r["output_max_abs"])
            p50 = _finite_float(r["p50_us"])
            p95 = _finite_float(r["p95_us"])
            ips = _finite_float(r["throughput_ips"])
            toks = _finite_float(r["tok_per_s"])
            dcs = _finite_float(r["ane0_dcs_rd_kib"])
            gpu = _finite_float(r["gpu_avg_watts"])
            ticks = _exact_int(r["smc_ticks_seen"])
            samps = _exact_int(r["smc_valid_samples"])
            rej = _exact_int(r["smc_rejected_reads"])
            phpc = _finite_float(r["smc_phpc_w"])
            pmvr = _finite_float(r["smc_pmvr_w"])
            rsum = _finite_float(r["smc_rail_sum_phpc_pmvr_w"])
            psvr = _finite_float(r["smc_psvr_w"])
            pstr = _finite_float(r["smc_pstr_w"])
            pstruj = _finite_float(r["pstr_uj_per_tok"])
            dpstruj = _finite_float(r["delta_pstr_uj_per_tok"])
            puj = _finite_float(r["psvr_uj_per_tok"])
            dpuj = _finite_float(r["delta_psvr_uj_per_tok"])
            rsuj = _finite_float(r["rail_sum_phpc_pmvr_uj_per_tok"])
            drsuj = _finite_float(r["delta_rail_sum_phpc_pmvr_uj_per_tok"])
            tdie = _finite_float(r["hid_tdie0_c"])

            exp_ane = (u == "cpuAndNE" and sv >= 32)
            if exp_ane:
                if not (ao == EXPECTED_16L_NORM_OPS and co == 0 and dcs > 1500.0):
                    en_bad.append(f"ane_dispatch:{sv}/{u}/r{rnd}")
            else:
                if not (ao == 0 and co == EXPECTED_16L_NORM_OPS and 0.0 <= dcs < 10.0):
                    en_bad.append(f"cpu_dispatch:{sv}/{u}/r{rnd}")
            if not (
                _exact_int(r["depth_layers"]) == 16
                and iters >= 100
                and bs >= 2.5
                and onf == 0
                and 0.5 < omx < 20.0
                and 0.0 < p50 <= p95 < 30000.0
                and abs(toks - ips * sv) <= max(1.0, 0.0005 * toks)
                and 0.0 < gpu < 1.5
                and ticks >= 2
                and samps >= 2
                and rej == 0
                and abs((phpc + pmvr) - rsum) < 0.01
                and 0.0 < psvr < 15.0
                and pstr > psvr
                and abs(pstruj - (pstr * 1e6) / toks) <= max(0.05, 0.001 * pstruj)
                and abs(dpstruj - (max(pstr - idle_pstr_w, 0.0) * 1e6) / toks) <= max(0.05, 0.002 * max(dpstruj, 1.0))
                and abs(puj - (psvr * 1e6) / toks) <= max(0.05, 0.001 * puj)
                and abs(dpuj - (max(psvr - idle_psvr_w, 0.0) * 1e6) / toks) <= max(0.05, 0.002 * max(dpuj, 1.0))
                and abs(rsuj - (rsum * 1e6) / toks) <= max(0.05, 0.001 * rsuj)
                and abs(drsuj - (max(rsum - idle_soc_w, 0.0) * 1e6) / toks) <= max(0.05, 0.002 * max(drsuj, 1.0))
                and 15.0 < tdie < 105.0
            ):
                en_bad.append(f"burst_inv:{sv}/{u}/r{rnd}")
            by_arm.setdefault((sv, u), []).append({
                "ao": float(ao), "co": float(co), "onf": float(onf), "omx": omx, "rej": float(rej),
                "p50": p50, "p95": p95, "toks": toks, "dcs": dcs, "gpu": gpu,
                "pstr": pstr, "psvr": psvr, "rsum": rsum,
                "pstruj": pstruj, "dpstruj": dpstruj, "puj": puj, "dpuj": dpuj, "rsuj": rsuj, "drsuj": drsuj, "tdie": tdie,
            })

        if len(seen_b) != 24:
            en_bad.append(f"unique_bursts={len(seen_b)}")

        for r in ag_rows:
            sv = _exact_int(r["seq_len"])
            u = r["units"]
            ag_map[(sv, u)] = r
            bs = by_arm.get((sv, u), [])
            if len(bs) != 3 or _exact_int(r["depth_layers"]) != 16 or _exact_int(r["n_accepted_bursts"]) != 3:
                en_bad.append(f"agg_cnt:{sv}/{u}")
                continue
            p50s = sorted(b["p50"] for b in bs)
            pstrujs = sorted(b["pstruj"] for b in bs)
            pujs = sorted(b["puj"] for b in bs)
            rsujs = sorted(b["rsuj"] for b in bs)
            checks_agg = [
                _exact_int(r["ane_ops"]) == int(bs[0]["ao"]),
                _exact_int(r["cpu_ops"]) == int(bs[0]["co"]),
                _exact_int(r["output_nonfinite_total"]) == 0,
                abs(_finite_float(r["output_max_abs_max"]) - round(max(b["omx"] for b in bs), 4)) <= 1e-4,
                _exact_int(r["smc_rejected_reads_total"]) == 0,
                abs(_finite_float(r["p50_us_median"]) - round(statistics.median(p50s), 2)) <= 0.011,
                abs(_finite_float(r["p50_us_min"]) - round(p50s[0], 2)) <= 0.011,
                abs(_finite_float(r["p50_us_max"]) - round(p50s[-1], 2)) <= 0.011,
                abs(_finite_float(r["p50_us_spread"]) - round(p50s[-1] - p50s[0], 2)) <= 0.011,
                abs(_finite_float(r["p95_us_median"]) - round(statistics.median(b["p95"] for b in bs), 2)) <= 0.011,
                abs(_finite_float(r["tok_per_s_median"]) - round(statistics.median(b["toks"] for b in bs), 1)) <= 0.11,
                abs(_finite_float(r["ane0_dcs_rd_kib_median"]) - round(statistics.median(b["dcs"] for b in bs), 2)) <= 0.011,
                abs(_finite_float(r["gpu_avg_watts_min"]) - round(min(b["gpu"] for b in bs), 4)) <= 1e-4,
                abs(_finite_float(r["gpu_avg_watts_max"]) - round(max(b["gpu"] for b in bs), 4)) <= 1e-4,
                abs(_finite_float(r["smc_pstr_w_median"]) - round(statistics.median(b["pstr"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["smc_psvr_w_median"]) - round(statistics.median(b["psvr"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["smc_rail_sum_phpc_pmvr_w_median"]) - round(statistics.median(b["rsum"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["pstr_uj_per_tok_median"]) - round(statistics.median(pstrujs), 3)) <= 0.002,
                abs(_finite_float(r["pstr_uj_per_tok_spread"]) - round(pstrujs[-1] - pstrujs[0], 3)) <= 0.002,
                abs(_finite_float(r["delta_pstr_uj_per_tok_median"]) - round(statistics.median(b["dpstruj"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["psvr_uj_per_tok_median"]) - round(statistics.median(pujs), 3)) <= 0.002,
                abs(_finite_float(r["psvr_uj_per_tok_spread"]) - round(pujs[-1] - pujs[0], 3)) <= 0.002,
                abs(_finite_float(r["delta_psvr_uj_per_tok_median"]) - round(statistics.median(b["dpuj"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["rail_sum_phpc_pmvr_uj_per_tok_median"]) - round(statistics.median(rsujs), 3)) <= 0.002,
                abs(_finite_float(r["rail_sum_phpc_pmvr_uj_per_tok_spread"]) - round(rsujs[-1] - rsujs[0], 3)) <= 0.002,
                abs(_finite_float(r["delta_rail_sum_phpc_pmvr_uj_per_tok_median"]) - round(statistics.median(b["drsuj"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["hid_tdie0_c_median"]) - round(statistics.median(b["tdie"] for b in bs), 2)) <= 0.011,
            ]
            if not all(checks_agg):
                en_bad.append(f"agg_math:{sv}/{u}")

        a512, c512 = ag_map[(512, "cpuAndNE")], ag_map[(512, "cpuOnly")]
        a256, c256 = ag_map[(256, "cpuAndNE")], ag_map[(256, "cpuOnly")]
        if not (
            _finite_float(a256["pstr_uj_per_tok_median"]) < _finite_float(c256["pstr_uj_per_tok_median"])
            and _finite_float(a256["psvr_uj_per_tok_median"]) < _finite_float(c256["psvr_uj_per_tok_median"])
            and _finite_float(a512["p50_us_median"]) < _finite_float(c512["p50_us_median"])
            and _finite_float(a512["tok_per_s_median"]) > _finite_float(c512["tok_per_s_median"])
            and _finite_float(a512["pstr_uj_per_tok_median"]) < _finite_float(c512["pstr_uj_per_tok_median"])
            and _finite_float(a512["psvr_uj_per_tok_median"]) < _finite_float(c512["psvr_uj_per_tok_median"])
        ):
            en_bad.append("ane_scaling_invariants")
    except Exception as exc:
        en_bad.append(f"exc:{exc}")
    _add(
        checks,
        "part_i_latency_energy_24bursts_and_8agg",
        len(en_bad) == 0,
        f"bursts={len(bu_rows)}, agg={len(ag_rows)}, bad={en_bad[:5]}",
    )

    # 7. Full byte-exact canonical README.md reconstruction from data/
    rd_bad: list[str] = []
    try:
        rs_gt_pstr = sum(1 for r in bu_rows if _finite_float(r["smc_rail_sum_phpc_pmvr_w"]) > _finite_float(r["smc_pstr_w"]))
        md_text = rd_p.read_text(encoding="utf-8")
        exp_text = render_canonical_readme(summary, lb_by_layer, cb_pool, pr_index, rc_pool, (wins, losses, ties, tag_counts), ag_map, (rs_gt_pstr, len(bu_rows)))
        if md_text != exp_text:
            got_ls = md_text.splitlines()
            exp_ls = exp_text.splitlines()
            if len(got_ls) != len(exp_ls):
                rd_bad.append(f"line_count:{len(got_ls)}!={len(exp_ls)}")
            for li, (gl, el) in enumerate(zip(got_ls, exp_ls), 1):
                if gl != el:
                    rd_bad.append(f"L{li}_mismatch")
                    if len(rd_bad) >= 5:
                        break
    except Exception as exc:
        rd_bad.append(f"exc:{exc}")
    _add(
        checks,
        "readme_full_canonical_parity",
        len(rd_bad) == 0,
        f"full_byte_exact=true, bad={rd_bad[:5]}",
    )


def run_all_checks(root: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    verify_hygiene_and_manifest(root, checks)
    verify_datasets_and_readme(root, checks)
    all_ok = all(c["ok"] for c in checks)
    return {
        "study": "cdqi_v4_apple_m1max_16c_ane",
        "all_ok": all_ok,
        "passed": sum(1 for c in checks if c["ok"]),
        "total": len(checks),
        "checks": checks,
    }


def _rehash_manifest(root: Path) -> None:
    files = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.relative_to(root).as_posix() != "SHA256SUMS"
    )
    lines = [f"{hashlib.sha256((root / rel).read_bytes()).hexdigest()}  {rel}" for rel in files]
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _edit_csv_first_match(path: Path, pred: Any, col: str, new_val: str) -> None:
    with path.open("r", newline="", encoding="utf-8") as fp:
        r = csv.DictReader(fp)
        fields = list(r.fieldnames or [])
        rows = list(r)
    changed = False
    for row in rows:
        if pred(row):
            row[col] = new_val
            changed = True
            break
    if not changed:
        raise RuntimeError(f"fault predicate matched no row in {path.name}")
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run_fault_tests(root: Path) -> dict[str, Any]:
    results: list[dict[str, Any]] = []

    def run_case(name: str, expected_failed_checks: set[str], mutator: Any) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "study"
            shutil.copytree(root, tmp)
            mutator(tmp)
            res = run_all_checks(tmp)
            failed = {c["check"] for c in res["checks"] if not c["ok"]}
            caught = (not res["all_ok"]) and expected_failed_checks.issubset(failed)
            results.append({
                "case": name,
                "caught": caught,
                "expected": sorted(expected_failed_checks),
                "failed": sorted(failed),
            })

    base = run_all_checks(root)
    if not base["all_ok"]:
        raise RuntimeError(f"Baseline verification failed before fault tests: {[c for c in base['checks'] if not c['ok']]}")

    # 1-11: Manifest & Hygiene faults (including all B3 hygiene gaps!)
    def m01(p: Path) -> None:
        s = (p / "SHA256SUMS").read_text(encoding="utf-8")
        (p / "SHA256SUMS").write_text("0" * 64 + s[64:], encoding="utf-8")
    run_case("f01_corrupt_sha256sums", {"sha256sums_verified"}, m01)
    run_case("f02_extra_unmanifested_file", {"hygiene_no_unmanifested_files"}, lambda p: (p / "stray.txt").write_text("x\n", encoding="utf-8"))
    def m03(p: Path) -> None:
        (p / "evil_bin").write_bytes(b"\xcf\xfa\xed\xfe\x00\x00\x00\x00")
        _rehash_manifest(p)
    run_case("f03_macho_binary_in_manifest", {"hygiene_no_binaries"}, m03)
    def m04(p: Path) -> None:
        (p / "weights.pt").write_text("stub\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f04_forbidden_pt_file", {"hygiene_no_forbidden_weights_or_tags"}, m04)
    def m05(p: Path) -> None:
        (p / "model.onnx").write_text("stub\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f05_forbidden_onnx_file", {"hygiene_no_forbidden_weights_or_tags"}, m05)
    def m06(p: Path) -> None:
        (p / "model.mlmodel").write_text("stub\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f06_forbidden_mlmodel_file", {"hygiene_no_forbidden_weights_or_tags"}, m06)
    def m07(p: Path) -> None:
        (p / "README.md").write_text((p / "README.md").read_text(encoding="utf-8") + "AUDIT" + "-99\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f07_audit_tag_in_readme", {"hygiene_no_forbidden_weights_or_tags"}, m07)
    def m08(p: Path) -> None:
        (p / "src" / "leak.py").write_text("x = '/" + "ho" + "me/alice'\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f08_host_path_no_trailing_slash", {"hygiene_zero_host_paths"}, m08)
    def m09(p: Path) -> None:
        (p / "src" / "bad_assert.py").write_text("def f(x):\n    assert x > 0\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f09_bare_assert_in_py", {"hygiene_zero_bare_asserts"}, m09)
    def m10(p: Path) -> None:
        f = p / "data" / "cdqi_v4_ane_latency_energy.csv"
        f.write_bytes(f.read_bytes().replace(b"\n", b"\r\n"))
        _rehash_manifest(p)
    run_case("f10_crlf_line_endings", {"hygiene_lf_only"}, m10)
    def m11(p: Path) -> None:
        f = p / "data" / "cdqi_v4_ane_latency_energy.csv"
        f.write_bytes(f.read_bytes() + b"\r")
        _rehash_manifest(p)
    run_case("f11_bare_cr_byte", {"hygiene_lf_only"}, m11)

    # 12-17: Summary JSON & pinning faults
    def m12(p: Path) -> None:
        f = p / "data" / "cdqi_v4_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["checkpoints"][0]["final_train_loss"] = float("nan")
        f.write_text(json.dumps(s, allow_nan=True) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f12_nan_train_loss", {"summary_json_and_checkpoints"}, m12)
    def m13(p: Path) -> None:
        f = p / "data" / "cdqi_v4_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["checkpoints"][0]["weights_sha256"] = "a" * 64
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f13_fake_unique_weights_sha256", {"summary_json_and_checkpoints"}, m13)
    def m14(p: Path) -> None:
        f = p / "data" / "cdqi_v4_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["reference_commit"] = "0" * 40
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f14_zeroed_reference_commit", {"summary_json_and_checkpoints"}, m14)
    def m15(p: Path) -> None:
        f = p / "data" / "cdqi_v4_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["idle_smc_baseline"]["smc_rejected_reads"] = 1
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f15_idle_smc_rejected_reads", {"summary_json_and_checkpoints"}, m15)
    def m16(p: Path) -> None:
        f = p / "data" / "cdqi_v4_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["rope_baseline_ane_contrast"]["fp16_relu2_overflow_norm_threshold"] = 260.0
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f16_rope_threshold_inconsistent", {"summary_json_and_checkpoints"}, m16)
    def m17(p: Path) -> None:
        f = p / "data" / "cdqi_v4_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["wy_prewrite_fp32_max_err"] = 0.01
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f17_wy_parity_error", {"summary_json_and_checkpoints"}, m17)

    # 18-29: Data invariants (Part E, CBNorm64, Projections, Recall, Bursts, Agg)
    def m18(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_q15_16_layer_bounds.csv", lambda r: r["layer"] == "w_down", "worst_q15_bound_num", str(40000 * (1 << 20)))
        _rehash_manifest(p)
    run_case("f18_q15_16_bound_overflow", {"part_e_q15_16_layer_bounds"}, m18)
    def m19(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_q15_16_layer_bounds.csv", lambda r: r["layer"] == "wq", "worst_f16_l1", "99.9999")
        _rehash_manifest(p)
    run_case("f19_f16_l1_mismatch", {"part_e_q15_16_layer_bounds"}, m19)
    def m20(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_cbnorm64_live_ane.csv", lambda r: r["variant"] == "separate_gate_up_prescaled_fp16" and r["norm_regime"] == "stress_436" and r["units"] == "cpuAndNE", "silent_zero_blocks", "1")
        _rehash_manifest(p)
    run_case("f20_sep_prescale_silent_zero", {"part_i_cbnorm64_live_ane"}, m20)
    def m21(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_cbnorm64_live_ane.csv", lambda r: r["units"] == "cpuAndNE", "max_z_abs", "99.0")
        _rehash_manifest(p)
    run_case("f21_cbnorm64_max_z_abs_99", {"part_i_cbnorm64_live_ane"}, m21)
    def m22(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_cbnorm64_live_ane.csv", lambda r: r["units"] == "cpuAndNE" and r["norm_regime"] == "real_t256", "rmse_vs_fp64", "0")
        _rehash_manifest(p)
    run_case("f22_cbnorm64_zero_rmse", {"part_i_cbnorm64_live_ane"}, m22)
    def m23(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_ane_projections_and_2p.csv", lambda r: r["layer"] == "w_down" and r["p_gain"] == "10", "p_gain", "15")
        _rehash_manifest(p)
    run_case("f23_unsafe_p_gain_15", {"part_i_e_projections_and_2p"}, m23)
    def m24(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_ane_projections_and_2p.csv", lambda r: r["layer"] == "wq" and r["weight_fmt"] == "fp16", "rmse_vs_orig_w_fp64", "0")
        _rehash_manifest(p)
    run_case("f24_projections_zero_rmse", {"part_i_e_projections_and_2p"}, m24)
    def m25(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_ane_recall.csv", lambda r: r["eval_tag"] == "T256" and r["weight_fmt"] == "lut4_w4_h64", "nonfinite_logits", "1")
        _rehash_manifest(p)
    run_case("f25_recall_nonfinite_logit", {"part_i_end2end_ane_recall"}, m25)
    def m26(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_ane_latency_energy_bursts.csv", lambda r: r["seq_len"] == "512" and r["units"] == "cpuAndNE", "gpu_avg_watts", "0.0")
        _rehash_manifest(p)
    run_case("f26_gpu_zero_telemetry_bypass", {"part_i_latency_energy_24bursts_and_8agg"}, m26)
    def m27(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_ane_latency_energy_bursts.csv", lambda r: r["seq_len"] == "512" and r["units"] == "cpuAndNE", "gpu_avg_watts", "1.8")
        _rehash_manifest(p)
    run_case("f27_gpu_active_contamination", {"part_i_latency_energy_24bursts_and_8agg"}, m27)
    def m28(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_ane_latency_energy_bursts.csv", lambda r: r["seq_len"] == "512" and r["units"] == "cpuAndNE", "output_nonfinite_count", "1")
        _rehash_manifest(p)
    run_case("f28_burst_nonfinite_output", {"part_i_latency_energy_24bursts_and_8agg"}, m28)
    def m29(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_ane_latency_energy_bursts.csv", lambda r: r["seq_len"] == "512" and r["units"] == "cpuAndNE", "smc_rejected_reads", "1")
        _rehash_manifest(p)
    run_case("f29_burst_rejected_smc_reads", {"part_i_latency_energy_24bursts_and_8agg"}, m29)
    def m30(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "cdqi_v4_ane_latency_energy.csv", lambda r: r["seq_len"] == "512" and r["units"] == "cpuAndNE", "pstr_uj_per_tok_median", "9.999")
        _rehash_manifest(p)
    run_case("f30_energy_agg_drift", {"part_i_latency_energy_24bursts_and_8agg"}, m30)

    # 31-36: Full-README B3 pinning faults (table cell, indented row, separator, header, 8.12 MiB, fake claim line)
    def m31(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8").replace("| `T32` | 576 | 99.48% |", "| `T32` | 576 | 99.49% |", 1), encoding="utf-8")
        _rehash_manifest(p)
    run_case("f31_readme_single_cell_tamper", {"readme_full_canonical_parity"}, m31)
    def m32(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8").replace("| `T32` |", " | `T32` |", 1), encoding="utf-8")
        _rehash_manifest(p)
    run_case("f32_readme_indented_row", {"readme_full_canonical_parity"}, m32)
    def m33(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8").replace("| --- | --- |", "|:---| --- |", 1), encoding="utf-8")
        _rehash_manifest(p)
    run_case("f33_readme_separator_tamper", {"readme_full_canonical_parity"}, m33)
    def m34(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8").replace("| Layer | Shape |", "| Layer | FakeShape |", 1), encoding="utf-8")
        _rehash_manifest(p)
    run_case("f34_readme_header_tamper", {"readme_full_canonical_parity"}, m34)
    def m35(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8").replace("8.12 MiB", "9.99 MiB", 1), encoding="utf-8")
        _rehash_manifest(p)
    run_case("f35_readme_unchecked_number_edit", {"readme_full_canonical_parity"}, m35)
    def m36(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8") + "\nANE is 50x faster than every GPU.\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f36_readme_added_fake_claim", {"readme_full_canonical_parity"}, m36)
    def m37(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8").replace("`22/24` bursts", "`24/24` bursts", 1), encoding="utf-8")
        _rehash_manifest(p)
    run_case("f37_readme_rail_sum_count_tamper", {"readme_full_canonical_parity"}, m37)

    all_caught = all(r["caught"] for r in results)
    return {
        "fault_test_all_caught": all_caught,
        "caught": sum(1 for r in results if r["caught"]),
        "total": len(results),
        "cases": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--fault-test", action="store_true")
    args = ap.parse_args()

    if args.fault_test:
        res = run_fault_tests(args.root.resolve())
        payload = json.dumps(res, indent=2, sort_keys=True) + "\n"
        sys.stdout.write(payload)
        return 0 if res["fault_test_all_caught"] else 1

    res = run_all_checks(args.root.resolve())
    payload = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        args.out_json.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
