#!/usr/bin/env python3
"""Wave-8 CDQI v4 Live 16-Core Apple Neural Engine (ANE H13) Study Orchestrator.

Pairs bit-for-bit on the exact same 9 frozen ARM64 checkpoints (45,958 params,
Moissanite-Labs/holosphere#31 d9a421b6) with the M1 Max Metal study, executing:

  Phase 0: Deterministic 9-seed runtime training + exact 612/612-row rational Q15.16
           certification (via train_cdqi_v4_export.py into ephemeral scratch) + quiet
           Tick-2+ idle AppleSMC baseline capture.
  Phase 1: Live 16c ANE vs CPU FP16 CBNorm64 overflow hardware proof across all 9
           checkpoints x 3 implementations (naive_fp16, product_prescaled_fp16,
           separate_gate_up_prescaled_fp16) x 4 norm regimes (real_t256, spec_16,
           stress_64, stress_436) + RoPE ReLU^2 baseline contrast.
  Phase 2: Live 16c ANE projections across all 9 linear layers (612/612 rows) in native
           FP16, native 4-bit constexpr_lut_to_dense Plain W4, and native 4-bit
           constexpr_lut_to_dense W4-H64 (with Split-K Lowering C on w_down [64, 128])
           + Astra adaptive 2^p gain sweep (p = 0..10) & signed Q15.16 emulation.
  Phase 3: End-to-end live 16c ANE recall across all 9 checkpoints x 6 eval regimes
           (T=32, 64, 128, 256, 512, and T=256 shuffled null) x 3 native ANE weight
           formats (FP16, LUT4 Plain W4, LUT4 W4-H64) with separate-prescaled CBNorm64
           executing live on ANE (cpu_ops == 0) in Stage A + Stage B.
  Phase 4: Unanchored CoreML planner dispatch cliff (1-layer S=1..2048) + fail-closed
           3-round randomized interleaved Tick-2+ AppleSMC & IOReport latency/energy
           scaling on 16-layer unanchored CDQI v4 (S=1, 32, 256, 512; cpuAndNE vs cpuOnly).

Zero hardcoded host paths, zero bare asserts, LF-only CSV/JSON output, zero committed weights.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, Iterator, List, Tuple

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY_ROOT = HERE.parent
DATA_DIR = STUDY_ROOT / "data"
BIN_DIR = STUDY_ROOT.parent / "bin"
RUNNER_BIN = BIN_DIR / "cdqi_v4_ane_runner"
SCRATCH_DIR = BIN_DIR / "cdqi_v4_ane_scratch"
MODEL_DIR = BIN_DIR / "cdqi_v4_ane_models"

LAGS = (0, 1, 2, 4)
DYADIC_TAUS = np.array([1.0, 4.0, 16.0, 64.0, 256.0, 1024.0], dtype=np.float64)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def build_h64() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return h / 8.0


H64_F64 = build_h64()
H64_F16 = H64_F64.astype(np.float16)


@contextmanager
def acquire_bench_lock(tag: str = "ane") -> Iterator[None]:
    """Acquire atomic .bench_lock OUTSIDE subprocess timeout; always release in finally."""
    lock_env = os.environ.get("BENCH_LOCK_DIR")
    lock_dir = Path(lock_env) if lock_env else (STUDY_ROOT.parent.parent / ".bench_lock")
    owner_file = lock_dir / "owner"
    pid = os.getpid()
    acquired = False
    waited = 0
    while True:
        try:
            os.mkdir(lock_dir)
            acquired = True
            owner_file.write_text(
                f"agent=ane pid={pid} ts={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} cmd={tag}\n",
                encoding="utf-8",
            )
            break
        except FileExistsError:
            time.sleep(0.5)
            waited += 1
            if waited % 20 == 0:
                cur = owner_file.read_text(encoding="utf-8").strip() if owner_file.is_file() else "unknown"
                print(f"  [ane] Waiting for .bench_lock ({waited * 0.5:.0f}s), held by: {cur}", flush=True)
    try:
        yield
    finally:
        if acquired and lock_dir.is_dir():
            try:
                if owner_file.is_file() and f"pid={pid} " in owner_file.read_text(encoding="utf-8"):
                    shutil.rmtree(lock_dir)
            except OSError:
                pass


def run_locked_runner(args: List[str], timeout_s: int = 90) -> Dict[str, Any]:
    tag = args[0] if args else "cdqi_v4_ane_runner"
    with acquire_bench_lock(tag):
        proc = subprocess.run([str(RUNNER_BIN)] + args, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"cdqi_v4_ane_runner failed ({args[:4]}): {proc.stderr[:400]}")
    return json.loads(proc.stdout)


def compile_mlmodel(mlm: ct.models.MLModel, name: str) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pkg = MODEL_DIR / f"{name}.mlpackage"
    mlc = MODEL_DIR / f"{name}.mlmodelc"
    if pkg.exists():
        shutil.rmtree(pkg)
    if mlc.exists():
        shutil.rmtree(mlc)
    mlm.save(str(pkg))
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg), str(MODEL_DIR)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    shutil.rmtree(pkg)
    return mlc


def write_csv_lf(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def make_anchor_weights(seed: int = 9191) -> Tuple[List[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    ws = [(rng.standard_normal((1024, 1024, 1, 1)).astype(np.float32) * np.float32(0.02)).astype(np.float16) for _ in range(4)]
    x_anc = (rng.standard_normal(1024).astype(np.float32) * np.float32(0.05)).astype(np.float16)
    return ws, x_anc


def capture_quiet_idle_smc() -> Dict[str, Any]:
    for attempt in range(12):
        if attempt > 0:
            time.sleep(3.0)
        try:
            cand = run_locked_runner(["--idle-smc-ms", "2800"])
        except RuntimeError as exc:
            print(f"  [IDLE RETRY {attempt + 1}] runner error: {exc}", flush=True)
            continue
        if (
            int(cand.get("smc_valid", 0)) == 1
            and int(cand.get("smc_valid_samples", 0)) >= 2
            and int(cand.get("smc_ticks_seen", 0)) >= 2
            and int(cand.get("smc_rejected_reads", 1)) == 0
            and 0.0 < float(cand.get("smc_psvr_w", 99.0)) < 5.5
            and 0.0 < float(cand.get("smc_soc_phpc_pmvr_w", 99.0)) < 16.0
            and float(cand.get("smc_pstr_w", 0.0)) > float(cand.get("smc_psvr_w", 99.0))
        ):
            return cand
        print(
            f"  [IDLE RETRY {attempt + 1}] valid={cand.get('smc_valid')}/{cand.get('smc_valid_samples')} "
            f"soc={cand.get('smc_soc_phpc_pmvr_w'):.2f}W psvr={cand.get('smc_psvr_w'):.2f}W",
            flush=True,
        )
    raise RuntimeError("FAIL-CLOSED: Unable to capture quiet Tick-2+ idle SMC baseline")


def quantize_w4_group64_lut_spec(w_f32: np.ndarray, use_h64: bool) -> Dict[str, Any]:
    """Build exact symmetric [-7, +7] group-64 16-entry LUT & uint4 indices per 64-col block."""
    m, k = w_f32.shape
    require(k % 64 == 0, f"Expected k%64==0, got {k}")
    n_groups = k // 64
    w64 = w_f32.astype(np.float64)
    luts_f16: List[np.ndarray] = []
    idxs_u4: List[np.ndarray] = []
    w_hat_blocks: List[np.ndarray] = []
    w_deq_rot_blocks: List[np.ndarray] = []

    for g in range(n_groups):
        sub = w64[:, g * 64 : (g + 1) * 64]
        sub_rot = (sub @ H64_F64) if use_h64 else sub
        sc = np.maximum(np.max(np.abs(sub_rot), axis=1, keepdims=True) / 7.0, 1e-8)
        q_int = np.clip(np.rint(sub_rot / sc), -7.0, 7.0).astype(np.int32)
        q_u4 = (q_int + 7).reshape(m, 64, 1, 1).astype(types.np_uint4_dtype)
        lut = np.zeros((m, 1, 1, 1, 16, 1), dtype=np.float16)
        for lv in range(15):
            lut[:, 0, 0, 0, lv, 0] = ((lv - 7.0) * sc[:, 0]).astype(np.float16)
        # Reconstructed W_hat matching hardware LUT entries (exact fp16 LUT * H64 if rotated)
        lut_mat = lut[:, 0, 0, 0, :, 0].astype(np.float64)
        w_deq_rot = np.take_along_axis(lut_mat, (q_int + 7), axis=1)
        w_hat_blk = (w_deq_rot @ H64_F64) if use_h64 else w_deq_rot
        luts_f16.append(lut)
        idxs_u4.append(q_u4)
        w_hat_blocks.append(w_hat_blk)
        w_deq_rot_blocks.append(w_deq_rot)

    return {
        "n_groups": n_groups,
        "luts_f16": luts_f16,
        "idxs_u4": idxs_u4,
        "w_hat_f64": np.concatenate(w_hat_blocks, axis=1),
        "w_deq_rot_f64": np.concatenate(w_deq_rot_blocks, axis=1),
    }


def mil_linear_op(
    x_var: Any,
    w_f32: np.ndarray,
    fmt: str,
    prefix: str,
    bias_f32: np.ndarray | None = None,
) -> Any:
    """Emit MIL 1x1 conv for FP16, native LUT4 Plain W4, or native LUT4 W4-H64 (Split-K Lowering C)."""
    m, k = w_f32.shape
    if fmt == "fp16":
        w4 = w_f32.astype(np.float16).reshape(m, k, 1, 1)
        if bias_f32 is not None:
            return mb.conv(
                x=x_var,
                weight=mb.const(val=w4, name=f"{prefix}_w"),
                bias=mb.const(val=bias_f32.astype(np.float16), name=f"{prefix}_b"),
                pad_type="valid",
                name=f"{prefix}_c",
            )
        return mb.conv(x=x_var, weight=mb.const(val=w4, name=f"{prefix}_w"), pad_type="valid", name=f"{prefix}_c")

    use_h64 = (fmt == "lut4_w4_h64")
    spec = quantize_w4_group64_lut_spec(w_f32, use_h64=use_h64)
    h64_w = H64_F16.reshape(64, 64, 1, 1)
    n_g = spec["n_groups"]
    partials = []
    for g in range(n_g):
        if n_g == 1:
            xg = x_var
        else:
            xg = mb.slice_by_size(
                x=x_var,
                begin=[0, g * 64, 0, 0],
                size=[1, 64, x_var.shape[2], x_var.shape[3]],
                name=f"{prefix}_sl{g}",
            )
        if use_h64:
            xg = mb.conv(x=xg, weight=mb.const(val=h64_w, name=f"{prefix}_h{g}"), pad_type="valid", name=f"{prefix}_rot{g}")
        wl = mb.constexpr_lut_to_dense(indices=spec["idxs_u4"][g], lut=spec["luts_f16"][g], name=f"{prefix}_wl{g}")
        partials.append(mb.conv(x=xg, weight=wl, pad_type="valid", name=f"{prefix}_c{g}"))
    out = partials[0]
    for g in range(1, n_g):
        out = mb.add(x=out, y=partials[g], name=f"{prefix}_sum{g}")
    if bias_f32 is not None:
        out = mb.add(x=out, y=mb.const(val=bias_f32.astype(np.float16).reshape(1, m, 1, 1), name=f"{prefix}_b"), name=f"{prefix}_badd")
    return out


def mil_cbnorm64_prescaled_single(x_var: Any, gain_f32: np.ndarray, prefix: str) -> Any:
    """Overflow-safe prescaled CBNorm64 for a single 64- or 128-channel tensor on live ANE."""
    c_dim = int(x_var.shape[1])
    h_dim = int(x_var.shape[2])
    w_dim = int(x_var.shape[3])
    n_blk = c_dim // 64
    outs = []
    for bi in range(n_blk):
        xb = x_var if n_blk == 1 else mb.slice_by_size(x=x_var, begin=[0, bi * 64, 0, 0], size=[1, 64, h_dim, w_dim], name=f"{prefix}_sl{bi}")
        mb_abs = mb.reduce_max(x=mb.abs(x=xb, name=f"{prefix}_ab{bi}"), axes=[1], keep_dims=True, name=f"{prefix}_rm{bi}")
        sc = mb.maximum(x=mb_abs, y=mb.const(val=np.float16(1.0), name=f"{prefix}_one{bi}"), name=f"{prefix}_mx{bi}")
        inv_sc = mb.real_div(x=mb.const(val=np.float16(1.0), name=f"{prefix}_o2{bi}"), y=sc, name=f"{prefix}_inv{bi}")
        xs = mb.mul(x=xb, y=inv_sc, name=f"{prefix}_xs{bi}")
        msq = mb.reduce_mean(x=mb.mul(x=xs, y=xs, name=f"{prefix}_sq{bi}"), axes=[1], keep_dims=True, name=f"{prefix}_mn{bi}")
        den = mb.add(x=mb.mul(x=inv_sc, y=inv_sc, name=f"{prefix}_isq{bi}"), y=msq, name=f"{prefix}_den{bi}")
        outs.append(mb.mul(x=xs, y=mb.rsqrt(x=den, name=f"{prefix}_rs{bi}"), name=f"{prefix}_yb{bi}"))
    y = outs[0] if n_blk == 1 else mb.concat(values=outs, axis=1, name=f"{prefix}_cat")
    return mb.mul(x=y, y=mb.const(val=gain_f32.astype(np.float16).reshape(1, c_dim, 1, 1), name=f"{prefix}_g"), name=f"{prefix}_out")


def mil_cbnorm64_swiglu(x_var: Any, wg: np.ndarray, wu: np.ndarray, g_fb: np.ndarray, fmt: str, variant: str, prefix: str) -> Any:
    """Emit MIL SwiGLU + CBNorm64 FFN under naive, product-prescaled, or separate-gate-up-prescaled FP16."""
    s_dim = int(x_var.shape[3])
    h_dim = int(x_var.shape[2])
    g_act = mb.silu(x=mil_linear_op(x_var, wg, fmt, f"{prefix}_wg"), name=f"{prefix}_silu")
    u_act = mil_linear_op(x_var, wu, fmt, f"{prefix}_wu")
    outs = []
    if variant == "naive_fp16":
        p = mb.mul(x=g_act, y=u_act, name=f"{prefix}_prod")
        for bi in (0, 1):
            pb = mb.slice_by_size(x=p, begin=[0, bi * 64, 0, 0], size=[1, 64, h_dim, s_dim], name=f"{prefix}_sl{bi}")
            msq = mb.reduce_mean(x=mb.mul(x=pb, y=pb, name=f"{prefix}_sq{bi}"), axes=[1], keep_dims=True, name=f"{prefix}_mn{bi}")
            den = mb.add(x=mb.const(val=np.float16(1.0), name=f"{prefix}_o{bi}"), y=msq, name=f"{prefix}_den{bi}")
            outs.append(mb.mul(x=pb, y=mb.rsqrt(x=den, name=f"{prefix}_rs{bi}"), name=f"{prefix}_y{bi}"))
    elif variant == "product_prescaled_fp16":
        p = mb.mul(x=g_act, y=u_act, name=f"{prefix}_prod")
        for bi in (0, 1):
            pb = mb.slice_by_size(x=p, begin=[0, bi * 64, 0, 0], size=[1, 64, h_dim, s_dim], name=f"{prefix}_sl{bi}")
            sc = mb.maximum(x=mb.reduce_max(x=mb.abs(x=pb), axes=[1], keep_dims=True), y=mb.const(val=np.float16(1.0)))
            inv_sc = mb.real_div(x=mb.const(val=np.float16(1.0)), y=sc)
            ps = mb.mul(x=pb, y=inv_sc)
            msq = mb.reduce_mean(x=mb.mul(x=ps, y=ps), axes=[1], keep_dims=True)
            den = mb.add(x=mb.mul(x=inv_sc, y=inv_sc), y=msq)
            outs.append(mb.mul(x=ps, y=mb.rsqrt(x=den)))
    elif variant == "separate_gate_up_prescaled_fp16":
        for bi in (0, 1):
            gb = mb.slice_by_size(x=g_act, begin=[0, bi * 64, 0, 0], size=[1, 64, h_dim, s_dim], name=f"{prefix}_gsl{bi}")
            ub = mb.slice_by_size(x=u_act, begin=[0, bi * 64, 0, 0], size=[1, 64, h_dim, s_dim], name=f"{prefix}_usl{bi}")
            mg = mb.maximum(x=mb.reduce_max(x=mb.abs(x=gb), axes=[1], keep_dims=True), y=mb.const(val=np.float16(1.0)))
            mu = mb.maximum(x=mb.reduce_max(x=mb.abs(x=ub), axes=[1], keep_dims=True), y=mb.const(val=np.float16(1.0)))
            inv_mg = mb.real_div(x=mb.const(val=np.float16(1.0)), y=mg)
            inv_mu = mb.real_div(x=mb.const(val=np.float16(1.0)), y=mu)
            ps = mb.mul(x=mb.mul(x=gb, y=inv_mg), y=mb.mul(x=ub, y=inv_mu))
            inv_m = mb.mul(x=inv_mg, y=inv_mu)
            msq = mb.reduce_mean(x=mb.mul(x=ps, y=ps), axes=[1], keep_dims=True)
            den = mb.add(x=mb.mul(x=inv_m, y=inv_m), y=msq)
            outs.append(mb.mul(x=ps, y=mb.rsqrt(x=den)))
    else:
        raise ValueError(f"Unknown CBNorm64 variant: {variant}")
    z_cat = mb.concat(values=outs, axis=1, name=f"{prefix}_cat")
    return mb.mul(x=z_cat, y=mb.const(val=g_fb.astype(np.float16).reshape(1, 128, 1, 1), name=f"{prefix}_gfb"), name=f"{prefix}_z")


def cbnorm64_swiglu_fp64_ref(u_in: np.ndarray, wg: np.ndarray, wu: np.ndarray, g_fb: np.ndarray) -> np.ndarray:
    g_raw = u_in.astype(np.float64) @ wg.astype(np.float64).T
    g = g_raw / (1.0 + np.exp(-np.clip(g_raw, -60.0, 60.0)))
    u = u_in.astype(np.float64) @ wu.astype(np.float64).T
    p = g * u
    n_s = u_in.shape[0]
    pb = p.reshape(n_s, 2, 64)
    yb = pb / np.sqrt(1.0 + np.mean(pb * pb, axis=-1, keepdims=True))
    return yb.reshape(n_s, 128) * g_fb.astype(np.float64)[None, :]


def count_v022_ez_prods(w_f16: np.ndarray, x_f16: np.ndarray) -> float:
    """Mean per-token count of non-zero products hitting V022 early-zero (e_w + e_x < -16) across all rows."""
    wa = np.abs(w_f16.astype(np.float64))
    nz_w = wa > 0.0
    ew = np.maximum(np.floor(np.log2(np.where(nz_w, wa, 1.0))), -14.0)  # [M, K]
    xa = np.abs(x_f16.astype(np.float64))  # [S, K]
    total = 0.0
    for s_i in range(xa.shape[0]):
        xs = xa[s_i]
        nz_x = xs > 0.0
        ex = np.maximum(np.floor(np.log2(np.where(nz_x, xs, 1.0))), -14.0)  # [K]
        nz = nz_w & nz_x[None, :]
        total += float(np.sum(nz & ((ew + ex[None, :]) < -16.0)))
    return total / float(xa.shape[0])


def q15_16_emul_sqnr(w_f64: np.ndarray, x_f64: np.ndarray, p_gain: int) -> Tuple[float, int]:
    """Exact signed Q15.16 fixed-point emulation (int32 scaled by 2^16, limit +/-32767.999985)."""
    scale_q = float(1 << 16)
    max_i32 = (1 << 31) - 1
    g = float(1 << p_gain)
    x_sc = x_f64 * g
    w_q = np.rint(w_f64 * scale_q) / scale_q
    x_q = np.rint(x_sc * scale_q) / scale_q
    # Exact dot products accumulated in Q15.16; detect any overflow > 32767.999985
    y_acc = x_q @ w_q.T  # [S, M]
    y_i64 = np.rint(y_acc * scale_q).astype(np.int64)
    overflows = int(np.sum(np.abs(y_i64) > max_i32))
    y_clamped = np.clip(y_i64, -max_i32, max_i32).astype(np.float64) / (scale_q * g)
    y_ref = x_f64 @ w_f64.T
    sig = float(np.mean(y_ref * y_ref))
    err = float(np.mean((y_ref - y_clamped) ** 2))
    sqnr = 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))
    return sqnr, overflows


def run_phase1_cbnorm64_live_ane(
    ckpts: List[Dict[str, Any]],
    anchor_ws: List[np.ndarray],
    anc_p: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print("[Phase 1] Running 216 live 16c ANE vs CPU FP16 CBNorm64 overflow proofs (9 ckpts x 3 variants x 4 norms x 2 units)...", flush=True)
    rows: List[Dict[str, Any]] = []
    variants = ["naive_fp16", "product_prescaled_fp16", "separate_gate_up_prescaled_fp16"]
    s_dim = 128

    for c_meta in ckpts:
        cid = c_meta["checkpoint_id"]
        d = np.load(str(SCRATCH_DIR / f"{cid}.npz"))
        wg, wu, wd, g_fb = d["w_gate"], d["w_up"], d["w_down"], d["ffn_ball_gain"]
        wu64 = wu.astype(np.float64)
        u_dirs = wu64 / np.maximum(np.linalg.norm(wu64, axis=1, keepdims=True), 1e-12)
        u_real = d["act_u2_t256"][:s_dim].astype(np.float64)

        norm_inputs = [
            ("real_t256", u_real, float(np.max(np.linalg.norm(u_real, axis=1)))),
            ("spec_16", u_dirs * 16.0, 16.0),
            ("stress_64", u_dirs * 64.0, 64.0),
            ("stress_436", u_dirs * 436.0, 436.0),
        ]

        # Compile all 3 CBNorm64 + w_down anchored graphs once per checkpoint!
        compiled: Dict[str, Path] = {}
        for var in variants:
            @mb.program(
                input_specs=[
                    mb.TensorSpec(shape=(1, 64, 1, s_dim), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
                ],
                opset_version=ct.target.iOS18,
            )
            def prog_cb(x, x_anchor):
                z = mil_cbnorm64_swiglu(x, wg, wu, g_fb, "fp16", var, "ffn")
                y_down = mil_linear_op(z, wd, "fp16", "wdown")
                out_cat = mb.concat(values=[z, y_down], axis=1, name="y_out")  # [1, 192, 1, 128]
                a = x_anchor
                for i, aw in enumerate(anchor_ws):
                    a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid")
                return out_cat, a

            mlm = ct.convert(prog_cb, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
            compiled[var] = compile_mlmodel(mlm, f"cb_{cid}_{var}")

        for var in variants:
            mlc = compiled[var]
            for reg_name, u_mat, max_u_norm in norm_inputs:
                ref_z = cbnorm64_swiglu_fp64_ref(u_mat, wg, wu, g_fb)  # [128, 128]
                xin_p = MODEL_DIR / f"xin_cb_{cid}_{reg_name}.bin"
                np.ascontiguousarray(u_mat.T.reshape(1, 64, 1, s_dim), dtype=np.float16).tofile(str(xin_p))
                out_p = MODEL_DIR / f"out_cb_{cid}_{var}_{reg_name}.bin"

                for unit_mode in ("cpuAndNE", "cpuOnly"):
                    info = run_locked_runner([
                        "--model", str(mlc),
                        "--units", unit_mode,
                        "--input-bin", f"x={xin_p}",
                        "--input-bin", f"x_anchor={anc_p}",
                        "--dump-output", str(out_p),
                        "--dump-name", "y_out",
                        "--warmup", "1",
                        "--iters", "4",
                    ])
                    raw = np.fromfile(str(out_p), dtype=np.float16).reshape(192, s_dim).T.astype(np.float64)
                    z_out = raw[:, :128]
                    wdown_out = raw[:, 128:]
                    counts = info["compute_plan"]["counts"]
                    if unit_mode == "cpuAndNE":
                        require(int(counts.get("CPU", 0)) == 0 and int(counts.get("ANE", 0)) >= 20, f"CBNorm64 fell back to CPU: {counts}")

                    nan_b = inf_b = sz_b = dist_b = 0
                    max_err = 0.0
                    sq_err_sum = 0.0
                    n_valid_el = 0
                    for s_i in range(s_dim):
                        for b_i in range(2):
                            yb = z_out[s_i, b_i * 64 : (b_i + 1) * 64]
                            rb = ref_z[s_i, b_i * 64 : (b_i + 1) * 64]
                            if np.any(np.isnan(yb)):
                                nan_b += 1
                            elif np.any(np.isinf(yb)):
                                inf_b += 1
                            elif float(np.max(np.abs(yb))) == 0.0 and float(np.max(np.abs(rb))) > 0.1:
                                sz_b += 1
                            else:
                                be = float(np.max(np.abs(yb - rb)))
                                max_err = max(max_err, be)
                                if be > 0.5:
                                    dist_b += 1
                                sq_err_sum += float(np.sum((yb - rb) ** 2))
                                n_valid_el += 64
                    rmse_v = math.sqrt(sq_err_sum / n_valid_el) if n_valid_el > 0 else 0.0
                    fin_z = z_out[np.isfinite(z_out)]
                    fin_wd = wdown_out[np.isfinite(wdown_out)]
                    rows.append({
                        "checkpoint_id": cid,
                        "variant": var,
                        "norm_regime": reg_name,
                        "input_norm_max": round(max_u_norm, 3),
                        "units": unit_mode,
                        "ane_ops": int(counts.get("ANE", 0)),
                        "cpu_ops": int(counts.get("CPU", 0)),
                        "ane0_dcs_rd_mib": round(float(info["telemetry"]["ane0_dcs_rd_mib_per_iter"]), 3),
                        "blocks_total": 256,
                        "nan_blocks": nan_b,
                        "inf_blocks": inf_b,
                        "silent_zero_blocks": sz_b,
                        "distorted_blocks_gt0p5": dist_b,
                        "max_abs_err_vs_fp64": f"{max_err:.6g}",
                        "rmse_vs_fp64": f"{rmse_v:.6g}",
                        "max_z_abs": round(float(np.max(np.abs(fin_z))) if fin_z.size else 0.0, 4),
                        "w_down_max_abs": round(float(np.max(np.abs(fin_wd))) if fin_wd.size else 0.0, 4),
                    })
                    if out_p.exists():
                        out_p.unlink()
                if xin_p.exists():
                    xin_p.unlink()

        for mlc in compiled.values():
            shutil.rmtree(mlc)
        c_ane_436 = [r for r in rows if r["checkpoint_id"] == cid and r["norm_regime"] == "stress_436" and r["units"] == "cpuAndNE"]
        print(
            f"  [CBNorm64 ANE @436] {cid:16s} | "
            + " | ".join(
                f"{r['variant'].split('_')[0]}:nan={r['nan_blocks']},sz={r['silent_zero_blocks']},dist={r['distorted_blocks_gt0p5']},err={r['max_abs_err_vs_fp64']}"
                for r in c_ane_436
            ),
            flush=True,
        )

    # RoPE ReLU^2 baseline live 16c ANE contrast (canonical seed)
    dr = np.load(str(SCRATCH_DIR / "rope_canonical.npz"))
    rwu64, rwd64 = dr["w_up"].astype(np.float64), dr["w_down"].astype(np.float64)
    col_gain = np.sum(rwu64 ** 2, axis=1) * np.max(np.abs(rwd64), axis=0)
    j_star = int(np.argmax(col_gain))
    u_rope_dir = rwu64[j_star] / np.linalg.norm(rwu64[j_star])

    # Exact FP64 norm where ReLU^2 intermediate hits FP16 max 65504
    z_unit_max = float(np.max(np.maximum(rwu64 @ u_rope_dir, 0.0)))
    norm_fp16_relu2_inf = math.sqrt(65504.0) / z_unit_max
    z_436_max = float(np.max(np.maximum(rwu64 @ (u_rope_dir * 436.0), 0.0) ** 2))
    wd_436_max = float(np.max(np.abs(rwd64 @ (np.maximum(rwu64 @ (u_rope_dir * 436.0), 0.0) ** 2))))

    rwu16 = dr["w_up"].astype(np.float16).reshape(192, 64, 1, 1)
    rwd16 = dr["w_down"].astype(np.float16).reshape(64, 192, 1, 1)

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, 64, 1, 64), dtype=types.fp16),
            mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
        ],
        opset_version=ct.target.iOS18,
    )
    def p_rope(x, x_anchor):
        h = mb.relu(x=mb.conv(x=x, weight=mb.const(val=rwu16, name="rwu"), pad_type="valid"))
        z = mb.mul(x=h, y=h)
        y = mb.conv(x=z, weight=mb.const(val=rwd16, name="rwd"), pad_type="valid", name="y_out")
        a = x_anchor
        for i, aw in enumerate(anchor_ws):
            a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid")
        return y, a

    mlc_r = compile_mlmodel(ct.convert(p_rope, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), "rope_ffn_contrast")
    safe_norms = [11.8, 16.0, 64.0, 128.0, 256.0]
    x_rm = np.zeros((64, 64), dtype=np.float16)
    for i, nv in enumerate(safe_norms):
        x_rm[:, i] = (u_rope_dir * nv).astype(np.float16)
    xin_r = MODEL_DIR / "xin_rope.bin"
    out_r = MODEL_DIR / "out_rope.bin"
    np.ascontiguousarray(x_rm.reshape(1, 64, 1, 64), dtype=np.float16).tofile(str(xin_r))
    inf_r = run_locked_runner([
        "--model", str(mlc_r), "--units", "cpuAndNE",
        "--input-bin", f"x={xin_r}", "--input-bin", f"x_anchor={anc_p}",
        "--dump-output", str(out_r), "--dump-name", "y_out", "--warmup", "1", "--iters", "4",
    ])
    y_rm = np.fromfile(str(out_r), dtype=np.float16).reshape(64, 64).astype(np.float64)
    rc = inf_r["compute_plan"]["counts"]
    require(int(rc.get("CPU", 0)) == 0 and int(rc.get("ANE", 0)) >= 4, f"RoPE fell back to CPU: {rc}")
    rope_trace = []
    for i, nv in enumerate(safe_norms):
        z_fp64 = np.maximum(rwu64 @ (u_rope_dir * nv), 0.0) ** 2
        y_fp64 = rwd64 @ z_fp64
        rope_trace.append({
            "norm": nv,
            "fp64_relu2_max": round(float(np.max(z_fp64)), 2),
            "fp64_wdown_max": round(float(np.max(np.abs(y_fp64))), 2),
            "live_ane_wdown_max": round(float(np.max(np.abs(y_rm[:, i]))), 2),
        })
    shutil.rmtree(mlc_r)
    xin_r.unlink()
    out_r.unlink()

    rope_summary = {
        "aligned_channel_j_star": j_star,
        "live_ane_ops": int(rc["ANE"]),
        "live_cpu_ops": int(rc["CPU"]),
        "fp16_relu2_overflow_norm_threshold": round(norm_fp16_relu2_inf, 2),
        "fp64_relu2_max_at_436": round(z_436_max, 2),
        "fp64_wdown_max_at_436": round(wd_436_max, 2),
        "safe_live_ane_trace": rope_trace,
    }
    return rows, rope_summary


def run_phase2_projections_and_2p(
    anchor_ws: List[np.ndarray],
    anc_p: Path,
) -> List[Dict[str, Any]]:
    print("[Phase 2] Running all 9 layers (612/612 rows) + Astra 2^p gain sweep (p=0..10) LIVE on 16c ANE...", flush=True)
    d = np.load(str(SCRATCH_DIR / "ckpt0_canonical.npz"))
    s_dim = 64
    layer_specs = [
        ("wq", d["wq"], None, d["act_u1_t256"][:s_dim]),
        ("wk", d["wk"], None, d["act_u1_t256"][:s_dim]),
        ("wv", d["wv"], None, d["act_u1_t256"][:s_dim]),
        ("wo", d["wo"], None, d["act_y_flat_t256"][:s_dim]),
        ("w_beta", d["w_beta_w"], d["w_beta_b"], d["act_u1_t256"][:s_dim]),
        ("w_gate", d["w_gate"], None, d["act_u2_t256"][:s_dim]),
        ("w_up", d["w_up"], None, d["act_u2_t256"][:s_dim]),
        ("w_down", d["w_down"], None, d["act_z_ffn_t256"][:s_dim]),
        ("head", d["head"], None, d["act_h_fin_t256"][:s_dim]),
    ]
    fmts = ["fp16", "lut4_w4_plain", "lut4_w4_h64"]
    rows: List[Dict[str, Any]] = []

    for lname, w32, b32, x_real in layer_specs:
        m, k = w32.shape
        w_orig64 = w32.astype(np.float64)
        b64 = b32.astype(np.float64) if b32 is not None else None
        rna_drift = float(k) / 131072.0

        for fmt in fmts:
            if fmt == "fp16":
                w_hat64 = w32.astype(np.float16).astype(np.float64)
                w_ez_f16 = w32.astype(np.float16)
            else:
                qspec = quantize_w4_group64_lut_spec(w32, use_h64=(fmt == "lut4_w4_h64"))
                w_hat64 = qspec["w_hat_f64"]
                # For W4-H64, the ANE LUT4 conv operates on rotated weights W_deq_rot and rotated inputs x @ H_64
                w_ez_f16 = qspec["w_deq_rot_f64"].astype(np.float16) if fmt == "lut4_w4_h64" else w_hat64.astype(np.float16)
            b_hat64 = b32.astype(np.float16).astype(np.float64) if b32 is not None else None

            # Exact outward row-L1 bound for adaptive 2^p certification
            row_l1_max = float(np.max(np.sum(np.abs(w_hat64), axis=1))) * 1.001

            @mb.program(
                input_specs=[
                    mb.TensorSpec(shape=(1, k, 1, s_dim), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
                ],
                opset_version=ct.target.iOS18,
            )
            def prog_lin(x, x_anchor):
                y = mil_linear_op(x, w32, fmt, "lin", bias_f32=b32)
                y_out = mb.identity(x=y, name="y_out")
                a = x_anchor
                for i, aw in enumerate(anchor_ws):
                    a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid")
                return y_out, a

            mlc = compile_mlmodel(
                ct.convert(prog_lin, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16),
                f"proj_{lname}_{fmt}",
            )

            # Part A: all 9 layers at p=0 (real_t256); Part B: w_down sweeps p in {0,2,4,6,8,10} on real_t256 AND small_bulk_0p01!
            sweep_plan: List[Tuple[str, np.ndarray, List[int]]] = [("real_t256", x_real.astype(np.float64), [0, 2, 4, 6, 8, 10] if lname == "w_down" else [0])]
            if lname == "w_down":
                sweep_plan.append(("small_bulk_0p01", x_real.astype(np.float64) * 0.01, [0, 2, 4, 6, 8, 10]))

            for reg_name, x64, p_list in sweep_plan:
                y_orig = x64 @ w_orig64.T + (b64[None, :] if b64 is not None else 0.0)
                y_what = x64 @ w_hat64.T + (b_hat64[None, :] if b_hat64 is not None else 0.0)
                x_inf = float(np.max(np.abs(x64)))
                b_p_cert = row_l1_max * x_inf

                for p_g in p_list:
                    gain = float(1 << p_g)
                    inv_gain = float(2.0 ** (-p_g))
                    x_scaled_f16 = (x64 * gain).astype(np.float16)
                    xin_p = MODEL_DIR / f"xin_p_{lname}_{fmt}_{reg_name}_p{p_g}.bin"
                    out_p = MODEL_DIR / f"out_p_{lname}_{fmt}_{reg_name}_p{p_g}.bin"
                    np.ascontiguousarray(x_scaled_f16.T.reshape(1, k, 1, s_dim), dtype=np.float16).tofile(str(xin_p))

                    info = run_locked_runner([
                        "--model", str(mlc), "--units", "cpuAndNE",
                        "--input-bin", f"x={xin_p}", "--input-bin", f"x_anchor={anc_p}",
                        "--dump-output", str(out_p), "--dump-name", "y_out", "--warmup", "1", "--iters", "4",
                    ])
                    y_raw = np.fromfile(str(out_p), dtype=np.float16).reshape(m, s_dim).T.astype(np.float64)
                    counts = info["compute_plan"]["counts"]
                    require(int(counts.get("CPU", 0)) == 0 and int(counts.get("ANE", 0)) >= 5, f"Proj {lname}/{fmt} fell back to CPU: {counts}")

                    # Note: for w_beta with bias, p_g is only 0 so inv_gain=1.0
                    y_ane = y_raw * inv_gain
                    nonfin = int(np.sum(~np.isfinite(y_ane)))
                    max_pre = float(np.max(np.abs(y_raw[np.isfinite(y_raw)]))) if np.any(np.isfinite(y_raw)) else 0.0
                    d_orig = y_ane - y_orig
                    d_what = y_ane - y_what
                    rmse_or = float(np.sqrt(np.mean(d_orig * d_orig)))
                    linf_or = float(np.max(np.abs(d_orig)))
                    rmse_wh = float(np.sqrt(np.mean(d_what * d_what)))
                    linf_wh = float(np.max(np.abs(d_what)))
                    if fmt == "lut4_w4_h64":
                        # Sum V022 early-zero products across BOTH ANE convs: H_64 rotation conv + rotated LUT4 conv
                        ez_h64 = sum(
                            count_v022_ez_prods(H64_F16, x_scaled_f16[:, g * 64 : (g + 1) * 64])
                            for g in range(k // 64)
                        )
                        x_rot_f16 = np.concatenate(
                            [
                                (x_scaled_f16[:, g * 64 : (g + 1) * 64].astype(np.float64) @ H64_F64).astype(np.float16)
                                for g in range(k // 64)
                            ],
                            axis=1,
                        )
                        ez_cnt = ez_h64 + count_v022_ez_prods(w_ez_f16, x_rot_f16)
                    else:
                        ez_cnt = count_v022_ez_prods(w_ez_f16, x_scaled_f16)
                    q15_sqnr, q15_ovf = q15_16_emul_sqnr(w_hat64, x64, p_g)

                    rows.append({
                        "layer": lname,
                        "rows": m,
                        "cols": k,
                        "weight_fmt": fmt,
                        "regime": reg_name,
                        "p_gain": p_g,
                        "p_cap": 10,
                        "b_p_cert": round(b_p_cert, 6),
                        "x_inf": round(x_inf, 6),
                        "rna_drift": rna_drift,
                        "ane_ops": int(counts["ANE"]),
                        "cpu_ops": int(counts["CPU"]),
                        "ane0_dcs_rd_mib": round(float(info["telemetry"]["ane0_dcs_rd_mib_per_iter"]), 3),
                        "nonfinite_count": nonfin,
                        "max_ane_pre_unscale": round(max_pre, 4),
                        "v022_ez_prods_per_tok": round(ez_cnt, 2),
                        "rmse_vs_orig_w_fp64": f"{rmse_or:.8g}",
                        "linf_vs_orig_w_fp64": f"{linf_or:.8g}",
                        "rmse_vs_w_hat_fp64": f"{rmse_wh:.8g}",
                        "linf_vs_w_hat_fp64": f"{linf_wh:.8g}",
                        "q15_16_emul_sqnr_db": round(q15_sqnr, 2),
                        "q15_16_emul_overflows": q15_ovf,
                    })
                    xin_p.unlink()
                    out_p.unlink()
            shutil.rmtree(mlc)
        print(f"  [Proj] {lname:7s} ({m:3d}x{k:3d}) done across 3 native ANE formats.", flush=True)
    return rows


def host_cdqi_mixer_fp64(
    q0: np.ndarray,
    k0: np.ndarray,
    v0: np.ndarray,
    beta_pre: np.ndarray,
    d: Any,
) -> np.ndarray:
    """Exact FP64 host mixer (delay taps + HouseholderDelta WY + CSOT + RMD + sink) -> y_last [B, 64]."""
    b_sz, t_sz, _ = q0.shape
    h_sz, dh = 4, 16
    q0 = q0.reshape(b_sz, t_sz, h_sz, dh)
    k0 = k0.reshape(b_sz, t_sz, h_sz, dh)
    v0 = v0.reshape(b_sz, t_sz, h_sz, dh)

    dl = d["delay_logits"].astype(np.float64)
    dl_m = dl - np.max(dl, axis=-1, keepdims=True)
    mu = np.exp(dl_m) / np.sum(np.exp(dl_m), axis=-1, keepdims=True)  # (3, 4, 4)

    q = np.zeros_like(q0)
    k = np.zeros_like(k0)
    v = np.zeros_like(v0)
    for li, lag in enumerate(LAGS):
        if lag == 0:
            q += q0 * mu[0, None, None, :, None, li]
            k += k0 * mu[1, None, None, :, None, li]
            v += v0 * mu[2, None, None, :, None, li]
        elif lag < t_sz:
            q[:, lag:] += q0[:, :-lag] * mu[0, None, None, :, None, li]
            k[:, lag:] += k0[:, :-lag] * mu[1, None, None, :, None, li]
            v[:, lag:] += v0[:, :-lag] * mu[2, None, None, :, None, li]

    q = np.transpose(q, (0, 2, 1, 3))  # (B, H, T, 16)
    k = np.transpose(k, (0, 2, 1, 3))
    v = np.transpose(v, (0, 2, 1, 3))

    q = q / np.sqrt(0.015625 + np.sum(q * q, axis=-1, keepdims=True))
    k = k / np.sqrt(0.015625 + np.sum(k * k, axis=-1, keepdims=True))
    v = v / np.sqrt(1.0 + np.mean(v * v, axis=-1, keepdims=True))

    beta = 2.0 / (1.0 + np.exp(-np.clip(beta_pre.astype(np.float64), -60.0, 60.0)))
    beta = np.transpose(beta, (0, 2, 1))  # (B, H, T)

    # Exact chunk-16 pre-write HouseholderDelta WY recurrence (matches verify_cdqi_v4.py bit-for-bit!)
    s_dh = 4.0
    v_hat = v / s_dh
    decay = 63.0 / 64.0
    state = np.zeros((b_sz, h_sz, dh, dh), dtype=np.float64)
    y_rec_last = np.zeros((b_sz, h_sz, dh), dtype=np.float64)
    chunk = 16
    for t0 in range(0, t_sz, chunk):
        t1 = min(t0 + chunk, t_sz)
        c_len = t1 - t0
        qc = q[:, :, t0:t1, :]
        kc = k[:, :, t0:t1, :]
        vc = v_hat[:, :, t0:t1, :]
        bc = beta[:, :, t0:t1]
        idx = np.arange(c_len, dtype=np.float64)
        diff = idx[:, None] - idx[None, :]
        tril = np.tril(np.ones((c_len, c_len), dtype=bool), k=-1)
        dec_u = np.where(tril, decay ** np.maximum(diff, 0.0), 0.0)[None, None, :, :]
        dec_y = np.where(tril, decay ** np.maximum(diff - 1.0, 0.0), 0.0)[None, None, :, :]
        dec_t = (decay ** idx)[None, None, :, None]
        dec_t1 = (decay ** (idx + 1.0))[None, None, :, None]

        kk = np.matmul(kc, np.swapaxes(kc, -2, -1))
        m_mat = bc[:, :, :, None] * dec_u * kk
        sk = np.matmul(kc, np.swapaxes(state, -2, -1))
        rhs = bc[:, :, :, None] * (vc - dec_t1 * sk)
        # Unit lower-triangular forward substitution (c_len <= 16 -> exact & super fast!)
        u_mat = rhs.copy()
        for a_i in range(1, c_len):
            u_mat[:, :, a_i, :] -= np.sum(m_mat[:, :, a_i, :a_i, None] * u_mat[:, :, :a_i, :], axis=2)

        if t1 == t_sz:
            # Only need readout at final step t = T - 1!
            a_last = c_len - 1
            sq_last = np.matmul(qc[:, :, a_last : a_last + 1, :], np.swapaxes(state, -2, -1))[:, :, 0, :]
            qk_last = np.sum(qc[:, :, a_last : a_last + 1, :] * kc[:, :, :a_last, :], axis=-1) * dec_y[:, :, a_last, :a_last]
            y_raw_last = (decay ** a_last) * sq_last + np.sum(qk_last[:, :, :, None] * u_mat[:, :, :a_last, :], axis=2)
            y_rec_last = s_dh * y_raw_last / np.sqrt(1.0 + np.sum(y_raw_last * y_raw_last, axis=-1, keepdims=True))
        else:
            dec_end = (decay ** (float(c_len - 1) - idx))[None, None, :, None]
            s_tilde = (decay ** float(c_len)) * state + np.matmul(np.swapaxes(u_mat * dec_end, -2, -1), kc)
            fn = np.sqrt(np.sum(s_tilde * s_tilde, axis=(-2, -1), keepdims=True) + 1e-12)
            state = s_tilde / np.maximum(fn / s_dh, 1.0)

    # CSOT occlusion + RMD + Sink at final token t = T - 1
    gamma_h = 8.0 + 24.0 / (1.0 + np.exp(-d["raw_temp"].astype(np.float64)))
    kappa_last = max(1.0, math.log(math.e + float(t_sz)) / math.log(math.e + 32.0))
    alpha_occ = 4.0 + 60.0 / (1.0 + np.exp(-d["raw_occ"].astype(np.float64)))
    alpha_rmd = 2.0 / (1.0 + np.exp(-d["raw_alpha"].astype(np.float64)))
    theta0 = d["theta0"].astype(np.float64)

    # occ_before_{T-1}[j] = sum_{r = j+1}^{T-2} 0.5 * beta[r] * relu(k[r] . k[j] - 0.5)^2
    k_past = k[:, :, :-1, :]  # (B, H, T-1, 16)
    kk_past = np.matmul(k_past, np.swapaxes(k_past, -2, -1))  # (B, H, T-1, T-1)
    tril_p = np.tril(np.ones((t_sz - 1, t_sz - 1), dtype=bool), k=-1)
    occ_pair = 0.5 * beta[:, :, :-1, None] * (np.maximum(kk_past - 0.5, 0.0) ** 2)
    occ_pair = np.where(tril_p[None, None, :, :], occ_pair, 0.0)
    occ_last = np.sum(occ_pair, axis=2)  # (B, H, T-1)

    dt_last = np.arange(t_sz - 1, 0, -1, dtype=np.float64)  # T-1 down to 1
    hd_rmd_last = np.mean(dt_last[:, None] / (dt_last[:, None] + DYADIC_TAUS[None, :]), axis=-1)  # (T-1,)

    q_last = q[:, :, -1, :]  # (B, H, 16)
    dots_last = np.sum(q_last[:, :, None, :] * k_past, axis=-1) * (gamma_h[None, :, None] * kappa_last)
    scores_last = (
        dots_last
        - (alpha_occ[None, :, None] * kappa_last) * occ_last
        - alpha_rmd[None, :, None] * hd_rmd_last[None, None, :]
    )
    sink_last = np.broadcast_to((theta0 * kappa_last)[None, :, None], (b_sz, h_sz, 1))
    all_sc = np.concatenate([sink_last, scores_last], axis=-1)  # (B, H, T)
    sc_m = all_sc - np.max(all_sc, axis=-1, keepdims=True)
    probs = np.exp(sc_m) / np.sum(np.exp(sc_m), axis=-1, keepdims=True)
    y_last = probs[:, :, :1] * y_rec_last + np.sum(probs[:, :, 1:, None] * v[:, :, :-1, :], axis=2)
    return y_last.reshape(b_sz, 64)


def run_phase3_end2end_ane_recall(
    ckpts: List[Dict[str, Any]],
    anchor_ws: List[np.ndarray],
    anc_p: Path,
) -> List[Dict[str, Any]]:
    print("[Phase 3] Running 11,232 live 16c ANE end-to-end recall evaluations (9 ckpts x 6 regimes x 3 ANE formats)...", flush=True)
    rows: List[Dict[str, Any]] = []
    fmts = ["fp16", "lut4_w4_plain", "lut4_w4_h64"]
    eval_tags = [
        ("T32", 32, 64, 0),
        ("T64", 64, 64, 0),
        ("T128", 128, 64, 0),
        ("T256", 256, 64, 0),
        ("T512", 512, 64, 0),
        ("T256_null", 256, 96, 1),
    ]

    for c_meta in ckpts:
        cid = c_meta["checkpoint_id"]
        d = np.load(str(SCRATCH_DIR / f"{cid}.npz"))
        key_emb = d["key_emb"].astype(np.float64)
        val_emb = d["val_emb"].astype(np.float64)
        in_g = d["in_norm_gain"].astype(np.float64)
        n1_g = d["norm1_gain"].astype(np.float64)
        g1_val = float(0.05 + 0.90 / (1.0 + math.exp(-float(d["raw_g1"]))))
        g2_val = float(0.05 + 0.90 / (1.0 + math.exp(-float(d["raw_g2"]))))

        def host_cbnorm64_64(x: np.ndarray, g: np.ndarray) -> np.ndarray:
            return (x / np.sqrt(1.0 + np.mean(x * x, axis=-1, keepdims=True))) * g

        for fmt in fmts:
            # Stage A: (1, 64, 64, 256) -> (wq, wk, wv, w_beta) -> concat [1, 196, 64, 256] 100% ANE!
            @mb.program(
                input_specs=[
                    mb.TensorSpec(shape=(1, 64, 64, 256), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
                ],
                opset_version=ct.target.iOS18,
            )
            def prog_stage_a(x, x_anchor):
                q0 = mil_linear_op(x, d["wq"], fmt, "wq")
                k0 = mil_linear_op(x, d["wk"], fmt, "wk")
                v0 = mil_linear_op(x, d["wv"], fmt, "wv")
                bp = mil_linear_op(x, d["w_beta_w"], fmt, "wb", bias_f32=d["w_beta_b"])
                y_out = mb.concat(values=[q0, k0, v0, bp], axis=1, name="y_out")
                a = x_anchor
                for i, aw in enumerate(anchor_ws):
                    a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid")
                return y_out, a

            # Stage B: (y_last, h_last) [1, 64, 1, 64] -> wo + out_ball1 + res1 + norm2 + sep_pre SwiGLU CBNorm64 + w_down + out_ball2 + res2 + final_norm + head -> logits [1, 32, 1, 64] 100% ANE!
            @mb.program(
                input_specs=[
                    mb.TensorSpec(shape=(1, 64, 1, 64), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 64, 1, 64), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
                ],
                opset_version=ct.target.iOS18,
            )
            def prog_stage_b(y_in, h_in, x_anchor):
                wo_y = mil_linear_op(y_in, d["wo"], fmt, "wo")
                phi1 = mil_cbnorm64_prescaled_single(wo_y, d["out_ball1_gain"], "ob1")
                h1 = mb.add(
                    x=mb.mul(x=h_in, y=mb.const(val=np.float16(1.0 - g1_val))),
                    y=mb.mul(x=phi1, y=mb.const(val=np.float16(g1_val))),
                )
                u2 = mil_cbnorm64_prescaled_single(h1, d["norm2_gain"], "n2")
                z = mil_cbnorm64_swiglu(u2, d["w_gate"], d["w_up"], d["ffn_ball_gain"], fmt, "separate_gate_up_prescaled_fp16", "ffn")
                wd_z = mil_linear_op(z, d["w_down"], fmt, "wd")
                phi2 = mil_cbnorm64_prescaled_single(wd_z, d["out_ball2_gain"], "ob2")
                h2 = mb.add(
                    x=mb.mul(x=h1, y=mb.const(val=np.float16(1.0 - g2_val))),
                    y=mb.mul(x=phi2, y=mb.const(val=np.float16(g2_val))),
                )
                hf = mil_cbnorm64_prescaled_single(h2, d["final_norm_gain"], "fn")
                logits = mb.identity(x=mil_linear_op(hf, d["head"], fmt, "hd"), name="y_out")
                a = x_anchor
                for i, aw in enumerate(anchor_ws):
                    a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid")
                return logits, a

            mlc_a = compile_mlmodel(ct.convert(prog_stage_a, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), f"recA_{cid}_{fmt}")
            mlc_b = compile_mlmodel(ct.convert(prog_stage_b, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), f"recB_{cid}_{fmt}")

            def eval_stage_a(u1_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
                # u1_mat: [B, T, 64] -> chunk into (64, 256) tiles on ANE
                b_n, t_n, _ = u1_mat.shape
                q_all = np.empty((b_n, t_n, 64), dtype=np.float64)
                k_all = np.empty((b_n, t_n, 64), dtype=np.float64)
                v_all = np.empty((b_n, t_n, 64), dtype=np.float64)
                bp_all = np.empty((b_n, t_n, 4), dtype=np.float64)
                last_info: Dict[str, Any] = {}
                xin_p = MODEL_DIR / f"xin_a_{cid}_{fmt}.bin"
                out_p = MODEL_DIR / f"out_a_{cid}_{fmt}.bin"
                for b0 in range(0, b_n, 64):
                    b1 = min(b0 + 64, b_n)
                    for t0 in range(0, t_n, 256):
                        t1 = min(t0 + 256, t_n)
                        tile = np.zeros((64, 256, 64), dtype=np.float16)
                        tile[: b1 - b0, : t1 - t0, :] = u1_mat[b0:b1, t0:t1, :].astype(np.float16)
                        # NCHW (1, 64, 64, 256)
                        np.ascontiguousarray(np.transpose(tile, (2, 0, 1))[None, :, :, :], dtype=np.float16).tofile(str(xin_p))
                        last_info = run_locked_runner([
                            "--model", str(mlc_a), "--units", "cpuAndNE",
                            "--input-bin", f"x={xin_p}", "--input-bin", f"x_anchor={anc_p}",
                            "--dump-output", str(out_p), "--dump-name", "y_out", "--warmup", "1", "--iters", "1",
                        ])
                        out_t = np.fromfile(str(out_p), dtype=np.float16).reshape(196, 64, 256)
                        out_hwc = np.transpose(out_t, (1, 2, 0)).astype(np.float64)  # (64, 256, 196)
                        q_all[b0:b1, t0:t1, :] = out_hwc[: b1 - b0, : t1 - t0, 0:64]
                        k_all[b0:b1, t0:t1, :] = out_hwc[: b1 - b0, : t1 - t0, 64:128]
                        v_all[b0:b1, t0:t1, :] = out_hwc[: b1 - b0, : t1 - t0, 128:192]
                        bp_all[b0:b1, t0:t1, :] = out_hwc[: b1 - b0, : t1 - t0, 192:196]
                xin_p.unlink()
                out_p.unlink()
                return q_all, k_all, v_all, bp_all, last_info

            def eval_stage_b(y_last: np.ndarray, h_last: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
                b_n = y_last.shape[0]
                logits_all = np.empty((b_n, 32), dtype=np.float64)
                last_info: Dict[str, Any] = {}
                xy_p = MODEL_DIR / f"xy_b_{cid}_{fmt}.bin"
                xh_p = MODEL_DIR / f"xh_b_{cid}_{fmt}.bin"
                out_p = MODEL_DIR / f"out_b_{cid}_{fmt}.bin"
                for b0 in range(0, b_n, 64):
                    b1 = min(b0 + 64, b_n)
                    yt = np.zeros((64, 64), dtype=np.float16)
                    ht = np.zeros((64, 64), dtype=np.float16)
                    yt[: b1 - b0, :] = y_last[b0:b1, :].astype(np.float16)
                    ht[: b1 - b0, :] = h_last[b0:b1, :].astype(np.float16)
                    np.ascontiguousarray(yt.T.reshape(1, 64, 1, 64), dtype=np.float16).tofile(str(xy_p))
                    np.ascontiguousarray(ht.T.reshape(1, 64, 1, 64), dtype=np.float16).tofile(str(xh_p))
                    last_info = run_locked_runner([
                        "--model", str(mlc_b), "--units", "cpuAndNE",
                        "--input-bin", f"y_in={xy_p}", "--input-bin", f"h_in={xh_p}", "--input-bin", f"x_anchor={anc_p}",
                        "--dump-output", str(out_p), "--dump-name", "y_out", "--warmup", "1", "--iters", "1",
                    ])
                    out_t = np.fromfile(str(out_p), dtype=np.float16).reshape(32, 64).T.astype(np.float64)
                    logits_all[b0:b1, :] = out_t[: b1 - b0, :]
                xy_p.unlink()
                xh_p.unlink()
                out_p.unlink()
                return logits_all, last_info

            for tag, seq_len, n_ex, is_null in eval_tags:
                kb = d[f"eval_{tag}_keys"]
                vb = d[f"eval_{tag}_vals"]
                tb = d[f"eval_{tag}_targets"]
                cpu_logits = d[f"eval_{tag}_cpu_logits"].astype(np.float64)

                h0 = np.concatenate([key_emb[kb], val_emb[vb]], axis=-1)  # (B, T, 64)
                h = host_cbnorm64_64(h0, in_g)
                u1 = host_cbnorm64_64(h, n1_g)
                q0, k0, v0, bp, inf_a = eval_stage_a(u1)
                y_last = host_cdqi_mixer_fp64(q0, k0, v0, bp, d)
                ane_logits, inf_b = eval_stage_b(y_last, h[:, -1, :])

                ca = inf_a["compute_plan"]["counts"]
                cb = inf_b["compute_plan"]["counts"]
                require(int(ca.get("CPU", 0)) == 0 and int(cb.get("CPU", 0)) == 0, f"Recall ANE fallback: A={ca} B={cb}")

                cpu_pred = np.argmax(cpu_logits, axis=-1)
                ane_pred = np.argmax(ane_logits, axis=-1)
                cpu_acc = 100.0 * float(np.mean(cpu_pred == tb))
                ane_acc = 100.0 * float(np.mean(ane_pred == tb))
                parity = 100.0 * float(np.mean(ane_pred == cpu_pred))
                diff = ane_logits - cpu_logits
                max_le = float(np.max(np.abs(diff)))
                rmse_le = float(np.sqrt(np.mean(diff * diff)))
                nonfin = int(np.sum(~np.isfinite(ane_logits)))

                rows.append({
                    "checkpoint_id": cid,
                    "eval_tag": tag,
                    "seq_len": seq_len,
                    "n_examples": n_ex,
                    "is_shuffled_null": is_null,
                    "weight_fmt": fmt,
                    "stageA_ane_ops": int(ca["ANE"]),
                    "stageB_ane_ops": int(cb["ANE"]),
                    "total_cpu_ops": int(ca["CPU"]) + int(cb["CPU"]),
                    "nonfinite_logits": nonfin,
                    "cpu_fp32_acc_pct": round(cpu_acc, 4),
                    "ane_acc_pct": round(ane_acc, 4),
                    "cpu_argmax_parity_pct": round(parity, 4),
                    "max_logit_err": f"{max_le:.6g}",
                    "rmse_logit_err": f"{rmse_le:.6g}",
                })

            shutil.rmtree(mlc_a)
            shutil.rmtree(mlc_b)
        c_256 = [r for r in rows if r["checkpoint_id"] == cid and r["eval_tag"] == "T256"]
        print(
            f"  [Recall T256] {cid:16s} | "
            + " | ".join(f"{r['weight_fmt']}={r['ane_acc_pct']:.2f}%(par={r['cpu_argmax_parity_pct']:.1f}%)" for r in c_256),
            flush=True,
        )
    return rows


def mil_cdqi_v4_normed_block(
    h_in: Any,
    d: Any,
    g1_val: float,
    g2_val: float,
    prefix: str,
) -> Any:
    """Authentic normalized CDQI v4 linear + CBNorm64 + gated-residual block (100% finite).

    Includes: norm1 CBNorm64, wq/wk/wv/wo (with spatial-local q+k+v mixer proxy), out_ball1
    CBNorm64, gated residual g1, norm2 CBNorm64, separate-prescaled SwiGLU CBNorm64
    (w_gate, w_up, ffn_ball), w_down, out_ball2 CBNorm64, and gated residual g2.
    Excludes outer/recurrent ops: embeddings, in_norm, w_beta, 4-tap delay, WY recurrence,
    CSOT/RMD softmax, final_norm, and head.
    """
    u1 = mil_cbnorm64_prescaled_single(h_in, d["norm1_gain"], f"{prefix}_n1")
    q = mil_linear_op(u1, d["wq"], "fp16", f"{prefix}_wq")
    k = mil_linear_op(u1, d["wk"], "fp16", f"{prefix}_wk")
    v = mil_linear_op(u1, d["wv"], "fp16", f"{prefix}_wv")
    o = mil_linear_op(mb.add(x=mb.add(x=q, y=k, name=f"{prefix}_qk"), y=v, name=f"{prefix}_qkv"), d["wo"], "fp16", f"{prefix}_wo")
    phi1 = mil_cbnorm64_prescaled_single(o, d["out_ball1_gain"], f"{prefix}_ob1")
    h1 = mb.add(
        x=mb.mul(x=h_in, y=mb.const(val=np.float16(1.0 - g1_val), name=f"{prefix}_mg1"), name=f"{prefix}_h1a"),
        y=mb.mul(x=phi1, y=mb.const(val=np.float16(g1_val), name=f"{prefix}_pg1"), name=f"{prefix}_h1b"),
        name=f"{prefix}_h1",
    )
    u2 = mil_cbnorm64_prescaled_single(h1, d["norm2_gain"], f"{prefix}_n2")
    z = mil_cbnorm64_swiglu(u2, d["w_gate"], d["w_up"], d["ffn_ball_gain"], "fp16", "separate_gate_up_prescaled_fp16", f"{prefix}_ffn")
    wd_z = mil_linear_op(z, d["w_down"], "fp16", f"{prefix}_wd")
    phi2 = mil_cbnorm64_prescaled_single(wd_z, d["out_ball2_gain"], f"{prefix}_ob2")
    return mb.add(
        x=mb.mul(x=h1, y=mb.const(val=np.float16(1.0 - g2_val), name=f"{prefix}_mg2"), name=f"{prefix}_h2a"),
        y=mb.mul(x=phi2, y=mb.const(val=np.float16(g2_val), name=f"{prefix}_pg2"), name=f"{prefix}_h2b"),
        name=f"{prefix}_h2",
    )


def run_phase4_scaling_and_energy(idle_smc: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    print("[Phase 4] Measuring unanchored CoreML planner cliff (1-layer normalized) & 16-layer finite normalized ANE vs CPU latency/energy (3x Tick-2+)...", flush=True)
    d = np.load(str(SCRATCH_DIR / "ckpt0_canonical.npz"))
    g1_val = float(0.05 + 0.90 / (1.0 + math.exp(-float(d["raw_g1"]))))
    g2_val = float(0.05 + 0.90 / (1.0 + math.exp(-float(d["raw_g2"]))))

    # 1. Single-layer unanchored planner cliff across S = {1, 32, 256, 512, 1024, 2048}
    cliff_rows: List[Dict[str, Any]] = []
    rng_x = np.random.default_rng(20261226)
    for s_val in (1, 32, 256, 512, 1024, 2048):
        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 64, 1, s_val), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def p_1l(x):
            return mil_cdqi_v4_normed_block(x, d, g1_val, g2_val, "l0")

        mlc = compile_mlmodel(ct.convert(p_1l, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), f"cliff_1l_norm_s{s_val}")
        xin = MODEL_DIR / f"xin_cliff_s{s_val}.bin"
        (rng_x.standard_normal((1, 64, 1, s_val)).astype(np.float32) * 0.25).astype(np.float16).tofile(str(xin))
        inf = run_locked_runner(["--model", str(mlc), "--units", "cpuAndNE", "--input-bin", f"x={xin}", "--warmup", "4", "--iters", "20"])
        c = inf["compute_plan"]["counts"]
        out_nf = int(inf["output_nonfinite_count"])
        out_mx = float(inf["output_max_abs"])
        require(out_nf == 0 and 0.0 < out_mx < 50.0, f"1L normalized cliff S={s_val} non-finite/out-of-range: nf={out_nf} max={out_mx}")
        cliff_rows.append({
            "seq_len": s_val,
            "ane_ops": int(c["ANE"]),
            "cpu_ops": int(c["CPU"]),
            "p50_us": round(float(inf["latency"]["p50_us"]), 2),
            "ane0_dcs_rd_kib": round(float(inf["telemetry"]["ane0_dcs_rd_kib_per_iter"]), 2),
            "output_nonfinite_count": out_nf,
            "output_max_abs": round(out_mx, 4),
        })
        print(f"  [1L Norm Cliff] S={s_val:4d}: ANE/CPU={c['ANE']:3d}/{c['CPU']:3d} p50={inf['latency']['p50_us']:6.1f}us DCS={inf['telemetry']['ane0_dcs_rd_kib_per_iter']:.1f}KiB nf={out_nf} max={out_mx:.3f}", flush=True)
        shutil.rmtree(mlc)
        xin.unlink()

    # 2. Stacked 16-layer unanchored normalized CDQI v4 fail-closed 3-round randomized Tick-2+ energy across S={1,32,256,512}
    burst_rows: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []
    idle_soc_w = float(idle_smc["smc_soc_phpc_pmvr_w"])
    idle_psvr_w = float(idle_smc["smc_psvr_w"])
    idle_pstr_w = float(idle_smc["smc_pstr_w"])

    for s_val in (1, 32, 256, 512):
        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 64, 1, s_val), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def p_16l(x):
            h = x
            for i in range(16):
                h = mil_cdqi_v4_normed_block(h, d, g1_val, g2_val, f"l{i}")
            return h

        mlc = compile_mlmodel(ct.convert(p_16l, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), f"stack16_norm_s{s_val}")
        xin = MODEL_DIR / f"xin_16l_s{s_val}.bin"
        (rng_x.standard_normal((1, 64, 1, s_val)).astype(np.float32) * 0.25).astype(np.float16).tofile(str(xin))

        unit_arms = ["cpuAndNE", "cpuOnly"]
        order_rng = random.Random(20261226 + s_val)
        arm_bursts: Dict[str, List[Dict[str, Any]]] = {u: [] for u in unit_arms}

        for rnd in range(1, 4):
            ro = list(unit_arms)
            order_rng.shuffle(ro)
            for u_arm in ro:
                accepted: Dict[str, Any] | None = None
                for attempt in range(24):
                    time.sleep(0.6 if attempt == 0 else 4.0)
                    cand = run_locked_runner([
                        "--model", str(mlc),
                        "--units", u_arm,
                        "--input-bin", f"x={xin}",
                        "--warmup", "10",
                        "--iters", "100",
                        "--min-burst-ms", "2800",
                        "--tick2-smc",
                    ])
                    ctel = cand["telemetry"]
                    clat = cand["latency"]
                    out_nf = int(cand["output_nonfinite_count"])
                    out_mx = float(cand["output_max_abs"])
                    require(out_nf == 0 and 0.0 < out_mx < 50.0, f"FAIL-CLOSED 16L S={s_val} {u_arm} non-finite/out-of-range: nf={out_nf} max={out_mx}")
                    if (
                        int(ctel["smc_valid"]) == 1
                        and int(ctel["smc_valid_samples"]) >= 2
                        and int(ctel["smc_ticks_seen"]) >= 2
                        and int(ctel["smc_rejected_reads"]) == 0
                        and 0.0 < float(ctel["gpu_avg_watts"]) < 1.5
                        and 0.0 < float(ctel["smc_psvr_w"]) < 15.0
                        and float(ctel["smc_pstr_w"]) > float(ctel["smc_psvr_w"])
                        and float(clat["p95_us"]) < 30000.0
                    ):
                        accepted = cand
                        break
                    print(
                        f"  [REJECT r{rnd} try{attempt+1}] S={s_val} {u_arm}: valid={ctel['smc_valid']}/{ctel['smc_valid_samples']} "
                        f"rej={ctel['smc_rejected_reads']} gpu={ctel['gpu_avg_watts']:.2f}W psvr={ctel['smc_psvr_w']:.2f}W "
                        f"pstr={ctel['smc_pstr_w']:.2f}W p95={clat['p95_us']:.1f}us",
                        flush=True,
                    )
                if accepted is None:
                    raise RuntimeError(f"FAIL-CLOSED: S={s_val} {u_arm} round {rnd} failed quiet gates on all 24 attempts")

                tel = accepted["telemetry"]
                lat = accepted["latency"]
                cnts = accepted["compute_plan"]["counts"]
                soc_w = float(tel["smc_soc_phpc_pmvr_w"])
                psvr_w = float(tel["smc_psvr_w"])
                pstr_w = float(tel["smc_pstr_w"])
                ips = float(accepted["throughput_ips"])
                tok_s = ips * float(s_val)
                b_row = {
                    "depth_layers": 16,
                    "seq_len": s_val,
                    "units": u_arm,
                    "round": rnd,
                    "ane_ops": int(cnts["ANE"]),
                    "cpu_ops": int(cnts["CPU"]),
                    "completed_iters": int(accepted["completed_iters"]),
                    "burst_s": round(float(accepted["burst_s"]), 3),
                    "output_nonfinite_count": int(accepted["output_nonfinite_count"]),
                    "output_max_abs": round(float(accepted["output_max_abs"]), 4),
                    "p50_us": round(float(lat["p50_us"]), 2),
                    "p95_us": round(float(lat["p95_us"]), 2),
                    "throughput_ips": round(ips, 2),
                    "tok_per_s": round(tok_s, 1),
                    "ane0_dcs_rd_kib": round(float(tel["ane0_dcs_rd_kib_per_iter"]), 2),
                    "gpu_avg_watts": round(float(tel["gpu_avg_watts"]), 4),
                    "smc_ticks_seen": int(tel["smc_ticks_seen"]),
                    "smc_valid_samples": int(tel["smc_valid_samples"]),
                    "smc_rejected_reads": int(tel["smc_rejected_reads"]),
                    "smc_phpc_w": round(float(tel["smc_phpc_w"]), 3),
                    "smc_pmvr_w": round(float(tel["smc_pmvr_w"]), 3),
                    "smc_rail_sum_phpc_pmvr_w": round(soc_w, 3),
                    "smc_psvr_w": round(psvr_w, 3),
                    "smc_pstr_w": round(pstr_w, 3),
                    "pstr_uj_per_tok": round((pstr_w * 1e6) / tok_s, 3),
                    "delta_pstr_uj_per_tok": round((max(pstr_w - idle_pstr_w, 0.0) * 1e6) / tok_s, 3),
                    "psvr_uj_per_tok": round((psvr_w * 1e6) / tok_s, 3),
                    "delta_psvr_uj_per_tok": round((max(psvr_w - idle_psvr_w, 0.0) * 1e6) / tok_s, 3),
                    "rail_sum_phpc_pmvr_uj_per_tok": round((soc_w * 1e6) / tok_s, 3),
                    "delta_rail_sum_phpc_pmvr_uj_per_tok": round((max(soc_w - idle_soc_w, 0.0) * 1e6) / tok_s, 3),
                    "hid_tdie0_c": round(float(tel["hid_tdie0_c"]), 2),
                }
                burst_rows.append(b_row)
                arm_bursts[u_arm].append(b_row)

        for u_arm in unit_arms:
            bs = arm_bursts[u_arm]
            p50s = sorted(float(b["p50_us"]) for b in bs)
            pstrujs = sorted(float(b["pstr_uj_per_tok"]) for b in bs)
            pujs = sorted(float(b["psvr_uj_per_tok"]) for b in bs)
            rsujs = sorted(float(b["rail_sum_phpc_pmvr_uj_per_tok"]) for b in bs)
            agg = {
                "depth_layers": 16,
                "seq_len": s_val,
                "units": u_arm,
                "n_accepted_bursts": len(bs),
                "ane_ops": bs[0]["ane_ops"],
                "cpu_ops": bs[0]["cpu_ops"],
                "output_nonfinite_total": sum(int(b["output_nonfinite_count"]) for b in bs),
                "output_max_abs_max": round(max(float(b["output_max_abs"]) for b in bs), 4),
                "smc_rejected_reads_total": sum(int(b["smc_rejected_reads"]) for b in bs),
                "p50_us_median": round(statistics.median(p50s), 2),
                "p50_us_min": round(p50s[0], 2),
                "p50_us_max": round(p50s[-1], 2),
                "p50_us_spread": round(p50s[-1] - p50s[0], 2),
                "p95_us_median": round(statistics.median(float(b["p95_us"]) for b in bs), 2),
                "tok_per_s_median": round(statistics.median(float(b["tok_per_s"]) for b in bs), 1),
                "ane0_dcs_rd_kib_median": round(statistics.median(float(b["ane0_dcs_rd_kib"]) for b in bs), 2),
                "gpu_avg_watts_min": round(min(float(b["gpu_avg_watts"]) for b in bs), 4),
                "gpu_avg_watts_max": round(max(float(b["gpu_avg_watts"]) for b in bs), 4),
                "smc_pstr_w_median": round(statistics.median(float(b["smc_pstr_w"]) for b in bs), 3),
                "smc_psvr_w_median": round(statistics.median(float(b["smc_psvr_w"]) for b in bs), 3),
                "smc_rail_sum_phpc_pmvr_w_median": round(statistics.median(float(b["smc_rail_sum_phpc_pmvr_w"]) for b in bs), 3),
                "pstr_uj_per_tok_median": round(statistics.median(pstrujs), 3),
                "pstr_uj_per_tok_spread": round(pstrujs[-1] - pstrujs[0], 3),
                "delta_pstr_uj_per_tok_median": round(statistics.median(float(b["delta_pstr_uj_per_tok"]) for b in bs), 3),
                "psvr_uj_per_tok_median": round(statistics.median(pujs), 3),
                "psvr_uj_per_tok_spread": round(pujs[-1] - pujs[0], 3),
                "delta_psvr_uj_per_tok_median": round(statistics.median(float(b["delta_psvr_uj_per_tok"]) for b in bs), 3),
                "rail_sum_phpc_pmvr_uj_per_tok_median": round(statistics.median(rsujs), 3),
                "rail_sum_phpc_pmvr_uj_per_tok_spread": round(rsujs[-1] - rsujs[0], 3),
                "delta_rail_sum_phpc_pmvr_uj_per_tok_median": round(statistics.median(float(b["delta_rail_sum_phpc_pmvr_uj_per_tok"]) for b in bs), 3),
                "hid_tdie0_c_median": round(statistics.median(float(b["hid_tdie0_c"]) for b in bs), 2),
            }
            agg_rows.append(agg)
            print(
                f"  [16L Norm Energy] S={s_val:3d} {u_arm:8s} ANE/CPU={agg['ane_ops']:4d}/{agg['cpu_ops']:4d} "
                f"p50={agg['p50_us_median']:7.1f}us ({agg['tok_per_s_median']:9.0f} tok/s) "
                f"DCS={agg['ane0_dcs_rd_kib_median']:6.1f}KiB PSTR={agg['pstr_uj_per_tok_median']:7.2f}uJ/tok "
                f"PSVR={agg['psvr_uj_per_tok_median']:6.2f}uJ/tok nf={agg['output_nonfinite_total']} max={agg['output_max_abs_max']:.3f} "
                f"gpu={agg['gpu_avg_watts_min']:.2f}-{agg['gpu_avg_watts_max']:.2f}W",
                flush=True,
            )
        shutil.rmtree(mlc)
        xin.unlink()

    return cliff_rows, burst_rows, agg_rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--torch-python", default=os.environ.get("TORCH_PYTHON", sys.executable))
    ap.add_argument("--reuse-scratch", action="store_true")
    ap.add_argument("--refresh-phase2-phase4", action="store_true", help="Preserve verified Phase 1 & 3 CSVs while refreshing Phase 2 & 4")
    args = ap.parse_args()

    require(RUNNER_BIN.is_file(), f"Missing runner binary {RUNNER_BIN}; run `make build` first")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    try:
        if not (args.reuse_scratch and (SCRATCH_DIR / "meta.json").is_file()):
            if SCRATCH_DIR.exists():
                shutil.rmtree(SCRATCH_DIR)
            subprocess.run(
                [args.torch_python, str(HERE / "train_cdqi_v4_export.py"), "--scratch-dir", str(SCRATCH_DIR)],
                check=True,
            )

        meta = json.loads((SCRATCH_DIR / "meta.json").read_text(encoding="utf-8"))
        ckpts = meta["checkpoints"]
        layer_bounds = meta["layer_bounds"]

        idle_smc = capture_quiet_idle_smc()
        print(
            f"[Phase 0] Quiet Tick-2+ idle SMC ({idle_smc['smc_valid_samples']} samples): "
            f"PHPC+PMVR={idle_smc['smc_soc_phpc_pmvr_w']:.2f}W PSVR={idle_smc['smc_psvr_w']:.2f}W PSTR={idle_smc['smc_pstr_w']:.2f}W",
            flush=True,
        )

        anchor_ws, x_anc = make_anchor_weights(9191)
        anc_p = MODEL_DIR / "x_anchor_1024.bin"
        x_anc.tofile(str(anc_p))

        if args.refresh_phase2_phase4:
            old_sum = json.loads((DATA_DIR / "cdqi_v4_ane_summary.json").read_text(encoding="utf-8"))
            rope_summary = old_sum["rope_baseline_ane_contrast"]
            cb_rows = None
            rec_rows = None
        else:
            cb_rows, rope_summary = run_phase1_cbnorm64_live_ane(ckpts, anchor_ws, anc_p)

        proj_rows = run_phase2_projections_and_2p(anchor_ws, anc_p)

        if not args.refresh_phase2_phase4:
            rec_rows = run_phase3_end2end_ane_recall(ckpts, anchor_ws, anc_p)

        cliff_rows, burst_rows, agg_rows = run_phase4_scaling_and_energy(idle_smc)

        # Compute exact shuffled-target true-label collisions and CPU FP32 shuffled accuracy across 864 null examples
        null_cpu_hits = 0
        null_true_cols = 0
        null_tot = 0
        for c_meta in ckpts:
            cid = c_meta["checkpoint_id"]
            dn = np.load(str(SCRATCH_DIR / f"{cid}.npz"))
            tb_n = dn["eval_T256_null_targets"]
            tb_orig = dn["eval_T256_null_unshuffled_targets"]
            null_tot += int(tb_n.size)
            null_true_cols += int(np.sum(tb_n == tb_orig))
            null_cpu_hits += int(np.sum(np.argmax(dn["eval_T256_null_cpu_logits"], axis=-1) == tb_n))

        summary = {
            "study": meta["study"],
            "reference_pr": meta["reference_pr"],
            "reference_commit": meta["reference_commit"],
            "runtime_env": {
                **meta["runtime_env"],
                "coremltools_version": ct.__version__,
            },
            "wy_prewrite_fp32_max_err": meta["wy_prewrite_fp32_max_err"],
            "total_checkpoints": meta["total_checkpoints"],
            "rope_baseline_params": meta["rope_baseline_params"],
            "checkpoints": ckpts,
            "idle_smc_baseline": idle_smc,
            "rope_baseline_ane_contrast": rope_summary,
            "unanchored_1layer_dispatch_cliff": cliff_rows,
            "shuffled_null_eval": {
                "total_examples": null_tot,
                "uniform_chance_pct": 3.125,
                "true_label_collisions": null_true_cols,
                "true_label_collision_pct": round(100.0 * null_true_cols / max(null_tot, 1), 2),
                "cpu_fp32_shuffled_hits": null_cpu_hits,
                "cpu_fp32_shuffled_acc_pct": round(100.0 * null_cpu_hits / max(null_tot, 1), 2),
            },
        }

        (DATA_DIR / "cdqi_v4_ane_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if not args.refresh_phase2_phase4:
            write_csv_lf(DATA_DIR / "cdqi_v4_q15_16_layer_bounds.csv", list(layer_bounds[0].keys()), layer_bounds)
            write_csv_lf(DATA_DIR / "cdqi_v4_cbnorm64_live_ane.csv", list(cb_rows[0].keys()), cb_rows)
            write_csv_lf(DATA_DIR / "cdqi_v4_ane_recall.csv", list(rec_rows[0].keys()), rec_rows)
        write_csv_lf(DATA_DIR / "cdqi_v4_ane_projections_and_2p.csv", list(proj_rows[0].keys()), proj_rows)
        write_csv_lf(DATA_DIR / "cdqi_v4_ane_latency_energy_bursts.csv", list(burst_rows[0].keys()), burst_rows)
        write_csv_lf(DATA_DIR / "cdqi_v4_ane_latency_energy.csv", list(agg_rows[0].keys()), agg_rows)
        print("[DONE] Wrote all CDQI v4 Live 16c ANE artifacts cleanly to data/.", flush=True)
    finally:
        if MODEL_DIR.exists():
            shutil.rmtree(MODEL_DIR)
        if not args.reuse_scratch and SCRATCH_DIR.exists():
            shutil.rmtree(SCRATCH_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
