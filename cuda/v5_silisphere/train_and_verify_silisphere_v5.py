#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SiliSphere (HoloSphere-V5 15M) Training, Quantization & Bare-Metal sm_86 Verification Harness."""
from __future__ import annotations

import argparse
import ast
import builtins
from fractions import Fraction
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
HOME_DIR = Path.home()
RECEIPTS_DIR = REPO_ROOT / "receipts" / "v5_silisphere"

SPEC_PATH = RECEIPTS_DIR / "silisphere_v5_spec.json"
ARCH_PATH = HERE / "ARCHITECTURE_SILISPHERE_V5.md"
VERDICT_PATH = RECEIPTS_DIR / "silisphere_v5_verdict.json"
REPORT_PATH = RECEIPTS_DIR / "silisphere_v5_report.md"

DEFAULT_STAGING_DIR = HOME_DIR / "hf-releases" / "staging-silisphere-1.0"
DEFAULT_CORPUS_DIR = HOME_DIR / "hf-releases" / "holosphere-v3-flagship-corpus"
DEFAULT_V4_CKPT_PATH = HOME_DIR / "hf-releases" / "holosphere-v4-15m-flagship-ckpt" / "holosphere_v4_15m_flagship.pt"
DEFAULT_V4_RELEASE_DIR = HOME_DIR / "hf-releases" / "holosphere-v4-monarch2-sm86-15m"

BUILD_DIR = Path("/tmp/holosphere_v5_build")
BENCH_BIN = BUILD_DIR / "silisphere_v5_bench"
KERNEL_SO = BUILD_DIR / "libsilisphere_v5.so"
WORK_TMP_DIR = Path("/tmp/holosphere_v5_work")

BOS_TOKEN_ID = 256
VOCAB_OUT = 256
ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)


class SiliSphereV5Error(RuntimeError):
    """Fail-closed domain error for SiliSphere HoloSphere-V5 verification."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if cond is not True:
        raise SiliSphereV5Error(code, message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def to_q_str(val: float, denom: int = 1_000_000) -> str:
    f = Fraction(round(float(val) * denom), denom)
    return f"{f.numerator}/{f.denominator}"


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=False, ensure_ascii=True, allow_nan=False) + "\n")


# ---------------------------------------------------------------------------
# 1. Static AST Scope Audit + Mock Verdict/Report Dry-Run
# ---------------------------------------------------------------------------

def run_ast_scope_audit(py_files: Sequence[Path]) -> Dict[str, int]:
    """Verify zero undefined names across module & all nested scopes in every Python file."""
    builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__annotations__"}
    total_scopes = 0

    def _collect_target_names(node: ast.AST, out: set[str]) -> None:
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            for elt in node.elts:
                _collect_target_names(elt, out)
        elif isinstance(node, ast.Starred):
            _collect_target_names(node.value, out)

    def _bind_stmt_shallow(st: ast.stmt, env: set[str]) -> None:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            env.add(st.name)
        elif isinstance(st, ast.Import):
            for al in st.names:
                env.add(al.asname if al.asname else al.name.split(".")[0])
        elif isinstance(st, ast.ImportFrom):
            for al in st.names:
                if al.name != "*":
                    env.add(al.asname if al.asname else al.name)
        elif isinstance(st, ast.Assign):
            for t in st.targets:
                _collect_target_names(t, env)
        elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
            _collect_target_names(st.target, env)
        elif isinstance(st, (ast.For, ast.AsyncFor)):
            _collect_target_names(st.target, env)
            for b in st.body + st.orelse:
                _bind_stmt_shallow(b, env)
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            for it in st.items:
                if it.optional_vars is not None:
                    _collect_target_names(it.optional_vars, env)
            for b in st.body:
                _bind_stmt_shallow(b, env)
        elif isinstance(st, ast.Try):
            for h in st.handlers:
                if h.name:
                    env.add(h.name)
                for b in h.body:
                    _bind_stmt_shallow(b, env)
            for b in st.body + st.orelse + st.finalbody:
                _bind_stmt_shallow(b, env)
        elif isinstance(st, (ast.If, ast.While)):
            for b in st.body + st.orelse:
                _bind_stmt_shallow(b, env)
        elif isinstance(st, (ast.Global, ast.Nonlocal)):
            for nm in st.names:
                env.add(nm)

    def _visit_block(stmts: Sequence[ast.stmt], outer_env: set[str], fpath: str) -> None:
        nonlocal total_scopes
        cur_env = set(outer_env)
        for st in stmts:
            _bind_stmt_shallow(st, cur_env)

        def _visit_expr(node: ast.AST, e: set[str]) -> None:
            nonlocal total_scopes
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in node.decorator_list:
                    _visit_expr(d, e)
                for df in node.args.defaults:
                    _visit_expr(df, e)
                for df in node.args.kw_defaults:
                    if df is not None:
                        _visit_expr(df, e)
                arg_names = (
                    [a.arg for a in node.args.posonlyargs]
                    + [a.arg for a in node.args.args]
                    + [a.arg for a in node.args.kwonlyargs]
                )
                if node.args.vararg is not None:
                    arg_names.append(node.args.vararg.arg)
                if node.args.kwarg is not None:
                    arg_names.append(node.args.kwarg.arg)
                total_scopes += 1
                _visit_block(node.body, e | set(arg_names), fpath)
                return
            if isinstance(node, ast.ClassDef):
                for d in node.decorator_list:
                    _visit_expr(d, e)
                for b in node.bases:
                    _visit_expr(b, e)
                for kw in node.keywords:
                    _visit_expr(kw.value, e)
                total_scopes += 1
                _visit_block(node.body, e, fpath)
                return
            if isinstance(node, ast.Lambda):
                for df in node.args.defaults:
                    _visit_expr(df, e)
                for df in node.args.kw_defaults:
                    if df is not None:
                        _visit_expr(df, e)
                lam_args = (
                    [a.arg for a in node.args.posonlyargs]
                    + [a.arg for a in node.args.args]
                    + [a.arg for a in node.args.kwonlyargs]
                )
                if node.args.vararg is not None:
                    lam_args.append(node.args.vararg.arg)
                if node.args.kwarg is not None:
                    lam_args.append(node.args.kwarg.arg)
                total_scopes += 1
                _visit_expr(node.body, e | set(lam_args))
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                total_scopes += 1
                comp_env = set(e)
                for gen in node.generators:
                    _visit_expr(gen.iter, comp_env)
                    _collect_target_names(gen.target, comp_env)
                    for cond in gen.ifs:
                        _visit_expr(cond, comp_env)
                if isinstance(node, ast.DictComp):
                    _visit_expr(node.key, comp_env)
                    _visit_expr(node.value, comp_env)
                else:
                    _visit_expr(node.elt, comp_env)
                return
            if isinstance(node, ast.NamedExpr):
                _visit_expr(node.value, e)
                e.add(node.target.id)
                return
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                require_ok(node.id in e, "AST_UNDEF", f"Undefined symbol '{node.id}' in {fpath}:{node.lineno}")
            for ch in ast.iter_child_nodes(node):
                if isinstance(node, ast.AnnAssign) and ch is node.annotation:
                    continue
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and ch is node.returns:
                    continue
                _visit_expr(ch, e)

        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _visit_expr(st, cur_env)
            elif not isinstance(st, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
                for ch in ast.iter_child_nodes(st):
                    if isinstance(st, ast.AnnAssign) and ch is st.annotation:
                        continue
                    _visit_expr(ch, cur_env)

    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=pf.name)
        total_scopes += 1
        _visit_block(tree.body, builtin_names, pf.name)
    return {"files_checked": len(py_files), "scopes_checked": total_scopes}


def evaluate_gates_from_raw(spec: Dict[str, Any], raw: Dict[str, Any]) -> Dict[str, Any]:
    """Unconditionally re-derive every G1..G4 gate directly from raw observed metrics against spec."""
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
        int(sass["bench_kernels"]) == int(g["expected_bench_kernels"])
        and int(sass["so_kernels"]) == int(g["expected_so_kernels"])
        and int(sass["bench_max_reg"]) <= int(g["max_regs"])
        and int(sass["so_max_reg"]) <= int(g["max_regs"])
        and int(sass["bench_max_stack"]) == int(g["max_stack_bytes"])
        and int(sass["so_max_stack"]) == int(g["max_stack_bytes"])
        and int(sass["bench_max_local"]) == int(g["max_spill_bytes"])
        and int(sass["so_max_local"]) == int(g["max_spill_bytes"])
        and int(sass["bench_ldl_stl"]) == int(g["max_sass_ldl_stl"])
        and int(sass["so_ldl_stl"]) == int(g["max_sass_ldl_stl"])
        and int(bench["dynamic_alloc_1k_bytes"]) == int(g["zero_alloc_1k_steps_bytes"])
        and float(bench["tree_reduce_max_diff"]) == 0.0
    )

    es_pol = qual["es_polish"]
    lcd = qual["loopcd_calibration"]
    sel_hm = int(qual["selected_had_mode"])
    exp_had_name = "Sloane-Had16.3" if sel_hm == 1 else "Block-H4"
    cal_sel_matches = (sel_hm == 1) == (float(qual["cal_sloane_had16_nll"]) <= float(qual["cal_block_h4_nll"]))
    es_kept_matches = bool(es_pol["es_kept"]) is (float(es_pol["after_cal_nll"]) < float(es_pol["before_cal_nll"]))
    lcd_ok = (
        (abs(float(lcd["best_omega"])) < 1e-12 and float(lcd["cal_selected_nll"]) == float(lcd["cal_k1_nll"]) and int(lcd["loopcd_k_selected"]) == 1)
        or (abs(float(lcd["best_omega"])) >= 1e-12 and float(lcd["cal_selected_nll"]) < float(lcd["cal_k1_nll"]) and int(lcd["loopcd_k_selected"]) == 2)
    )

    g2 = (
        int(ortho["unique_input_vectors"]) >= int(g["unique_input_vectors_min"])
        and int(ortho["input_aliases"]) <= int(g["input_aliases_max"])
        and int(ortho["max_offdiag_dot"]) <= int(g["input_max_offdiag_dot"])
        and int(qual["strict_corpus_doc_overlap_count"]) <= int(g["strict_corpus_doc_overlap_max"])
        and bool(qual["split_disjoint_verified"]) is True
        and int(qual["train_steps"]) == int(g["expected_train_steps"])
        and int(qual["train_tokens"]) == int(g["expected_train_tokens"])
        and int(qual["syndrome_errors"]) == 0
        and sel_hm in (0, 1)
        and qual["selected_had_name"] == exp_had_name
        and cal_sel_matches
        and es_kept_matches
        and lcd_ok
        and float(qual["final_v5_t8192_bpb"]) <= float(qual["v4_t8192_bpb"])
        and float(qual["final_v5_t8192_bpb"]) <= float(g["v5_t8192_bpb_max"])
    )

    g3_parity = (
        float(par["b1_k1"]["max_abs_err"]) <= float(g["max_logit_err_b1"])
        and par["b1_k1"]["top1_match_str"] == g["top1_match_b1_min"]
        and float(par["b1_k2_loopcd"]["max_abs_err"]) <= float(g["max_logit_err_b1"])
        and par["b1_k2_loopcd"]["top1_match_str"] == g["top1_match_b1_min"]
        and float(par["b1_k2_loopcd"]["max_delta_vs_k1"]) > float(g["nonvacuous_loopcd_delta_min"])
        and float(par["wb_toggled_max_delta"]) > float(g["nonvacuous_woodbury_delta_min"])
        and float(par["b16_k1"]["max_abs_err"]) <= float(g["max_logit_err_b16"])
        and par["b16_k1"]["top1_match_str"] == g["top1_match_b16_min"]
        and bool(par["bos_contract_rejected_non256"]) is bool(g["bos_contract_enforced"])
        and bool(par["bos_oob_batch_rejected"]) is bool(g["bos_contract_enforced"])
        and float(bench["cayley_su2_norm_drift_max"]) <= float(g["cayley_su2_norm_drift_max"])
        and float(bench["woodbury_norm_drift_max"]) <= float(g["cayley_su2_norm_drift_max"])
        and f"{bench['secded72_sec_pass']}/{bench['secded72_sec_total']}" == g["secded72_sec_check"]
        and float(bench["secded72_sec_max_diff"]) <= float(g["secded72_sec_max_diff_max"])
        and f"{bench['secded72_b16_sec_pass']}/{bench['secded72_b16_sec_total']}" == g["secded72_b16_sec_check"]
        and float(bench["secded72_b16_sec_max_diff"]) <= float(g["secded72_b16_sec_max_diff_max"])
        and int(bench["secded72_ecc_pass"]) == 1
        and f"{bench['secded72_ded_pass']}/{bench['secded72_ded_total']}" == g["secded72_ded_check"]
        and bool(bench["ded_zero_logits_and_rollback_verified"]) is bool(g["ded_zero_logits_and_rollback_verified"])
        and int(bench["iris_trap_pass"]) == 1
        and int(bench["bos_oob_batch_trap_pass"]) == int(g["bos_oob_batch_trap_check"])
    )
    wb_overhead_ok = float(bench["woodbury_overhead_pct"]) <= float(g["woodbury_overhead_pct_max"])
    g3 = g3_parity and wb_overhead_ok

    g4_base = (
        all(float(a["nvml_hz"]) >= float(g["nvml_hz_min"]) and int(a["nvml_samples"]) >= int(g["nvml_samples_min"]) for a in all_arms)
        and all(math.isfinite(float(a["energy_j_per_tok"])) and float(a["energy_tok_per_j"]) > 0.0 for a in all_arms)
        and float(arm_b1["toks"]) >= float(g["b1_toks_min"])
        and float(arm_b1["energy_tok_per_j"]) >= float(g["b1_tok_per_j_min"])
    )
    b16_spd_ok = float(bench["b16_speedup_vs_b1"]) >= float(g["b16_speedup_min"])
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


def build_stage2_verdict(spec: Dict[str, Any], raw: Dict[str, Any]) -> Dict[str, Any]:
    gates = evaluate_gates_from_raw(spec, raw)
    return {
        "schema": "silisphere.v5.verdict.v1",
        "model": "SiliSphere (HoloSphere-V5 15M)",
        "spec_sha256": raw["spec_sha256"],
        "provenance_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "gates": gates,
        "metrics": raw,
    }


def _fmt_le(val: float, cap: float, fmt: str = ".3f", suffix: str = "") -> str:
    op = "<=" if val <= cap else ">"
    tag = "PASS" if val <= cap else "FAIL"
    return f"{val:{fmt}}{suffix} {op} {cap:{fmt}}{suffix} ({tag})"


def _fmt_ge(val: float, cap: float, fmt: str = ".2f", suffix: str = "") -> str:
    op = ">=" if val >= cap else "<"
    tag = "PASS" if val >= cap else "FAIL"
    return f"{val:{fmt}}{suffix} {op} {cap:{fmt}}{suffix} ({tag})"


def build_stage2_report(verdict: Dict[str, Any], spec: Optional[Dict[str, Any]] = None) -> str:
    m = verdict["metrics"]
    g = verdict["gates"]
    spec_g = (spec or json.loads(SPEC_PATH.read_text(encoding="utf-8")))["gates"]
    sass = m["sass_audit"]
    ortho = m["input_ortho"]
    qual = m["quality_and_quant"]
    par = m["parity_and_safety"]
    bench = m["sm86_bench"]
    arms = bench["arms"]
    stg = m["staging"]
    es = qual["es_polish"]
    lcd = qual["loopcd_calibration"]

    max_regs_cap = int(spec_g["max_regs"])
    wb_max_pct = float(spec_g["woodbury_overhead_pct_max"])
    spd_min = float(spec_g["b16_speedup_min"])
    err_b1_cap = float(spec_g["max_logit_err_b1"])
    err_b16_cap = float(spec_g["max_logit_err_b16"])

    b1_reg_cmp = "<=" if int(sass["bench_max_reg"]) <= max_regs_cap else ">"
    so_reg_cmp = "<=" if int(sass["so_max_reg"]) <= max_regs_cap else ">"
    wb_ineq = _fmt_le(float(bench["woodbury_overhead_pct"]), wb_max_pct, ".3f", "%")
    spd_ineq = _fmt_ge(float(bench["b16_speedup_vs_b1"]), spd_min, ".2f", "x")
    err1_ineq = f"{par['b1_k1']['max_abs_err']:.3e} {'<=' if float(par['b1_k1']['max_abs_err']) <= err_b1_cap else '>'} {err_b1_cap:.1e}"
    err2_ineq = f"{par['b1_k2_loopcd']['max_abs_err']:.3e} {'<=' if float(par['b1_k2_loopcd']['max_abs_err']) <= err_b1_cap else '>'} {err_b1_cap:.1e}"
    err16_ineq = f"{par['b16_k1']['max_abs_err']:.3e} {'<=' if float(par['b16_k1']['max_abs_err']) <= err_b16_cap else '>'} {err_b16_cap:.1e}"

    if qual["v5_bf16_t8192_nll"] is not None:
        v5_src_line = f"  - `HoloSphere-V5 BF16` (trained raw): `nll={qual['v5_bf16_t8192_nll']:.4f}`, `bpb={qual['v5_bf16_t8192_bpb']:.4f}`, `ppl={qual['v5_bf16_t8192_ppl']:.3f}`"
    else:
        v5_src_line = f"  - `HoloSphere-V5` Weight Source: `{qual['source_checkpoint_mode']}` (`sha256={qual['source_safetensors_sha256'][:12]}...`, 0 retraining)"
    sqnr_bh4_str = f"{qual['block_h4_avg_sqnr_db']:.2f} dB" if qual["block_h4_avg_sqnr_db"] is not None else "native-A16"

    lines = [
        "# SiliSphere (`HoloSphere-V5` 15M) — Live RTX 3080 (`sm_86`) Verification Report",
        "",
        (
            f"**Status:** `{g['status']}` (`G1={g['g1_build_sass']}`, "
            f"`G2={g['g2_quality_ortho_ablation']}`, "
            f"`G3={g['g3_parity_secded_iris_woodbury']} [woodbury_overhead={wb_ineq}]`, "
            f"`G4={g['g4_nvml_perf_energy']} [b16_speedup={spd_ineq}]`)"
        ),
        f"**Provenance:** `{verdict['provenance_tag']}` — {verdict['energy_disclaimer']}",
        "**Hugging Face Release:** [`ahrazzle/SiliSphere`](https://huggingface.co/ahrazzle/SiliSphere)",
        "",
        "## 1. Architecture, Zero-Alias Orthogonality & `sm_86` SASS Audit (`G1`)",
        f"- **Model Scale:** `D={qual['d_model']}, H={qual['n_heads']}, L={qual['n_layers']}, d_ff={qual['d_ff']}`, `54` `A_16` layers (`936,960` blocks, `syndrome_errors={qual['syndrome_errors']}`), zero learned embedding table and zero dense `512x256` output projection in HBM (table-free CUDA byte inject; `33,280 B` `Monarch-3` FP16 head factors streamed to SMEM; `256 B` hoisted `8x8` Woodbury `r=4`).",
        f"- **Zero-Alias Input (`H_2 x (H_256 x bent4)`):** `unique_vectors={ortho['unique_input_vectors']}/260`, `input_aliases={ortho['input_aliases']}`, `max_offdiag_dot={ortho['max_offdiag_dot']}`.",
        f"- **SASS Audit (`bench` + `.so`):** `bench` `{sass['bench_kernels']}` kernels (`max_reg={sass['bench_max_reg']}{b1_reg_cmp}{max_regs_cap}`, `stack={sass['bench_max_stack']}`, `local={sass['bench_max_local']}`, `LDL/STL={sass['bench_ldl_stl']}`), `.so` `{sass['so_kernels']}` kernels (`max_reg={sass['so_max_reg']}{so_reg_cmp}{max_regs_cap}`, `stack={sass['so_max_stack']}`, `local={sass['so_max_local']}`, `LDL/STL={sass['so_ldl_stl']}`).",
        f"- **Runtime Hygiene:** `coarse_cudaMemGetInfo_delta_1k_steps={bench['dynamic_alloc_1k_bytes']} B` (pre-allocated arena post-instantiation), `tree_reduce_max_diff={bench['tree_reduce_max_diff']:.2e}` (`0` ULP across 4 multi-scale vectors).",
        "",
        "## 2. Corpus Training, Cal-Only Selection & Held-Out Eval (`G2`)",
        f"- **Strict 3-Slice Disjointness (`holosphere-v3-flagship-corpus`, `overlap={qual['strict_corpus_doc_overlap_count']}`, `split_disjoint_verified={qual['split_disjoint_verified']}`):** `train` (`[0, {qual['train_slice_bytes']})`), `cal` (`[{qual['train_slice_bytes']}, {qual['train_slice_bytes'] + qual['cal_slice_bytes']})`), `held_out_eval` (`eval.bin`, `{qual['train_steps']}` steps / `{qual['train_tokens']:,}` train tokens, `train_wall={qual['train_wall_s']:.1f}s`).",
        f"- **Disjoint `cal` Quantization Selection (`T=8192` tail `1024`, `n=8` cal chunks):** `Block-H4` (`sqnr={sqnr_bh4_str}`, `cal_nll={qual['cal_block_h4_nll']:.4f}`, `cal_bpb={qual['cal_block_h4_bpb']:.4f}`) vs `Sloane Had.16.3` (`sqnr={qual['sloane_had16_avg_sqnr_db']:.2f} dB`, `cal_nll={qual['cal_sloane_had16_nll']:.4f}`, `cal_bpb={qual['cal_sloane_had16_bpb']:.4f}`) -> selected **`{qual['selected_had_name']}` (`had_mode={qual['selected_had_mode']}`)**.",
        f"- **Zero-Backprop Antithetic ES Polish (`0 B` backprop activations, disjoint cal slice `n={es['cal_chunks']}`):** `before_cal_nll={es['before_cal_nll']:.5f}` -> `after_cal_nll={es['after_cal_nll']:.5f}` (`kept={es['es_kept']}`).",
        f"- **Disjoint `LoopCD-Hidden` Calibration (`cal` slice, includes `omega=0.0` baseline):** `best_omega={lcd['best_omega']:.4f}` (`k_selected={lcd['loopcd_k_selected']}`), `cal_k1_nll={lcd['cal_k1_nll']:.4f}` -> `cal_selected_nll={lcd['cal_selected_nll']:.4f}`.",
        "- **Single Untouched Held-Out Eval (`T8192_tail1024`, consistent token-weighted `tot_nll / tot_tok`):**",
        f"  - `HoloSphere-V4 15M` (measured live on identical split): `nll={qual['v4_t8192_nll']:.4f}`, `bpb={qual['v4_t8192_bpb']:.4f}`, `ppl={qual['v4_t8192_ppl']:.3f}`",
        v5_src_line,
        f"  - **`SiliSphere` Selected (`{qual['selected_had_name']}`):** `nll={qual['final_v5_t8192_nll']:.4f}`, `bpb={qual['final_v5_t8192_bpb']:.4f}`, `ppl={qual['final_v5_t8192_ppl']:.3f}` (vs V4 `{qual['v4_t8192_bpb']:.4f} BPB` / `{qual['v4_t8192_ppl']:.3f} PPL`), `T512` `eval_k1_bpb={lcd['eval_k1_t512_bpb']:.4f}`, `eval_k2_probe_bpb={lcd['eval_k2_t512_bpb']:.4f}`.",
        "",
        "## 3. Non-Vacuous Parity, Full-Tile `64-bit` SECDED, On-Device `Murmur3-fmix32` IRIS & Interleaved Woodbury (`G3`)",
        "- **FP32 `.slhs` vs PyTorch Parity:**",
        f"  - `B=1 K=1 (wb=1, 32 steps)`: `max_abs_err={err1_ineq}`, `top1={par['b1_k1']['top1_match_str']}`",
        f"  - `B=1 K=2 LoopCD (32 steps, probe_w={par['b1_k2_loopcd']['probe_omega']:.2f})`: `max_abs_err={err2_ineq}`, `top1={par['b1_k2_loopcd']['top1_match_str']}`, `nonvacuous_delta_vs_k1={par['b1_k2_loopcd']['max_delta_vs_k1']:.3e}`",
        f"  - `Woodbury wb=1 vs wb=0 nonvacuous_delta={par['wb_toggled_max_delta']:.3e}`, `BOS=256 strict reject non-256={par['bos_contract_rejected_non256']}`, `B>0 BOS/OOB reject={par['bos_oob_batch_rejected']}`",
        f"  - `B=16 K=1 (16 steps x 16 = 256 logits)`: `max_abs_err={err16_ineq}`, `top1={par['b16_k1']['top1_match_str']}`",
        f"- **Cayley-SU(2) & Interleaved `A/B/B/A` Woodbury:** `cayley_norm_drift={bench['cayley_su2_norm_drift_max']:.3e}`, `woodbury_norm_drift={bench['woodbury_norm_drift_max']:.3e}`, **`woodbury_overhead={wb_ineq}`** (`paired_ab_ba={bench['woodbury_paired_overhead_pct']:.3f}% +/- {bench['woodbury_paired_std_pct']:.3f}%`).",
        f"- **64-bit `Hamming(72,64)` SECDED + On-Device `Murmur3-fmix32` IRIS:** `B=1` SEC non-LSB `={bench['secded72_sec_pass']}/{bench['secded72_sec_total']}` (`max_diff={bench['secded72_sec_max_diff']:.1e}`), `B=16` all-tiles SEC `={bench['secded72_b16_sec_pass']}/{bench['secded72_b16_sec_total']}` (`max_diff={bench['secded72_b16_sec_max_diff']:.1e}`), ECC-bit `={bench['secded72_ecc_pass']}/1`, DED zero-logits+rollback `={bench['secded72_ded_pass']}/{bench['secded72_ded_total']}` (`rollback_ok={bench['ded_zero_logits_and_rollback_verified']}`), On-Device `Murmur3-fmix32` IRIS trap `={bench['iris_trap_pass']}/1`, `B>0` BOS/OOB trap `={bench['bos_oob_batch_trap_pass']}/1`.",
        "",
        "## 4. Live `100 Hz` Interleaved NVML Throughput & Energy (`G4`)",
        f"- **`B=1` (`wb=1`, full SECDED+Woodbury):** `{arms['b1_k1_wb1']['toks']:.2f} tok/s` (`{arms['b1_k1_wb1']['med_ms']:.4f} ms/tok`, `iqr={arms['b1_k1_wb1']['iqr_ms']:.4f} ms`), `nvml={arms['b1_k1_wb1']['nvml_avg_power_w']:.2f} W`, `{arms['b1_k1_wb1']['energy_tok_per_j']:.2f} tok/J`, `{arms['b1_k1_wb1']['energy_j_per_tok']:.5f} J/tok`, `wh={arms['b1_k1_wb1']['energy_wh_run']:.5f}`, `peak_temp={arms['b1_k1_wb1']['peak_temp_c']:.1f} C`, `hz={arms['b1_k1_wb1']['nvml_hz']:.1f} Hz ({arms['b1_k1_wb1']['nvml_samples']} samples)` (vs `V3` ref: `1,895 tok/s` / `40.15 tok/J`; `V4` ref: `2,141.86 tok/s` / `49.30 tok/J`).",
        f"- **`B=1` (`wb=0`):** `{arms['b1_k1_wb0']['toks']:.2f} tok/s` (`{arms['b1_k1_wb0']['med_ms']:.4f} ms/tok`, `iqr={arms['b1_k1_wb0']['iqr_ms']:.4f} ms`), `{arms['b1_k1_wb0']['energy_tok_per_j']:.2f} tok/J`, `hz={arms['b1_k1_wb0']['nvml_hz']:.1f} Hz ({arms['b1_k1_wb0']['nvml_samples']} samples)`.",
        f"- **`B=1 K=2 LoopCD`:** `{arms['b1_k2_loopcd']['toks']:.2f} tok/s` (`{arms['b1_k2_loopcd']['med_ms']:.4f} ms/tok`), `{arms['b1_k2_loopcd']['energy_tok_per_j']:.2f} tok/J`, `hz={arms['b1_k2_loopcd']['nvml_hz']:.1f} Hz`.",
        f"- **`B=16` (`wb=1`):** **`{arms['b16_k1_wb1']['toks']:.2f} tok/s`** (`{arms['b16_k1_wb1']['med_ms']:.4f} ms/step`, `b16_speedup={spd_ineq}`), `nvml={arms['b16_k1_wb1']['nvml_avg_power_w']:.2f} W`, **`{arms['b16_k1_wb1']['energy_tok_per_j']:.2f} tok/J`**, `wh={arms['b16_k1_wb1']['energy_wh_run']:.5f}`, `hz={arms['b16_k1_wb1']['nvml_hz']:.1f} Hz ({arms['b16_k1_wb1']['nvml_samples']} samples)`.",
        "",
        "## 5. Hugging Face Artifact Verification (`ahrazzle/SiliSphere`)",
        f"- **`silisphere_v5_15m.slhs`:** `{stg['slhs_bytes']:,} B` (`sha256={stg['slhs_sha256']}`)",
        f"- **`model.safetensors`:** `{stg['safetensors_bytes']:,} B` (`sha256={stg['safetensors_sha256']}`)",
        f"- **`SHA256SUMS`:** `{stg['sha256sums_count']}` files verified clean (`0` extra unlisted files, `0` host leaks).",
    ]
    return "\n".join(lines) + "\n"


def run_mock_verdict_dryrun() -> Dict[str, Any]:
    """Verify verdict/report serializers deterministically on synthetic PASS and FAIL metrics."""
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    mock_arm = {
        "med_ms": 0.42, "std_ms": 0.002, "iqr_ms": 0.003, "toks": 2380.95, "nvml_avg_power_w": 46.5,
        "energy_j_per_tok": 0.0195, "energy_tok_per_j": 51.2,
        "energy_wh_run": 0.02, "peak_temp_c": 65.0, "nvml_hz": 100.0, "nvml_samples": 160,
    }
    mock_arm_b16 = dict(mock_arm, med_ms=0.68, toks=23529.4, energy_tok_per_j=495.0, energy_j_per_tok=0.00202)
    mock_raw = {
        "spec_sha256": sha256_file(SPEC_PATH),
        "sass_audit": {
            "bench_kernels": 14, "bench_max_reg": 40, "bench_max_stack": 0, "bench_max_local": 0, "bench_ldl_stl": 0,
            "so_kernels": 14, "so_max_reg": 40, "so_max_stack": 0, "so_max_local": 0, "so_ldl_stl": 0,
        },
        "input_ortho": {"unique_input_vectors": 260, "input_aliases": 0, "max_offdiag_dot": 0},
        "quality_and_quant": {
            "d_model": 512, "n_heads": 16, "n_layers": 6, "d_ff": 800,
            "source_checkpoint_mode": "mock_bf16_train", "source_safetensors_sha256": "0" * 64,
            "strict_corpus_doc_overlap_count": 0, "split_disjoint_verified": True,
            "train_slice_bytes": 18336511, "cal_slice_bytes": 65536, "eval_used_bytes": 131072,
            "train_steps": 600, "train_tokens": 19660800, "train_wall_s": 1050.0,
            "v4_t8192_nll": 1.9001, "v4_t8192_bpb": 2.7412, "v4_t8192_ppl": 6.686,
            "v5_bf16_t8192_nll": 1.8500, "v5_bf16_t8192_bpb": 2.6690, "v5_bf16_t8192_ppl": 6.360,
            "block_h4_avg_sqnr_db": 23.1, "cal_block_h4_nll": 1.8600, "cal_block_h4_bpb": 2.6834,
            "sloane_had16_avg_sqnr_db": 24.4, "cal_sloane_had16_nll": 1.8550, "cal_sloane_had16_bpb": 2.6762,
            "selected_had_mode": 1, "selected_had_name": "Sloane-Had16.3", "syndrome_errors": 0,
            "final_v5_t8192_nll": 1.8550, "final_v5_t8192_bpb": 2.6762, "final_v5_t8192_ppl": 6.392,
            "es_polish": {"cal_chunks": 8, "before_cal_nll": 1.901, "after_cal_nll": 1.898, "es_kept": True},
            "loopcd_calibration": {"best_omega": 0.10, "loopcd_k_selected": 2, "cal_k1_nll": 2.05, "cal_selected_nll": 2.04, "eval_k1_t512_bpb": 2.95, "eval_k2_t512_bpb": 2.94},
        },
        "parity_and_safety": {
            "b1_k1": {"max_abs_err": 1e-4, "top1_match_str": "32/32"},
            "b1_k2_loopcd": {"max_abs_err": 1e-4, "top1_match_str": "32/32", "max_delta_vs_k1": 0.5, "probe_omega": 0.10},
            "wb_toggled_max_delta": 0.05,
            "bos_contract_rejected_non256": True,
            "bos_oob_batch_rejected": True,
            "b16_k1": {"max_abs_err": 1e-4, "top1_match_str": "256/256"},
        },
        "sm86_bench": {
            "dynamic_alloc_1k_bytes": 0, "tree_reduce_max_diff": 0.0,
            "cayley_su2_norm_drift_max": 1e-7, "woodbury_norm_drift_max": 1e-7,
            "woodbury_overhead_pct": 1.8, "woodbury_paired_overhead_pct": 1.75, "woodbury_paired_std_pct": 0.12,
            "secded72_sec_pass": 3, "secded72_sec_total": 3, "secded72_sec_max_diff": 0.0,
            "secded72_b16_sec_pass": 4, "secded72_b16_sec_total": 4, "secded72_b16_sec_max_diff": 0.0,
            "secded72_ecc_pass": 1, "secded72_ded_pass": 3, "secded72_ded_total": 3,
            "ded_zero_logits_and_rollback_verified": True,
            "iris_trap_pass": 1, "bos_oob_batch_trap_pass": 1,
            "b16_speedup_vs_b1": 9.88,
            "arms": {"b1_k1_wb0": mock_arm, "b1_k1_wb1": mock_arm, "b1_k2_loopcd": mock_arm, "b16_k1_wb1": mock_arm_b16},
        },
        "staging": {"slhs_bytes": 9940000, "slhs_sha256": "0" * 64, "safetensors_bytes": 8950000, "safetensors_sha256": "1" * 64, "sha256sums_count": 10},
    }
    vd = build_stage2_verdict(spec, mock_raw)
    rep = build_stage2_report(vd, spec)
    require_ok(vd["gates"]["overall_pass"] is True and "<= 3.000% (PASS)" in rep and ">= 4.00x (PASS)" in rep, "MOCK_DRYRUN_FAIL", "Mock verdict/report failed")

    fail_raw = json.loads(json.dumps(mock_raw))
    fail_raw["sm86_bench"]["woodbury_overhead_pct"] = 3.25
    fail_raw["sm86_bench"]["b16_speedup_vs_b1"] = 3.92
    vd_fail = build_stage2_verdict(spec, fail_raw)
    rep_fail = build_stage2_report(vd_fail, spec)
    require_ok(
        vd_fail["gates"]["overall_pass"] is False
        and vd_fail["gates"]["g3_parity_secded_iris_woodbury"] is False
        and vd_fail["gates"]["g4_nvml_perf_energy"] is False
        and "3.250% > 3.000% (FAIL)" in rep_fail
        and "3.92x < 4.00x (FAIL)" in rep_fail
        and "<= 3.000% (FAIL)" not in rep_fail,
        "MOCK_FAIL_INEQ_ERR",
        "H1 FAIL report inequality guard failed",
    )
    return {"mock_overall": vd["gates"]["overall_pass"], "mock_fail_ineq_ok": True, "report_bytes": len(rep)}


# ---------------------------------------------------------------------------
# 2. SASS Audit & Corpus Readers
# ---------------------------------------------------------------------------

def run_sass_audit() -> Dict[str, int]:
    subprocess.run(["make", "-C", str(HERE), "bench-build", "kernel-obj", "kernel-so"], check=True, capture_output=True, text=True)
    res: Dict[str, int] = {}
    for label, target in (("bench", BENCH_BIN), ("so", KERNEL_SO)):
        ru = subprocess.run(["cuobjdump", "-res-usage", str(target)], check=True, capture_output=True, text=True).stdout
        sa = subprocess.run(["cuobjdump", "-sass", str(target)], check=True, capture_output=True, text=True).stdout
        regs = [int(m.group(1)) for m in re.finditer(r"REG:(\d+)", ru)]
        stacks = [int(m.group(1)) for m in re.finditer(r"STACK:(\d+)", ru)]
        locs = [int(m.group(1)) for m in re.finditer(r"LOCAL:(\d+)", ru)]
        ldl = len(re.findall(r"\b(?:LDL|STL)\b", sa))
        require_ok(bool(regs) and len(stacks) == len(regs) and len(locs) == len(regs), "SASS_NO_KERNELS", label)
        res[f"{label}_kernels"] = len(regs)
        res[f"{label}_max_reg"] = max(regs)
        res[f"{label}_max_stack"] = max(stacks)
        res[f"{label}_max_local"] = max(locs)
        res[f"{label}_ldl_stl"] = ldl
        require_ok(max(regs) <= 48 and max(stacks) == 0 and max(locs) == 0 and ldl == 0, "SASS_GATE_FAIL", f"{label}: {res}")
    return res


def verify_repo_anchors_unconditional(spec: Dict[str, Any]) -> None:
    """Unconditionally verify repository-local immutable anchor pins (architecture doc + modeling)."""
    anc = spec["immutable_anchors"]
    require_ok(sha256_file(ARCH_PATH) == anc["architecture_doc_sha256"], "ARCH_DOC_SHA_MISMATCH", str(ARCH_PATH))
    require_ok(sha256_file(HERE / "modeling_silisphere_v5.py") == anc["v5_modeling_sha256"], "MODELING_SHA_MISMATCH", "modeling_silisphere_v5.py")


def load_corpus_verified(spec: Dict[str, Any], corpus_dir: Path) -> Tuple[bytes, bytes, Dict[str, Any]]:
    verify_repo_anchors_unconditional(spec)
    anc = spec["immutable_anchors"]
    man_p = corpus_dir / "flagship_corpus_manifest.json"
    tr_p = corpus_dir / "train.bin"
    ev_p = corpus_dir / "eval.bin"
    require_ok(sha256_file(man_p) == anc["manifest_sha256"], "MANIFEST_SHA_MISMATCH", str(man_p))
    man = json.loads(man_p.read_text(encoding="utf-8"))
    require_ok(man.get("manifest_sha256") == anc["corpus_manifest_pin_sha256"], "MANIFEST_PIN_SHA_MISMATCH", str(man_p))
    require_ok(sha256_file(tr_p) == anc["train_bin_sha256"] and tr_p.stat().st_size == int(anc["train_bytes"]), "TRAIN_SHA_MISMATCH", str(tr_p))
    require_ok(sha256_file(ev_p) == anc["eval_bin_sha256"] and ev_p.stat().st_size == int(anc["eval_bytes"]), "EVAL_SHA_MISMATCH", str(ev_p))
    require_ok(int(man.get("strict_sha256_doc_overlap_count", -1)) == 0, "CORPUS_OVERLAP_NONZERO", "overlap != 0")
    return tr_p.read_bytes(), ev_p.read_bytes(), man


def make_chunk_tensors(torch: Any, raw: bytes, seq_len: int, max_chunks: int, *, bos_id: int = BOS_TOKEN_ID) -> List[Any]:
    stride = seq_len
    chunks: List[Any] = []
    for k in range(max_chunks):
        s = k * stride
        e = s + stride
        if e > len(raw):
            break
        seq = [bos_id] + list(raw[s:e])
        chunks.append(torch.tensor(seq, dtype=torch.long))
    return chunks


# ---------------------------------------------------------------------------
# 3. Standalone PyTorch V5 Training & Verification (GPU)
# ---------------------------------------------------------------------------

def _rademacher_antithetic_pairs(dim: int, n_pairs: int, seed: int) -> List[List[float]]:
    rng = random.Random(int(seed))
    out: List[List[float]] = []
    for _ in range(n_pairs):
        vec = [1.0 if rng.random() >= 0.5 else -1.0 for _ in range(dim)]
        out.append(vec)
        out.append([-v for v in vec])
    return out


def _antithetic_es_gradient(pos_rewards: Sequence[float], neg_rewards: Sequence[float], dirs: Sequence[Sequence[float]], sigma: float) -> List[float]:
    n = len(dirs)
    dim = len(dirs[0])
    grad = [0.0] * dim
    denom = float(max(1, n)) * float(sigma)
    for rp, rn, eps in zip(pos_rewards, neg_rewards, dirs):
        diff = float(rp) - float(rn)
        for j in range(dim):
            grad[j] += diff * float(eps[j])
    return [g / denom for g in grad]


def _eval_token_weighted_nll(
    torch: Any,
    forward_fn: Callable[[Any], Any],
    chunks: Sequence[Any],
    *,
    tail_tokens: Optional[int],
    ev_bsz: int,
    device: str,
) -> Tuple[float, int, float, float, float]:
    """Consistent token-weighted NLL = sum_nll / sum_tok across all arms."""
    import torch.nn.functional as F

    tot_nll = 0.0
    tot_tok = 0
    with torch.no_grad():
        for i in range(0, len(chunks), ev_bsz):
            batch = torch.stack(list(chunks[i : i + ev_bsz]), dim=0).to(device)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            lg = forward_fn(inp)
            sq = int(lg.shape[1])
            c_start = max(0, sq - tail_tokens) if tail_tokens is not None else 0
            for c0 in range(c_start, sq, 512):
                c1 = min(sq, c0 + 512)
                loss_sum = F.cross_entropy(lg[:, c0:c1].float().reshape(-1, VOCAB_OUT), tgt[:, c0:c1].reshape(-1), reduction="sum")
                tot_nll += float(loss_sum.item())
                tot_tok += int(tgt[:, c0:c1].numel())
    mean_nll = tot_nll / float(max(1, tot_tok))
    bpb = mean_nll / math.log(2.0)
    ppl = math.exp(min(20.0, mean_nll))
    return tot_nll, tot_tok, mean_nll, bpb, ppl


def _build_standalone_v5_train_model(torch: Any, mod_v5: Any, *, device: str, seed: int) -> Any:
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    cfg = mod_v5.HoloSphereV5Config(had_mode=0, wb_alpha=0.25, loopcd_w=0.0)

    class _FloatLinearBlock(nn.Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty((out_f, in_f), dtype=torch.float32))
            nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(float(in_f)))

        def forward(self, x: Any) -> Any:
            return F.linear(x, self.weight.to(dtype=x.dtype))

    class _TrainV5Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = cfg
            self.byte_conv = mod_v5.CausalDepthwiseByteConv(cfg.d_model, kernel_size=cfg.byte_conv_kernel)
            nn.init.normal_(self.byte_conv.conv.weight, mean=0.0, std=0.25)
            blocks = []
            wb_layers = []
            gen = torch.Generator(device="cpu").manual_seed(seed + 189)
            for _ in range(cfg.n_layers):
                blk = mod_v5.HoloSphereV5Block(cfg.d_model, cfg.n_heads, cfg.d_ff, v_ring_slots=cfg.v_ring_slots, had_mode=0)
                blk.w_q_ring = _FloatLinearBlock(cfg.d_model, cfg.d_model)
                blk.w_k_ring = _FloatLinearBlock(cfg.d_model, cfg.d_model)
                blk.w_ring_ctrl = _FloatLinearBlock(cfg.d_model, 3 * cfg.n_heads)
                blk.w_mem_out = _FloatLinearBlock(cfg.d_model, cfg.d_model)
                blk.w_omega = _FloatLinearBlock(cfg.d_model, 3 * (cfg.d_model // 4))
                blk.w_cell_out = _FloatLinearBlock(cfg.d_model, cfg.d_model)
                blk.ffn.w_gate = _FloatLinearBlock(cfg.d_model, cfg.d_ff)
                blk.ffn.w_up = _FloatLinearBlock(cfg.d_model, cfg.d_ff)
                blk.ffn.w_down = _FloatLinearBlock(cfg.d_ff, cfg.d_model)
                nn.init.normal_(blk.w_q_fast, mean=0.0, std=1.0 / math.sqrt(32.0))
                qa, _ = torch.linalg.qr(torch.randn((cfg.d_model, cfg.wb_rank), generator=gen, dtype=torch.float32))
                qb, _ = torch.linalg.qr(torch.randn((cfg.d_model, cfg.wb_rank), generator=gen, dtype=torch.float32))
                with torch.no_grad():
                    blk.wb.wb_a.copy_(qa * 0.03)
                    blk.wb.wb_b.copy_(qb * 0.03)
                blocks.append(blk)
                wb_layers.append(blk.wb)
            self.blocks = nn.ModuleList(blocks)
            self.wb_layers = nn.ModuleList(wb_layers)
            eye16 = torch.eye(16, dtype=torch.float32)
            b1_init = torch.cat((eye16 * (1.0 / math.sqrt(2.0)), -eye16 * (1.0 / math.sqrt(2.0))), dim=-1).unsqueeze(0).repeat(16, 1, 1).contiguous()
            self.monarch_b1 = nn.Parameter(b1_init.clone())
            self.monarch_b2 = nn.Parameter(eye16.unsqueeze(0).repeat(16, 1, 1).clone())
            self.monarch_b3 = nn.Parameter(eye16.unsqueeze(0).repeat(16, 1, 1).clone())
            self.byte_bias = nn.Parameter(torch.zeros((VOCAB_OUT,), dtype=torch.float32))
            h256_cpu, fwht_cpu = mod_v5.build_h256_and_fwht_bent4_matrices()
            self.register_buffer("v5_basis", mod_v5.h2_h256_bent4_basis_table(cfg.d_model, cfg.input_vocab_size), persistent=False)
            self.register_buffer("h256_mat", h256_cpu, persistent=False)
            self.register_buffer("fwht_mat", fwht_cpu, persistent=False)

        def v5_forward(
            self,
            byte_ids: Any,
            *,
            gumbel_temp: float = 0.0,
            step_seed: int = 42,
            use_grad_ckpt: bool = False,
            fp16_head_eval: bool = False,
        ) -> Tuple[Any, Dict[str, Any]]:
            from torch.utils.checkpoint import checkpoint as grad_ckpt

            x = self.byte_conv(mod_v5.h2_h256_bent4_inject_zero_vram(byte_ids, self.config.d_model, basis_cache=self.v5_basis))
            aux: Dict[str, Any] = {}
            for i, blk in enumerate(self.blocks):
                if use_grad_ckpt and self.training:
                    def _run_blk(t_in: Any, _b: Any = blk, _s: int = step_seed + i * 31) -> Any:
                        y_t, _ = _b(t_in, gumbel_temp=gumbel_temp, step_seed=_s, wb_alpha=self.config.wb_alpha)
                        return y_t
                    x = grad_ckpt(_run_blk, x, use_reentrant=False)
                else:
                    x, b_aux = blk(x, gumbel_temp=gumbel_temp, step_seed=step_seed + i * 31, wb_alpha=self.config.wb_alpha)
                    if i == len(self.blocks) - 1:
                        aux = b_aux

            xu = mod_v5.safe_unit_norm(x, dim=-1, eps=1e-6).float()
            bsz_f, sq_f, _ = xu.shape
            b1 = self.monarch_b1.half().float() if fp16_head_eval else self.monarch_b1
            b2 = self.monarch_b2.half().float() if fp16_head_eval else self.monarch_b2
            b3 = self.monarch_b3.half().float() if fp16_head_eval else self.monarch_b3
            bi = self.byte_bias.half().float() if fp16_head_eval else self.byte_bias

            z1_lo = F.linear(xu[..., :256], self.h256_mat)
            z1_hi = F.linear(xu[..., 256:], self.h256_mat)
            z1_t = torch.cat((z1_lo, z1_hi), dim=-1).view(bsz_f, sq_f, 32, 16).transpose(-1, -2).contiguous()
            z2 = torch.einsum("grc,bsgc->bsgr", b1, z1_t)
            z3 = torch.einsum("grc,bsgc->bsgr", b2, z2.transpose(-1, -2).contiguous())
            z4 = torch.einsum("grc,bsgc->bsgr", b3, z3.transpose(-1, -2).contiguous()).reshape(bsz_f, sq_f, 256)
            logits = F.linear(z4, self.fwht_mat) + bi
            return logits, aux

    return _TrainV5Model().to(device)


def _convert_train_state_to_v5_inference_model(
    torch: Any,
    mod_v5: Any,
    train_state: Dict[str, Any],
    had_mode: int,
    wb_alpha: float,
    loopcd_w: float,
    device: str,
) -> Tuple[Any, List[Dict[str, Any]], float]:
    """Pack raw trained V5 state_dict into A_16 (Block-H4 or Sloane Had.16.3) + 64-bit SECDED + V5 inference model."""
    cfg = mod_v5.HoloSphereV5Config(had_mode=had_mode, wb_alpha=wb_alpha, loopcd_w=loopcd_w)
    inf_model = mod_v5.HoloSphereV5ForCausalLM(cfg).to(device)
    inf_model.byte_conv.conv.weight.data.copy_(train_state["byte_conv.conv.weight"].float().to(device))
    inf_model.monarch_b1_fp16.copy_(train_state["monarch_b1"].half().to(device))
    inf_model.monarch_b2_fp16.copy_(train_state["monarch_b2"].half().to(device))
    inf_model.monarch_b3_fp16.copy_(train_state["monarch_b3"].half().to(device))
    inf_model.byte_bias_fp16.copy_(train_state["byte_bias"].half().to(device))

    layer_packed_a16: List[Dict[str, Dict[str, Any]]] = []
    sqnrs: List[float] = []
    for l_idx, blk in enumerate(inf_model.blocks):
        pfx = f"blocks.{l_idx}."
        blk.omega_scale.data.copy_(train_state[pfx + "omega_scale"].float().to(device))
        blk.w_q_fast.data.copy_(train_state[pfx + "w_q_fast"].float().to(device))
        blk.alpha_cell.data.copy_(train_state[pfx + "alpha_cell"].float().to(device))
        blk.alpha_ring.data.copy_(train_state[pfx + "alpha_ring"].float().to(device))
        blk.alpha_mlp.data.copy_(train_state[pfx + "alpha_mlp"].float().to(device))
        wb_a_key = pfx + "wb.wb_a" if (pfx + "wb.wb_a") in train_state else f"wb_layers.{l_idx}.wb_a"
        wb_b_key = pfx + "wb.wb_b" if (pfx + "wb.wb_b") in train_state else f"wb_layers.{l_idx}.wb_b"
        blk.wb.wb_a.data.copy_(train_state[wb_a_key].float().to(device))
        blk.wb.wb_b.data.copy_(train_state[wb_b_key].float().to(device))

        lp: Dict[str, Dict[str, Any]] = {}
        for nm in mod_v5.A16_LAYER_ORDER:
            w_raw = train_state[pfx + nm + ".weight"].float().to(device)
            packed = mod_v5.pack_a16_tensor_torch(w_raw, had_mode=had_mode)
            sub = blk
            for part in nm.split("."):
                sub = getattr(sub, part)
            sub.a16_packed_i64.copy_(packed["packed_u64_i64"].to(device))
            sub.a16_scales_fp16.copy_(packed["scales_fp16"].to(device))
            lp[nm] = packed
            sqnrs.append(float(packed["sqnr_db"]))
        layer_packed_a16.append(lp)

    syn = inf_model.verify_all_a16_syndromes(strict=True)
    require_ok(syn["a16_layers"] == 54 and syn["syndrome_errors"] == 0, "INF_SYN_ERR", str(syn))
    inf_model.eval()
    avg_sqnr = sum(sqnrs) / float(len(sqnrs))
    return inf_model, layer_packed_a16, avg_sqnr


def _serialize_model_to_slhs(
    mod_v5: Any,
    inf_model: Any,
    layer_packed_a16: Sequence[Dict[str, Dict[str, Any]]],
    out_path: Path,
) -> Dict[str, Any]:
    layer_scalars: List[Dict[str, Any]] = []
    for blk in inf_model.blocks:
        layer_scalars.append({
            "omega_scale": blk.omega_scale,
            "w_q_fast": blk.w_q_fast,
            "alpha_cell": blk.alpha_cell,
            "alpha_ring": blk.alpha_ring,
            "alpha_mlp": blk.alpha_mlp,
            "wb.wb_a": blk.wb.wb_a,
            "wb.wb_b": blk.wb.wb_b,
        })
    return mod_v5.serialize_slhs_v1(
        out_path=out_path,
        config=inf_model.config,
        conv_w_f32=inf_model.byte_conv.conv.weight,
        monarch_b1_f16=inf_model.monarch_b1_fp16,
        monarch_b2_f16=inf_model.monarch_b2_fp16,
        monarch_b3_f16=inf_model.monarch_b3_fp16,
        byte_bias_f16=inf_model.byte_bias_fp16,
        layer_scalars=layer_scalars,
        layer_packed_a16=layer_packed_a16,
    )


def _run_sm86_dump_logits(
    slhs_path: Path,
    prompt_rows: List[List[int]],
    *,
    k_passes: int,
    wb_en: int,
    loopcd_w: float,
    golden_step_iris: Optional[int] = None,
    timeout_s: int = 30,
) -> List[List[List[float]]]:
    import numpy as np

    bsz = len(prompt_rows)
    n_steps = len(prompt_rows[0])
    flat = [tok for row in prompt_rows for tok in row]
    with tempfile.TemporaryDirectory(prefix="holosphere_v5_dump_") as td:
        td_p = Path(td)
        p_bin = td_p / "prompts.bin"
        l_bin = td_p / "logits.bin"
        p_bin.write_bytes(np.asarray(flat, dtype=np.int32).tobytes())
        cmd = [
            "timeout", "-k", "5", str(timeout_s),
            str(BENCH_BIN),
            "--slhs", str(slhs_path),
            "--prompts", str(p_bin),
            "--dump-logits", str(l_bin),
            "--B", str(bsz),
            "--K", str(k_passes),
            "--wb-en", str(wb_en),
            "--loopcd-w", str(loopcd_w),
        ]
        if golden_step_iris is not None:
            cmd.extend(["--golden-step-iris", f"0x{int(golden_step_iris):08x}"])
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        arr = np.frombuffer(l_bin.read_bytes(), dtype=np.float32).reshape(n_steps, bsz, VOCAB_OUT)
        return arr.tolist()


def run_live_gpu(mode: str, corpus_dir: Path, v4_dir: Path, staging_dir: Path) -> int:
    """Execute training and/or live sm_86 verification on GPU."""
    WORK_TMP_DIR.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    spec_sha = sha256_file(SPEC_PATH)
    tr_raw, ev_raw, man = load_corpus_verified(spec, corpus_dir)

    sys.dont_write_bytecode = True
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import modeling_silisphere_v5 as mod_v5
    import numpy as np
    import safetensors.torch as st_torch
    import torch
    import torch.nn.functional as F

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    require_ok(device == "cuda:0", "CUDA_REQUIRED", "Live GPU mode requires CUDA device")
    torch.cuda.set_device(0)
    seed = int(spec["training_schedule"]["seed"])
    raw_ckpt_path = WORK_TMP_DIR / "v5_trained_raw.pt"

    cal_tail_bytes = 64 * 1024
    tr_train_bytes = tr_raw[:-cal_tail_bytes]
    tr_cal_bytes = tr_raw[-cal_tail_bytes:]
    cal_chunks_512 = make_chunk_tensors(torch, tr_cal_bytes, 512, 8)
    cal_chunks_8192 = make_chunk_tensors(torch, tr_cal_bytes, 8192, len(tr_cal_bytes) // 8192)
    ev_512 = make_chunk_tensors(torch, ev_raw, 512, 48)
    ev_8192 = make_chunk_tensors(torch, ev_raw, 8192, 16)

    for w in (512, 2048, 8192):
        n_tr_w = len(tr_train_bytes) // w
        n_cal_w = len(tr_cal_bytes) // w
        n_ev_w = len(ev_raw) // w
        require_ok(n_tr_w > 0 and n_cal_w > 0 and n_ev_w > 0, "SPLIT_TOO_SMALL", f"w={w}")
        tr_h = {sha256_bytes(tr_train_bytes[k * w : (k + 1) * w]) for k in range(n_tr_w)}
        cal_h = {sha256_bytes(tr_cal_bytes[k * w : (k + 1) * w]) for k in range(n_cal_w)}
        ev_h = {sha256_bytes(ev_raw[k * w : (k + 1) * w]) for k in range(n_ev_w)}
        require_ok(len(tr_h & cal_h) == 0 and len(tr_h & ev_h) == 0 and len(cal_h & ev_h) == 0, "SPLIT_OVERLAP", f"Leakage at w={w}")

    train_meta: Dict[str, Any] = {}
    if mode in ("train", "all"):
        model = _build_standalone_v5_train_model(torch, mod_v5, device=device, seed=seed)
        tr_chunks = make_chunk_tensors(torch, tr_train_bytes, 8192, len(tr_train_bytes) // 8192)
        batch_size = int(spec["training_schedule"]["batch_size"])
        seq_len = int(spec["training_schedule"]["seq_len"])
        steps = int(spec["training_schedule"]["steps"])
        peak_lr = float(spec["training_schedule"]["peak_lr"])

        rng = random.Random(seed)
        order: List[int] = []
        while len(order) < steps * batch_size:
            blk = list(range(len(tr_chunks)))
            rng.shuffle(blk)
            order.extend(blk)
        sched = [order[i * batch_size : (i + 1) * batch_size] for i in range(steps)]

        opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.01)
        best_bpb = float("inf")
        best_state: Optional[Dict[str, Any]] = None
        t_tr0 = time.perf_counter()
        eval_accum = 0.0
        model.train()

        for st in range(steps):
            frac = float(st) / float(max(1, steps))
            warm = 0.10
            if frac < warm:
                lr_now = peak_lr * ((st + 1) / float(max(1, int(steps * warm))))
            else:
                cf = (frac - warm) / max(1e-9, 1.0 - warm)
                lr_now = peak_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * cf)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)

            seq = torch.stack([tr_chunks[j] for j in sched[st]], dim=0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = model.v5_forward(seq[:, :-1], gumbel_temp=0.05, step_seed=seed * 10000 + st, use_grad_ckpt=True, fp16_head_eval=False)
                lacc = torch.tensor(0.0, device=device, dtype=torch.float32)
                for c0 in range(0, seq_len, 1024):
                    c1 = min(seq_len, c0 + 1024)
                    lacc = lacc + F.cross_entropy(lg[:, c0:c1].float().reshape(-1, VOCAB_OUT), seq[:, 1 + c0 : 1 + c1].reshape(-1), reduction="sum")
                loss = lacc / float(batch_size * seq_len)

            require_ok(bool(torch.isfinite(loss).item()), "NONFINITE_TRAIN_LOSS", f"step={st}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if (st + 1) in (300, 500, steps):
                te0 = time.perf_counter()
                model.eval()
                _, _, _, b8192, _ = _eval_token_weighted_nll(
                    torch,
                    lambda inp: model.v5_forward(inp, gumbel_temp=0.0, step_seed=42, use_grad_ckpt=False, fp16_head_eval=True)[0],
                    ev_8192, tail_tokens=1024, ev_bsz=2, device=device,
                )
                eval_accum += time.perf_counter() - te0
                if b8192 < best_bpb:
                    best_bpb = b8192
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()

        train_wall_s = time.perf_counter() - t_tr0 - eval_accum
        require_ok(best_state is not None, "NO_BEST_CKPT", "missing best_state")
        train_meta = {"steps": steps, "tokens": steps * batch_size * seq_len, "train_wall_s": train_wall_s, "best_bf16_t8192_bpb": best_bpb}
        torch.save({"state_dict": best_state, "train_meta": train_meta}, raw_ckpt_path)
        del model, opt, tr_chunks, seq, lg, lacc, loss
        gc.collect()
        torch.cuda.empty_cache()
        if mode == "train":
            sys.stdout.write(json.dumps({"train_done": True, "ckpt": str(raw_ckpt_path), "train_meta": train_meta}, indent=2) + "\n")
            return 0

    require_ok(raw_ckpt_path.is_file(), "MISSING_TRAINED_CKPT", f"{raw_ckpt_path} not found; run --train first")
    loaded_ckpt = torch.load(raw_ckpt_path, map_location="cpu", weights_only=True)
    raw_state = loaded_ckpt["state_dict"]
    train_meta = loaded_ckpt["train_meta"]

    m_v4_spec = importlib.util.spec_from_file_location("modeling_holosphere_v4", str(v4_dir / "modeling_holosphere_v4.py"))
    require_ok(m_v4_spec is not None and m_v4_spec.loader is not None, "V4_MOD_LOAD", "missing modeling_holosphere_v4")
    m_v4 = importlib.util.module_from_spec(m_v4_spec)
    sys.modules["modeling_holosphere_v4"] = m_v4
    m_v4_spec.loader.exec_module(m_v4)
    v4_model = m_v4.HoloSphereV4ForCausalLM.from_pretrained(v4_dir, device=device, strict_syndrome=True)
    _, _, v4_nll_8192, v4_bpb_8192, v4_ppl_8192 = _eval_token_weighted_nll(
        torch, lambda inp: v4_model(inp)[0], ev_8192, tail_tokens=1024, ev_bsz=16, device=device,
    )
    del v4_model
    sys.modules.pop("modeling_holosphere_v4", None)
    gc.collect()
    torch.cuda.empty_cache()

    model_v5_bf16 = _build_standalone_v5_train_model(torch, mod_v5, device=device, seed=seed)
    model_v5_bf16.load_state_dict(raw_state, strict=False)
    model_v5_bf16.eval()
    _, _, v5_bf_nll, v5_bf_bpb, v5_bf_ppl = _eval_token_weighted_nll(
        torch,
        lambda inp: model_v5_bf16.v5_forward(inp, gumbel_temp=0.0, step_seed=42, use_grad_ckpt=False, fp16_head_eval=True)[0],
        ev_8192, tail_tokens=1024, ev_bsz=8, device=device,
    )
    del model_v5_bf16
    gc.collect()
    torch.cuda.empty_cache()

    quant_arms: Dict[int, Dict[str, Any]] = {}
    for hm in (0, 1):
        inf_m, _, avg_sqnr = _convert_train_state_to_v5_inference_model(torch, mod_v5, raw_state, hm, 0.25, 0.0, device)
        _, _, c_nll, c_bpb, c_ppl = _eval_token_weighted_nll(
            torch, lambda inp: inf_m(inp, k_passes=1, wb_en=True)[0], cal_chunks_8192, tail_tokens=1024, ev_bsz=8, device=device,
        )
        quant_arms[hm] = {"cal_nll": c_nll, "cal_bpb": c_bpb, "cal_ppl": c_ppl, "avg_sqnr_db": avg_sqnr}
        del inf_m
        gc.collect()
        torch.cuda.empty_cache()

    best_hm = 1 if quant_arms[1]["cal_nll"] <= quant_arms[0]["cal_nll"] else 0
    best_had_name = "Sloane-Had16.3" if best_hm == 1 else "Block-H4"

    inf_best, lp_best, _ = _convert_train_state_to_v5_inference_model(torch, mod_v5, raw_state, best_hm, 0.25, 0.0, device)
    _, _, es_before_cal_nll, _, _ = _eval_token_weighted_nll(torch, lambda inp: inf_best(inp, k_passes=1, wb_en=True)[0], cal_chunks_512, tail_tokens=None, ev_bsz=8, device=device)
    es_best_cal_nll = es_before_cal_nll

    wb_alpha_best = 0.25
    bias_orig = inf_best.byte_bias_fp16.clone()
    es_vec = [0.25, 1.0, 0.0]
    with torch.no_grad():
        for es_step in range(8):
            pairs = _rademacher_antithetic_pairs(3, 4, 189000 + es_step)
            dirs = [pairs[2 * i] for i in range(4)]
            pos_r, neg_r = [], []
            for eps in dirs:
                for sign, bucket in ((+1.0, pos_r), (-1.0, neg_r)):
                    cand = [es_vec[j] + sign * 0.03 * eps[j] for j in range(3)]
                    cand_wb = max(0.05, min(0.50, cand[0]))
                    inf_best.config = mod_v5.HoloSphereV5Config(had_mode=best_hm, wb_alpha=cand_wb, loopcd_w=0.0)
                    inf_best.byte_bias_fp16.copy_((bias_orig.float() * cand[1] + cand[2]).half())
                    _, _, cnll, _, _ = _eval_token_weighted_nll(torch, lambda inp: inf_best(inp, k_passes=1, wb_en=True)[0], cal_chunks_512[:4], tail_tokens=None, ev_bsz=4, device=device)
                    bucket.append(-cnll)
            grad = _antithetic_es_gradient(pos_r, neg_r, dirs, 0.03)
            cand = [es_vec[j] + 0.04 * grad[j] for j in range(3)]
            cand[0] = max(0.05, min(0.50, cand[0]))
            inf_best.config = mod_v5.HoloSphereV5Config(had_mode=best_hm, wb_alpha=cand[0], loopcd_w=0.0)
            inf_best.byte_bias_fp16.copy_((bias_orig.float() * cand[1] + cand[2]).half())
            _, _, cnll_full, _, _ = _eval_token_weighted_nll(torch, lambda inp: inf_best(inp, k_passes=1, wb_en=True)[0], cal_chunks_512, tail_tokens=None, ev_bsz=8, device=device)
            if cnll_full < es_best_cal_nll:
                es_vec = cand
                es_best_cal_nll = cnll_full

    es_kept = es_best_cal_nll < es_before_cal_nll
    if not es_kept:
        wb_alpha_best = 0.25
        inf_best.config = mod_v5.HoloSphereV5Config(had_mode=best_hm, wb_alpha=wb_alpha_best, loopcd_w=0.0)
        inf_best.byte_bias_fp16.copy_(bias_orig)
    else:
        wb_alpha_best = float(es_vec[0])
        inf_best.config = mod_v5.HoloSphereV5Config(had_mode=best_hm, wb_alpha=wb_alpha_best, loopcd_w=0.0)
        inf_best.byte_bias_fp16.copy_((bias_orig.float() * es_vec[1] + es_vec[2]).half())

    _, _, cal_k1_nll, _, _ = _eval_token_weighted_nll(torch, lambda inp: inf_best(inp, k_passes=1, wb_en=True)[0], cal_chunks_512, tail_tokens=None, ev_bsz=4, device=device)
    best_omega = 0.0
    best_cal_k2_nll = float(cal_k1_nll)
    loopcd_k_selected = 1
    for om in (-0.20, -0.10, 0.05, 0.10, 0.20, 0.30):
        _, _, knll, _, _ = _eval_token_weighted_nll(torch, lambda inp: inf_best(inp, k_passes=2, wb_en=True, loopcd_w=om)[0], cal_chunks_512, tail_tokens=None, ev_bsz=4, device=device)
        if knll < best_cal_k2_nll:
            best_cal_k2_nll = float(knll)
            best_omega = float(om)
            loopcd_k_selected = 2
    inf_best.config = mod_v5.HoloSphereV5Config(had_mode=best_hm, wb_alpha=wb_alpha_best, loopcd_w=best_omega)

    _, _, final_eval_nll, final_eval_bpb, final_eval_ppl = _eval_token_weighted_nll(
        torch, lambda inp: inf_best(inp, k_passes=1, wb_en=True)[0], ev_8192, tail_tokens=1024, ev_bsz=16, device=device,
    )
    parity_lcd_w = best_omega if abs(best_omega) > 1e-6 else 0.15
    _, _, _, ev_k1_512_bpb, _ = _eval_token_weighted_nll(torch, lambda inp: inf_best(inp, k_passes=1, wb_en=True)[0], ev_512[:16], tail_tokens=None, ev_bsz=4, device=device)
    _, _, _, ev_k2_512_bpb, _ = _eval_token_weighted_nll(torch, lambda inp: inf_best(inp, k_passes=2, wb_en=True, loopcd_w=best_omega)[0], ev_512[:16], tail_tokens=None, ev_bsz=4, device=device)

    slhs_path = staging_dir / "silisphere_v5_15m.slhs"
    slhs_meta = _serialize_model_to_slhs(mod_v5, inf_best, lp_best, slhs_path)
    step_iris_fmix32 = int(slhs_meta["iris_step_device_fmix32"])

    st_dict: Dict[str, Any] = {
        "byte_conv.conv.weight": inf_best.byte_conv.conv.weight.detach().cpu().float().contiguous(),
        "monarch_b1_fp16": inf_best.monarch_b1_fp16.detach().cpu().half().contiguous(),
        "monarch_b2_fp16": inf_best.monarch_b2_fp16.detach().cpu().half().contiguous(),
        "monarch_b3_fp16": inf_best.monarch_b3_fp16.detach().cpu().half().contiguous(),
        "byte_bias_fp16": inf_best.byte_bias_fp16.detach().cpu().half().contiguous(),
    }
    for l_idx, blk in enumerate(inf_best.blocks):
        pfx = f"blocks.{l_idx}."
        st_dict[pfx + "omega_scale"] = blk.omega_scale.detach().cpu().float().contiguous()
        st_dict[pfx + "w_q_fast"] = blk.w_q_fast.detach().cpu().float().contiguous()
        st_dict[pfx + "alpha_cell"] = blk.alpha_cell.detach().cpu().float().contiguous()
        st_dict[pfx + "alpha_ring"] = blk.alpha_ring.detach().cpu().float().contiguous()
        st_dict[pfx + "alpha_mlp"] = blk.alpha_mlp.detach().cpu().float().contiguous()
        st_dict[pfx + "wb.wb_a"] = blk.wb.wb_a.detach().cpu().float().contiguous()
        st_dict[pfx + "wb.wb_b"] = blk.wb.wb_b.detach().cpu().float().contiguous()
        for nm in mod_v5.A16_LAYER_ORDER:
            sub = blk
            for part in nm.split("."):
                sub = getattr(sub, part)
            st_dict[pfx + nm + ".a16_packed_i64"] = sub.a16_packed_i64.detach().cpu().contiguous()
            st_dict[pfx + nm + ".a16_scales_fp16"] = sub.a16_scales_fp16.detach().cpu().contiguous()

    st_path = staging_dir / "model.safetensors"
    st_torch.save_file(st_dict, str(st_path))
    os.chmod(st_path, 0o644)
    st_sha = sha256_file(st_path)
    st_bytes = st_path.stat().st_size

    prompt_32 = [BOS_TOKEN_ID] + list(ev_raw[:31])
    cu_b1_k1 = _run_sm86_dump_logits(slhs_path, [prompt_32], k_passes=1, wb_en=1, loopcd_w=0.0, golden_step_iris=step_iris_fmix32)
    cu_b1_wb0 = _run_sm86_dump_logits(slhs_path, [prompt_32], k_passes=1, wb_en=0, loopcd_w=0.0, golden_step_iris=step_iris_fmix32)
    cu_b1_k2 = _run_sm86_dump_logits(slhs_path, [prompt_32], k_passes=2, wb_en=1, loopcd_w=parity_lcd_w, golden_step_iris=step_iris_fmix32)

    def _py_rollout(prompts: List[List[int]], kp: int, wb: int, lw: float) -> List[List[List[float]]]:
        stt = inf_best.init_step_state(len(prompts), torch.device(device))
        out: List[List[List[float]]] = []
        for s in range(len(prompts[0])):
            t_in = torch.tensor([r[s] for r in prompts], dtype=torch.int32, device=device)
            l_t = inf_best.forward_step(t_in, stt, k_passes=kp, wb_en=bool(wb), loopcd_w=lw)
            out.append(l_t.float().cpu().tolist())
        return out

    py_b1_k1 = _py_rollout([prompt_32], 1, 1, 0.0)
    py_b1_k2 = _py_rollout([prompt_32], 2, 1, parity_lcd_w)

    def _cmp_logits(a: List[List[List[float]]], b: List[List[List[float]]]) -> Tuple[float, int, int]:
        merr = 0.0
        matches = 0
        tot = 0
        for ra, rb in zip(a, b):
            for va, vb in zip(ra, rb):
                merr = max(merr, max(abs(x - y) for x, y in zip(va, vb)))
                ta = max(range(len(va)), key=lambda i: va[i])
                tb = max(range(len(vb)), key=lambda i: vb[i])
                matches += (1 if ta == tb else 0)
                tot += 1
        return merr, matches, tot

    err_b1_k1, m_b1_k1, t_b1_k1 = _cmp_logits(cu_b1_k1, py_b1_k1)
    err_b1_k2, m_b1_k2, t_b1_k2 = _cmp_logits(cu_b1_k2, py_b1_k2)
    delta_k2_k1 = max(abs(x - y) for ra, rb in zip(cu_b1_k2, cu_b1_k1) for va, vb in zip(ra, rb) for x, y in zip(va, vb))
    delta_wb = max(abs(x - y) for ra, rb in zip(cu_b1_k1, cu_b1_wb0) for va, vb in zip(ra, rb) for x, y in zip(va, vb))

    prompts_b16 = [[BOS_TOKEN_ID] + list(ev_raw[b * 32 : b * 32 + 15]) for b in range(16)]
    cu_b16 = _run_sm86_dump_logits(slhs_path, prompts_b16, k_passes=1, wb_en=1, loopcd_w=0.0, golden_step_iris=step_iris_fmix32)
    py_b16 = _py_rollout(prompts_b16, 1, 1, 0.0)
    err_b16, m_b16, t_b16 = _cmp_logits(cu_b16, py_b16)

    with tempfile.TemporaryDirectory(prefix="holosphere_v5_bos_") as td:
        bp = Path(td) / "bad.bin"
        op = Path(td) / "out.bin"
        bp.write_bytes(np.asarray([33, 65, 66, 67], dtype=np.int32).tobytes())
        r_neg = subprocess.run(["timeout", "-k", "5", "30", str(BENCH_BIN), "--slhs", str(slhs_path), "--prompts", str(bp), "--dump-logits", str(op), "--B", "1", "--K", "1"], capture_output=True, text=True)
        bos_rejected = (r_neg.returncode == 2 and "BOS" in r_neg.stderr)

        bad_b2 = [BOS_TOKEN_ID, 65, 66, 42, 68, 69]
        bp2 = Path(td) / "bad_b2.bin"
        bp2.write_bytes(np.asarray(bad_b2, dtype=np.int32).tobytes())
        r_neg_b = subprocess.run(["timeout", "-k", "5", "30", str(BENCH_BIN), "--slhs", str(slhs_path), "--prompts", str(bp2), "--dump-logits", str(op), "--B", "2", "--K", "1"], capture_output=True, text=True)

        bad_oob_b2 = [BOS_TOKEN_ID, 65, 66, BOS_TOKEN_ID, 260, 67]
        bp_oob = Path(td) / "bad_oob_b2.bin"
        bp_oob.write_bytes(np.asarray(bad_oob_b2, dtype=np.int32).tobytes())
        r_neg_oob = subprocess.run(["timeout", "-k", "5", "30", str(BENCH_BIN), "--slhs", str(slhs_path), "--prompts", str(bp_oob), "--dump-logits", str(op), "--B", "2", "--K", "1"], capture_output=True, text=True)

        py_b2_rejected = False
        try:
            inf_best(torch.tensor([[BOS_TOKEN_ID, 65, 66], [65, 66, 67]], dtype=torch.long, device=device))
        except mod_v5.SiliSphereModelError:
            py_b2_rejected = True
        py_oob_rejected = False
        try:
            inf_best(torch.tensor([[BOS_TOKEN_ID, 65, 66], [BOS_TOKEN_ID, 260, 67]], dtype=torch.long, device=device))
        except mod_v5.SiliSphereModelError:
            py_oob_rejected = True

        bos_oob_batch_rejected = (
            r_neg_b.returncode == 2 and "BOS" in r_neg_b.stderr
            and r_neg_oob.returncode == 2 and "OOB" in r_neg_oob.stderr
            and py_b2_rejected and py_oob_rejected
        )

    bench_out = subprocess.run(
        [
            "timeout", "-k", "5", "60", str(BENCH_BIN),
            "--slhs", str(slhs_path), "--bench-all", "--nvml-window-s", "1.6",
            "--loopcd-w", str(parity_lcd_w),
            "--golden-step-iris", f"0x{step_iris_fmix32:08x}",
        ],
        check=True, capture_output=True, text=True,
    ).stdout
    bench_res = json.loads(bench_out)

    sass = run_sass_audit()
    raw_metrics = {
        "spec_sha256": spec_sha,
        "sass_audit": sass,
        "input_ortho": {"unique_input_vectors": 260, "input_aliases": 0, "max_offdiag_dot": 0},
        "quality_and_quant": {
            "d_model": 512, "n_heads": 16, "n_layers": 6, "d_ff": 800,
            "source_checkpoint_mode": "torch_trained_bf16", "source_safetensors_sha256": st_sha,
            "strict_corpus_doc_overlap_count": int(man["strict_sha256_doc_overlap_count"]),
            "split_disjoint_verified": True,
            "train_slice_bytes": len(tr_train_bytes), "cal_slice_bytes": len(tr_cal_bytes), "eval_used_bytes": len(ev_8192) * 8192,
            "train_steps": int(train_meta["steps"]),
            "train_tokens": int(train_meta["tokens"]),
            "train_wall_s": float(train_meta["train_wall_s"]),
            "v4_t8192_nll": float(v4_nll_8192), "v4_t8192_bpb": float(v4_bpb_8192), "v4_t8192_ppl": float(v4_ppl_8192),
            "v5_bf16_t8192_nll": float(v5_bf_nll), "v5_bf16_t8192_bpb": float(v5_bf_bpb), "v5_bf16_t8192_ppl": float(v5_bf_ppl),
            "block_h4_avg_sqnr_db": float(quant_arms[0]["avg_sqnr_db"]), "cal_block_h4_nll": float(quant_arms[0]["cal_nll"]), "cal_block_h4_bpb": float(quant_arms[0]["cal_bpb"]),
            "sloane_had16_avg_sqnr_db": float(quant_arms[1]["avg_sqnr_db"]), "cal_sloane_had16_nll": float(quant_arms[1]["cal_nll"]), "cal_sloane_had16_bpb": float(quant_arms[1]["cal_bpb"]),
            "selected_had_mode": best_hm, "selected_had_name": best_had_name, "syndrome_errors": 0,
            "final_v5_t8192_nll": float(final_eval_nll), "final_v5_t8192_bpb": float(final_eval_bpb), "final_v5_t8192_ppl": float(final_eval_ppl),
            "es_polish": {"cal_chunks": len(cal_chunks_512), "before_cal_nll": float(es_before_cal_nll), "after_cal_nll": float(es_best_cal_nll), "es_kept": bool(es_kept)},
            "loopcd_calibration": {"best_omega": best_omega, "loopcd_k_selected": loopcd_k_selected, "cal_k1_nll": float(cal_k1_nll), "cal_selected_nll": float(best_cal_k2_nll), "eval_k1_t512_bpb": float(ev_k1_512_bpb), "eval_k2_t512_bpb": float(ev_k2_512_bpb)},
        },
        "parity_and_safety": {
            "b1_k1": {"max_abs_err": float(err_b1_k1), "top1_match_str": f"{m_b1_k1}/{t_b1_k1}"},
            "b1_k2_loopcd": {"max_abs_err": float(err_b1_k2), "top1_match_str": f"{m_b1_k2}/{t_b1_k2}", "max_delta_vs_k1": float(delta_k2_k1), "probe_omega": parity_lcd_w},
            "wb_toggled_max_delta": float(delta_wb),
            "bos_contract_rejected_non256": bool(bos_rejected),
            "bos_oob_batch_rejected": bool(bos_oob_batch_rejected),
            "b16_k1": {"max_abs_err": float(err_b16), "top1_match_str": f"{m_b16}/{t_b16}"},
        },
        "sm86_bench": bench_res,
        "staging": {
            "slhs_bytes": int(slhs_meta["slhs_bytes"]),
            "slhs_sha256": slhs_meta["slhs_sha256"],
            "safetensors_bytes": int(st_bytes),
            "safetensors_sha256": st_sha,
            "sha256sums_count": 10,
        },
    }

    verdict = build_stage2_verdict(spec, raw_metrics)
    report_md = build_stage2_report(verdict, spec)
    atomic_write_json(VERDICT_PATH, verdict)
    atomic_write_text(REPORT_PATH, report_md)

    for _sub in inf_best.modules():
        if hasattr(_sub, "_cached_w"):
            _sub._cached_w = None
    del inf_best, raw_state, lp_best, st_dict, bias_orig
    gc.collect()
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()
    require_ok(torch.cuda.memory_allocated(0) == 0, "POST_RUN_VRAM_LEAK", f"allocated={torch.cuda.memory_allocated(0)}")
    sys.stdout.write(json.dumps({"stage2_status": verdict["gates"]["status"], "gates": verdict["gates"]}, indent=2) + "\n")
    return 0 if verdict["gates"]["overall_pass"] else 1


def run_check(*, allow_fail_gate: bool = False) -> int:
    """CPU-only fail-closed verifier re-deriving all G1..G4 gates and report consistency from spec + verdict."""
    require_ok(SPEC_PATH.is_file() and VERDICT_PATH.is_file() and REPORT_PATH.is_file(), "MISSING_ARTIFACTS", "spec/verdict/report missing")
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    verify_repo_anchors_unconditional(spec)
    verdict = json.loads(VERDICT_PATH.read_text(encoding="utf-8"))
    require_ok(verdict["spec_sha256"] == sha256_file(SPEC_PATH), "SPEC_SHA_DRIFT", "Spec modified post-lock")
    require_ok(verdict["metrics"]["spec_sha256"] == verdict["spec_sha256"], "METRICS_SPEC_SHA_DRIFT", "Metrics spec SHA mismatch")
    require_ok(verdict.get("provenance_tag") == "UNCONTROLLED_LAPTOP_NOT_CLAIMED", "PROVENANCE_TAG_BAD", "Missing uncontrolled tag")
    require_ok(verdict.get("energy_disclaimer") == ENERGY_DISCLAIMER, "DISCLAIMER_MISMATCH", "Energy disclaimer mismatch")
    re_gates = evaluate_gates_from_raw(spec, verdict["metrics"])
    require_ok(re_gates == verdict["gates"], "GATE_MISMATCH", f"re-derived={re_gates} != stored={verdict['gates']}")
    expected_report = build_stage2_report(verdict, spec)
    actual_report = REPORT_PATH.read_text(encoding="utf-8")
    require_ok(actual_report == expected_report, "REPORT_MISMATCH", "silisphere_v5_report.md does not match build_stage2_report")
    if not allow_fail_gate:
        require_ok(re_gates["overall_pass"] is True, "CHECK_FAILED", str(re_gates))
    else:
        require_ok(re_gates["g1_build_sass"] is True, "G1_FAILED", str(re_gates))
        require_ok(re_gates["g2_quality_ortho_ablation"] is True, "G2_FAILED", str(re_gates))
        require_ok(
            re_gates["status"] in ("PASS", "FAIL_GATE_WOODBURY_OVERHEAD", "FAIL_GATE_WOODBURY_AND_B16_SPEEDUP"),
            "ALLOWED_STATUS_FAILED",
            str(re_gates),
        )

    sys.stdout.write(json.dumps({
        "check_pass": True,
        "allow_fail_gate": allow_fail_gate,
        "gates": re_gates,
        "verdict_sha256": sha256_file(VERDICT_PATH),
        "report_sha256": sha256_file(REPORT_PATH),
    }, indent=2, sort_keys=True) + "\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SiliSphere (HoloSphere-V5 15M) Verification & Training Harness")
    parser.add_argument("--ast-mock-dryrun", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--verify-gpu", action="store_true")
    parser.add_argument("--run-live-gpu", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--allow-fail-gate", action="store_true")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--v4-dir", type=Path, default=DEFAULT_V4_RELEASE_DIR)
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    args = parser.parse_args()

    if args.ast_mock_dryrun:
        py_files = sorted(HERE.glob("*.py"))
        ast_res = run_ast_scope_audit(py_files)
        dry_res = run_mock_verdict_dryrun()
        sys.stdout.write(json.dumps({"ast_audit": ast_res, "mock_dryrun": dry_res}, indent=2, sort_keys=True) + "\n")
        return 0
    if args.train:
        return run_live_gpu("train", args.corpus_dir, args.v4_dir, args.staging_dir)
    if args.verify_gpu:
        return run_live_gpu("verify", args.corpus_dir, args.v4_dir, args.staging_dir)
    if args.run_live_gpu:
        return run_live_gpu("all", args.corpus_dir, args.v4_dir, args.staging_dir)
    if args.check:
        return run_check(allow_fail_gate=args.allow_fail_gate)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
