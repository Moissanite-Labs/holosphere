"""GPU training, head-to-head ancestry evaluation, and 50 Hz NVML benchmark for Caelis-v2.

Runs on cloud GPU (NVIDIA L4), downloads the published parent checkpoint
`ahrazzle/caelis-v1`, verifies its exact SHA-256 digest, runs head-to-head
evaluations on E1, E2, E3, E4 (quotient-safe S_4 + feature-scrambled nulls),
and E5 (24-cell S^3(Q) 2-body/spectral-blind stress benchmark), verifies
Zero-Cholesky near-singular stability, large-N scaling, Schmitt-Cayley chatter
suppression, real >=10 Hz NVML power/energy telemetry, and cold-reload parity.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, snapshot_download
from safetensors.torch import load_file as load_safetensors

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmarks_v2 import (
    EuclideanTransformerBaseline,
    TwoBodyGramBaseline,
    benchmark_large_n_scaling,
    compute_isotropy_metrics,
    evaluate_e5_axes,
    evaluate_feature_scrambled_null,
    evaluate_quotient_safe_s4_null,
    exact_binomial_upper_tail_p,
    generate_task_dataset_v2,
    isotropy_regularizer,
    set_all_seeds,
)
from caelis_interpose import (
    run_schmitt_cayley_chatter_bench,
    verify_near_singular_stability,
    verify_so_d_invariance_v2,
)
from configuration_caelis_v2 import CaelisV2Config
from exact_q_oracle import run_all_exact_q_oracles
from modeling_caelis_v2 import CaelisV2Model

PARENT_REPO_ID = "ahrazzle/caelis-v1"
PARENT_EXPECTED_SAFETENSORS_SHA256 = (
    "21c18a41948060ecd0e7fe5614118c9e7aaf28ec3a1f0c3f3fa97da1cb908169"
)
NVML_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
L4_RATE_USD_PER_HOUR = 0.80
HARD_BUDGET_CAP_USD = 2.50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_parent_caelis_v1(local_dir: Path, device: torch.device) -> tuple[nn.Module, dict[str, torch.Tensor], dict[str, Any]]:
    """Download ahrazzle/caelis-v1, verify exact SHA-256, and load CaelisModel."""
    snapshot_download(repo_id=PARENT_REPO_ID, local_dir=str(local_dir))
    st_path = local_dir / "model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Parent checkpoint missing: {st_path}")
    actual_sha = sha256_file(st_path)
    if actual_sha != PARENT_EXPECTED_SAFETENSORS_SHA256:
        raise RuntimeError(
            f"Parent safetensors SHA-256 mismatch: expected {PARENT_EXPECTED_SAFETENSORS_SHA256}, got {actual_sha}"
        )

    cfg_path = local_dir / "config.json"
    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Load configuration_caelis and modeling_caelis cleanly in an isolated package namespace
    pkg_name = "_caelis_v1_parent_pkg"
    if pkg_name not in sys.modules:
        import types

        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(local_dir)]
        sys.modules[pkg_name] = pkg

    cfg_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.configuration_caelis", local_dir / "configuration_caelis.py"
    )
    if cfg_spec is None or cfg_spec.loader is None:
        raise RuntimeError("Could not load parent configuration_caelis.py")
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    sys.modules[f"{pkg_name}.configuration_caelis"] = cfg_mod
    cfg_spec.loader.exec_module(cfg_mod)

    mod_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.modeling_caelis", local_dir / "modeling_caelis.py"
    )
    if mod_spec is None or mod_spec.loader is None:
        raise RuntimeError("Could not load parent modeling_caelis.py")
    mod_mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[f"{pkg_name}.modeling_caelis"] = mod_mod
    mod_spec.loader.exec_module(mod_mod)

    v1_cfg = cfg_mod.CaelisConfig(**{k: v for k, v in cfg_dict.items() if k not in ("auto_map", "architectures", "transformers_version")})
    v1_model = mod_mod.CaelisModel(v1_cfg)
    parent_sd = load_safetensors(str(st_path), device="cpu")
    missing, unexpected = v1_model.load_state_dict(parent_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Parent strict load mismatch: missing={missing}, unexpected={unexpected}")
    v1_model.to(device).eval()

    meta = {
        "repo_id": PARENT_REPO_ID,
        "safetensors_sha256": actual_sha,
        "safetensors_bytes": st_path.stat().st_size,
        "num_params": sum(p.numel() for p in v1_model.parameters()),
        "num_state_dict_keys": len(parent_sd),
    }
    return v1_model, parent_sd, meta


@torch.no_grad()
def eval_relational_model_on_split(
    model: nn.Module,
    split: dict[str, torch.Tensor],
    device: torch.device,
    use_v2_features: bool,
    batch_size: int = 128,
    compute_twin_drift: bool = True,
) -> dict[str, Any]:
    """Evaluate a Caelis-v1 or Caelis-v2 model on a benchmark split."""
    model.eval()
    n_key = "rel_node_v2" if use_v2_features else "rel_node"
    e_key = "rel_edge_v2" if use_v2_features else "rel_edge"
    n2_key = "rel_node_v2_2" if use_v2_features else "rel_node_2"
    e2_key = "rel_edge_v2_2" if use_v2_features else "rel_edge_2"

    nodes = split[n_key]
    edges = split[e_key]
    y = split["y"]
    n_total = int(y.shape[0])

    logits_list: list[torch.Tensor] = []
    emb_list: list[torch.Tensor] = []
    for start in range(0, n_total, batch_size):
        bn = nodes[start : start + batch_size].to(device)
        be = edges[start : start + batch_size].to(device)
        out = model(node_features=bn, edge_features=be)
        logits_list.append(out.logits.detach().cpu())
        emb_list.append(out.pooled_embedding.detach().cpu())

    logits = torch.cat(logits_list, dim=0)
    embs = torch.cat(emb_list, dim=0)
    preds = logits.argmax(dim=-1)
    k_correct = int((preds == y).sum().item())
    acc = k_correct / float(n_total)
    iso = compute_isotropy_metrics(embs)
    res: dict[str, Any] = {
        "n": n_total,
        "correct": k_correct,
        "acc": acc,
        "p_value_vs_chance_0.25": exact_binomial_upper_tail_p(k_correct, n_total, 0.25),
        "r_eff": iso["r_eff"],
        "r_eff_norm": iso["r_eff_norm"],
        "norm_drift_max": iso["norm_drift_max"],
        "preds": preds,
        "logits": logits,
    }

    if compute_twin_drift and n2_key in split and e2_key in split:
        nodes2 = split[n2_key]
        edges2 = split[e2_key]
        logits2_list: list[torch.Tensor] = []
        for start in range(0, n_total, batch_size):
            bn2 = nodes2[start : start + batch_size].to(device)
            be2 = edges2[start : start + batch_size].to(device)
            out2 = model(node_features=bn2, edge_features=be2)
            logits2_list.append(out2.logits.detach().cpu())
        logits2 = torch.cat(logits2_list, dim=0)
        p1 = F.softmax(logits, dim=-1)
        p2 = F.softmax(logits2, dim=-1)
        tv = 0.5 * (p1 - p2).abs().sum(dim=-1)
        flips = (logits.argmax(dim=-1) != logits2.argmax(dim=-1)).float()
        res["orbit_drift_tv_mean"] = float(tv.mean().item())
        res["orbit_drift_tv_max"] = float(tv.max().item())
        res["pred_flip_rate"] = float(flips.mean().item())
    return res


def _strip_tensors(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k not in ("preds", "logits")}


def make_v2_optimizer(
    model: CaelisV2Model,
    parent_keys: set[str],
    lr_parent: float,
    lr_new: float,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    p_parent: list[nn.Parameter] = []
    p_new: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in parent_keys:
            p_parent.append(param)
        else:
            p_new.append(param)
    return torch.optim.AdamW(
        [
            {"params": p_parent, "lr": lr_parent, "weight_decay": weight_decay},
            {"params": p_new, "lr": lr_new, "weight_decay": weight_decay},
        ]
    )


def train_single_task_caelis(
    model_kind: str,
    parent_sd: dict[str, torch.Tensor],
    v1_factory: Callable[[], nn.Module],
    dataset: dict[str, dict[str, torch.Tensor]],
    seed: int,
    device: torch.device,
    epochs: int = 32,
    batch_size: int = 128,
    chiral_scale: float = 150.0,
    shuffle_train_labels: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train Caelis-v1 (FT) or Caelis-v2 (ancestry) on a single task, selecting by val_id."""
    set_all_seeds(seed)
    parent_keys = set(parent_sd.keys())

    if model_kind == "v1":
        model = v1_factory()
        model.load_state_dict(parent_sd, strict=True)
        model.to(device)
        use_v2_feat = False
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    elif model_kind == "v2":
        cfg = CaelisV2Config(chiral_scale=chiral_scale)
        model, _ = CaelisV2Model.from_caelis_v1_ancestry(parent_sd, cfg)
        model.to(device)
        use_v2_feat = True
        opt = make_v2_optimizer(model, parent_keys, lr_parent=8.0e-4, lr_new=3.2e-3, weight_decay=1e-4)
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_key = "rel_node_v2" if use_v2_feat else "rel_node"
    e_key = "rel_edge_v2" if use_v2_feat else "rel_edge"
    if use_v2_feat and chiral_scale == 0.0:
        ds_eff: dict[str, dict[str, torch.Tensor]] = {}
        for split_name, sp in dataset.items():
            sp_c = dict(sp)
            for nk in ("rel_node_v2", "rel_node_v2_2"):
                if nk in sp_c:
                    t_zero = sp_c[nk].clone()
                    t_zero[..., 10:12] = 0.0
                    sp_c[nk] = t_zero
            ds_eff[split_name] = sp_c
    else:
        ds_eff = dataset

    tr_n = ds_eff["train"][n_key].to(device)
    tr_e = ds_eff["train"][e_key].to(device)
    tr_y = ds_eff["train"]["y"].clone().to(device)
    if shuffle_train_labels:
        g = torch.Generator(device=device)
        g.manual_seed(seed + 99991)
        tr_y = tr_y[torch.randperm(tr_y.shape[0], generator=g, device=device)]

    n_train = int(tr_y.shape[0])
    # Evaluate step-0 strictly on val_id (unless shuffled-label null, which must train)
    if shuffle_train_labels:
        best_val_acc = -1.0
        best_val_loss = float("inf")
        best_sd = copy.deepcopy(model.state_dict())
        best_epoch = 0
    else:
        val0 = eval_relational_model_on_split(
            model, ds_eff["val_id"], device=device, use_v2_features=use_v2_feat, compute_twin_drift=False
        )
        best_val_acc = float(val0["acc"])
        best_val_loss = float(F.cross_entropy(val0["logits"], ds_eff["val_id"]["y"]).item())
        best_sd = copy.deepcopy(model.state_dict())
        best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            out = model(node_features=tr_n[idx], edge_features=tr_e[idx], labels=tr_y[idx])
            loss = out.loss + 0.08 * isotropy_regularizer(out.pooled_embedding)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Select strictly on val_id (ZERO OOD peeking)
        if ep % 3 == 0 or ep == epochs:
            val_res = eval_relational_model_on_split(
                model, ds_eff["val_id"], device=device, use_v2_features=use_v2_feat, compute_twin_drift=False
            )
            val_loss = float(F.cross_entropy(val_res["logits"], ds_eff["val_id"]["y"]).item())
            if (val_res["acc"] > best_val_acc) or (val_res["acc"] == best_val_acc and val_loss < best_val_loss):
                best_val_acc = float(val_res["acc"])
                best_val_loss = val_loss
                best_sd = copy.deepcopy(model.state_dict())
                best_epoch = ep

    model.load_state_dict(best_sd)
    ood_res = eval_relational_model_on_split(
        model, ds_eff["test_ood"], device=device, use_v2_features=use_v2_feat, compute_twin_drift=True
    )
    summary = _strip_tensors(ood_res)
    summary["val_id_acc"] = best_val_acc
    summary["best_epoch"] = best_epoch
    summary["seed"] = seed
    if "twobody_node" in ds_eff["test_ood"]:
        summary["e5_axes"] = evaluate_e5_axes(ood_res["preds"], ds_eff["test_ood"]["y"])
    return model, summary


def train_e5_baseline(
    baseline_kind: str,
    dataset: dict[str, dict[str, torch.Tensor]],
    seed: int,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Train TwoBodyGramBaseline or EuclideanTransformerBaseline on E5, selecting by val_id."""
    set_all_seeds(seed)
    if baseline_kind == "twobody":
        model: nn.Module = TwoBodyGramBaseline(n_nodes=8, glob_dim=14, d_hid=256, num_labels=4).to(device)
        lr = 2.0e-3
    elif baseline_kind == "euclidean":
        model = EuclideanTransformerBaseline(raw_dim=4, seq_len=8, d_model=96, n_layers=2, n_heads=4, num_labels=4).to(device)
        lr = 2.0e-3
    else:
        raise ValueError(f"Unknown baseline_kind: {baseline_kind}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    tr_y = dataset["train"]["y"].to(device)
    va_y = dataset["val_id"]["y"].to(device)
    te_y = dataset["test_ood"]["y"].to(device)
    n_train = int(tr_y.shape[0])

    if baseline_kind == "twobody":
        tr_x = (dataset["train"]["twobody_node"].to(device), dataset["train"]["twobody_glob"].to(device))
        va_x = (dataset["val_id"]["twobody_node"].to(device), dataset["val_id"]["twobody_glob"].to(device))
        te_x = (dataset["test_ood"]["twobody_node"].to(device), dataset["test_ood"]["twobody_glob"].to(device))
    else:
        tr_x = (dataset["train"]["raw_seq"].to(device),)
        va_x = (dataset["val_id"]["raw_seq"].to(device),)
        te_x = (dataset["test_ood"]["raw_seq"].to(device),)

    best_val = -1.0
    best_sd = copy.deepcopy(model.state_dict())
    best_ep = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = tuple(t[idx] for t in tr_x)
            logits = model(*bx)
            loss = F.cross_entropy(logits, tr_y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_logits = model(*va_x)
            va_acc = float((va_logits.argmax(dim=-1) == va_y).float().mean().item())
        if va_acc > best_val:
            best_val = va_acc
            best_sd = copy.deepcopy(model.state_dict())
            best_ep = ep

    model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        te_logits = model(*te_x)
        preds = te_logits.argmax(dim=-1).cpu()
    axes = evaluate_e5_axes(preds, dataset["test_ood"]["y"])
    return {
        "baseline": baseline_kind,
        "seed": seed,
        "num_params": sum(p.numel() for p in model.parameters()),
        "val_id_acc": best_val,
        "best_epoch": best_ep,
        "acc": axes["acc_4class"],
        "e5_axes": axes,
    }


def train_unified_caelis_v2(
    parent_sd: dict[str, torch.Tensor],
    v1_model: nn.Module,
    datasets: dict[str, dict[str, dict[str, torch.Tensor]]],
    seed: int,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 128,
) -> tuple[CaelisV2Model, dict[str, Any]]:
    """Train unified multi-task Caelis-v2 on E1+E2+E3+E5 from frozen ahrazzle/caelis-v1 ancestry.

    Preserves 100% of inherited `ahrazzle/caelis-v1` backbone parameters with exact zero weight
    drift, training only the newly compounded zero-gated v2 residual operators (Faddeev-LeVerrier
    resolvent heads, SU(2) Cayley transport, chorded triangles, pre-edge injection, and the
    SO(d)- & S_L-invariant residual gate/adapters) with functional ancestry distillation (LwF)
    strictly on the E1/E3 training splits (zero OOD peeking).
    """
    set_all_seeds(seed)
    cfg = CaelisV2Config()
    model, transfer_receipt = CaelisV2Model.from_caelis_v1_ancestry(parent_sd, cfg)
    model.to(device)
    parent_keys = set(parent_sd.keys())

    # Freeze all 109 inherited parent parameters (exact zero drift on parent manifold)
    trainable_new: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if name in parent_keys:
            param.requires_grad = False
        else:
            param.requires_grad = True
            trainable_new.append(param)

    opt = torch.optim.AdamW(trainable_new, lr=5.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    tasks = ("E1", "E2", "E3", "E5")
    tr_tensors = {
        t: (
            datasets[t]["train"]["rel_node_v2"].to(device),
            datasets[t]["train"]["rel_edge_v2"].to(device),
            datasets[t]["train"]["y"].to(device),
        )
        for t in tasks
    }
    # Precompute frozen parent teacher logits strictly on E1 & E3 TRAIN splits (zero OOD peeking)
    v1_model.eval()
    teacher_logits: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for t in ("E1", "E3"):
            t_n = datasets[t]["train"]["rel_node"].to(device)
            t_e = datasets[t]["train"]["rel_edge"].to(device)
            teacher_logits[t] = v1_model(node_features=t_n, edge_features=t_e).logits.detach()

    steps_per_epoch = max(int(tr_tensors[t][2].shape[0]) for t in tasks) // batch_size
    distill_temp = 2.0

    best_score = -1.0
    best_val_loss = float("inf")
    best_sd = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_by_task: dict[str, float] = {}

    for ep in range(1, epochs + 1):
        model.train()
        perms = {
            t: torch.randperm(tr_tensors[t][2].shape[0], device=device)
            for t in tasks
        }
        for step in range(steps_per_epoch):
            total_loss = torch.zeros((), device=device)
            for t in tasks:
                tn, te, ty = tr_tensors[t]
                n_t = int(ty.shape[0])
                start = (step * batch_size) % n_t
                if start + batch_size <= n_t:
                    idx = perms[t][start : start + batch_size]
                else:
                    rem = (start + batch_size) - n_t
                    idx = torch.cat((perms[t][start:], perms[t][:rem]), dim=0)
                out = model(node_features=tn[idx], edge_features=te[idx], labels=ty[idx])
                if t == "E2":
                    # Exact O(4) parity symmetrization strictly on E2 train (mirror flips pseudoscalar ch10..11)
                    tn_mir = tn[idx].clone()
                    tn_mir[..., 10:12] = -tn_mir[..., 10:12]
                    out_m = model(node_features=tn_mir, edge_features=te[idx], labels=ty[idx])
                    task_loss = (
                        0.5 * (out.loss + out_m.loss)
                        + 0.08 * isotropy_regularizer(out.pooled_embedding)
                        + 1.0 * F.mse_loss(out.logits, out_m.logits)
                    )
                else:
                    task_loss = out.loss + 0.08 * isotropy_regularizer(out.pooled_embedding)
                if t in teacher_logits:
                    kl = F.kl_div(
                        F.log_softmax(out.logits / distill_temp, dim=-1),
                        F.softmax(teacher_logits[t][idx] / distill_temp, dim=-1),
                        reduction="batchmean",
                    ) * (distill_temp * distill_temp)
                    task_loss = task_loss + 2.0 * kl
                total_loss = total_loss + 0.25 * task_loss

            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_new, 2.0)
            opt.step()
        sched.step()

        # Select strictly by val_id (ZERO OOD peeking)
        if ep % 3 == 0 or ep == epochs:
            val_accs: dict[str, float] = {}
            val_losses: list[float] = []
            for t in tasks:
                vr = eval_relational_model_on_split(
                    model, datasets[t]["val_id"], device=device, use_v2_features=True, compute_twin_drift=False
                )
                val_accs[t] = float(vr["acc"])
                val_losses.append(float(F.cross_entropy(vr["logits"], datasets[t]["val_id"]["y"]).item()))
            mean_val = statistics.fmean(val_accs.values())
            min_val = min(val_accs.values())
            score = mean_val + 0.25 * min_val
            mean_vloss = statistics.fmean(val_losses)
            if (score > best_score) or (abs(score - best_score) < 1e-12 and mean_vloss < best_val_loss):
                best_score = score
                best_val_loss = mean_vloss
                best_sd = copy.deepcopy(model.state_dict())
                best_epoch = ep
                best_val_by_task = dict(val_accs)

    model.load_state_dict(best_sd)
    for param in model.parameters():
        param.requires_grad = True
    parent_max_drift = max(
        float((model.state_dict()[k].detach().cpu() - parent_sd[k].detach().cpu()).abs().max().item())
        for k in parent_keys
        if k in model.state_dict()
    )
    ood_by_task: dict[str, Any] = {}
    for t in tasks:
        res = eval_relational_model_on_split(
            model, datasets[t]["test_ood"], device=device, use_v2_features=True, compute_twin_drift=True
        )
        entry = _strip_tensors(res)
        if t == "E5":
            entry["e5_axes"] = evaluate_e5_axes(res["preds"], datasets[t]["test_ood"]["y"])
        ood_by_task[t] = entry

    meta = {
        "seed": seed,
        "best_epoch": best_epoch,
        "val_id_score": best_score,
        "val_id_by_task": best_val_by_task,
        "transfer_receipt": transfer_receipt,
        "parent_max_weight_drift": parent_max_drift,
        "trainable_new_params": sum(p.numel() for p in trainable_new),
        "ood_by_task": ood_by_task,
        "ood_mean_e1_e3": statistics.fmean(ood_by_task[t]["acc"] for t in ("E1", "E2", "E3")),
        "ood_mean_all4": statistics.fmean(ood_by_task[t]["acc"] for t in tasks),
    }
    return model, meta


def measure_nvml_workload(
    name: str,
    fn: Callable[[], tuple[int, int]],
    min_duration_s: float = 3.2,
    poll_interval_s: float = 0.02,
) -> dict[str, Any]:
    """Measure real >=10 Hz (target ~50 Hz) hardware NVML power & energy during GPU execution."""
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_name_raw = pynvml.nvmlDeviceGetName(handle)
        gpu_name = gpu_name_raw.decode("utf-8") if isinstance(gpu_name_raw, bytes) else str(gpu_name_raw)

        # Warmup
        _ = fn()
        torch.cuda.synchronize()

        samples_ts: list[float] = []
        samples_w: list[float] = []
        temps: list[float] = []
        throttle_union = 0
        stop_evt = threading.Event()

        def _sampler() -> None:
            nonlocal throttle_union
            while not stop_evt.is_set():
                t_now = time.perf_counter()
                p_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
                temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                try:
                    thr = int(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle))
                except Exception:
                    thr = 0
                samples_ts.append(t_now)
                samples_w.append(float(p_mw) / 1000.0)
                temps.append(float(temp))
                throttle_union |= thr
                time.sleep(poll_interval_s)

        th = threading.Thread(target=_sampler, daemon=True)
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        th.start()

        total_samples = 0
        total_tokens = 0
        iters = 0
        while (time.perf_counter() - t_start) < min_duration_s or iters < 3:
            ns, nt = fn()
            total_samples += ns
            total_tokens += nt
            iters += 1
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        stop_evt.set()
        th.join(timeout=5.0)

        duration_s = max(t_end - t_start, 1e-6)
        if len(samples_w) < 2:
            raise RuntimeError(f"NVML collected too few samples ({len(samples_w)}) for {name}")

        # Trapezoidal integration over sampled timestamps, scaled to exact window duration
        energy_j = 0.0
        for i in range(1, len(samples_w)):
            dt = max(samples_ts[i] - samples_ts[i - 1], 0.0)
            energy_j += 0.5 * (samples_w[i - 1] + samples_w[i]) * dt
        span = max(samples_ts[-1] - samples_ts[0], 1e-6)
        avg_power_w = energy_j / span if span > 0 else float(np.mean(samples_w))
        energy_j_total = avg_power_w * duration_s
        peak_power_w = float(max(samples_w))
        avg_temp_c = float(np.mean(temps)) if temps else 0.0
        known_mask = 0x7FF
        unknown_bits = int(throttle_union & ~known_mask)
        eff_hz = len(samples_w) / duration_s

        return {
            "workload": name,
            "gpu_name": gpu_name,
            "energy_power_status": "PROVISIONAL_CLOUD_GPU_NVML",
            "disclaimer": NVML_DISCLAIMER,
            "window_duration_s": round(duration_s, 4),
            "nvml_samples": len(samples_w),
            "nvml_hz": round(eff_hz, 2),
            "nvml_avg_power_w": round(avg_power_w, 4),
            "nvml_peak_power_w": round(peak_power_w, 4),
            "gpu_temp_c": round(avg_temp_c, 2),
            "throttle_mask": int(throttle_union),
            "unknown_bits": unknown_bits,
            "num_iterations": iters,
            "num_queries": int(total_samples),
            "num_samples": int(total_samples),
            "num_tokens": int(total_tokens),
            "energy_j_total": round(energy_j_total, 6),
            "energy_wh_run": round(energy_j_total / 3600.0, 8),
            "energy_j_per_query": round(energy_j_total / max(total_samples, 1), 8),
            "energy_j_per_sample": round(energy_j_total / max(total_samples, 1), 8),
            "energy_queries_per_j": round(total_samples / max(energy_j_total, 1e-12), 4),
            "energy_j_per_tok": round(energy_j_total / max(total_tokens, 1), 8),
            "energy_tok_per_j": round(total_tokens / max(energy_j_total, 1e-12), 4),
        }
    finally:
        pynvml.nvmlShutdown()


def _agg_seeds(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    vals = [float(r[key]) for r in rows]
    return {
        "mean": float(statistics.fmean(vals)),
        "std": float(statistics.pstdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)),
        "max": float(max(vals)),
        "values": vals,
    }


def main() -> int:
    t_job_start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for HF cloud NVML job")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[INFO] Starting Caelis-v2 GPU evaluation on {gpu_name} (torch={torch.__version__})", flush=True)

    out_dir = Path("/workspace/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    parent_dir = Path("/workspace/caelis_v1_parent")

    # 1. Exact-Q pure-stdlib oracle verification
    print("[STAGE 1] Running exact-Q pure-stdlib oracle...", flush=True)
    oracle_report = run_all_exact_q_oracles()
    if not oracle_report.get("all_passed", False):
        raise RuntimeError("Exact-Q oracle failed!")
    print("[STAGE 1] Exact-Q oracle PASSED (all 4 families)", flush=True)

    # 2. Download & verify live ahrazzle/caelis-v1
    print("[STAGE 2] Downloading and verifying ahrazzle/caelis-v1...", flush=True)
    v1_model, parent_sd, parent_meta = load_parent_caelis_v1(parent_dir, device)
    v1_cls = type(v1_model)
    v1_cfg_copy = copy.deepcopy(v1_model.config)
    v1_factory = lambda: v1_cls(copy.deepcopy(v1_cfg_copy))
    print(f"[STAGE 2] Loaded {PARENT_REPO_ID}: sha256={parent_meta['safetensors_sha256'][:16]}... params={parent_meta['num_params']}", flush=True)

    # 3. Generate deterministic benchmarks E1, E2, E3, E5 (data_seed=202612)
    print("[STAGE 3] Generating E1, E2, E3, E5 splits (data_seed=202612)...", flush=True)
    datasets = {
        "E1": generate_task_dataset_v2("E1", n_train=640, n_val=160, n_ood=320, data_seed=202612),
        "E2": generate_task_dataset_v2("E2", n_train=640, n_val=160, n_ood=320, data_seed=202612),
        "E3": generate_task_dataset_v2("E3", n_train=640, n_val=160, n_ood=320, data_seed=202612),
        "E5": generate_task_dataset_v2(
            "E5",
            n_train=1280,
            n_val=320,
            n_ood=640,
            data_seed=202612,
            e5_sigma_train=0.012,
            e5_sigma_val=0.015,
            e5_sigma_ood=0.015,
        ),
    }

    # 4. Head-to-head downloaded ahrazzle/caelis-v1 zero-shot evaluation + E4 nulls
    print("[STAGE 4] Evaluating downloaded ahrazzle/caelis-v1 zero-shot on E1-E3, E5 & E4 nulls...", flush=True)
    v1_zeroshot: dict[str, Any] = {}
    v1_e4_nulls: dict[str, Any] = {}
    for t in ("E1", "E2", "E3", "E5"):
        res = eval_relational_model_on_split(
            v1_model, datasets[t]["test_ood"], device=device, use_v2_features=False, compute_twin_drift=True
        )
        entry = _strip_tensors(res)
        if t == "E5":
            entry["e5_axes"] = evaluate_e5_axes(res["preds"], datasets[t]["test_ood"]["y"])
        v1_zeroshot[t] = entry
        v1_e4_nulls[t] = {
            "quotient_safe_s4": evaluate_quotient_safe_s4_null(res["preds"], datasets[t]["test_ood"]["y"]),
            "feature_scrambled_16seed": evaluate_feature_scrambled_null(
                lambda n, e: v1_model(node_features=n, edge_features=e).logits,
                datasets[t]["test_ood"]["rel_node"].to(device),
                datasets[t]["test_ood"]["rel_edge"].to(device),
                datasets[t]["test_ood"]["y"].to(device),
                n_seeds=16,
            ),
        }
        print(f"  v1 zero-shot {t}: acc={entry['acc']:.4f} drift={entry.get('orbit_drift_tv_mean', 0.0):.2e}", flush=True)

    # Verify Step-0 ancestry transfer parity (zero training steps!)
    v2_step0, step0_receipt = CaelisV2Model.from_caelis_v1_ancestry(parent_sd, CaelisV2Config())
    v2_step0.to(device).eval()
    v2_step0_eval = {
        t: _strip_tensors(
            eval_relational_model_on_split(
                v2_step0, datasets[t]["test_ood"], device=device, use_v2_features=True, compute_twin_drift=True
            )
        )
        for t in ("E1", "E2", "E3")
    }
    print(
        f"  v2 step-0 ancestry transfer ({step0_receipt['transferred_count']}/{step0_receipt['v1_keys_total']} keys): "
        f"E1={v2_step0_eval['E1']['acc']:.4f}, E2={v2_step0_eval['E2']['acc']:.4f}, E3={v2_step0_eval['E3']['acc']:.4f}",
        flush=True,
    )

    # 5. 3-seed per-task evaluations (E1, E2, E3 + full 4-arm + ablation + null E5)
    seeds = [101, 202, 303]
    print("[STAGE 5] Running 3-seed per-task evaluations (seeds=101,202,303)...", flush=True)
    per_task_v2: dict[str, list[dict[str, Any]]] = {"E1": [], "E2": [], "E3": []}
    for t in ("E1", "E2", "E3"):
        t_task = time.perf_counter()
        for s in seeds:
            _, summary = train_single_task_caelis("v2", parent_sd, v1_factory, datasets[t], seed=s, device=device, epochs=30, batch_size=128)
            per_task_v2[t].append(summary)
        agg = _agg_seeds(per_task_v2[t], "acc")
        print(f"  per-task Caelis-v2 {t}: {agg['mean']:.4f} +/- {agg['std']:.4f} ({time.perf_counter()-t_task:.1f}s)", flush=True)

    e5_arms: dict[str, list[dict[str, Any]]] = {
        "euclidean_transformer": [],
        "twobody_gram_deepsets": [],
        "caelis_v1_ft_e5": [],
        "caelis_v2_nochiral_ablation": [],
        "caelis_v2_ancestry_e5": [],
        "caelis_v2_shuffled_label_null": [],
    }
    for s in seeds:
        t_s = time.perf_counter()
        e5_arms["euclidean_transformer"].append(train_e5_baseline("euclidean", datasets["E5"], seed=s, device=device, epochs=40, batch_size=128))
        e5_arms["twobody_gram_deepsets"].append(train_e5_baseline("twobody", datasets["E5"], seed=s, device=device, epochs=40, batch_size=128))
        _, r_v1 = train_single_task_caelis("v1", parent_sd, v1_factory, datasets["E5"], seed=s, device=device, epochs=36, batch_size=128)
        e5_arms["caelis_v1_ft_e5"].append(r_v1)
        _, r_nc = train_single_task_caelis("v2", parent_sd, v1_factory, datasets["E5"], seed=s, device=device, epochs=36, batch_size=128, chiral_scale=0.0)
        e5_arms["caelis_v2_nochiral_ablation"].append(r_nc)
        _, r_v2 = train_single_task_caelis("v2", parent_sd, v1_factory, datasets["E5"], seed=s, device=device, epochs=36, batch_size=128, chiral_scale=150.0)
        e5_arms["caelis_v2_ancestry_e5"].append(r_v2)
        _, r_null = train_single_task_caelis("v2", parent_sd, v1_factory, datasets["E5"], seed=s, device=device, epochs=24, batch_size=128, chiral_scale=150.0, shuffle_train_labels=True)
        e5_arms["caelis_v2_shuffled_label_null"].append(r_null)
        print(f"  E5 seed={s} all 6 arms done in {time.perf_counter()-t_s:.1f}s", flush=True)

    e5_summary: dict[str, Any] = {}
    for arm_name, rows in e5_arms.items():
        e5_summary[arm_name] = {
            "acc_4class": _agg_seeds(rows, "acc"),
            "acc_axis1_3body": _agg_seeds([{"v": r["e5_axes"]["acc_axis1_3body"]} for r in rows], "v"),
            "acc_axis2_chiral": _agg_seeds([{"v": r["e5_axes"]["acc_axis2_chiral"]} for r in rows], "v"),
            "per_seed": rows,
        }
        print(
            f"  E5 {arm_name:30s}: 4cls={e5_summary[arm_name]['acc_4class']['mean']:.4f}+/-{e5_summary[arm_name]['acc_4class']['std']:.4f} "
            f"| ax1={e5_summary[arm_name]['acc_axis1_3body']['mean']:.4f} | ax2={e5_summary[arm_name]['acc_axis2_chiral']['mean']:.4f}",
            flush=True,
        )

    # 6. Unified multi-task flagship Caelis-v2 (3 seeds; select checkpoint strictly by val_id!)
    print("[STAGE 6] Training 3-seed unified multi-task Caelis-v2 (E1+E2+E3+E5)...", flush=True)
    unified_runs: list[dict[str, Any]] = []
    best_unified_model: Optional[CaelisV2Model] = None
    best_unified_val_score = -1.0
    best_unified_seed = -1
    for s in seeds:
        t_u = time.perf_counter()
        u_model, u_meta = train_unified_caelis_v2(
            parent_sd, v1_model, datasets, seed=s, device=device, epochs=50, batch_size=128
        )
        unified_runs.append(u_meta)
        print(
            f"  unified seed={s} ({time.perf_counter()-t_u:.1f}s): val_score={u_meta['val_id_score']:.4f} | "
            f"OOD E1={u_meta['ood_by_task']['E1']['acc']:.4f} E2={u_meta['ood_by_task']['E2']['acc']:.4f} "
            f"E3={u_meta['ood_by_task']['E3']['acc']:.4f} E5={u_meta['ood_by_task']['E5']['acc']:.4f}",
            flush=True,
        )
        if u_meta["val_id_score"] > best_unified_val_score:
            best_unified_val_score = float(u_meta["val_id_score"])
            best_unified_model = u_model
            best_unified_seed = s

    if best_unified_model is None:
        raise RuntimeError("No unified model produced")
    flagship = best_unified_model.eval()
    flagship_meta = next(r for r in unified_runs if r["seed"] == best_unified_seed)

    # E4 nulls for flagship Caelis-v2 across all 4 tasks
    v2_e4_nulls: dict[str, Any] = {}
    for t in ("E1", "E2", "E3", "E5"):
        res = eval_relational_model_on_split(
            flagship, datasets[t]["test_ood"], device=device, use_v2_features=True, compute_twin_drift=False
        )
        v2_e4_nulls[t] = {
            "quotient_safe_s4": evaluate_quotient_safe_s4_null(res["preds"], datasets[t]["test_ood"]["y"]),
            "feature_scrambled_16seed": evaluate_feature_scrambled_null(
                lambda n, e: flagship(node_features=n, edge_features=e).logits,
                datasets[t]["test_ood"]["rel_node_v2"].to(device),
                datasets[t]["test_ood"]["rel_edge_v2"].to(device),
                datasets[t]["test_ood"]["y"].to(device),
                n_seeds=16,
            ),
        }

    # 7. Exact SO(d) invariance, Zero-Cholesky near-singular stability, Schmitt-Cayley chatter, large-N scaling
    print("[STAGE 7] Running SO(d), Zero-Cholesky, Schmitt-Cayley, and large-N GPU scaling...", flush=True)
    so_d_inv = verify_so_d_invariance_v2(flagship, dims=(4, 8), n_trials=32, seq_len=12, seed=202612, device=device)
    near_sing = verify_near_singular_stability(flagship, n_trials_per_regime=50, seq_len=16, seed=202612, device=device)
    schmitt_bench = run_schmitt_cayley_chatter_bench(n_random_seeds=100, steps=64)
    large_n_rows = benchmark_large_n_scaling(v1_model, flagship, n_values=(16, 64, 128, 256, 512), device=device, repeats=5)
    for row in large_n_rows:
        print(
            f"  large-N N={row['n_points']:3d}: v1={row['v1_full_ms']}ms (oom={row['v1_oom']}, {row['v1_full_peak_mb']}MB) | "
            f"v2_rel={row['v2_relational_ms']:.2f}ms ({row['v2_relational_peak_mb']:.2f}MB) | "
            f"v2_lin={row['v2_resolvent_only_ms']:.2f}ms ({row['v2_resolvent_only_peak_mb']:.2f}MB)",
            flush=True,
        )

    # 8. Real ~50 Hz hardware NVML power & energy telemetry
    print("[STAGE 8] Measuring real ~50 Hz hardware NVML power/energy telemetry...", flush=True)
    e1_v1_n = datasets["E1"]["test_ood"]["rel_node"].to(device)
    e1_v1_e = datasets["E1"]["test_ood"]["rel_edge"].to(device)
    e1_v2_n = datasets["E1"]["test_ood"]["rel_node_v2"].to(device)
    e1_v2_e = datasets["E1"]["test_ood"]["rel_edge_v2"].to(device)
    e5_v2_n = datasets["E5"]["test_ood"]["rel_node_v2"].to(device)
    e5_v2_e = datasets["E5"]["test_ood"]["rel_edge_v2"].to(device)
    rng_nvml = np.random.default_rng(202612)
    pts_128 = torch.from_numpy(rng_nvml.standard_normal((16, 128, 4)).astype(np.float32)).to(device)
    from benchmarks_v2 import lift_vector_set_to_relational_v1_compat

    @torch.no_grad()
    def _wl_v1_e1() -> tuple[int, int]:
        _ = v1_model(node_features=e1_v1_n, edge_features=e1_v1_e)
        return int(e1_v1_n.shape[0]), int(e1_v1_n.shape[0] * e1_v1_n.shape[1])

    @torch.no_grad()
    def _wl_v2_e1() -> tuple[int, int]:
        _ = flagship(node_features=e1_v2_n, edge_features=e1_v2_e)
        return int(e1_v2_n.shape[0]), int(e1_v2_n.shape[0] * e1_v2_n.shape[1])

    @torch.no_grad()
    def _wl_v2_e5() -> tuple[int, int]:
        _ = flagship(node_features=e5_v2_n, edge_features=e5_v2_e)
        return int(e5_v2_n.shape[0]), int(e5_v2_n.shape[0] * e5_v2_n.shape[1])

    @torch.no_grad()
    def _wl_v1_n128() -> tuple[int, int]:
        n1, e1 = lift_vector_set_to_relational_v1_compat(pts_128[:2])
        _ = v1_model(node_features=n1, edge_features=e1)
        return 2, 2 * 128

    @torch.no_grad()
    def _wl_v2_rel_n128() -> tuple[int, int]:
        _ = flagship(input_vectors=pts_128)
        return 16, 16 * 128

    @torch.no_grad()
    def _wl_v2_lin_n128() -> tuple[int, int]:
        _ = flagship.forward_resolvent_only(pts_128)
        return 16, 16 * 128

    nvml_telemetry = {
        "caelis_v1_e1_L16": measure_nvml_workload("caelis_v1_e1_L16", _wl_v1_e1),
        "caelis_v2_e1_L16": measure_nvml_workload("caelis_v2_e1_L16", _wl_v2_e1),
        "caelis_v2_e5_L8": measure_nvml_workload("caelis_v2_e5_L8", _wl_v2_e5),
        "caelis_v1_largeN_128": measure_nvml_workload("caelis_v1_largeN_128", _wl_v1_n128),
        "caelis_v2_rel_largeN_128": measure_nvml_workload("caelis_v2_rel_largeN_128", _wl_v2_rel_n128),
        "caelis_v2_lin_largeN_128": measure_nvml_workload("caelis_v2_lin_largeN_128", _wl_v2_lin_n128),
    }
    for k, v in nvml_telemetry.items():
        print(
            f"  NVML {k:24s}: {v['nvml_avg_power_w']:.2f}W @ {v['nvml_hz']:.1f}Hz ({v['nvml_samples']} samp), "
            f"{v['energy_j_per_sample']:.6f} J/sample, {v['energy_j_per_tok']:.6f} J/tok",
            flush=True,
        )

    # 9. Save flagship model.safetensors + config.json & verify cold-reload parity (delta == 0.000000)
    print("[STAGE 9] Saving model.safetensors + config.json & verifying cold-reload parity...", flush=True)
    flagship_cpu = copy.deepcopy(flagship).cpu().eval()
    flagship_cpu.save_pretrained(str(out_dir), safe_serialization=True)
    # Copy custom code into out_dir so AutoModel.from_pretrained(..., trust_remote_code=True) works directly
    for fname in ("configuration_caelis_v2.py", "modeling_caelis_v2.py", "caelis_interpose.py"):
        (out_dir / fname).write_text((SCRIPT_DIR / fname).read_text(encoding="utf-8"), encoding="utf-8")

    # Ensure config.json has exact auto_map and architectures
    cfg_json_path = out_dir / "config.json"
    cfg_data = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    cfg_data["architectures"] = ["CaelisV2Model"]
    cfg_data["auto_map"] = {
        "AutoConfig": "configuration_caelis_v2.CaelisV2Config",
        "AutoModel": "modeling_caelis_v2.CaelisV2Model",
        "AutoModelForSequenceClassification": "modeling_caelis_v2.CaelisV2Model",
    }
    cfg_json_path.write_text(json.dumps(cfg_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Cold reload test on CPU via CaelisV2Model.from_pretrained AND AutoModel.from_pretrained
    with torch.no_grad():
        probe_n = datasets["E5"]["test_ood"]["rel_node_v2"][:32]
        probe_e = datasets["E5"]["test_ood"]["rel_edge_v2"][:32]
        ref_logits_cpu = flagship_cpu(node_features=probe_n, edge_features=probe_e).logits
        ref_emb_cpu = flagship_cpu(node_features=probe_n, edge_features=probe_e).pooled_embedding

        reloaded_direct = CaelisV2Model.from_pretrained(str(out_dir)).cpu().eval()
        rel_out = reloaded_direct(node_features=probe_n, edge_features=probe_e)
        delta_direct_logits = float((ref_logits_cpu - rel_out.logits).abs().max().item())
        delta_direct_emb = float((ref_emb_cpu - rel_out.pooled_embedding).abs().max().item())

        from transformers import AutoModel

        reloaded_auto = AutoModel.from_pretrained(str(out_dir), trust_remote_code=True).cpu().eval()
        auto_out = reloaded_auto(node_features=probe_n, edge_features=probe_e)
        delta_auto_logits = float((ref_logits_cpu - auto_out.logits).abs().max().item())
        delta_auto_emb = float((ref_emb_cpu - auto_out.pooled_embedding).abs().max().item())

    if max(delta_direct_logits, delta_direct_emb, delta_auto_logits, delta_auto_emb) != 0.0:
        raise RuntimeError(
            f"Cold reload parity failed: direct={delta_direct_logits}/{delta_direct_emb}, auto={delta_auto_logits}/{delta_auto_emb}"
        )

    st_v2_path = out_dir / "model.safetensors"
    st_v2_sha = sha256_file(st_v2_path)
    st_v2_bytes = st_v2_path.stat().st_size

    # Evaluate strict GO / NO-GO gates G1..G6
    v1_e1_e3_mean = statistics.fmean(v1_zeroshot[t]["acc"] for t in ("E1", "E2", "E3"))
    v2_e1_e3_mean = float(flagship_meta["ood_mean_e1_e3"])
    max_reg = max(v1_zeroshot[t]["acc"] - flagship_meta["ood_by_task"][t]["acc"] for t in ("E1", "E2", "E3"))
    g1_pass = (max_reg <= 0.005) and (v2_e1_e3_mean >= v1_e1_e3_mean - 1e-9)

    s4_means = [v2_e4_nulls[t]["quotient_safe_s4"]["mean_acc"] for t in ("E1", "E2", "E3", "E5")]
    scr_means = [v2_e4_nulls[t]["feature_scrambled_16seed"]["mean_acc"] for t in ("E1", "E2", "E3", "E5")]
    g2_pass = all(abs(m - 0.25) <= 0.005 for m in s4_means) and all(0.18 <= m <= 0.32 for m in scr_means)

    v2_e5_acc = float(flagship_meta["ood_by_task"]["E5"]["acc"])
    v2_e5_p = float(flagship_meta["ood_by_task"]["E5"]["e5_axes"]["p_value_4class_vs_chance_0.25"])
    tb_e5_acc = float(e5_summary["twobody_gram_deepsets"]["acc_4class"]["mean"])
    v1_e5_ft_acc = float(e5_summary["caelis_v1_ft_e5"]["acc_4class"]["mean"])
    g3_pass = (v2_e5_acc >= 0.92) and (v2_e5_p < 1e-20) and (tb_e5_acc <= 0.32) and (v1_e5_ft_acc <= 0.56)

    g4_sing_pass = (
        all(near_sing[r]["fl_failure_rate"] == 0.0 and near_sing[r]["max_fl_resolvent_residual"] < 1e-12 and near_sing[r]["model_outputs_all_finite"] for r in near_sing)
        and all(near_sing[r]["cholesky_failure_rate"] == 1.0 for r in ("rank1", "rank2", "duplicate_pair"))
    )
    row_large = max(large_n_rows, key=lambda r: int(r["n_points"])) if large_n_rows else None
    g4_speed_pass = row_large is not None and (
        row_large["v1_oom"] or (row_large.get("speedup_v2_rel_vs_v1", 0.0) > 1.5 and row_large.get("mem_reduction_v2_rel_vs_v1", 0.0) > 2.0)
    )
    g4_pass = g4_sing_pass and g4_speed_pass

    g5_pass = (
        schmitt_bench["deterministic_raw_flips"] == 16
        and schmitt_bench["deterministic_guarded_flips"] == 1
        and schmitt_bench["chatter_reduction_factor"] >= 3.0
        and schmitt_bench["max_quaternion_norm_err"] < 1e-12
    )

    g6_pass = (
        delta_direct_logits == 0.0
        and delta_auto_logits == 0.0
        and all(v["nvml_hz"] >= 10.0 and v["nvml_avg_power_w"] > 0.0 for v in nvml_telemetry.values())
    )

    elapsed_s = time.perf_counter() - t_job_start
    estimated_cost_usd = (elapsed_s / 3600.0) * L4_RATE_USD_PER_HOUR
    if estimated_cost_usd > HARD_BUDGET_CAP_USD:
        raise RuntimeError(f"Budget cap exceeded: ${estimated_cost_usd:.4f} > ${HARD_BUDGET_CAP_USD:.2f}")

    go_verdict = all((g1_pass, g2_pass, g3_pass, g4_pass, g5_pass, g6_pass))

    eval_report = {
        "schema": "caelis.v2.eval_report",
        "hardware": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "job_elapsed_seconds": round(elapsed_s, 2),
            "estimated_cost_usd": round(estimated_cost_usd, 6),
            "budget_cap_usd": HARD_BUDGET_CAP_USD,
        },
        "ancestry_parent": parent_meta,
        "flagship_checkpoint": {
            "selected_seed": best_unified_seed,
            "selection_criterion": "val_id_mean + 0.25 * val_id_min (zero OOD peeking)",
            "safetensors_sha256": st_v2_sha,
            "safetensors_bytes": st_v2_bytes,
            "num_params": sum(p.numel() for p in flagship_cpu.parameters()),
            "num_state_dict_keys": len(flagship_cpu.state_dict()),
            "cold_reload_direct_logits_delta": delta_direct_logits,
            "cold_reload_direct_emb_delta": delta_direct_emb,
            "cold_reload_auto_logits_delta": delta_auto_logits,
            "cold_reload_auto_emb_delta": delta_auto_emb,
        },
        "exact_q_oracle": oracle_report,
        "step0_ancestry_transfer": {
            "receipt": step0_receipt,
            "ood_eval": v2_step0_eval,
        },
        "head_to_head_v1_vs_v2": {
            "v1_downloaded_zeroshot": v1_zeroshot,
            "v1_e1_e3_mean": v1_e1_e3_mean,
            "v2_unified_flagship": flagship_meta["ood_by_task"],
            "v2_e1_e3_mean": v2_e1_e3_mean,
            "v2_all4_mean": flagship_meta["ood_mean_all4"],
            "v2_unified_3seed_summary": {
                t: _agg_seeds([{"v": r["ood_by_task"][t]["acc"]} for r in unified_runs], "v")
                for t in ("E1", "E2", "E3", "E5")
            },
            "v2_unified_3seed_runs": unified_runs,
        },
        "per_task_v2_3seed": {
            t: {"acc": _agg_seeds(per_task_v2[t], "acc"), "per_seed": per_task_v2[t]}
            for t in ("E1", "E2", "E3")
        },
        "e5_benchmark_4way_plus_ablations": e5_summary,
        "e4_quotient_safe_nulls": {
            "v1_downloaded": v1_e4_nulls,
            "v2_unified_flagship": v2_e4_nulls,
        },
        "so_d_invariance_v2": so_d_inv,
        "near_singular_stability": near_sing,
        "schmitt_cayley_chatter": schmitt_bench,
        "large_n_gpu_scaling": large_n_rows,
        "go_no_go_gates": {
            "G1_ancestry_e1_e3": g1_pass,
            "G2_e4_nulls": g2_pass,
            "G3_e5_breakthrough": g3_pass,
            "G4_zero_cholesky_and_speed": g4_pass,
            "G5_schmitt_cayley": g5_pass,
            "G6_cold_reload_and_nvml": g6_pass,
            "verdict": "GO" if go_verdict else "NO-GO",
        },
    }

    (out_dir / "eval_report.json").write_text(json.dumps(eval_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "nvml_telemetry.json").write_text(json.dumps(nvml_telemetry, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[VERDICT] {eval_report['go_no_go_gates']}", flush=True)
    print(f"[COST] elapsed={elapsed_s:.2f}s, estimated_usd=${estimated_cost_usd:.5f}", flush=True)

    # Upload outputs back to temporary private staging repo
    staging_repo = os.environ.get("STAGING_REPO_ID", "")
    if staging_repo:
        print(f"[UPLOAD] Uploading outputs to private staging repo {staging_repo}...", flush=True)
        api = HfApi()
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=staging_repo,
            repo_type="model",
            path_in_repo="outputs",
            commit_message="Upload Caelis-v2 GPU evaluation outputs",
        )
        print("[UPLOAD] Complete!", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
