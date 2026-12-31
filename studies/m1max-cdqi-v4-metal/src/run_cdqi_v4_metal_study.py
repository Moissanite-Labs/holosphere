#!/usr/bin/env python3
"""Runtime multi-seed CDQI v4 trainer & live Apple M1 Max Metal evaluator.

Trains the exact 45,958-parameter CDQI v4 architecture from Moissanite-Labs/holosphere#31
(commit d9a421b6058ba7f1f1b33c7c08d874090f42d7a2) deterministically in FP32 on CPU across:
  - ckpt_0 (canonical ARM64 seed: init=20261226, data=777)
  - ckpt_1..ckpt_8 (8 fresh seeds for multi-seed stability)

Writes ephemeral weight/eval bundles ONLY into --scratch-dir (never into this study
directory, keeping zero .pt/.bin files committed), invokes the compiled Metal binary
(../bin/cdqi_v4_metal) for live Apple7 GPU evaluation of:
  1. Hardware-native nibble-packed W4-H64 (fused 6-stage H_64 FWHT) vs Plain W4 vs FP32
     across all 9 linear layers and T in {32, 64, 128, 256, 512, 1024} + shuffled null.
  2. Live MTLMathModeSafe WD-CSD v6 + CSOT + RMD + Sink-Boosted ExactPivot pruning across
     3 clustering modes (key_id_bucket, time_order_bc16, pca_group_max5) at T=256 and T=512
     and margins {6.5, 8.0}, with 100% FP64 head/cluster verification.

Clears ephemeral scratch bundles before exit.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

N_KEYS = 32
N_VALS = 32


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"CDQI_V4_METAL_GATE_FAILED: {msg}")


def build_hadamard_64() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(6):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / 8.0


H64_CPU = build_hadamard_64()


def quant4_group64(x: torch.Tensor, use_h64: bool) -> torch.Tensor:
    orig_shape = x.shape
    xb = x.reshape(-1, 64)
    xh = torch.matmul(xb, H64_CPU) if use_h64 else xb
    amax = xh.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    xq = torch.clamp(torch.round(xh / scale), -7.0, 7.0) * scale
    xr = torch.matmul(xq, H64_CPU) if use_h64 else xq
    return xr.reshape(orig_shape)


def rational_sqrt_ceil(val: Fraction, denom_bits: int = 20) -> Fraction:
    if val == 0:
        return Fraction(0, 1)
    scale = 1 << denom_bits
    scaled = val * (scale * scale)
    n_ceil = (scaled.numerator + scaled.denominator - 1) // scaled.denominator
    root = math.isqrt(n_ceil)
    while root * root < n_ceil:
        root += 1
    return Fraction(root, scale)


def householder_delta_wy_prewrite(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: float = 63.0 / 64.0,
    cap_r: float = 4.0,
    chunk: int = 16,
) -> torch.Tensor:
    b_sz, h_sz, t_sz, dh = q.shape
    state = torch.zeros(b_sz, h_sz, dh, dh, dtype=q.dtype)
    outs: List[torch.Tensor] = []
    idx = torch.arange(chunk, dtype=q.dtype)
    diff = idx[:, None] - idx[None, :]
    tril_strict = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool), diagonal=-1)
    eye_c = torch.eye(chunk, dtype=q.dtype)[None, None, :, :]

    for start in range(0, t_sz, chunk):
        end = min(start + chunk, t_sz)
        c_len = end - start
        qc = q[:, :, start:end, :]
        kc = k[:, :, start:end, :]
        vc = v[:, :, start:end, :]
        bc = beta[:, :, start:end]

        d_mat = diff[:c_len, :c_len]
        ts = tril_strict[:c_len, :c_len]
        dec_pow_t = (decay ** idx[:c_len])[None, None, :, None]
        dec_pow_t1 = (decay ** (idx[:c_len] + 1.0))[None, None, :, None]
        dec_mat_u = torch.where(ts, decay ** d_mat.clamp(min=0.0), torch.zeros_like(d_mat))[None, None, :, :]
        dec_mat_y = torch.where(ts, decay ** (d_mat - 1.0).clamp(min=0.0), torch.zeros_like(d_mat))[None, None, :, :]

        kk = torch.matmul(kc, kc.transpose(-2, -1))
        m_mat = bc.unsqueeze(-1) * dec_mat_u * kk
        sk = torch.matmul(kc, state.transpose(-2, -1))
        rhs = bc.unsqueeze(-1) * (vc - dec_pow_t1 * sk)
        u_mat = torch.linalg.solve_triangular(eye_c[:, :, :c_len, :c_len] + m_mat, rhs, upper=False, unitriangular=True)

        sq = torch.matmul(qc, state.transpose(-2, -1))
        qk_mat = torch.matmul(qc, kc.transpose(-2, -1)) * dec_mat_y
        yc = dec_pow_t * sq + torch.matmul(qk_mat, u_mat)

        dec_end = (decay ** (float(c_len - 1) - idx[:c_len]))[None, None, :, None]
        s_tilde = (decay ** float(c_len)) * state + torch.matmul((u_mat * dec_end).transpose(-2, -1), kc)
        if cap_r > 0.0:
            fn = torch.sqrt((s_tilde * s_tilde).sum(dim=(-2, -1), keepdim=True) + 1e-12)
            state = s_tilde / torch.clamp(fn / cap_r, min=1.0)
        else:
            state = s_tilde
        outs.append(yc)
    return torch.cat(outs, dim=2)


class CBNorm64(nn.Module):
    def __init__(self, d: int, g_max: float = 2.0) -> None:
        super().__init__()
        self.d = d
        self.g_max = g_max
        init_raw = math.atanh(math.sqrt(2.0) / g_max)
        self.raw_g = nn.Parameter(torch.full((d,), init_raw))

    def gain(self) -> torch.Tensor:
        return self.g_max * torch.tanh(self.raw_g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        xb = x.view(*orig_shape[:-1], -1, 64)
        yb = xb * torch.rsqrt(1.0 + (xb * xb).mean(dim=-1, keepdim=True))
        return yb.view(orig_shape) * self.gain()


def sample_direct_kv_batch(
    batch_size: int, seq_len: int, gen: torch.Generator, max_distinct_in_seq: int = 32
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    keys = torch.zeros(batch_size, seq_len, dtype=torch.long)
    vals = torch.zeros(batch_size, seq_len, dtype=torch.long)
    targets = torch.zeros(batch_size, dtype=torch.long)
    k_seq = min(max_distinct_in_seq, N_KEYS)

    for b in range(batch_size):
        seq_vocab = torch.randperm(N_KEYS, generator=gen)[:k_seq] + 1
        last_val: Dict[int, int] = {}
        last_pos: Dict[int, int] = {}
        for t in range(seq_len - 1):
            if t < min(k_seq * 2, seq_len - 3) and (t % 2 == 0):
                k_id = int(seq_vocab[(t // 2) % k_seq].item())
                v_id = int(torch.randint(1, N_VALS + 1, (1,), generator=gen).item())
                keys[b, t] = k_id
                vals[b, t] = v_id
                last_val[k_id] = v_id
                last_pos[k_id] = t
            else:
                if float(torch.rand(1, generator=gen).item()) < 0.45 and len(last_val) > 0:
                    keys[b, t] = 0
                    vals[b, t] = 0
                else:
                    pick_idx = int(torch.randint(0, k_seq, (1,), generator=gen).item())
                    k_id = int(seq_vocab[pick_idx].item())
                    v_id = int(torch.randint(1, N_VALS + 1, (1,), generator=gen).item())
                    keys[b, t] = k_id
                    vals[b, t] = v_id
                    last_val[k_id] = v_id
                    last_pos[k_id] = t
        active = sorted(last_val.keys(), key=lambda k: last_pos[k])
        if b % 2 == 0:
            qk = active[0]
        else:
            qk = active[int(torch.randint(0, len(active), (1,), generator=gen).item())]
        keys[b, seq_len - 1] = qk
        vals[b, seq_len - 1] = 0
        targets[b] = last_val[qk] - 1
    return keys, vals, targets


def _init_linear_det(mod: nn.Linear, gen: torch.Generator) -> None:
    bound = 1.0 / math.sqrt(float(mod.weight.shape[1]))
    with torch.no_grad():
        mod.weight.uniform_(-bound, bound, generator=gen)
        if mod.bias is not None:
            mod.bias.zero_()


class CdqiV4Model(nn.Module):
    LAGS = (0, 1, 2, 4)

    def __init__(self, gen: torch.Generator, d: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.d = d
        self.h = n_heads
        self.dh = d // n_heads
        self.key_emb = nn.Embedding(N_KEYS + 1, d // 2, padding_idx=0)
        self.val_emb = nn.Embedding(N_VALS + 1, d // 2, padding_idx=0)
        with torch.no_grad():
            self.key_emb.weight.zero_()
            self.val_emb.weight.zero_()
            self.key_emb.weight[1:].normal_(0.0, 1.0, generator=gen)
            self.val_emb.weight[1:].normal_(0.0, 1.0, generator=gen)

        self.in_norm = CBNorm64(d, g_max=2.0)
        self.norm1 = CBNorm64(d, g_max=2.0)
        init_delay = torch.zeros(3, n_heads, 4)
        init_delay[:, :, 0] = 3.5
        self.delay_logits = nn.Parameter(init_delay)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.w_beta = nn.Linear(d, n_heads, bias=True)
        self.raw_temp = nn.Parameter(torch.full((n_heads,), 0.5))
        self.theta0 = nn.Parameter(torch.full((n_heads,), 3.0))
        self.raw_occ = nn.Parameter(torch.full((n_heads,), 0.2))
        self.raw_alpha = nn.Parameter(torch.tensor([-1.5, -1.0, -0.5, 0.0]))
        self.register_buffer("dyadic_taus", torch.tensor([1.0, 4.0, 16.0, 64.0, 256.0, 1024.0]))
        self.out_ball1 = CBNorm64(d, g_max=2.0)
        self.raw_g1 = nn.Parameter(torch.tensor(0.4))
        self.norm2 = CBNorm64(d, g_max=2.0)
        self.w_gate = nn.Linear(d, 2 * d, bias=False)
        self.w_up = nn.Linear(d, 2 * d, bias=False)
        self.ffn_ball = CBNorm64(2 * d, g_max=2.0)
        self.w_down = nn.Linear(2 * d, d, bias=False)
        self.out_ball2 = CBNorm64(d, g_max=2.0)
        self.raw_g2 = nn.Parameter(torch.tensor(0.4))
        self.final_norm = CBNorm64(d, g_max=2.0)
        self.head = nn.Linear(d, N_VALS, bias=False)

        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                _init_linear_det(mod, gen)

    def forward_stages(self, keys: torch.Tensor, vals: torch.Tensor) -> Dict[str, torch.Tensor]:
        b_sz, t_sz = keys.shape
        d_sz = self.d
        h = torch.cat([self.key_emb(keys), self.val_emb(vals)], dim=-1)
        h = self.in_norm(h)
        u = self.norm1(h)
        mu = torch.softmax(self.delay_logits, dim=-1)
        q0 = self.wq(u).view(b_sz, t_sz, self.h, self.dh)
        k0 = self.wk(u).view(b_sz, t_sz, self.h, self.dh)
        v0 = self.wv(u).view(b_sz, t_sz, self.h, self.dh)
        qtaps, ktaps, vtaps = [], [], []
        for lag in self.LAGS:
            if lag == 0:
                qtaps.append(q0); ktaps.append(k0); vtaps.append(v0)
            elif lag < t_sz:
                pad = torch.zeros(b_sz, lag, self.h, self.dh, dtype=u.dtype)
                qtaps.append(torch.cat([pad, q0[:, :-lag]], dim=1))
                ktaps.append(torch.cat([pad, k0[:, :-lag]], dim=1))
                vtaps.append(torch.cat([pad, v0[:, :-lag]], dim=1))
            else:
                z0 = torch.zeros_like(q0)
                qtaps.append(z0); ktaps.append(z0); vtaps.append(z0)
        q = (torch.stack(qtaps, dim=-1) * mu[0][None, None, :, None, :]).sum(-1).transpose(1, 2)
        k = (torch.stack(ktaps, dim=-1) * mu[1][None, None, :, None, :]).sum(-1).transpose(1, 2)
        v = (torch.stack(vtaps, dim=-1) * mu[2][None, None, :, None, :]).sum(-1).transpose(1, 2)

        q = q * torch.rsqrt(0.015625 + (q * q).sum(dim=-1, keepdim=True))
        k = k * torch.rsqrt(0.015625 + (k * k).sum(dim=-1, keepdim=True))
        v = v * torch.rsqrt(1.0 + (v * v).mean(dim=-1, keepdim=True))

        beta = 2.0 * torch.sigmoid(self.w_beta(u)).transpose(1, 2)
        s_dh = math.sqrt(float(self.dh))
        y_rec = householder_delta_wy_prewrite(q, k, v / s_dh, beta, 63.0 / 64.0, s_dh, chunk=16)
        y_rec = s_dh * y_rec * torch.rsqrt(1.0 + (y_rec * y_rec).sum(dim=-1, keepdim=True))

        gamma_h = 8.0 + 24.0 * torch.sigmoid(self.raw_temp)
        t_cnt = torch.arange(1, t_sz + 1, dtype=h.dtype)
        kappa = (torch.log(math.e + t_cnt) / math.log(math.e + 32.0)).clamp(min=1.0)[None, None, :, None]

        kk_sim = torch.matmul(k, k.transpose(-2, -1))
        tril_strict = torch.tril(torch.ones(t_sz, t_sz, dtype=torch.bool), diagonal=-1)
        occ_pair = 0.5 * beta.unsqueeze(-1) * (F.relu(kk_sim - 0.5) ** 2)
        occ_pair = occ_pair.masked_fill(~tril_strict[None, None, :, :], 0.0)
        occ_cum = torch.cumsum(occ_pair, dim=-2)
        occ_before_t = torch.cat([torch.zeros(b_sz, self.h, 1, t_sz, dtype=h.dtype), occ_cum[:, :, :-1, :]], dim=-2)
        alpha_occ = 4.0 + 60.0 * torch.sigmoid(self.raw_occ)

        pos = torch.arange(t_sz, dtype=h.dtype)
        dt = (pos[:, None] - pos[None, :]).clamp(min=0.0)
        hd_rmd = (dt[:, :, None] / (dt[:, :, None] + self.dyadic_taus[None, None, :])).mean(dim=-1)
        alpha_rmd = 2.0 * torch.sigmoid(self.raw_alpha)

        dots = torch.matmul(q, k.transpose(-2, -1)) * gamma_h[None, :, None, None] * kappa
        scores = (
            dots
            - (alpha_occ[None, :, None, None] * kappa) * occ_before_t
            - alpha_rmd[None, :, None, None] * hd_rmd[None, None, :, :]
        )
        mask = torch.triu(torch.ones(t_sz, t_sz, dtype=torch.bool), diagonal=0)
        scores = scores.masked_fill(mask, -1e9)
        sink = self.theta0[None, :, None, None] * kappa
        probs = torch.softmax(torch.cat([sink.expand(b_sz, -1, -1, -1), scores], dim=-1), dim=-1)
        y = probs[..., :1] * y_rec + torch.matmul(probs[..., 1:], v)

        h_pre_wo = h
        phi1 = self.out_ball1(self.wo(y.transpose(1, 2).contiguous().view(b_sz, t_sz, d_sz)))
        g1 = 0.05 + 0.90 * torch.sigmoid(self.raw_g1)
        h = (1.0 - g1) * h + g1 * phi1
        u2 = self.norm2(h)
        z = self.ffn_ball(F.silu(self.w_gate(u2)) * self.w_up(u2))
        phi2 = self.out_ball2(self.w_down(z))
        g2 = 0.05 + 0.90 * torch.sigmoid(self.raw_g2)
        h = (1.0 - g2) * h + g2 * phi2
        full_logits = self.head(self.final_norm(h))

        return {
            "logits": full_logits[:, -1, :],
            "full_logits": full_logits,
            "q_last": q[:, :, -1, :],
            "k_past": k[:, :, :-1, :],
            "v_past": v[:, :, :-1, :],
            "occ_last": -(alpha_occ[None, :, None] * kappa[:, :, -1, :]) * occ_before_t[:, :, -1, :-1],
            "rmd_last": -alpha_rmd[:, None] * hd_rmd[-1, :-1][None, :],
            "y_rec_last": y_rec[:, :, -1, :],
            "gk_last": (gamma_h * kappa[0, 0, -1, 0]),
            "sink_last": (self.theta0 * kappa[0, 0, -1, 0]),
            "h_last": h_pre_wo[:, -1, :],
        }


def serialize_weights_bytes(m: CdqiV4Model) -> bytes:
    tensors = [
        m.key_emb.weight, m.val_emb.weight,
        m.in_norm.raw_g, m.norm1.raw_g,
        m.delay_logits,
        m.wq.weight, m.wk.weight, m.wv.weight, m.wo.weight,
        m.w_beta.weight, m.w_beta.bias,
        m.raw_temp, m.theta0, m.raw_occ, m.raw_alpha,
        m.out_ball1.raw_g, m.raw_g1,
        m.norm2.raw_g,
        m.w_gate.weight, m.w_up.weight,
        m.ffn_ball.raw_g,
        m.w_down.weight,
        m.out_ball2.raw_g, m.raw_g2,
        m.final_norm.raw_g,
        m.head.weight,
    ]
    parts = [t.detach().contiguous().cpu().numpy().astype("<f4").tobytes() for t in tensors]
    return b"".join(parts)


def check_exact_q15_16_all_612_rows(m: CdqiV4Model) -> Tuple[int, float, float]:
    layers = [
        ("wq", m.wq), ("wk", m.wk), ("wv", m.wv), ("wo", m.wo),
        ("w_beta", m.w_beta), ("w_gate", m.w_gate), ("w_up", m.w_up),
        ("w_down", m.w_down), ("head", m.head),
    ]
    rows_checked = 0
    worst = Fraction(0, 1)
    for _, lin in layers:
        w = lin.weight.detach().double()
        b = lin.bias.detach().double() if lin.bias is not None else None
        n_rows, n_cols = w.shape
        for r in range(n_rows):
            acc = Fraction(0, 1)
            for b0 in range(0, n_cols, 64):
                sq = Fraction(0, 1)
                for c in range(b0, b0 + 64):
                    wq = Fraction.from_float(float(w[r, c].item()))
                    sq += wq * wq
                acc += rational_sqrt_ceil(sq)
            rb = Fraction(16, 1) * acc
            if b is not None:
                rb += abs(Fraction.from_float(float(b[r].item())))
            require(rb <= Fraction(32767, 1), f"Q15.16 row bound overflow: {float(rb)}")
            if rb > worst:
                worst = rb
            rows_checked += 1
    return rows_checked, round(float(worst), 4), round(32767.0 / float(worst), 2)


def train_checkpoint(init_seed: int, data_seed: int) -> Tuple[CdqiV4Model, Dict[str, Any]]:
    ig = torch.Generator().manual_seed(init_seed)
    dg = torch.Generator().manual_seed(data_seed)
    m = CdqiV4Model(ig)
    n_params = sum(p.numel() for p in m.parameters())
    require(n_params == 45958, f"Expected 45958 params, got {n_params}")

    # Step-0 causal leak check
    lg = torch.Generator().manual_seed(31415)
    kb0, vb0, _ = sample_direct_kv_batch(4, 24, lg, max_distinct_in_seq=12)
    kb1, vb1 = kb0.clone(), vb0.clone()
    kb1[:, 12:] = (kb1[:, 12:] % N_KEYS) + 1
    vb1[:, 12:] = (vb1[:, 12:] % N_VALS) + 1
    with torch.no_grad():
        o0 = m.forward_stages(kb0, vb0)["full_logits"]
        o1 = m.forward_stages(kb1, vb1)["full_logits"]
        causal_leak = float((o0[:, :12, :] - o1[:, :12, :]).abs().max().item())
    require(causal_leak == 0.0, f"Causal leak detected: {causal_leak}")

    opt = torch.optim.AdamW(m.parameters(), lr=4.2e-3, weight_decay=0.01)
    final_loss = 0.0
    for _ in range(280):
        kb, vb, tb = sample_direct_kv_batch(28, 32, dg, max_distinct_in_seq=8)
        out = m.forward_stages(kb, vb)["logits"]
        loss = F.cross_entropy(out, tb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
    m.eval()

    w_bytes = serialize_weights_bytes(m)
    w_sha = hashlib.sha256(w_bytes).hexdigest()
    rows_q15, worst_q15, headroom_q15 = check_exact_q15_16_all_612_rows(m)
    meta = {
        "init_seed": init_seed,
        "data_seed": data_seed,
        "params": n_params,
        "causal_leak": causal_leak,
        "final_train_loss": round(final_loss, 5),
        "weights_sha256": w_sha,
        "q15_16_rows_certified": rows_q15,
        "q15_16_worst_row_bound": worst_q15,
        "q15_16_headroom_x": headroom_q15,
    }
    return m, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal-bin", default="../bin/cdqi_v4_metal", help="Path to compiled cdqi_v4_metal binary")
    parser.add_argument("--data-dir", default="data", help="Output directory for study CSV/JSON artifacts")
    parser.add_argument("--scratch-dir", default="../bin/cdqi_v4_scratch", help="Ephemeral scratch directory for runtime bundles")
    args = parser.parse_args()

    study_root = Path(__file__).resolve().parent.parent
    metal_bin = (study_root / args.metal_bin).resolve() if not Path(args.metal_bin).is_absolute() else Path(args.metal_bin)
    data_dir = (study_root / args.data_dir).resolve() if not Path(args.data_dir).is_absolute() else Path(args.data_dir)
    scratch_dir = (study_root / args.scratch_dir).resolve() if not Path(args.scratch_dir).is_absolute() else Path(args.scratch_dir)

    require(metal_bin.exists(), f"Missing Metal binary: {metal_bin}")
    data_dir.mkdir(parents=True, exist_ok=True)
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # Verify WY pre-write parity once
    wy_gen = torch.Generator().manual_seed(999)
    qt = F.normalize(torch.randn(2, 4, 35, 16, generator=wy_gen), dim=-1)
    kt = F.normalize(torch.randn(2, 4, 35, 16, generator=wy_gen), dim=-1)
    vt = torch.randn(2, 4, 35, 16, generator=wy_gen) * 0.3
    bt = 2.0 * torch.sigmoid(torch.randn(2, 4, 35, generator=wy_gen))
    y_wy = householder_delta_wy_prewrite(qt, kt, vt, bt, 63.0 / 64.0, 0.0, chunk=16)
    s_seq = torch.zeros(2, 4, 16, 16)
    ys_seq = []
    for t_i in range(35):
        k_i, v_i, q_i = kt[:, :, t_i], vt[:, :, t_i], qt[:, :, t_i]
        b_i = bt[:, :, t_i].unsqueeze(-1).unsqueeze(-1)
        ys_seq.append(torch.matmul(s_seq, q_i.unsqueeze(-1)).squeeze(-1))
        sk_i = torch.matmul(s_seq, k_i.unsqueeze(-1))
        s_seq = (63.0 / 64.0) * (s_seq - b_i * torch.matmul(sk_i, k_i.unsqueeze(-2))) + b_i * torch.matmul(
            v_i.unsqueeze(-1), k_i.unsqueeze(-2)
        )
    wy_max_err = float((y_wy - torch.stack(ys_seq, dim=2)).abs().max().item())
    require(wy_max_err < 2e-6, f"WY parity failed: {wy_max_err}")

    seed_specs = [
        ("ckpt0_canonical", 20261226, 777),
        ("ckpt1_s1",        20261227, 1777),
        ("ckpt2_s2",        20261228, 2777),
        ("ckpt3_s3",        20261229, 3777),
        ("ckpt4_s4",        20261230, 4777),
        ("ckpt5_s5",        20261231, 5777),
        ("ckpt6_s6",        20261232, 6777),
        ("ckpt7_s7",        20261233, 7777),
        ("ckpt8_s8",        20261234, 8777),
    ]

    ckpts_meta: List[Dict[str, Any]] = []
    w4_rows: List[Dict[str, Any]] = []
    sparse_rows: List[Dict[str, Any]] = []
    shuffled_collision_tot = 0
    shuffled_eval_tot = 0

    eval_specs_w4 = [
        (32, 8, 64, 0),
        (64, 16, 64, 0),
        (128, 24, 64, 0),
        (256, 32, 64, 0),
        (512, 32, 64, 0),
        (1024, 32, 64, 0),
        (256, 32, 96, 1),  # shuffled negative control
    ]

    try:
        for idx, (cid, init_s, data_s) in enumerate(seed_specs):
            print(f"[{idx + 1}/9] Training {cid} (init={init_s}, data={data_s})...", flush=True)
            m, meta = train_checkpoint(init_s, data_s)
            meta["checkpoint_id"] = cid
            w_bytes = serialize_weights_bytes(m)

            # ---- Part 1: Export & Run Live Metal eval_w4 ----
            w4_bin = scratch_dir / f"{cid}_w4.bin"
            w4_json = scratch_dir / f"{cid}_w4.json"
            lin_mods = [m.wq, m.wk, m.wv, m.wo, m.w_beta, m.w_gate, m.w_up, m.w_down, m.head]

            with torch.no_grad():
                # Build CPU W4-H64 and CPU Plain W4 copies for exact parity reference
                m_h64 = CdqiV4Model(torch.Generator().manual_seed(1))
                m_h64.load_state_dict(m.state_dict())
                m_pln = CdqiV4Model(torch.Generator().manual_seed(1))
                m_pln.load_state_dict(m.state_dict())
                for mod in m_h64.modules():
                    if isinstance(mod, nn.Linear) and mod.weight.shape[1] % 64 == 0:
                        mod.weight.data.copy_(quant4_group64(mod.weight.data, True))
                for mod in m_pln.modules():
                    if isinstance(mod, nn.Linear) and mod.weight.shape[1] % 64 == 0:
                        mod.weight.data.copy_(quant4_group64(mod.weight.data, False))

                with w4_bin.open("wb") as fb:
                    fb.write(struct.pack("<Q", 0x4344514957343031))
                    fb.write(w_bytes)
                    # 9 per-layer direct probes
                    fb.write(struct.pack("<I", len(lin_mods)))
                    pgen = torch.Generator().manual_seed(9000 + idx)
                    for mod in lin_mods:
                        n_out, k_in = mod.weight.shape
                        x_p = torch.randn(16, k_in, generator=pgen)
                        wh = quant4_group64(mod.weight.data, True)
                        wp = quant4_group64(mod.weight.data, False)
                        yh = F.linear(x_p, wh, mod.bias)
                        yp = F.linear(x_p, wp, mod.bias)
                        fb.write(struct.pack("<III", 16, k_in, n_out))
                        fb.write(x_p.numpy().astype("<f4").tobytes())
                        fb.write(yh.numpy().astype("<f4").tobytes())
                        fb.write(yp.numpy().astype("<f4").tobytes())

                    fb.write(struct.pack("<I", len(eval_specs_w4)))
                    for t_len, k_seq, b_sz, is_null in eval_specs_w4:
                        eg_seed = (8888 + idx * 17) if is_null else (5256 + t_len + idx * 31)
                        eg = torch.Generator().manual_seed(eg_seed)
                        kb, vb, tb = sample_direct_kv_batch(b_sz, t_len, eg, max_distinct_in_seq=k_seq)
                        if is_null:
                            perm = torch.randperm(b_sz, generator=eg)
                            tb_shuf = tb[perm]
                            shuffled_collision_tot += int((tb_shuf == tb).sum().item())
                            shuffled_eval_tot += b_sz
                            tb = tb_shuf
                        lg_fp = m.forward_stages(kb, vb)["logits"]
                        lg_h64 = m_h64.forward_stages(kb, vb)["logits"]
                        lg_pln = m_pln.forward_stages(kb, vb)["logits"]
                        fb.write(struct.pack("<III", b_sz, t_len, is_null))
                        fb.write(kb.numpy().astype("<u4").tobytes())
                        fb.write(vb.numpy().astype("<u4").tobytes())
                        fb.write(tb.numpy().astype("<u4").tobytes())
                        fb.write(lg_fp.numpy().astype("<f4").tobytes())
                        fb.write(lg_h64.numpy().astype("<f4").tobytes())
                        fb.write(lg_pln.numpy().astype("<f4").tobytes())

            subprocess.run([str(metal_bin), "eval_w4", str(w4_bin), str(w4_json)], check=True)
            w4_res = json.loads(w4_json.read_text(encoding="utf-8"))
            require(w4_res["w4_h64_min_code"] >= -7 and w4_res["w4_h64_max_code"] <= 7, "W4-H64 code out of [-7,7]")
            require(w4_res["w4_plain_min_code"] >= -7 and w4_res["w4_plain_max_code"] <= 7, "W4-plain code out of [-7,7]")
            require(w4_res["layer_parity_max_err_w4_h64"] < 5e-5, f"W4-H64 layer err too large: {w4_res['layer_parity_max_err_w4_h64']}")
            require(w4_res["layer_parity_max_err_w4_plain"] < 5e-5, f"W4-plain layer err too large: {w4_res['layer_parity_max_err_w4_plain']}")

            meta["linear_fp32_bytes"] = w4_res["linear_fp32_bytes"]
            meta["linear_q4_packed_bytes"] = w4_res["linear_q4_packed_bytes"]
            meta["layer_parity_max_err_w4_h64"] = w4_res["layer_parity_max_err_w4_h64"]
            meta["layer_parity_max_err_w4_plain"] = w4_res["layer_parity_max_err_w4_plain"]
            meta["w4_h64_min_code"] = w4_res["w4_h64_min_code"]
            meta["w4_h64_max_code"] = w4_res["w4_h64_max_code"]

            for c in w4_res["cases"]:
                b_sz = int(c["B"])
                t_len = int(c["T"])
                is_null = int(c["is_null"])
                for mode_key, ck, ak, ek, rk in [
                    ("fp32_metal", "fp32_corr", "fp32_am_match", "fp32_max_err", "fp32_rms_err"),
                    ("w4_h64_metal", "w4_h64_corr", "w4_h64_am_match", "w4_h64_max_err", "w4_h64_rms_err"),
                    ("w4_plain_metal", "w4_plain_corr", "w4_plain_am_match", "w4_plain_max_err", "w4_plain_rms_err"),
                ]:
                    w4_rows.append({
                        "checkpoint_id": cid,
                        "T": t_len,
                        "is_shuffled_null": is_null,
                        "B": b_sz,
                        "precision_mode": mode_key,
                        "correct": int(c[ck]),
                        "acc_pct": round(100.0 * int(c[ck]) / b_sz, 2),
                        "cpu_argmax_match": int(c[ak]),
                        "cpu_argmax_match_pct": round(100.0 * int(c[ak]) / b_sz, 2),
                        "logit_max_abs_err_vs_cpu": f"{float(c[ek]):.4e}",
                        "logit_rms_err_vs_cpu": f"{float(c[rk]):.4e}",
                    })

            # ---- Part 2: Export & Run Live Metal eval_sparse (3 Clustering Modes x 2 Margins) ----
            sp_bin = scratch_dir / f"{cid}_sparse.bin"
            sp_json = scratch_dir / f"{cid}_sparse.json"
            with torch.no_grad():
                with sp_bin.open("wb") as fb:
                    fb.write(struct.pack("<Q", 0x4344514953503031))
                    fb.write(w_bytes)
                    fb.write(struct.pack("<I", 2))
                    for l_ev in (256, 512):
                        eg = torch.Generator().manual_seed(5000 + l_ev if idx == 0 else (5000 + l_ev + idx * 100))
                        kbs, vbs, tbs = [], [], []
                        for _ in range(2):
                            kb, vb, tb = sample_direct_kv_batch(24, l_ev, eg, max_distinct_in_seq=32)
                            kbs.append(kb); vbs.append(vb); tbs.append(tb)
                        kb_all = torch.cat(kbs, dim=0)
                        vb_all = torch.cat(vbs, dim=0)
                        tb_all = torch.cat(tbs, dim=0)
                        st = m.forward_stages(kb_all, vb_all)
                        b_sz = kb_all.shape[0]
                        n_past = l_ev - 1
                        fb.write(struct.pack("<IIII", b_sz, 4, n_past, 16))
                        fb.write(st["q_last"].contiguous().numpy().astype("<f4").tobytes())
                        fb.write(st["k_past"].contiguous().numpy().astype("<f4").tobytes())
                        fb.write(st["v_past"].contiguous().numpy().astype("<f4").tobytes())
                        fb.write(kb_all[:, :-1].contiguous().numpy().astype("<u4").tobytes())
                        fb.write(st["occ_last"].contiguous().numpy().astype("<f4").tobytes())
                        fb.write(st["rmd_last"].contiguous().numpy().astype("<f4").tobytes())
                        fb.write(st["y_rec_last"].contiguous().numpy().astype("<f4").tobytes())
                        fb.write(st["gk_last"].contiguous().numpy().astype("<f4").tobytes())
                        fb.write(st["sink_last"].contiguous().numpy().astype("<f4").tobytes())
                        fb.write(st["h_last"].contiguous().numpy().astype("<f4").tobytes())
                        fb.write(tb_all.contiguous().numpy().astype("<u4").tobytes())

            subprocess.run([str(metal_bin), "eval_sparse", str(sp_bin), str(sp_json)], check=True)
            sp_res = json.loads(sp_json.read_text(encoding="utf-8"))
            for r in sp_res["results"]:
                require(int(r["bound_violations"]) == 0, f"Bound violations on {cid}: {r}")
                b_sz = int(r["B"])
                sparse_rows.append({
                    "checkpoint_id": cid,
                    "T": int(r["T"]),
                    "B": b_sz,
                    "grouping": r["grouping"],
                    "margin": r["margin"],
                    "total_clusters": int(r["total_clusters"]),
                    "kept_clusters": int(r["kept_clusters"]),
                    "total_entries": int(r["total_entries"]),
                    "kept_entries": int(r["kept_entries"]),
                    "clusters_pruned_pct": r["clusters_pruned_pct"],
                    "top_head_clusters_pruned_pct": r["top_head_clusters_pruned_pct"],
                    "entries_skipped_pct": r["entries_skipped_pct"],
                    "bytes_read_pct_of_dense": r["bytes_read_pct_of_dense"],
                    "build_us_per_decode": r["build_us_per_decode"],
                    "dense_correct": int(r["dense_corr"]),
                    "sparse_correct": int(r["sparse_corr"]),
                    "dense_acc_pct": round(100.0 * int(r["dense_corr"]) / b_sz, 2),
                    "sparse_acc_pct": round(100.0 * int(r["sparse_corr"]) / b_sz, 2),
                    "bound_violations": int(r["bound_violations"]),
                    "fp16_body_fp32_ub_violations": int(r["fp16_body_fp32_ub_violations"]),
                    "fp16_ub_cast_violations": int(r["fp16_ub_cast_violations"]),
                    "max_out_err_vs_fp64": f"{float(r['max_out_err_vs_fp64']):.4e}",
                })

            ckpts_meta.append(meta)
            w4_bin.unlink(missing_ok=True)
            sp_bin.unlink(missing_ok=True)

        # Write artifacts
        ckpt_doc = {
            "study": "cdqi_v4_apple_m1max_metal",
            "reference_pr": "Moissanite-Labs/holosphere#31",
            "reference_commit": "d9a421b6058ba7f1f1b33c7c08d874090f42d7a2",
            "runtime_env": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python_version": sys.version.split()[0],
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "torch_num_threads": 1,
                "deterministic_algorithms": True,
            },
            "wy_prewrite_fp32_max_err": round(wy_max_err, 9),
            "shuffled_target_collisions": shuffled_collision_tot,
            "shuffled_target_total": shuffled_eval_tot,
            "total_checkpoints": len(ckpts_meta),
            "checkpoints": ckpts_meta,
        }
        (data_dir / "cdqi_v4_checkpoints.json").write_text(
            json.dumps(ckpt_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        w4_fields = [
            "checkpoint_id", "T", "is_shuffled_null", "B", "precision_mode",
            "correct", "acc_pct", "cpu_argmax_match", "cpu_argmax_match_pct",
            "logit_max_abs_err_vs_cpu", "logit_rms_err_vs_cpu",
        ]
        with (data_dir / "cdqi_v4_w4_metal_recall.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=w4_fields, lineterminator="\n")
            w.writeheader()
            w.writerows(w4_rows)

        sp_fields = [
            "checkpoint_id", "T", "B", "grouping", "margin",
            "total_clusters", "kept_clusters", "total_entries", "kept_entries",
            "clusters_pruned_pct", "top_head_clusters_pruned_pct", "entries_skipped_pct",
            "bytes_read_pct_of_dense", "build_us_per_decode",
            "dense_correct", "sparse_correct", "dense_acc_pct", "sparse_acc_pct",
            "bound_violations", "fp16_body_fp32_ub_violations", "fp16_ub_cast_violations",
            "max_out_err_vs_fp64",
        ]
        with (data_dir / "cdqi_v4_sparse_pruning_metal.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sp_fields, lineterminator="\n")
            w.writeheader()
            w.writerows(sparse_rows)

        print(f"[DONE] Wrote {len(ckpts_meta)} checkpoints, {len(w4_rows)} W4 rows, {len(sparse_rows)} sparse rows.")
    finally:
        if scratch_dir.exists():
            shutil.rmtree(scratch_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
