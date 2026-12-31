#!/usr/bin/env python3
"""Deterministic 9-seed CDQI v4 trainer, exact 612-row Q15.16 certifier, and ephemeral scratch exporter.

Trains the exact 9 frozen ARM64 checkpoints (ckpt0_canonical + 8 fresh seeds, matching
Moissanite-Labs/holosphere#31 d9a421b6 and the paired M1 Max Metal study bit-for-bit)
plus one matched RoPE ReLU^2 baseline into an ephemeral scratch directory (deleted after
live ANE runs; zero weight files are ever committed).

Pure Python + PyTorch CPU deterministic single-thread execution; zero bare asserts.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import sys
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
        raise RuntimeError(msg)


def rational_sqrt_ceil(val: Fraction, denom_bits: int = 20) -> Fraction:
    require(val >= 0, "rational_sqrt_ceil requires non-negative Fraction")
    if val == 0:
        return Fraction(0, 1)
    scale = 1 << denom_bits
    n_int = val.numerator * (scale * scale)
    d_int = val.denominator
    k = math.isqrt((n_int + d_int - 1) // d_int)
    while (k * k) * d_int < n_int:
        k += 1
    while k > 0 and ((k - 1) * (k - 1)) * d_int >= n_int:
        k -= 1
    return Fraction(k, scale)


def f16_bits_to_fraction(u16: int) -> Fraction:
    sign = -1 if (u16 & 0x8000) else 1
    exp = (u16 >> 10) & 0x1F
    mant = u16 & 0x03FF
    if exp == 0:
        return Fraction(sign * mant, 1 << 24)
    require(exp != 31, f"Non-finite binary16 bits: 0x{u16:04x}")
    shift = exp - 25
    val = (1024 + mant) * sign
    return Fraction(val << shift, 1) if shift >= 0 else Fraction(val, 1 << (-shift))


def row_abs_l1_f16_exact(row_f16: np.ndarray) -> Fraction:
    total = Fraction(0, 1)
    for u in row_f16.view(np.uint16).tolist():
        ua = u & 0x7FFF
        if ua == 0:
            continue
        total += f16_bits_to_fraction(ua)
    return total


def householder_delta_wy_prewrite(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    decay: float,
    cap_r: float,
    chunk: int = 16,
) -> torch.Tensor:
    b_sz, h_sz, t_sz, dh = q.shape
    state = torch.zeros(b_sz, h_sz, dh, dh, dtype=q.dtype)
    outs: List[torch.Tensor] = []
    idx = torch.arange(chunk, dtype=q.dtype)
    diff = idx[:, None] - idx[None, :]
    tril_strict = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool), diagonal=-1)
    eye_c = torch.eye(chunk, dtype=q.dtype)[None, None, :, :]

    for t0 in range(0, t_sz, chunk):
        t1 = min(t0 + chunk, t_sz)
        c_len = t1 - t0
        qc = q[:, :, t0:t1, :]
        kc = k[:, :, t0:t1, :]
        vc = v[:, :, t0:t1, :]
        bc = beta[:, :, t0:t1]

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
        require(d % 64 == 0, "CBNorm64 requires dimension divisible by 64")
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


class RMSNormStd(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps) * self.weight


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
        y_flat = y.transpose(1, 2).contiguous().view(b_sz, t_sz, d_sz)

        phi1 = self.out_ball1(self.wo(y_flat))
        g1 = 0.05 + 0.90 * torch.sigmoid(self.raw_g1)
        h = (1.0 - g1) * h + g1 * phi1
        u2 = self.norm2(h)
        z = self.ffn_ball(F.silu(self.w_gate(u2)) * self.w_up(u2))
        phi2 = self.out_ball2(self.w_down(z))
        g2 = 0.05 + 0.90 * torch.sigmoid(self.raw_g2)
        h = (1.0 - g2) * h + g2 * phi2
        h_fin = self.final_norm(h)
        full_logits = self.head(h_fin)

        return {
            "logits": full_logits[:, -1, :],
            "full_logits": full_logits,
            "u1": u,
            "y_flat": y_flat,
            "u2": u2,
            "z_ffn": z,
            "h_fin": h_fin,
        }


class RopeBaselineModel(nn.Module):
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
        self.norm1 = RMSNormStd(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNormStd(d)
        self.w_up = nn.Linear(d, 3 * d, bias=False)
        self.w_down = nn.Linear(3 * d, d, bias=False)
        self.final_norm = RMSNormStd(d)
        self.head = nn.Linear(d, N_VALS, bias=False)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                _init_linear_det(mod, gen)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        _, _, t_sz, dh = x.shape
        half = dh // 2
        idx = torch.arange(half, dtype=x.dtype)
        freqs = 1.0 / (64.0 ** (2.0 * idx / dh))
        t = torch.arange(t_sz, dtype=x.dtype)
        ang = torch.outer(t, freqs)[None, None, :, :]
        c, s = torch.cos(ang), torch.sin(ang)
        return torch.cat([x[..., :half] * c - x[..., half:] * s, x[..., :half] * s + x[..., half:] * c], dim=-1)

    def forward(self, keys: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        b_sz, t_sz = keys.shape
        h = torch.cat([self.key_emb(keys), self.val_emb(vals)], dim=-1)
        u = self.norm1(h)
        q = self._apply_rope(self.wq(u).view(b_sz, t_sz, self.h, self.dh).transpose(1, 2))
        k = self._apply_rope(self.wk(u).view(b_sz, t_sz, self.h, self.dh).transpose(1, 2))
        v = self.wv(u).view(b_sz, t_sz, self.h, self.dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        mask = torch.triu(torch.ones(t_sz, t_sz, dtype=torch.bool), diagonal=0)
        mask[0, 0] = False
        y = torch.matmul(torch.softmax(scores.masked_fill(mask, -1e9), dim=-1), v)
        h = h + self.wo(y.transpose(1, 2).contiguous().view(b_sz, t_sz, self.d))
        u2 = self.norm2(h)
        z = torch.relu(self.w_up(u2)) ** 2
        h = h + self.w_down(z)
        return self.head(self.final_norm(h)[:, -1, :])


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
    return b"".join(t.detach().contiguous().cpu().numpy().astype("<f4").tobytes() for t in tensors)


def certify_all_612_rows_exact(m: CdqiV4Model) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    layers = [
        ("wq", m.wq), ("wk", m.wk), ("wv", m.wv), ("wo", m.wo),
        ("w_beta", m.w_beta), ("w_gate", m.w_gate), ("w_up", m.w_up),
        ("w_down", m.w_down), ("head", m.head),
    ]
    rows_checked = 0
    worst_all = Fraction(0, 1)
    worst_layer = ""
    worst_row = -1
    layer_stats: List[Dict[str, Any]] = []

    for lname, lin in layers:
        w = lin.weight.detach().double()
        w16 = lin.weight.detach().cpu().numpy().astype(np.float16)
        b = lin.bias.detach().double() if lin.bias is not None else None
        n_rows, n_cols = w.shape
        rna_drift = Fraction(n_cols, 1 << 17)
        l_worst_l2 = Fraction(0, 1)
        l_worst_l2_row = -1
        l_worst_l1 = Fraction(0, 1)
        l_worst_l1_row = -1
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
            require(rb <= Fraction(32767, 1), f"Q15.16 overflow on {lname}[{r}]: {float(rb)}")
            if rb > l_worst_l2:
                l_worst_l2 = rb
                l_worst_l2_row = r
            if rb > worst_all:
                worst_all = rb
                worst_layer = lname
                worst_row = r

            wl1 = row_abs_l1_f16_exact(w16[r])
            if wl1 > l_worst_l1:
                l_worst_l1 = wl1
                l_worst_l1_row = r
            rows_checked += 1

        layer_stats.append({
            "layer": lname,
            "rows": int(n_rows),
            "cols": int(n_cols),
            "has_bias": int(b is not None),
            "worst_q15_row": int(l_worst_l2_row),
            "worst_q15_bound_num": int(l_worst_l2.numerator),
            "worst_q15_bound_den": int(l_worst_l2.denominator),
            "worst_q15_bound": round(float(l_worst_l2), 6),
            "q15_headroom_x": round(32767.0 / float(l_worst_l2), 2),
            "worst_f16_l1_row": int(l_worst_l1_row),
            "worst_f16_l1_num": int(l_worst_l1.numerator),
            "worst_f16_l1_den": int(l_worst_l1.denominator),
            "worst_f16_l1": round(float(l_worst_l1), 6),
            "rna_drift_num": int(rna_drift.numerator),
            "rna_drift_den": int(rna_drift.denominator),
        })

    require(rows_checked == 612, f"Expected 612 certified rows, got {rows_checked}")
    summary = {
        "q15_16_rows_certified": rows_checked,
        "q15_16_worst_layer": worst_layer,
        "q15_16_worst_row_idx": int(worst_row),
        "q15_16_worst_row_bound_num": int(worst_all.numerator),
        "q15_16_worst_row_bound_den": int(worst_all.denominator),
        "q15_16_worst_row_bound": round(float(worst_all), 4),
        "q15_16_headroom_x": round(32767.0 / float(worst_all), 2),
    }
    return summary, layer_stats


def train_v4_checkpoint(init_seed: int, data_seed: int) -> Tuple[CdqiV4Model, Dict[str, Any], List[Dict[str, Any]]]:
    ig = torch.Generator().manual_seed(init_seed)
    dg = torch.Generator().manual_seed(data_seed)
    m = CdqiV4Model(ig)
    n_params = sum(p.numel() for p in m.parameters())
    require(n_params == 45958, f"Expected 45958 params, got {n_params}")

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

    w_sha = hashlib.sha256(serialize_weights_bytes(m)).hexdigest()
    q_sum, layer_stats = certify_all_612_rows_exact(m)
    meta = {
        "init_seed": init_seed,
        "data_seed": data_seed,
        "params": n_params,
        "causal_leak": causal_leak,
        "final_train_loss": round(final_loss, 5),
        "weights_sha256": w_sha,
        **q_sum,
    }
    return m, meta, layer_stats


def train_rope_baseline(init_seed: int = 20261226, data_seed: int = 777) -> RopeBaselineModel:
    ig = torch.Generator().manual_seed(init_seed)
    dg = torch.Generator().manual_seed(data_seed)
    m = RopeBaselineModel(ig)
    opt = torch.optim.AdamW(m.parameters(), lr=4.2e-3, weight_decay=0.01)
    for _ in range(280):
        kb, vb, tb = sample_direct_kv_batch(28, 32, dg, max_distinct_in_seq=8)
        loss = F.cross_entropy(m(kb, vb), tb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    return m


def export_model_npz(m: CdqiV4Model, out_path: Path, eval_cache: Dict[str, np.ndarray]) -> None:
    arrs: Dict[str, np.ndarray] = {
        "key_emb": m.key_emb.weight.detach().cpu().numpy().astype(np.float32),
        "val_emb": m.val_emb.weight.detach().cpu().numpy().astype(np.float32),
        "in_norm_gain": m.in_norm.gain().detach().cpu().numpy().astype(np.float32),
        "norm1_gain": m.norm1.gain().detach().cpu().numpy().astype(np.float32),
        "delay_logits": m.delay_logits.detach().cpu().numpy().astype(np.float32),
        "wq": m.wq.weight.detach().cpu().numpy().astype(np.float32),
        "wk": m.wk.weight.detach().cpu().numpy().astype(np.float32),
        "wv": m.wv.weight.detach().cpu().numpy().astype(np.float32),
        "wo": m.wo.weight.detach().cpu().numpy().astype(np.float32),
        "w_beta_w": m.w_beta.weight.detach().cpu().numpy().astype(np.float32),
        "w_beta_b": m.w_beta.bias.detach().cpu().numpy().astype(np.float32),
        "raw_temp": m.raw_temp.detach().cpu().numpy().astype(np.float32),
        "theta0": m.theta0.detach().cpu().numpy().astype(np.float32),
        "raw_occ": m.raw_occ.detach().cpu().numpy().astype(np.float32),
        "raw_alpha": m.raw_alpha.detach().cpu().numpy().astype(np.float32),
        "out_ball1_gain": m.out_ball1.gain().detach().cpu().numpy().astype(np.float32),
        "raw_g1": m.raw_g1.detach().cpu().numpy().astype(np.float32),
        "norm2_gain": m.norm2.gain().detach().cpu().numpy().astype(np.float32),
        "w_gate": m.w_gate.weight.detach().cpu().numpy().astype(np.float32),
        "w_up": m.w_up.weight.detach().cpu().numpy().astype(np.float32),
        "ffn_ball_gain": m.ffn_ball.gain().detach().cpu().numpy().astype(np.float32),
        "w_down": m.w_down.weight.detach().cpu().numpy().astype(np.float32),
        "out_ball2_gain": m.out_ball2.gain().detach().cpu().numpy().astype(np.float32),
        "raw_g2": m.raw_g2.detach().cpu().numpy().astype(np.float32),
        "final_norm_gain": m.final_norm.gain().detach().cpu().numpy().astype(np.float32),
        "head": m.head.weight.detach().cpu().numpy().astype(np.float32),
    }
    arrs.update(eval_cache)
    np.savez(str(out_path), **arrs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", required=True)
    args = ap.parse_args()

    scratch = Path(args.scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)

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
        ("ckpt1_s1", 20261227, 1777),
        ("ckpt2_s2", 20261228, 2777),
        ("ckpt3_s3", 20261229, 3777),
        ("ckpt4_s4", 20261230, 4777),
        ("ckpt5_s5", 20261231, 5777),
        ("ckpt6_s6", 20261232, 6777),
        ("ckpt7_s7", 20261233, 7777),
        ("ckpt8_s8", 20261234, 8777),
    ]
    eval_specs = [
        ("T32", 32, 8, 64, 0),
        ("T64", 64, 16, 64, 0),
        ("T128", 128, 24, 64, 0),
        ("T256", 256, 32, 64, 0),
        ("T512", 512, 32, 64, 0),
        ("T256_null", 256, 32, 96, 1),
    ]

    ckpts_meta: List[Dict[str, Any]] = []
    all_layer_bounds: List[Dict[str, Any]] = []

    for idx, (cid, init_s, data_s) in enumerate(seed_specs):
        print(f"[Train {idx + 1}/9] {cid} (init={init_s}, data={data_s})...", flush=True)
        m, meta, lstats = train_v4_checkpoint(init_s, data_s)
        meta["checkpoint_id"] = cid
        ckpts_meta.append(meta)
        for ls in lstats:
            row_lb = {"checkpoint_id": cid, "init_seed": init_s, "data_seed": data_s, **ls}
            all_layer_bounds.append(row_lb)

        eval_cache: Dict[str, np.ndarray] = {}
        cpu_accs: Dict[str, float] = {}
        with torch.no_grad():
            for tag, seq_len, k_seq, n_ex, is_null in eval_specs:
                seed_ev = (8888 + idx) if is_null else (5000 + seq_len + idx * 1000)
                eg = torch.Generator().manual_seed(seed_ev)
                kb, vb, tb = sample_direct_kv_batch(n_ex, seq_len, eg, max_distinct_in_seq=k_seq)
                if is_null:
                    perm = torch.randperm(n_ex, generator=eg)
                    tb_eval = tb[perm]
                else:
                    tb_eval = tb
                st_out = m.forward_stages(kb, vb)
                logits = st_out["logits"]
                acc = round(100.0 * float((logits.argmax(-1) == tb_eval).float().mean().item()), 4)
                cpu_accs[tag] = acc
                eval_cache[f"eval_{tag}_keys"] = kb.numpy().astype(np.int32)
                eval_cache[f"eval_{tag}_vals"] = vb.numpy().astype(np.int32)
                eval_cache[f"eval_{tag}_targets"] = tb_eval.numpy().astype(np.int32)
                if is_null:
                    eval_cache[f"eval_{tag}_unshuffled_targets"] = tb.numpy().astype(np.int32)
                eval_cache[f"eval_{tag}_cpu_logits"] = logits.numpy().astype(np.float32)
                if tag == "T256":
                    # Capture authentic real-model stage activations (last 4 sequences x 256 = 1024 tokens, or 256 last tokens!)
                    eval_cache["act_u1_t256"] = st_out["u1"][:4].reshape(-1, 64).numpy().astype(np.float32)
                    eval_cache["act_y_flat_t256"] = st_out["y_flat"][:4].reshape(-1, 64).numpy().astype(np.float32)
                    eval_cache["act_u2_t256"] = st_out["u2"][:4].reshape(-1, 64).numpy().astype(np.float32)
                    eval_cache["act_z_ffn_t256"] = st_out["z_ffn"][:4].reshape(-1, 128).numpy().astype(np.float32)
                    eval_cache["act_h_fin_t256"] = st_out["h_fin"][:4].reshape(-1, 64).numpy().astype(np.float32)

        meta["cpu_fp32_acc_pct"] = cpu_accs
        export_model_npz(m, scratch / f"{cid}.npz", eval_cache)

    # Also train matched RoPE ReLU^2 baseline (canonical seed) for live ANE FFN overflow contrast
    print("[Train RoPE baseline] init=20261226, data=777...", flush=True)
    m_rope = train_rope_baseline(20261226, 777)
    rope_params = sum(p.numel() for p in m_rope.parameters())
    np.savez(
        str(scratch / "rope_canonical.npz"),
        w_up=m_rope.w_up.weight.detach().cpu().numpy().astype(np.float32),
        w_down=m_rope.w_down.weight.detach().cpu().numpy().astype(np.float32),
    )

    out_meta = {
        "study": "cdqi_v4_apple_m1max_16c_ane",
        "reference_pr": "Moissanite-Labs/holosphere#31",
        "reference_commit": "d9a421b6058ba7f1f1b33c7c08d874090f42d7a2",
        "runtime_env": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch_num_threads": 1,
            "deterministic_algorithms": True,
        },
        "wy_prewrite_fp32_max_err": round(wy_max_err, 9),
        "total_checkpoints": len(ckpts_meta),
        "rope_baseline_params": int(rope_params),
        "checkpoints": ckpts_meta,
        "layer_bounds": all_layer_bounds,
    }
    (scratch / "meta.json").write_text(json.dumps(out_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Exported 9 v4 checkpoints (ckpt0 sha={ckpts_meta[0]['weights_sha256'][:16]}...) + RoPE baseline.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
