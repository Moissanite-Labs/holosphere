# SPDX-License-Identifier: Apache-2.0
"""Self-contained benchmarks (E1, E2, E3, E4, E5), baselines, and exact stats for Caelis-v2.

Preserves exact E1, E2, E3 canonical generators and data_seed=202612 parity with
ahrazzle/caelis-v1 while adding:
  - E2 dual-lift support (exact v1 lift for v1 vs Zero-Cholesky FL v2 lift for v2 on
    identical raw point clouds),
  - E4 quotient-safe multi-permutation OOD label null (all 24 S_4 permutations) +
    16-seed feature-scrambled OOD null,
  - E5 exact 24-cell S^3(Q) Ruzsa-Weyl 2-body/spectral-blind + SO(4) chiral stress
    benchmark (N=8, 4 classes), with matched-capacity TwoBodyGramBaseline and
    B1EuclideanContinuousTransformer,
  - Exact stdlib binomial & permutation p-values, large-N scaling, and isotropy metrics.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
import time
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .modeling_caelis_v2 import (
        CaelisV2Model,
        lift_vector_set_to_relational_v2,
        safe_unit_norm,
    )
except ImportError:
    from modeling_caelis_v2 import (
        CaelisV2Model,
        lift_vector_set_to_relational_v2,
        safe_unit_norm,
    )


DISCRETE_ALPHABET = "0123456789ABCDEF.-+e|:;, "
CHAR_TO_ID = {ch: idx + 1 for idx, ch in enumerate(DISCRETE_ALPHABET)}
VOCAB_SIZE = len(DISCRETE_ALPHABET) + 2
MAX_TOK_LEN = 96

E5_24CELL_A_INDICES = (0, 1, 2, 4, 8, 11, 14, 16)
E5_24CELL_B_INDICES = (0, 1, 2, 4, 8, 9, 14, 18)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_discrete(text: str, max_len: int = MAX_TOK_LEN) -> list[int]:
    unk = VOCAB_SIZE - 1
    ids = [CHAR_TO_ID.get(ch, unk) for ch in text[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


def _int_to_base_str(n: int, base: int, width: int = 4) -> str:
    digits = "0123456789ABCDEF"
    if n == 0:
        return "0".rjust(width, "0")
    out: list[str] = []
    v = int(n)
    while v > 0:
        out.append(digits[v % base])
        v //= base
    return "".join(reversed(out)).rjust(width, "0")


def magma_classify_exact(tbl: tuple[tuple[int, ...], ...]) -> int:
    n = len(tbl)
    comm = all(tbl[i][j] == tbl[j][i] for i in range(n) for j in range(n))
    assoc = all(
        tbl[tbl[i][j]][k] == tbl[i][tbl[j][k]]
        for i in range(n)
        for j in range(n)
        for k in range(n)
    )
    if comm and assoc:
        return 0
    if comm and not assoc:
        return 1
    if (not comm) and assoc:
        return 2
    return 3


def signed_graph_classify_exact(n: int, edges: tuple[tuple[int, int, int], ...]) -> int:
    m = len(edges)
    beta1 = m - n + 1
    if beta1 <= 0:
        return 0
    if beta1 >= 2:
        return 3
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, sgn in edges:
        adj[u].append((v, sgn))
        adj[v].append((u, sgn))
    spin: dict[int, int] = {0: 1}
    stack = [0]
    balanced = True
    while stack and balanced:
        cur = stack.pop()
        for nxt, sgn in adj[cur]:
            expected = spin[cur] * sgn
            if nxt not in spin:
                spin[nxt] = expected
                stack.append(nxt)
            elif spin[nxt] != expected:
                balanced = False
                break
    return 1 if balanced else 2


def _build_e1_canonical_pools() -> dict[int, list[tuple[tuple[int, ...], ...]]]:
    rng = random.Random(202601)
    pools: dict[int, list[tuple[tuple[int, ...], ...]]] = {0: [], 1: [], 2: [], 3: []}
    seen: set[tuple[tuple[int, ...], ...]] = set()

    ca_seeds = [
        ((0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2)),
        ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0)),
        ((0, 0, 0, 0), (0, 1, 1, 1), (0, 1, 2, 2), (0, 1, 2, 3)),
        ((0, 1, 2, 3), (1, 1, 2, 3), (2, 2, 2, 3), (3, 3, 3, 3)),
        ((0, 0, 0, 0), (0, 1, 0, 1), (0, 0, 2, 2), (0, 1, 2, 3)),
        ((0, 0, 0, 0), (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2)),
        ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 2, 3), (0, 0, 3, 2)),
        ((0, 0, 0, 0), (0, 1, 1, 0), (0, 1, 1, 0), (0, 0, 0, 0)),
        ((0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (0, 1, 2, 3)),
        ((0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 2, 0), (0, 0, 0, 3)),
        ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
        ((0, 0, 0, 0), (0, 0, 1, 1), (0, 1, 2, 2), (0, 1, 2, 2)),
    ]
    nca_seeds = [
        ((0, 0, 0, 0), (1, 1, 1, 1), (2, 2, 2, 2), (3, 3, 3, 3)),
        ((0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3)),
        ((0, 1, 0, 1), (0, 1, 0, 1), (2, 3, 2, 3), (2, 3, 2, 3)),
        ((0, 0, 2, 2), (1, 1, 3, 3), (0, 0, 2, 2), (1, 1, 3, 3)),
        ((0, 0, 0, 0), (0, 1, 1, 1), (0, 2, 2, 2), (0, 3, 3, 3)),
        ((0, 0, 0, 0), (0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3)),
        ((0, 1, 2, 3), (1, 1, 1, 1), (2, 2, 2, 2), (3, 3, 3, 3)),
        ((0, 1, 2, 3), (1, 1, 2, 3), (2, 1, 2, 3), (3, 1, 2, 3)),
        ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 2, 2), (0, 0, 3, 3)),
        ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 2, 3), (0, 0, 2, 3)),
        ((0, 0, 0, 0), (0, 1, 1, 0), (0, 2, 2, 0), (0, 0, 0, 0)),
        ((0, 0, 0, 0), (0, 1, 2, 0), (0, 1, 2, 0), (0, 0, 0, 0)),
    ]

    perms = list(itertools.permutations([0, 1, 2, 3]))

    def _conjugate(tbl: tuple[tuple[int, ...], ...], p: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        inv = [0] * 4
        for idx, val in enumerate(p):
            inv[val] = idx
        return tuple(tuple(p[tbl[inv[i]][inv[j]]] for j in range(4)) for i in range(4))

    for s in ca_seeds:
        for p in perms:
            t = _conjugate(s, p)
            if t not in seen and magma_classify_exact(t) == 0:
                seen.add(t)
                pools[0].append(t)
    for s in nca_seeds:
        for p in perms:
            t = _conjugate(s, p)
            if t not in seen and magma_classify_exact(t) == 2:
                seen.add(t)
                pools[2].append(t)

    while len(pools[1]) < 160:
        grid = [[0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(i, 4):
                v = rng.randint(0, 3)
                grid[i][j] = v
                grid[j][i] = v
        t = tuple(tuple(r) for r in grid)
        if t not in seen and magma_classify_exact(t) == 1:
            seen.add(t)
            pools[1].append(t)

    while len(pools[3]) < 160:
        t = tuple(tuple(rng.randint(0, 3) for _ in range(4)) for _ in range(4))
        if t not in seen and magma_classify_exact(t) == 3:
            seen.add(t)
            pools[3].append(t)

    return pools


E1_POOLS = _build_e1_canonical_pools()


def lift_vector_set_to_relational_v1_compat(
    pts: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact copy of ahrazzle/caelis-v1's O(L^3) relational lift for apples-to-apples v1 eval."""
    orig_dtype = pts.dtype
    x64 = pts.to(torch.float64)
    bsz, seq_len, _ = x64.shape
    radii = torch.linalg.norm(x64, dim=-1).clamp(min=1e-12)
    u_hat = x64 / radii.unsqueeze(-1)
    gram = torch.matmul(u_hat, u_hat.transpose(-1, -2)).clamp(-1.0, 1.0)

    # O(L^3) Cayley-Menger spherical triangle invariants (v1 baseline)
    g_ij = gram.unsqueeze(-1)
    g_ik = gram.unsqueeze(-2)
    g_kj = gram.transpose(-1, -2).unsqueeze(-3)
    triple = g_ij * g_ik * g_kj
    det_g = (1.0 + 2.0 * triple - g_ij * g_ij - g_ik * g_ik - g_kj * g_kj).clamp(0.0, 1.0)

    log_r = torch.log(radii)
    lr_centered = log_r - log_r.mean(dim=-1, keepdim=True)
    lr_std = lr_centered.std(dim=-1, unbiased=False, keepdim=True)
    non_const = (lr_std >= 1e-4).to(torch.float64)
    lr_norm = torch.where(lr_std >= 1e-4, lr_centered / lr_std.clamp(min=1e-12), torch.zeros_like(lr_centered))

    diff_lr = lr_norm.unsqueeze(-1) - lr_norm.unsqueeze(-2)
    sgn_lr = torch.where(diff_lr.abs() < 1e-4, torch.zeros_like(diff_lr), torch.sign(diff_lr))

    tri_mean = triple.mean(dim=-1)
    det_mean = det_g.mean(dim=-1)
    det_max = det_g.amax(dim=-1)
    det_std = det_g.std(dim=-1, unbiased=False)
    eye = torch.eye(seq_len, device=pts.device, dtype=torch.float64).unsqueeze(0).expand(bsz, -1, -1)

    edge_features = torch.stack(
        (
            gram,
            gram * gram,
            (diff_lr.clamp(-4.0, 4.0)) / 4.0,
            sgn_lr,
            tri_mean,
            det_mean,
            det_max,
            det_std,
            eye,
        ),
        dim=-1,
    )

    if seq_len > 1:
        off_mask = ~torch.eye(seq_len, device=pts.device, dtype=torch.bool).unsqueeze(0)
        off_g = gram.masked_select(off_mask).view(bsz, seq_len, seq_len - 1)
        g_mean = off_g.mean(dim=-1)
        g_std = off_g.std(dim=-1, unbiased=False)
        g_min = off_g.amin(dim=-1)
        g_max = off_g.amax(dim=-1)
    else:
        zeros = torch.zeros((bsz, seq_len), device=pts.device, dtype=torch.float64)
        g_mean = g_std = g_min = g_max = zeros

    eigvals = torch.linalg.eigvalsh(gram).clamp(min=0.0) / float(max(seq_len, 1))
    eig_desc = torch.flip(eigvals, dims=[-1])
    if seq_len >= 4:
        top4_eig = eig_desc[:, :4]
    else:
        pad = torch.zeros((bsz, 4 - seq_len), device=pts.device, dtype=torch.float64)
        top4_eig = torch.cat((eig_desc, pad), dim=-1)
    top4_eig_node = top4_eig.unsqueeze(1).expand(bsz, seq_len, 4)

    node_det_mean = det_mean.mean(dim=-1)
    node_tri_mean = tri_mean.mean(dim=-1)
    node_features = torch.cat(
        (
            lr_norm.unsqueeze(-1),
            non_const.expand(bsz, seq_len).unsqueeze(-1),
            g_mean.unsqueeze(-1),
            g_std.unsqueeze(-1),
            g_min.unsqueeze(-1),
            g_max.unsqueeze(-1),
            node_det_mean.unsqueeze(-1),
            node_tri_mean.unsqueeze(-1),
            top4_eig_node,
        ),
        dim=-1,
    )
    return node_features.to(orig_dtype), edge_features.to(orig_dtype)


def random_orthogonal(dim: int, rng: np.random.Generator, special: bool = True) -> np.ndarray:
    m = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(m)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    if special and np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q.astype(np.float64)


def render_e1_instance(
    tbl: tuple[tuple[int, ...], ...],
    rng: random.Random,
    ood: bool,
) -> dict[str, Any]:
    if ood:
        radix = rng.choice((3, 7, 13))
        syms = rng.sample(range(100, 250), 4)
        order = [(i, j) for i in range(4) for j in range(4)]
        rng.shuffle(order)
    else:
        radix = rng.choice((2, 10))
        syms = rng.sample(range(10, 100), 4)
        order = [(i, j) for i in range(4) for j in range(4)]

    triples_num = [(syms[i], syms[j], syms[tbl[i][j]]) for (i, j) in order]
    triples_str = [
        (_int_to_base_str(a, radix, 4), _int_to_base_str(b, radix, 4), _int_to_base_str(c, radix, 4))
        for (a, b, c) in triples_num
    ]
    parts = [f"{a.lstrip('0') or '0'}:{b.lstrip('0') or '0'}={c.lstrip('0') or '0'}" for (a, b, c) in triples_str]
    disc_str = "|".join(parts)
    disc_ids = tokenize_discrete(disc_str, MAX_TOK_LEN)
    raw_num = (np.array(triples_num, dtype=np.float32) - 55.0) / 26.0

    edge = np.zeros((16, 16, 9), dtype=np.float32)
    for t in range(16):
        st = triples_str[t]
        for u in range(16):
            su = triples_str[u]
            idx = 0
            for a_i in range(3):
                for b_i in range(3):
                    if st[a_i] == su[b_i]:
                        edge[t, u, idx] = 1.0
                    idx += 1
    self_match = np.zeros((16, 3), dtype=np.float32)
    for t in range(16):
        a, b, c = triples_str[t]
        self_match[t, 0] = 1.0 if a == b else 0.0
        self_match[t, 1] = 1.0 if a == c else 0.0
        self_match[t, 2] = 1.0 if b == c else 0.0
    node_rel = np.concatenate((edge.mean(axis=1), self_match), axis=1)
    return {
        "disc_ids": disc_ids,
        "disc_str": disc_str,
        "raw_seq": raw_num,
        "rel_node": node_rel,
        "rel_edge": edge,
        "rel_node_v2": node_rel,
        "rel_edge_v2": edge,
    }


def sample_e2_canonical(cls: int, rng: np.random.Generator) -> np.ndarray:
    if cls == 0:
        th1 = float(rng.uniform(0.2, 1.3))
        th2 = float(rng.uniform(0.2, 1.3))
        pts = np.array(
            [
                [math.cos(th1), math.sin(th1), 0.0, 0.0],
                [-math.sin(th1), math.cos(th1), 0.0, 0.0],
                [0.0, 0.0, math.cos(th2), math.sin(th2)],
                [0.0, 0.0, -math.sin(th2), math.cos(th2)],
                [math.cos(th1) * 0.6, math.sin(th1) * 0.6, math.cos(th2) * 0.8, math.sin(th2) * 0.8],
                [-math.sin(th1) * 0.8, math.cos(th1) * 0.8, -math.sin(th2) * 0.6, math.cos(th2) * 0.6],
            ],
            dtype=np.float64,
        )
        return pts / np.linalg.norm(pts, axis=1, keepdims=True)
    if cls == 1:
        alpha = float(rng.uniform(1.22, 1.55))
        dirs = rng.standard_normal((6, 4))
        dirs[0] = np.array([1.0, 0.2, 0.0, 0.0])
        dirs[1] = np.array([0.0, 1.0, 0.2, 0.0])
        dirs[2] = np.array([0.0, 0.0, 1.0, 0.2])
        dirs[3] = np.array([0.2, 0.0, 0.0, 1.0])
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        radii = np.array([alpha**k for k in range(6)], dtype=np.float64)[:, None]
        return dirs * radii
    if cls == 2:
        r_ratio = float(rng.uniform(1.6, 2.8))
        base = rng.standard_normal((3, 4))
        base[0] = np.array([1.0, 0.1, 0.1, 0.0])
        base[1] = np.array([0.0, 1.0, 0.1, 0.1])
        base[2] = np.array([0.1, 0.0, 1.0, 0.2])
        base = base / np.linalg.norm(base, axis=1, keepdims=True)
        return np.vstack([base, -base * r_ratio])
    angles = np.sort(rng.uniform(0.1, 2.8, size=6))
    radii = rng.uniform(0.7, 2.2, size=6)
    pts = np.zeros((6, 4), dtype=np.float64)
    for i in range(6):
        pts[i, 0] = radii[i] * math.cos(float(angles[i]))
        pts[i, 1] = radii[i] * math.sin(float(angles[i]))
    return pts


def render_e2_instance(
    pts_canon: np.ndarray,
    rng: np.random.Generator,
    ood: bool,
) -> dict[str, Any]:
    if ood:
        if rng.random() < 0.5:
            scale = float(10.0 ** rng.uniform(-3.0, -1.0))
        else:
            scale = float(10.0 ** rng.uniform(1.0, 3.0))
        rot = random_orthogonal(4, rng, special=False)
        gamma = float(rng.uniform(0.55, 1.85))
    else:
        scale = float(rng.uniform(0.5, 2.0))
        skew = rng.uniform(-0.08, 0.08, size=(4, 4))
        skew = 0.5 * (skew - skew.T)
        rot = np.linalg.solve(np.eye(4) - 0.5 * skew, np.eye(4) + 0.5 * skew)
        gamma = 1.0

    norms = np.linalg.norm(pts_canon, axis=1, keepdims=True)
    dirs = pts_canon / np.maximum(norms, 1e-12)
    warped_norms = scale * (np.maximum(norms, 1e-12) ** gamma)
    pts = (dirs * warped_norms) @ rot.T

    toks = [",".join(f"{pts[i, j]:+.1e}" for j in range(4)) for i in range(6)]
    disc_str = "|".join(toks)
    disc_ids = tokenize_discrete(disc_str, MAX_TOK_LEN)
    raw_seq = pts.astype(np.float32)

    pts_t = torch.from_numpy(pts).unsqueeze(0)
    n1, e1 = lift_vector_set_to_relational_v1_compat(pts_t)
    n2, e2 = lift_vector_set_to_relational_v2(pts_t)
    return {
        "disc_ids": disc_ids,
        "disc_str": disc_str,
        "raw_seq": raw_seq,
        "rel_node": n1.squeeze(0).to(torch.float32).numpy(),
        "rel_edge": e1.squeeze(0).to(torch.float32).numpy(),
        "rel_node_v2": n2.squeeze(0).to(torch.float32).numpy(),
        "rel_edge_v2": e2.squeeze(0).to(torch.float32).numpy(),
    }


def sample_e3_canonical(cls: int, rng: random.Random) -> tuple[tuple[tuple[int, int, int], ...], list[float]]:
    while True:
        edges: list[tuple[int, int, int]] = []
        edge_set: set[tuple[int, int]] = set()
        for v in range(1, 6):
            u = rng.randint(0, v - 1)
            edges.append((u, v, rng.choice((-1, 1))))
            edge_set.add((min(u, v), max(u, v)))
        all_non = [(i, j) for i in range(6) for j in range(i + 1, 6) if (i, j) not in edge_set]
        if cls in (1, 2):
            u, v = rng.choice(all_non)
            edges.append((u, v, rng.choice((-1, 1))))
        elif cls == 3:
            for u, v in rng.sample(all_non, rng.choice((2, 3))):
                edges.append((u, v, rng.choice((-1, 1))))
        et = tuple(edges)
        if signed_graph_classify_exact(6, et) == cls:
            return et, [rng.uniform(-2.0, 2.0) for _ in range(6)]


def render_e3_instance(
    edges: tuple[tuple[int, int, int], ...],
    z_canon: list[float],
    rng: random.Random,
    ood: bool,
) -> dict[str, Any]:
    n = 6
    if ood:
        perm = list(range(n))
        rng.shuffle(perm)
        p_exp = rng.uniform(0.5, 2.0)
        z_a = rng.uniform(0.5, 5.0)
        z_b = rng.uniform(0.5, 3.0)
        z_c = rng.uniform(-20.0, 20.0)
        z_d = rng.uniform(0.1, 2.0)
    else:
        perm = list(range(n))
        p_exp = 1.0
        z_a, z_b, z_c, z_d = 1.0, 1.0, 0.0, 0.0

    adj = np.zeros((n, n), dtype=np.float64)
    for u, v, sgn in edges:
        pu, pv = perm[u], perm[v]
        mag = rng.uniform(0.05, 40.0) * (rng.uniform(0.5, 2.5) ** p_exp) if ood else rng.uniform(0.5, 2.0)
        w = float(sgn) * mag
        adj[pu, pv] = w
        adj[pv, pu] = w

    z_vec = np.zeros(n, dtype=np.float64)
    for i in range(n):
        zi = z_canon[i]
        z_vec[perm[i]] = (z_a * math.asinh(z_b * zi) + z_c + z_d * (zi**3)) if ood else zi

    toks = [f"{i}-{j}:{adj[i, j]:+.1f}" for i in range(n) for j in range(i + 1, n) if abs(adj[i, j]) > 1e-9]
    disc_str = "|".join(toks)
    disc_ids = tokenize_discrete(disc_str, MAX_TOK_LEN)
    raw_seq = np.concatenate((adj, z_vec[:, None]), axis=1).astype(np.float32)

    sgn_adj = np.sign(np.where(np.abs(adj) > 1e-12, adj, 0.0))
    uns_adj = np.abs(sgn_adj)
    deg = uns_adj.sum(axis=1)
    lap_u = np.diag(deg) - uns_adj
    lap_s = np.diag(deg) - sgn_adj
    eig_u = np.sort(np.linalg.eigvalsh(lap_u)) / 6.0
    eig_s = np.sort(np.linalg.eigvalsh(lap_s)) / 6.0
    ranks = np.argsort(np.argsort(z_vec)).astype(np.float64) / 5.0

    pos_e = (sgn_adj > 0).astype(np.float32)
    neg_e = (sgn_adj < 0).astype(np.float32)
    any_e = (uns_adj > 0).astype(np.float32)
    ord_lt = (z_vec[:, None] < z_vec[None, :]).astype(np.float32)
    ord_gt = (z_vec[:, None] > z_vec[None, :]).astype(np.float32)
    eye = np.eye(n, dtype=np.float32)
    zpad = np.zeros((n, n), dtype=np.float32)
    edge = np.stack((pos_e, neg_e, any_e, ord_lt, ord_gt, eye, zpad, zpad, zpad), axis=-1)

    node_rel = np.zeros((n, 12), dtype=np.float32)
    eig_s_sel = np.array([eig_s[0], eig_s[1], eig_s[2], eig_s[4], eig_s[5]], dtype=np.float32)
    for i in range(n):
        node_rel[i, 0] = float(deg[i]) / 5.0
        node_rel[i, 1] = float(ranks[i])
        node_rel[i, 2:7] = eig_u[1:6].astype(np.float32)
        node_rel[i, 7:12] = eig_s_sel

    return {
        "disc_ids": disc_ids,
        "disc_str": disc_str,
        "raw_seq": raw_seq,
        "rel_node": node_rel,
        "rel_edge": edge,
        "rel_node_v2": node_rel,
        "rel_edge_v2": edge,
    }


def _build_24cell_np() -> np.ndarray:
    verts: list[list[float]] = []
    for axis in range(4):
        for sgn in (1.0, -1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[axis] = sgn
            verts.append(v)
    for signs in itertools.product((0.5, -0.5), repeat=4):
        verts.append(list(signs))
    return np.array(verts, dtype=np.float64)


_V24_NP = _build_24cell_np()
_E5_A_CANON = _V24_NP[list(E5_24CELL_A_INDICES)]
_E5_B_CANON = _V24_NP[list(E5_24CELL_B_INDICES)]


def extract_twobody_spectral_features(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract maximal 2-body cosine + covariance/Gram spectral (U^2) features (ZERO 3-body/chirality).

    Returns:
      - node_2b: `(N, N)` per-node sorted pairwise cosine rows (exact 2-body neighborhood),
      - glob_2b: `(14,)` global covariance eigenvalues (4) + cosine moments 1..6 (6) +
                 positive cosine moments 1..4 (4).
    """
    n = pts.shape[0]
    u = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-12)
    g = np.clip(u @ u.T, -1.0, 1.0)
    node_2b = np.sort(g, axis=1).astype(np.float32)  # (N, N)
    s_mat = (u.T @ u) / float(max(n, 1))
    eigs = np.sort(np.linalg.eigvalsh(s_mat))
    gp = np.maximum(g, 0.0)
    moms = [float(np.mean(g**p)) for p in range(1, 7)]
    pmoms = [float(np.mean(gp**p)) for p in range(1, 5)]
    glob_2b = np.concatenate((eigs, np.array(moms + pmoms, dtype=np.float64))).astype(np.float32)
    return node_2b, glob_2b


def sample_e5_canonical(cls: int) -> np.ndarray:
    """Return canonical 8-point 24-cell S^3(Q) witness for class 0..3.

    0 = (A, +), 1 = (A, mirror), 2 = (B, +), 3 = (B, mirror).
    """
    base = _E5_A_CANON.copy() if cls in (0, 1) else _E5_B_CANON.copy()
    if cls in (1, 3):
        base[:, 3] *= -1.0
    return base


def render_e5_instance(
    pts_canon: np.ndarray,
    rng: np.random.Generator,
    ood: bool,
    sigma: float,
) -> dict[str, Any]:
    """Render E5 24-cell 8-point cloud with continuous jitter + SO(4) + positive scale + S_8 perm."""
    n = pts_canon.shape[0]
    noisy = pts_canon + rng.normal(0.0, sigma, size=pts_canon.shape)
    noisy = noisy / np.maximum(np.linalg.norm(noisy, axis=1, keepdims=True), 1e-12)

    if ood:
        if rng.random() < 0.5:
            scale = float(10.0 ** rng.uniform(-3.0, -1.0))
        else:
            scale = float(10.0 ** rng.uniform(1.0, 3.0))
        rot = random_orthogonal(4, rng, special=True)
    else:
        scale = float(rng.uniform(0.5, 2.0))
        skew = rng.uniform(-0.12, 0.12, size=(4, 4))
        skew = 0.5 * (skew - skew.T)
        rot = np.linalg.solve(np.eye(4) - 0.5 * skew, np.eye(4) + 0.5 * skew)

    perm = rng.permutation(n)
    pts = (noisy[perm] * scale) @ rot.T

    toks = [",".join(f"{pts[i, j]:+.1e}" for j in range(4)) for i in range(n)]
    disc_str = "|".join(toks)
    disc_ids = tokenize_discrete(disc_str, MAX_TOK_LEN)
    raw_seq = pts.astype(np.float32)

    pts_t = torch.from_numpy(pts).unsqueeze(0)
    n1, e1 = lift_vector_set_to_relational_v1_compat(pts_t)
    n2, e2 = lift_vector_set_to_relational_v2(pts_t)
    node_2b, glob_2b = extract_twobody_spectral_features(pts)
    return {
        "disc_ids": disc_ids,
        "disc_str": disc_str,
        "raw_seq": raw_seq,
        "rel_node": n1.squeeze(0).to(torch.float32).numpy(),
        "rel_edge": e1.squeeze(0).to(torch.float32).numpy(),
        "rel_node_v2": n2.squeeze(0).to(torch.float32).numpy(),
        "rel_edge_v2": e2.squeeze(0).to(torch.float32).numpy(),
        "twobody_node": node_2b,
        "twobody_glob": glob_2b,
    }


def generate_task_dataset_v2(
    task: str,
    n_train: int = 640,
    n_val: int = 160,
    n_ood: int = 320,
    data_seed: int = 202612,
    e5_sigma_train: float = 0.012,
    e5_sigma_val: float = 0.015,
    e5_sigma_ood: float = 0.015,
) -> dict[str, dict[str, Any]]:
    """Generate deterministic train (ID), val (ID), and held-out OOD + twin-gauge splits."""
    rng_py = random.Random(data_seed)
    rng_np = np.random.default_rng(data_seed)

    def _build_split(
        n_samples: int,
        ood: bool,
        with_twin: bool,
        split_offset: int,
        e5_sigma: float,
    ) -> dict[str, Any]:
        disc_list, raw_list, node_list, edge_list, y_list = [], [], [], [], []
        node_v2_list, edge_v2_list = [], []
        tb_node_list, tb_glob_list = [], []
        disc2_list, raw2_list, node2_list, edge2_list = [], [], [], []
        node2_v2_list, edge2_v2_list = [], []
        tb2_node_list, tb2_glob_list = [], []

        for idx in range(n_samples):
            cls = idx % 4
            if task == "E1":
                pool = E1_POOLS[cls]
                if len(pool) >= 40:
                    half = (len(pool) * 3) // 4
                    sub = pool[half:] if ood else pool[:half]
                else:
                    sub = pool
                obj = sub[(idx + split_offset) % len(sub)]
                v1 = render_e1_instance(obj, rng_py, ood=ood)
                v2 = render_e1_instance(obj, rng_py, ood=ood) if with_twin else None
            elif task == "E2":
                obj = sample_e2_canonical(cls, rng_np)
                v1 = render_e2_instance(obj, rng_np, ood=ood)
                v2 = render_e2_instance(obj, rng_np, ood=ood) if with_twin else None
            elif task == "E3":
                edges, z_c = sample_e3_canonical(cls, rng_py)
                v1 = render_e3_instance(edges, z_c, rng_py, ood=ood)
                v2 = render_e3_instance(edges, z_c, rng_py, ood=ood) if with_twin else None
            elif task == "E5":
                obj = sample_e5_canonical(cls)
                v1 = render_e5_instance(obj, rng_np, ood=ood, sigma=e5_sigma)
                v2 = render_e5_instance(obj, rng_np, ood=ood, sigma=e5_sigma) if with_twin else None
            else:
                raise ValueError(f"Unknown task: {task}")

            disc_list.append(v1["disc_ids"])
            raw_list.append(v1["raw_seq"])
            node_list.append(v1["rel_node"])
            edge_list.append(v1["rel_edge"])
            node_v2_list.append(v1["rel_node_v2"])
            edge_v2_list.append(v1["rel_edge_v2"])
            y_list.append(cls)
            if "twobody_node" in v1:
                tb_node_list.append(v1["twobody_node"])
                tb_glob_list.append(v1["twobody_glob"])

            if with_twin and v2 is not None:
                disc2_list.append(v2["disc_ids"])
                raw2_list.append(v2["raw_seq"])
                node2_list.append(v2["rel_node"])
                edge2_list.append(v2["rel_edge"])
                node2_v2_list.append(v2["rel_node_v2"])
                edge2_v2_list.append(v2["rel_edge_v2"])
                if "twobody_node" in v2:
                    tb2_node_list.append(v2["twobody_node"])
                    tb2_glob_list.append(v2["twobody_glob"])

        out: dict[str, Any] = {
            "disc_ids": torch.tensor(disc_list, dtype=torch.long),
            "raw_seq": torch.tensor(np.stack(raw_list, axis=0), dtype=torch.float32),
            "rel_node": torch.tensor(np.stack(node_list, axis=0), dtype=torch.float32),
            "rel_edge": torch.tensor(np.stack(edge_list, axis=0), dtype=torch.float32),
            "rel_node_v2": torch.tensor(np.stack(node_v2_list, axis=0), dtype=torch.float32),
            "rel_edge_v2": torch.tensor(np.stack(edge_v2_list, axis=0), dtype=torch.float32),
            "y": torch.tensor(y_list, dtype=torch.long),
        }
        if tb_node_list:
            out["twobody_node"] = torch.tensor(np.stack(tb_node_list, axis=0), dtype=torch.float32)
            out["twobody_glob"] = torch.tensor(np.stack(tb_glob_list, axis=0), dtype=torch.float32)
        if with_twin:
            out["disc_ids_2"] = torch.tensor(disc2_list, dtype=torch.long)
            out["raw_seq_2"] = torch.tensor(np.stack(raw2_list, axis=0), dtype=torch.float32)
            out["rel_node_2"] = torch.tensor(np.stack(node2_list, axis=0), dtype=torch.float32)
            out["rel_edge_2"] = torch.tensor(np.stack(edge2_list, axis=0), dtype=torch.float32)
            out["rel_node_v2_2"] = torch.tensor(np.stack(node2_v2_list, axis=0), dtype=torch.float32)
            out["rel_edge_v2_2"] = torch.tensor(np.stack(edge2_v2_list, axis=0), dtype=torch.float32)
            if tb2_node_list:
                out["twobody_node_2"] = torch.tensor(np.stack(tb2_node_list, axis=0), dtype=torch.float32)
                out["twobody_glob_2"] = torch.tensor(np.stack(tb2_glob_list, axis=0), dtype=torch.float32)
        return out

    return {
        "train": _build_split(n_train, ood=False, with_twin=True, split_offset=0, e5_sigma=e5_sigma_train),
        "val_id": _build_split(n_val, ood=False, with_twin=False, split_offset=17, e5_sigma=e5_sigma_val),
        "test_ood": _build_split(n_ood, ood=True, with_twin=True, split_offset=53, e5_sigma=e5_sigma_ood),
    }


# ---------------------------------------------------------------------------
# Baselines for E5 (Matched-Capacity 2-Body/U^2 DeepSets & Euclidean Transformer)
# ---------------------------------------------------------------------------


class TwoBodyGramBaseline(nn.Module):
    """Matched-capacity (~200k param) 2-body cosine + Gram/U^2 spectral DeepSets baseline.

    Receives EVERY node's complete sorted pairwise cosine row plus all covariance
    eigenvalues and global cosine moments 1..6 (ZERO 3-body triangles, ZERO chirality).
    """

    def __init__(self, n_nodes: int = 8, glob_dim: int = 14, d_hid: int = 256, num_labels: int = 4) -> None:
        super().__init__()
        self.node_net = nn.Sequential(
            nn.Linear(n_nodes, d_hid),
            nn.SiLU(),
            nn.LayerNorm(d_hid),
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * d_hid + glob_dim, d_hid),
            nn.SiLU(),
            nn.LayerNorm(d_hid),
            nn.Linear(d_hid, d_hid // 2),
            nn.SiLU(),
            nn.Linear(d_hid // 2, num_labels),
        )

    def forward(self, twobody_node: torch.Tensor, twobody_glob: torch.Tensor) -> torch.Tensor:
        h = self.node_net(twobody_node)
        pooled = torch.cat((h.mean(dim=1), h.amax(dim=1), twobody_glob), dim=-1)
        return self.head(pooled)


class EuclideanTransformerBaseline(nn.Module):
    """Euclidean Transformer operating directly on raw 4D coordinates (O(d)-unaware)."""

    def __init__(self, raw_dim: int = 4, seq_len: int = 8, d_model: int = 96, n_layers: int = 2, n_heads: int = 4, num_labels: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Linear(raw_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_labels)

    def forward(self, raw_seq: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(raw_seq) + self.pos_emb[:, : raw_seq.shape[1], :]
        x = self.encoder(x)
        return self.head(self.ln_f(x.mean(dim=1)))


# ---------------------------------------------------------------------------
# Statistical & Quotient-Safe Null Utilities (Zero Scipy Required)
# ---------------------------------------------------------------------------


def exact_binomial_upper_tail_p(k: int, n: int, p0: float) -> float:
    """Exact upper-tail binomial p-value P(Bin(n, p0) >= k) using log-space lgamma."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    log_p = math.log(p0)
    log_q = math.log(1.0 - p0)
    log_n_fact = math.lgamma(n + 1)
    total = 0.0
    for i in range(k, n + 1):
        log_pmf = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(log_pmf)
    return min(1.0, total)


def evaluate_e5_axes(preds: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Decompose 4-class E5 predictions into 4-class, 3-body Axis-1, and chiral Axis-2."""
    n = int(y.numel())
    k_4cls = int((preds == y).sum().item())
    # Axis-1 (3-body): {0,1} -> A (0), {2,3} -> B (1)
    p_ax1 = preds // 2
    y_ax1 = y // 2
    k_ax1 = int((p_ax1 == y_ax1).sum().item())
    # Axis-2 (chiral): {0,2} -> + (0), {1,3} -> mirror (1)
    p_ax2 = preds % 2
    y_ax2 = y % 2
    k_ax2 = int((p_ax2 == y_ax2).sum().item())
    return {
        "n": n,
        "acc_4class": k_4cls / float(n),
        "p_value_4class_vs_chance_0.25": exact_binomial_upper_tail_p(k_4cls, n, 0.25),
        "acc_axis1_3body": k_ax1 / float(n),
        "p_value_axis1_vs_chance_0.50": exact_binomial_upper_tail_p(k_ax1, n, 0.50),
        "acc_axis2_chiral": k_ax2 / float(n),
        "p_value_axis2_vs_chance_0.50": exact_binomial_upper_tail_p(k_ax2, n, 0.50),
    }


def evaluate_quotient_safe_s4_null(preds: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Exact 24-permutation S_4 OOD label null (eliminates single-seed S_4 fiber aliasing)."""
    accs: list[float] = []
    for perm in itertools.permutations((0, 1, 2, 3)):
        lut = torch.tensor(perm, dtype=torch.long, device=y.device)
        y_perm = lut[y]
        accs.append(float((preds == y_perm).float().mean().item()))
    return {
        "n_permutations": len(accs),
        "mean_acc": float(statistics.fmean(accs)),
        "std_acc": float(statistics.pstdev(accs)),
        "min_acc": float(min(accs)),
        "max_acc": float(max(accs)),
    }


@torch.no_grad()
def evaluate_feature_scrambled_null(
    forward_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    node_t: torch.Tensor,
    edge_t: torch.Tensor,
    y: torch.Tensor,
    n_seeds: int = 16,
) -> dict[str, float]:
    """16-seed feature-scrambled OOD null (shuffles node-vs-edge correspondence across batch)."""
    accs: list[float] = []
    n = int(y.shape[0])
    for s in range(n_seeds):
        g = torch.Generator(device=node_t.device)
        g.manual_seed(7000 + s)
        perm_n = torch.randperm(n, generator=g, device=node_t.device)
        perm_e = torch.randperm(n, generator=g, device=node_t.device)
        logits = forward_fn(node_t[perm_n], edge_t[perm_e])
        accs.append(float((logits.argmax(dim=-1) == y).float().mean().item()))
    return {
        "n_seeds": n_seeds,
        "mean_acc": float(statistics.fmean(accs)),
        "std_acc": float(statistics.pstdev(accs)),
    }


def isotropy_regularizer(z: torch.Tensor) -> torch.Tensor:
    """Exact Caelis-v1 off-diagonal squared-cosine spherical isotropy regularizer."""
    zn = safe_unit_norm(z, dim=-1, eps=1e-6)
    sim = zn @ zn.transpose(0, 1)
    eye = torch.eye(sim.shape[0], device=sim.device, dtype=sim.dtype)
    off = sim * (1.0 - eye)
    return (off * off).mean()


def compute_isotropy_metrics(z: torch.Tensor) -> dict[str, float]:
    u = safe_unit_norm(z.to(torch.float64), dim=-1)
    n, d = u.shape
    cov = (u.transpose(0, 1) @ u) / float(max(n, 1))
    eigs = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    tr1 = float(eigs.sum().item())
    tr2 = float((eigs * eigs).sum().item())
    r_eff = (tr1 * tr1) / max(tr2, 1e-12)
    return {
        "r_eff": r_eff,
        "r_eff_norm": r_eff / float(d),
        "norm_drift_max": float((z.norm(dim=-1) - 1.0).abs().max().item()),
    }


@torch.no_grad()
def benchmark_large_n_scaling(
    v1_model: nn.Module,
    v2_model: CaelisV2Model,
    n_values: tuple[int, ...] = (16, 64, 128, 256),
    device: Optional[torch.device] = None,
    repeats: int = 5,
) -> list[dict[str, Any]]:
    """Head-to-head large-N latency & memory scaling: v1 O(N^3) vs v2 O(N^2 d) & O(N d^2)."""
    dev = device if device is not None else next(v2_model.parameters()).device
    v1_model.eval()
    v2_model.eval()
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(202612)

    for n_pts in n_values:
        pts_np = rng.standard_normal((1, n_pts, 4)).astype(np.float32)
        pts = torch.from_numpy(pts_np).to(dev)
        row: dict[str, Any] = {"n_points": n_pts}

        # 1. Caelis-v1 full (O(N^3) lift + O(N^3) block)
        v1_oom = False
        v1_ms = None
        v1_mem_mb = None
        try:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                torch.cuda.synchronize(dev)
            # Warmup
            n1, e1 = lift_vector_set_to_relational_v1_compat(pts)
            _ = v1_model(node_features=n1, edge_features=e1)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            for _ in range(repeats):
                n1, e1 = lift_vector_set_to_relational_v1_compat(pts)
                _ = v1_model(node_features=n1, edge_features=e1)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                v1_mem_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
            v1_ms = (time.perf_counter() - t0) * 1000.0 / float(repeats)
        except RuntimeError:
            v1_oom = True
        row["v1_full_ms"] = v1_ms
        row["v1_full_peak_mb"] = v1_mem_mb
        row["v1_oom"] = v1_oom

        # 2. Caelis-v2 relational (Zero O(N^3) tensors, O(N^2 d))
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        _ = v2_model(input_vectors=pts)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = v2_model(input_vectors=pts)
        v2_rel_mem_mb = None
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            v2_rel_mem_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
        v2_rel_ms = (time.perf_counter() - t0) * 1000.0 / float(repeats)
        row["v2_relational_ms"] = v2_rel_ms
        row["v2_relational_peak_mb"] = v2_rel_mem_mb

        # 3. Caelis-v2 pure resolvent-only (O(N d^2), linear in N)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        _ = v2_model.forward_resolvent_only(pts)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = v2_model.forward_resolvent_only(pts)
        v2_lin_mem_mb = None
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            v2_lin_mem_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
        v2_lin_ms = (time.perf_counter() - t0) * 1000.0 / float(repeats)
        row["v2_resolvent_only_ms"] = v2_lin_ms
        row["v2_resolvent_only_peak_mb"] = v2_lin_mem_mb

        if v1_ms is not None:
            row["speedup_v2_rel_vs_v1"] = v1_ms / max(v2_rel_ms, 1e-9)
            row["speedup_v2_lin_vs_v1"] = v1_ms / max(v2_lin_ms, 1e-9)
        if v1_mem_mb is not None and v2_rel_mem_mb is not None:
            row["mem_reduction_v2_rel_vs_v1"] = v1_mem_mb / max(v2_rel_mem_mb, 1e-9)
        rows.append(row)
    return rows


__all__ = [
    "E5_24CELL_A_INDICES",
    "E5_24CELL_B_INDICES",
    "EuclideanTransformerBaseline",
    "TwoBodyGramBaseline",
    "benchmark_large_n_scaling",
    "compute_isotropy_metrics",
    "evaluate_e5_axes",
    "evaluate_feature_scrambled_null",
    "evaluate_quotient_safe_s4_null",
    "exact_binomial_upper_tail_p",
    "extract_twobody_spectral_features",
    "generate_task_dataset_v2",
    "isotropy_regularizer",
    "lift_vector_set_to_relational_v1_compat",
    "set_all_seeds",
]
