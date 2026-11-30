#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone PyTorch & SLHS v2 Wire Format Implementation for SiliSphere-2.0 (HoloSphere-V6 15M).

Architecture invariants:
  - Zero learned HBM embedding table: analytical H_2 x (H_256 x bent4) over tokens [0, 259]
    (260 pairwise orthogonal vectors in R^512, 0/4 aliases for BOS=256..UNK=259).
  - CausalDepthwiseByteConv(k=4) normalized onto S^511.
  - 6 UnifiedCellOp layers (54 A_16 layers, Sloane Had.16.3 * D * H_16 and Block-H4 modes):
      * 2-DCA k=2 cross-layer residual routing ([anchor, mid_sum, prev_1, prev_2]) with 0.05 floor.
      * Exact two-sided SO(4) quaternion rotation p_L * x_q * p_R with Cayley-SU(2) left holonomy
        and Monarch-2 -> T^2 -> S^3 Clifford-Hopf right rotor.
      * Strict FP32 S_fast (16x32x32) with MesaNet stability cap gamma_t <= 0.9975*(1 - 0.0025*eta^2).
      * V_ring (8 slots/head), SwiGLU (512->800->512), and 256 B hoisted r=4 Woodbury on S^511.
  - Optional final-block LoopCD-Hidden extrapolator with Goodfire RMS outlier guard.
  - Zero dense 512x256 output projection in HBM: Monarch-3 CTA-SMEM head + FWHT_256 x bent4.
  - Full 64-bit Hamming(72,64) SECDED + on-device Murmur3-fmix32 IRIS digest inside `.slhs` v2.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import safetensors.torch as safetensors_torch
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import PretrainedConfig as _HfPretrainedConfig
    from transformers import PreTrainedModel as _HfPreTrainedModel
    from transformers.modeling_outputs import CausalLMOutputWithPast as _HfCausalLMOutput
    _HAS_TRANSFORMERS = True
except ImportError:
    _HfPretrainedConfig = object  # type: ignore[assignment,misc]
    _HfPreTrainedModel = nn.Module  # type: ignore[assignment,misc]
    _HfCausalLMOutput = None
    _HAS_TRANSFORMERS = False

SLHS_MAGIC = 0x534C4853  # "SLHS"
SLHS_VERSION = 2
FLAG_SECDED72 = 1 << 0
FLAG_WOODBURY = 1 << 1

VOCAB_OUT_DEFAULT = 256
INPUT_VOCAB_DEFAULT = 260
BOS_ID = 256
D16_SIGN_MASK_DEFAULT = 0x695A  # 26970 (balanced +8/-8 anti-collapse diagonal)
DCA_FLOOR_DEFAULT = 0.05
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_WEIGHT_BYTES = 128 * 1024 * 1024
MAX_JSON_DEPTH = 64

H4_ROWS: Tuple[Tuple[int, int, int, int], ...] = (
    (1, 1, 1, 1),
    (1, -1, 1, -1),
    (1, 1, -1, -1),
    (1, -1, -1, 1),
)
PARITY_POS: Tuple[int, ...] = (1, 2, 4, 8)
MASKS_P: Dict[int, Tuple[int, ...]] = {
    1: (3, 5, 7, 9, 11, 13, 15),
    2: (3, 6, 7, 10, 11, 14, 15),
    4: (5, 6, 7, 12, 13, 14, 15),
    8: (9, 10, 11, 12, 13, 14, 15),
}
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
A16_LAYER_ORDER: Tuple[str, ...] = (
    "w_q_ring",
    "w_k_ring",
    "w_ring_ctrl",
    "w_mem_out",
    "w_omega",
    "w_cell_out",
    "ffn.w_gate",
    "ffn.w_up",
    "ffn.w_down",
)
EXPECTED_RECEIPT_SCHEMA = "silisphere.v6.hf_release_receipt.v1"
EXPECTED_ENERGY_STATUS = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"


class SiliSphereModelError(RuntimeError):
    """Fail-closed model loading, syndrome, or wire-format error."""


def _require(cond: bool, msg: str) -> None:
    if cond is not True:
        raise SiliSphereModelError(msg)


def _check_no_symlink_ancestors(path: Path) -> None:
    _require(".." not in path.parts, f"DOTDOT_PATH_FORBIDDEN: {path}")
    for anc in path.absolute().parents:
        if anc.is_symlink():
            raise SiliSphereModelError(f"SYMLINK_ANCESTOR_FORBIDDEN: {anc.name}")


def _read_regular_bytes_safe(
    path: Path,
    root: Path,
    *,
    allow_hf_hub_cache_symlinks: bool = False,
    max_bytes: int = MAX_JSON_BYTES,
) -> bytes:
    if not allow_hf_hub_cache_symlinks:
        _check_no_symlink_ancestors(path)
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise SiliSphereModelError(f"MISSING_FILE: {path.name}: {exc}") from exc
    open_path = path
    if stat.S_ISLNK(st.st_mode):
        _require(allow_hf_hub_cache_symlinks, f"SYMLINK_FORBIDDEN: {path.name}")
        abs_root = root.absolute()
        _require(abs_root.parent.name == "snapshots" and not abs_root.parent.is_symlink(), f"BAD_SNAPSHOT_SYMLINK: {path.name}")
        open_path = path.resolve()
        st = os.stat(open_path)
    _require(stat.S_ISREG(st.st_mode), f"NOT_REGULAR_FILE: {path.name}")
    _require(st.st_size <= max_bytes, f"FILE_TOO_LARGE: {path.name} ({st.st_size} > {max_bytes})")
    try:
        fd = os.open(open_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise SiliSphereModelError(f"OPEN_REGULAR_FAILED: {path.name}: {exc}") from exc
    try:
        fst = os.fstat(fd)
        _require(stat.S_ISREG(fst.st_mode), f"NOT_REGULAR_FD: {path.name}")
        _require(fst.st_dev == st.st_dev and fst.st_ino == st.st_ino, f"TOCTOU_STAT_MISMATCH: {path.name}")
        _require(fst.st_size <= max_bytes, f"FILE_TOO_LARGE_FD: {path.name} ({fst.st_size} > {max_bytes})")
        chunks: List[bytes] = []
        tot = 0
        while True:
            blk = os.read(fd, 1 << 20)
            if not blk:
                break
            tot += len(blk)
            _require(tot <= max_bytes, f"FILE_SIZE_GREW: {path.name}")
            chunks.append(blk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def crc32_ieee_py(data: bytes) -> int:
    import zlib
    return zlib.crc32(data) & 0xFFFFFFFF


IRIS_WEYL_MIX = 0x9E3779B9


def _iris_fmix32_py(h: int) -> int:
    h &= 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h & 0xFFFFFFFF


def compute_slhs_iris_crc32_words(words25: Sequence[int]) -> int:
    """IEEE CRC-32 (0xEDB88320) over the 25 pinned .slhs metadata header words."""
    _require(len(words25) == 25, "IRIS_WORDS_LEN")
    return crc32_ieee_py(struct.pack("<25I", *[int(w) & 0xFFFFFFFF for w in words25]))


def compute_slhs_step_device_iris_fmix32(
    meta25: Sequence[int],
    u32_segments: Sequence[Tuple[int, np.ndarray]],
) -> int:
    """Indexed Murmur3-fmix32 (acc_sum, acc_xor) reduction matching on-device CUDA."""
    _require(len(meta25) == 25, "IRIS_META25_LEN")
    acc_sum = 0
    acc_xor = 0
    for idx, word in enumerate(meta25):
        w = int(word) & 0xFFFFFFFF
        acc_sum = (acc_sum + _iris_fmix32_py(idx ^ w ^ IRIS_WEYL_MIX)) & 0xFFFFFFFF
        acc_xor ^= _iris_fmix32_py(((idx * IRIS_WEYL_MIX) & 0xFFFFFFFF) ^ ((~w) & 0xFFFFFFFF))
    for base_off, arr in u32_segments:
        flat = np.ascontiguousarray(arr).view(np.uint32).ravel()
        for i, val in enumerate(flat.tolist()):
            idx = (base_off + i) & 0xFFFFFFFF
            w = int(val) & 0xFFFFFFFF
            acc_sum = (acc_sum + _iris_fmix32_py(idx ^ w ^ IRIS_WEYL_MIX)) & 0xFFFFFFFF
            acc_xor ^= _iris_fmix32_py(((idx * IRIS_WEYL_MIX) & 0xFFFFFFFF) ^ ((~w) & 0xFFFFFFFF))
    return _iris_fmix32_py(acc_sum ^ acc_xor ^ IRIS_WEYL_MIX)


def _parity32_np(arr: np.ndarray) -> np.ndarray:
    x = arr.copy()
    x ^= x >> np.uint32(16)
    x ^= x >> np.uint32(8)
    x ^= x >> np.uint32(4)
    x ^= x >> np.uint32(2)
    x ^= x >> np.uint32(1)
    return (x & np.uint32(1)).astype(np.uint8)


_SECDED72_KLO = (0x56AAAD5B, 0x9B33366D, 0xE3C3C78E, 0x03FC07F0, 0x03FFF800, 0xFC000000, 0x00000000)
_SECDED72_KHI = (0xAB555555, 0xCD999999, 0xF1E1E1E1, 0x01FE01FE, 0x01FFFE00, 0x01FFFFFF, 0xFE000000)


def secded72_encode_np(u64_arr: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit Hamming(72,64) SECDED encoder over any uint64 NumPy shape."""
    u = np.ascontiguousarray(u64_arr, dtype=np.uint64)
    w0 = (u & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    w1 = ((u >> np.uint64(32)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    p7 = np.zeros_like(w0, dtype=np.uint8)
    for k in range(7):
        pk = _parity32_np((w0 & np.uint32(_SECDED72_KLO[k])) ^ (w1 & np.uint32(_SECDED72_KHI[k])))
        p7 |= (pk << np.uint8(k))
    pall = (_parity32_np(w0 ^ w1) ^ _parity32_np(p7.astype(np.uint32))) & np.uint8(1)
    return (p7 | (pall << np.uint8(7))).astype(np.uint8)


def safe_unit_norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps * eps)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1] - a[..., 2] * b[..., 2] - a[..., 3] * b[..., 3],
            a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0] + a[..., 2] * b[..., 3] - a[..., 3] * b[..., 2],
            a[..., 0] * b[..., 2] - a[..., 1] * b[..., 3] + a[..., 2] * b[..., 0] + a[..., 3] * b[..., 1],
            a[..., 0] * b[..., 3] + a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1] + a[..., 3] * b[..., 0],
        ),
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.stack((q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]), dim=-1)


def clifford_torus_s3_lift(angles: torch.Tensor) -> torch.Tensor:
    """Exact T^2 -> S^3 Clifford torus lift: (cos t1, sin t1, cos t2, sin t2) / sqrt(2)."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    t1 = angles[..., 0]
    t2 = angles[..., 1]
    return torch.stack(
        (
            torch.cos(t1) * inv_sqrt2,
            torch.sin(t1) * inv_sqrt2,
            torch.cos(t2) * inv_sqrt2,
            torch.sin(t2) * inv_sqrt2,
        ),
        dim=-1,
    )


def hopf_s3_to_s2(q: torch.Tensor) -> torch.Tensor:
    """Exact Hopf fibration S^3 -> S^2 preserving unit norm."""
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack(
        (
            2.0 * (q0 * q2 + q1 * q3),
            2.0 * (q1 * q2 - q0 * q3),
            q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3,
        ),
        dim=-1,
    )


def cayley_su2(w: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    w2 = (wf * wf).sum(dim=-1, keepdim=True)
    inv = 1.0 / (1.0 + w2)
    q = torch.cat(((1.0 - w2) * inv, 2.0 * wf * inv), dim=-1)
    return safe_unit_norm(q, dim=-1, eps=1e-12)


def bounded_cayley_omega(raw_w: torch.Tensor, r_max: float = 8.0) -> torch.Tensor:
    wf = raw_w.float()
    n2 = (wf * wf).sum(dim=-1, keepdim=True)
    return (wf * (float(r_max) * torch.rsqrt(float(r_max) * float(r_max) + n2))).to(raw_w.dtype)


def su2_prefix_left_action(du: torch.Tensor) -> torch.Tensor:
    seq_len = du.shape[1]
    cur = du.float()
    step = 1
    while step < seq_len:
        prod = safe_unit_norm(quat_mul(cur[:, step:], cur[:, :-step]), dim=-1, eps=1e-12)
        cur = torch.cat((cur[:, :step], prod), dim=1)
        step *= 2
    return cur


def mesanet_gamma_cap(eta: float) -> float:
    """Exact MesaNet stability cap: gamma_t <= 0.9975 * (1 - 0.0025 * eta^2)."""
    return 0.9975 * (1.0 - 0.0025 * float(eta) * float(eta))


def dca_floor_weights(logits: torch.Tensor, n_active: int, floor: float = DCA_FLOOR_DEFAULT) -> torch.Tensor:
    """GRN-v3 non-bypass floored routing weights across n_active residual slots."""
    _require(n_active >= 1, "DCA_N_ACTIVE")
    sub = logits[..., :n_active].float()
    probs = torch.softmax(sub, dim=-1)
    rem = max(0.0, 1.0 - float(n_active) * float(floor))
    return float(floor) + rem * probs


def h2_h256_bent4_basis_table(
    d_model: int = 512,
    input_vocab_size: int = INPUT_VOCAB_DEFAULT,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Zero-parameter deterministic H_2 x (H_256 x bent4) basis vectors [input_vocab_size, d_model]."""
    _require(d_model == 512, f"d_model={d_model} must be 512")
    dev = device if device is not None else torch.device("cpu")
    ids = torch.arange(input_vocab_size, dtype=torch.int64, device=dev).unsqueeze(-1)
    d_lo = torch.arange(256, dtype=torch.int64, device=dev).unsqueeze(0)
    lane = d_lo & 31
    db = d_lo ^ ((lane & 7) << 5)
    b4_raw = (lane & 3) & ((lane >> 2) & 3)
    bent4 = (b4_raw ^ (b4_raw >> 1)) & 1

    b_u8 = ids & 0xFF
    sp_bit = (ids >> 8) & 1
    v = b_u8 & db
    v = v ^ (v >> 4)
    v = v ^ (v >> 2)
    v = v ^ (v >> 1)
    par_lo = (v ^ bent4) & 1
    par_hi = par_lo ^ (1 - sp_bit)
    par_all = torch.cat((par_lo, par_hi), dim=-1)
    inv_sqrt32 = 1.0 / math.sqrt(32.0)
    return (1.0 - 2.0 * par_all.to(torch.float32)) * inv_sqrt32


def h2_h256_bent4_inject_zero_vram(
    byte_ids: torch.Tensor,
    d_model: int = 512,
    *,
    input_vocab_size: int = INPUT_VOCAB_DEFAULT,
    basis_cache: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    _require(d_model == 512, f"d_model={d_model} must be 512")
    _require(byte_ids.dtype in (torch.uint8, torch.int16, torch.int32, torch.int64), f"Invalid dtype {byte_ids.dtype}")
    if byte_ids.numel() > 0:
        lo = int(byte_ids.min().item())
        hi = int(byte_ids.max().item())
        _require(0 <= lo and hi < input_vocab_size, f"Token ID out of range [{lo}, {hi}]")
    tbl = basis_cache if basis_cache is not None else h2_h256_bent4_basis_table(d_model, input_vocab_size, byte_ids.device)
    return F.embedding(byte_ids.to(torch.long), tbl.to(device=byte_ids.device))


def build_h256_and_fwht_bent4_matrices() -> Tuple[torch.Tensor, torch.Tensor]:
    h256 = torch.tensor(
        [[(-0.0625 if ((k & j).bit_count() & 1) else 0.0625) for j in range(256)] for k in range(256)],
        dtype=torch.float32,
    )
    inv_sqrt32 = 1.0 / math.sqrt(32.0)
    rows: List[List[float]] = []
    for tok in range(256):
        row: List[float] = []
        for d in range(256):
            lane = d & 31
            db = d ^ ((lane & 7) << 5)
            b4 = ((lane & 3) & ((lane >> 2) & 3)).bit_count() & 1
            par = ((tok & db).bit_count() ^ b4) & 1
            row.append((-1.0 if par else 1.0) * inv_sqrt32)
        rows.append(row)
    return h256, torch.tensor(rows, dtype=torch.float32)


def get_sloane_had16_3_matrix(device: Optional[torch.device] = None) -> torch.Tensor:
    arr = [[1.0 if ch == "+" else -1.0 for ch in row] for row in SLOANE_HAD16_3_STRINGS]
    return torch.tensor(arr, dtype=torch.float32, device=device)


def get_sylvester_h16_matrix(device: Optional[torch.device] = None) -> torch.Tensor:
    arr = [[-1.0 if ((i & j).bit_count() & 1) else 1.0 for j in range(16)] for i in range(16)]
    return torch.tensor(arr, dtype=torch.float32, device=device)


def get_had16_3_d_h16_matrix(
    d16_sign_mask: int = D16_SIGN_MASK_DEFAULT,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Exact 16x16 orthogonal anti-collapse matrix Q = 0.25 * H_{16,3} @ D_16 @ 0.25 * H_16."""
    h16_3 = get_sloane_had16_3_matrix(device=device)
    h16 = get_sylvester_h16_matrix(device=device)
    d_vec = torch.tensor(
        [-1.0 if ((int(d16_sign_mask) >> i) & 1) else 1.0 for i in range(16)],
        dtype=torch.float32,
        device=device,
    )
    return 0.0625 * (h16_3 * d_vec.unsqueeze(0)) @ h16


def get_h4_matrix(device: Optional[torch.device] = None) -> torch.Tensor:
    return torch.tensor(H4_ROWS, dtype=torch.float32, device=device)


def gumbel_23bit_finite_torch(shape: Tuple[int, ...], *, device: torch.device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
    u32 = torch.randint(0, 1 << 32, shape, generator=gen, dtype=torch.int64).to(device=device)
    u = ((u32 >> 9).to(torch.float64) + 0.5) * (2.0 ** -23)
    return (-torch.log(-torch.log(u))).to(torch.float32)


def _snap_nibble_lsb_torch(u16: torch.Tensor, c16: torch.Tensor, req_lsb: torch.Tensor) -> torch.Tensor:
    need_flip = ((c16.to(torch.int32) & 1) != req_lsb)
    step = torch.where(u16 >= c16, torch.ones_like(c16), -torch.ones_like(c16))
    step = torch.where((c16 == 7.0) & (step > 0), -torch.ones_like(c16), step)
    step = torch.where((c16 == -8.0) & (step < 0), torch.ones_like(c16), step)
    return torch.where(need_flip, c16 + step, c16)


def pack_a16_tensor_torch(
    w_fp32: torch.Tensor,
    *,
    had_mode: int = 1,
    d16_sign_mask: int = D16_SIGN_MASK_DEFAULT,
) -> Dict[str, Any]:
    """Vectorized [16, 11, 4] Extended Hamming A_16 + 64-bit Hamming(72,64) SECDED packer.

    had_mode=0: Block-H4 (0.5 * H_4)
    had_mode=1: Anti-collapse Sloane Had.16.3 * D_16 * H_16
    """
    _require(had_mode in (0, 1), f"Invalid had_mode={had_mode}")
    out_dim, in_dim = int(w_fp32.shape[0]), int(w_fp32.shape[1])
    _require(in_dim > 0 and in_dim % 32 == 0, f"in_dim={in_dim} must be divisible by 32")
    wf = w_fp32.detach().float()
    dev = wf.device

    if had_mode == 0:
        h4 = get_h4_matrix(dev)
        w_blk = wf.reshape(out_dim, in_dim // 32, 8, 4)
        u_raw = 0.5 * torch.matmul(w_blk, h4)
        amax = u_raw.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6, max=65504.0 * 7.5)
        scale_fp16 = (amax / 7.5).to(torch.float16)
        u16 = (u_raw / scale_fp16.float()).reshape(out_dim, in_dim // 16, 16)
    else:
        q16 = get_had16_3_d_h16_matrix(d16_sign_mask=d16_sign_mask, device=dev)
        w_blk16 = wf.reshape(out_dim, in_dim // 16, 16)
        # Forward rotate rows: u = w_blk16 @ Q^T so (w_blk16 @ Q^T) @ (Q @ x) == w_blk16 @ x
        u_raw16 = torch.matmul(w_blk16, q16.t())
        u_g32 = u_raw16.reshape(out_dim, in_dim // 32, 32)
        amax = u_g32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6, max=65504.0 * 7.5)
        scale_fp16 = (amax / 7.5).to(torch.float16)
        sc_b16 = scale_fp16.float().repeat_interleave(2, dim=1)
        u16 = u_raw16 / sc_b16

    c16 = u16.round().clamp(-8.0, 7.0)
    c_list = [c16[..., j] for j in range(16)]
    for p in PARITY_POS:
        req_p = torch.zeros_like(c_list[0], dtype=torch.int32)
        for idx in MASKS_P[p]:
            req_p = req_p ^ (c_list[idx].to(torch.int32) & 1)
        c_list[p] = _snap_nibble_lsb_torch(u16[..., p], c_list[p], req_p)
    req_0 = torch.zeros_like(c_list[0], dtype=torch.int32)
    for j in range(1, 16):
        req_0 = req_0 ^ (c_list[j].to(torch.int32) & 1)
    c_list[0] = _snap_nibble_lsb_torch(u16[..., 0], c_list[0], req_0)
    c_valid = torch.stack(c_list, dim=-1).to(torch.int64)

    c_nib = (c_valid & 0xF).cpu().numpy().astype(np.uint64)
    w_u64_np = np.zeros((out_dim, in_dim // 16), dtype=np.uint64)
    for j in range(16):
        w_u64_np |= c_nib[..., j] << np.uint64(4 * j)

    ecc_u8_np = secded72_encode_np(w_u64_np).reshape(out_dim, in_dim // 32, 2)
    sc_u16_np = scale_fp16.reshape(out_dim, in_dim // 32).cpu().numpy().view(np.uint16).astype(np.uint32)
    sc_ecc_u32_np = sc_u16_np | (ecc_u8_np[..., 0].astype(np.uint32) << np.uint32(16)) | (
        ecc_u8_np[..., 1].astype(np.uint32) << np.uint32(24)
    )

    packed_u64_t = torch.from_numpy(w_u64_np.view(np.int64).copy())
    scales_fp16_t = scale_fp16.reshape(out_dim, in_dim // 32).detach().cpu().contiguous()
    w_deq_cpu, syn_errs = verify_and_dequant_a16(
        packed_u64_t, scales_fp16_t, had_mode=had_mode, d16_sign_mask=d16_sign_mask, strict_zero_syndrome=True
    )
    _require(syn_errs == 0, f"PACK_SYNDROME_ERR={syn_errs}")
    w_deq = w_deq_cpu.to(device=dev)
    sqnr_db = 10.0 * math.log10(
        float((wf * wf).sum().item()) / max(1e-24, float(((wf - w_deq) ** 2).sum().item()))
    )
    return {
        "packed_u64_i64": packed_u64_t,
        "w_u64_np": w_u64_np,
        "scales_fp16": scales_fp16_t,
        "w_sc_ecc_u32_np": np.ascontiguousarray(sc_ecc_u32_np, dtype=np.uint32),
        "w_deq": w_deq,
        "syndrome_errors": int(syn_errs),
        "total_a16_blocks": int(w_u64_np.size),
        "sqnr_db": float(sqnr_db),
    }


def verify_and_dequant_a16(
    packed_i64_or_u64: torch.Tensor,
    scales_fp16: torch.Tensor,
    *,
    had_mode: int = 1,
    d16_sign_mask: int = D16_SIGN_MASK_DEFAULT,
    strict_zero_syndrome: bool = True,
) -> Tuple[torch.Tensor, int]:
    """Fail-closed Extended Hamming [16, 11, 4] syndrome verifier + dequantizer."""
    _require(had_mode in (0, 1), f"Invalid had_mode={had_mode}")
    out_dim, n_blk16 = int(packed_i64_or_u64.shape[0]), int(packed_i64_or_u64.shape[1])
    in_dim = n_blk16 * 16
    raw_u8 = packed_i64_or_u64.contiguous().view(torch.uint8).view(out_dim, n_blk16, 8)
    lo = (raw_u8 & 0x0F).to(torch.int16)
    hi = ((raw_u8 >> 4) & 0x0F).to(torch.int16)
    nib_u4 = torch.stack((lo, hi), dim=-1).reshape(out_dim, n_blk16, 16)

    lsb = nib_u4 & 1
    p0 = lsb.sum(dim=-1) & 1
    s0 = lsb[..., [1, 3, 5, 7, 9, 11, 13, 15]].sum(dim=-1) & 1
    s1 = lsb[..., [2, 3, 6, 7, 10, 11, 14, 15]].sum(dim=-1) & 1
    s2 = lsb[..., [4, 5, 6, 7, 12, 13, 14, 15]].sum(dim=-1) & 1
    s3 = lsb[..., [8, 9, 10, 11, 12, 13, 14, 15]].sum(dim=-1) & 1
    syn = p0 | (s0 << 1) | (s1 << 2) | (s2 << 3) | (s3 << 4)
    syn_errors = int((syn != 0).sum().item())
    if strict_zero_syndrome and syn_errors != 0:
        raise SiliSphereModelError(f"Extended Hamming [16,11,4] syndrome failure: {syn_errors} corrupted blocks")

    c_signed = torch.where(nib_u4 >= 8, nib_u4 - 16, nib_u4).to(torch.float32)
    dev = packed_i64_or_u64.device
    if had_mode == 0:
        h4 = get_h4_matrix(dev)
        r_int8 = torch.matmul(c_signed.reshape(out_dim, n_blk16 // 2, 8, 4), h4)
        sc_f32 = scales_fp16.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
        w_deq = (0.5 * r_int8 * sc_f32).reshape(out_dim, in_dim)
    else:
        q16 = get_had16_3_d_h16_matrix(d16_sign_mask=d16_sign_mask, device=dev)
        r_unscaled = torch.matmul(c_signed, q16)
        sc_f32 = scales_fp16.to(torch.float32).repeat_interleave(2, dim=1).unsqueeze(-1)
        w_deq = (r_unscaled * sc_f32).reshape(out_dim, in_dim)
    return w_deq, syn_errors


class A16LinearV6(nn.Module):
    def __init__(self, in_features: int, out_features: int, had_mode: int = 1, d16_sign_mask: int = D16_SIGN_MASK_DEFAULT) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.had_mode = int(had_mode)
        self.d16_sign_mask = int(d16_sign_mask)
        self.register_buffer("a16_packed_i64", torch.zeros((out_features, in_features // 16), dtype=torch.int64))
        self.register_buffer("a16_scales_fp16", torch.ones((out_features, in_features // 32), dtype=torch.float16))
        self._cached_w: Optional[torch.Tensor] = None

    def verify_and_cache_weight(self, *, strict_zero_syndrome: bool = True) -> int:
        w_deq, syn_errs = verify_and_dequant_a16(
            self.a16_packed_i64,
            self.a16_scales_fp16,
            had_mode=self.had_mode,
            d16_sign_mask=self.d16_sign_mask,
            strict_zero_syndrome=strict_zero_syndrome,
        )
        self._cached_w = w_deq
        return syn_errs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._cached_w is None or self._cached_w.device != x.device:
            self.verify_and_cache_weight(strict_zero_syndrome=True)
        _require(self._cached_w is not None, "WEIGHT_CACHE_EMPTY")
        return F.linear(x, self._cached_w.to(dtype=x.dtype))


class CausalDepthwiseByteConv(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0))
        return safe_unit_norm(self.conv(xp).transpose(1, 2), dim=-1, eps=1e-6)


class Monarch2CliffordRightRotor(nn.Module):
    """Monarch-2 (512 -> 256) structured factorization + T^2 -> S^3 Clifford lift for p_R."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("m2_b1_fp16", torch.zeros((16, 16, 32), dtype=torch.float16))
        self.register_buffer("m2_b2_fp16", torch.zeros((16, 16, 16), dtype=torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        xf = x.float().reshape(-1, 32, 16).transpose(-1, -2).contiguous()  # [N, 16, 32]
        b1 = self.m2_b1_fp16.float()
        b2 = self.m2_b2_fp16.float()
        z2 = torch.einsum("grc,ngc->ngr", b1, xf)
        z3 = torch.einsum("grc,ngc->ngr", b2, z2.transpose(-1, -2).contiguous())
        ang = z3.reshape(*orig_shape, 128, 2)
        return clifford_torus_s3_lift(ang)


class CayleyWoodburyR4(nn.Module):
    """Per-layer 256 B hoisted 8x8 Woodbury rank-4 skew-symmetric Cayley map on S^{D-1}."""

    def __init__(self, d_model: int = 512, rank: int = 4) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.wb_a = nn.Parameter(torch.zeros((d_model, rank), dtype=torch.float32))
        self.wb_b = nn.Parameter(torch.zeros((d_model, rank), dtype=torch.float32))

    def forward(self, x: torch.Tensor, wb_alpha: float) -> torch.Tensor:
        if abs(wb_alpha) < 1e-12:
            return x
        with torch.amp.autocast(x.device.type, enabled=False):
            xf = x.float()
            a = self.wb_a.float() if self.training else self.wb_a.half().float()
            b = self.wb_b.float() if self.training else self.wb_b.half().float()
            u_mat = torch.cat((b, -a), dim=1)
            v_mat = torch.cat((a, b), dim=1)
            eye8 = torch.eye(2 * self.rank, device=xf.device, dtype=torch.float32)
            m_mat = eye8 - (0.5 * float(wb_alpha)) * (v_mat.transpose(0, 1) @ u_mat)
            p = xf @ v_mat
            c = float(wb_alpha) * torch.linalg.solve(m_mat, p.transpose(-1, -2)).transpose(-1, -2)
            return (xf + (c @ u_mat.transpose(0, 1))).to(x.dtype)


def chunk32_sfast_v6_fp32_reference(
    x_seq: torch.Tensor,
    w_su2_l: torch.Tensor,
    p_r: torch.Tensor,
    w_q_fast: torch.Tensor,
    *,
    cayley_t: float = 0.25,
    gamma: float = 0.92,
    eta: float = 0.15,
    eps: float = 1e-6,
    s_init: Optional[torch.Tensor] = None,
    u_init: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-sided p_L * x * p_R Clifford-Cayley + strict FP32 MesaNet-capped S_fast recurrence."""
    bsz, seq_len, d_model = x_seq.shape
    n_heads = d_model // 32
    dev = x_seq.device

    gamma_eff = min(float(gamma), mesanet_gamma_cap(float(eta)))

    s_cur = torch.zeros((bsz, n_heads, 32, 32), dtype=torch.float32, device=dev) if s_init is None else s_init.float().clone()
    if u_init is None:
        u_cur = torch.zeros((bsz, n_heads, 8, 4), dtype=torch.float32, device=dev)
        u_cur[..., 0] = 1.0
    else:
        u_cur = u_init.float().clone()

    t2 = cayley_t * cayley_t
    inv_t = 1.0 / (1.0 + t2)
    c_st = (1.0 - t2) * inv_t
    s_st = (2.0 * cayley_t) * inv_t

    du_all = cayley_su2(w_su2_l.float())
    u_prefix = su2_prefix_left_action(du_all.reshape(bsz, seq_len, n_heads * 8, 4)).reshape(bsz, seq_len, n_heads, 8, 4)
    u_path = safe_unit_norm(quat_mul(u_prefix, u_cur.unsqueeze(1)), dim=-1, eps=1e-12)
    x_h = x_seq.float().view(bsz, seq_len, n_heads, 8, 4)
    pr_conj = quat_conj(p_r.float().view(bsz, seq_len, n_heads, 8, 4))
    # Exact two-sided action conj(p_L) * x * conj(p_R)
    xt_all = quat_mul(quat_conj(u_path), quat_mul(x_h, pr_conj)).reshape(bsz, seq_len, n_heads, 32)
    z_slow_all = torch.einsum("bthd,hed->bthe", xt_all, w_q_fast.float())

    x_h32 = x_seq.float().view(bsz, seq_len, n_heads, 32)
    ys: List[torch.Tensor] = []
    for t in range(seq_len):
        xt = xt_all[:, t]
        xi = x_h32[:, t]
        s_pred = torch.einsum("bhrc,bhc->bhr", s_cur, xt)
        z_i = z_slow_all[:, t] + s_pred
        proj = (z_i * xi).sum(dim=-1, keepdim=True)
        v_i = z_i - proj * xi
        v_inv = torch.rsqrt((v_i * v_i).sum(dim=-1, keepdim=True) + eps)
        y_i = c_st * xi + s_st * (v_i * v_inv)
        err_i = y_i - s_pred
        s_cur = gamma_eff * s_cur + eta * torch.einsum("bhr,bhc->bhrc", err_i, xt)
        ys.append(y_i)

    return torch.stack(ys, dim=1).reshape(bsz, seq_len, d_model), s_cur, u_path[:, -1]


def loopcd_hidden_torch(
    h_b: torch.Tensor,
    h_r: torch.Tensor,
    omega: float,
    outlier_rms_thresh: float = 8.0,
) -> torch.Tensor:
    diff = h_r.float() - h_b.float()
    rms = torch.sqrt((diff * diff).mean(dim=-1, keepdim=True) + 1e-24)
    cap = rms * float(outlier_rms_thresh)
    masked_diff = torch.where(diff.abs() > cap, torch.zeros_like(diff), diff)
    return safe_unit_norm(h_r.float() + float(omega) * masked_diff, dim=-1, eps=1e-6).to(h_r.dtype)


class HoloSphereV6Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        v_ring_slots: int = 8,
        had_mode: int = 1,
        d16_sign_mask: int = D16_SIGN_MASK_DEFAULT,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.v_ring_slots = int(v_ring_slots)
        self.w_omega = A16LinearV6(d_model, 3 * (d_model // 4), had_mode=had_mode, d16_sign_mask=d16_sign_mask)
        self.omega_scale = nn.Parameter(torch.full((d_model // 4,), 0.20))
        self.w_q_fast = nn.Parameter(torch.zeros((n_heads, 32, 32), dtype=torch.float32))
        self.w_cell_out = A16LinearV6(d_model, d_model, had_mode=had_mode, d16_sign_mask=d16_sign_mask)
        self.w_q_ring = A16LinearV6(d_model, d_model, had_mode=had_mode, d16_sign_mask=d16_sign_mask)
        self.w_k_ring = A16LinearV6(d_model, d_model, had_mode=had_mode, d16_sign_mask=d16_sign_mask)
        self.w_mem_out = A16LinearV6(d_model, d_model, had_mode=had_mode, d16_sign_mask=d16_sign_mask)
        self.w_ring_ctrl = A16LinearV6(d_model, 3 * n_heads, had_mode=had_mode, d16_sign_mask=d16_sign_mask)
        self.m2_rotor = Monarch2CliffordRightRotor()

        class _FFN(nn.Module):
            def __init__(self, d: int, df: int, hm: int, dmask: int) -> None:
                super().__init__()
                self.w_gate = A16LinearV6(d, df, had_mode=hm, d16_sign_mask=dmask)
                self.w_up = A16LinearV6(d, df, had_mode=hm, d16_sign_mask=dmask)
                self.w_down = A16LinearV6(df, d, had_mode=hm, d16_sign_mask=dmask)

            def forward(self, xin: torch.Tensor) -> torch.Tensor:
                return self.w_down(F.silu(self.w_gate(xin)) * self.w_up(xin))

        self.ffn = _FFN(d_model, d_ff, had_mode, d16_sign_mask)
        self.alpha_cell = nn.Parameter(torch.full((d_model,), 0.15))
        self.alpha_ring = nn.Parameter(torch.full((d_model,), 0.10))
        self.alpha_mlp = nn.Parameter(torch.full((d_model,), 0.15))
        self.wb = CayleyWoodburyR4(d_model=d_model, rank=4)

    def _feature_space_v_ring(self, x: torch.Tensor, *, gumbel_temp: float, step_seed: int) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        h = self.n_heads
        m = self.v_ring_slots
        seg_len = max(1, seq_len // m)
        q_proj = safe_unit_norm(self.w_q_ring(x).view(bsz, seq_len, h, 32), dim=-1, eps=1e-6)
        k_proj = safe_unit_norm(self.w_k_ring(x).view(bsz, seq_len, h, 32), dim=-1, eps=1e-6)
        ctrl = torch.sigmoid(self.w_ring_ctrl(x).view(bsz, seq_len, h, 3))
        wg, vg, rg = ctrl[..., 0], ctrl[..., 1], ctrl[..., 2]
        x_h = x.view(bsz, seq_len, h, 32)
        k_slots, v_slots = [], []
        for k_idx in range(m):
            if k_idx == 0:
                t0, t1 = 0, 0
            else:
                t0 = min(k_idx * seg_len, seq_len - 1)
                t1 = min((k_idx + 1) * seg_len - 1, seq_len - 1)
            gw = (wg[:, t0] * vg[:, t1]).unsqueeze(-1)
            v_seg = safe_unit_norm((1.0 - gw) * x_h[:, t0] + gw * x_h[:, t1], dim=-1, eps=1e-6)
            k_slots.append(k_proj[:, t1])
            v_slots.append(v_seg)
        k_ring = torch.stack(k_slots, dim=2)
        v_ring = torch.stack(v_slots, dim=2)
        t_pos = torch.arange(seq_len, device=x.device).unsqueeze(1)
        slot_end = torch.tensor(
            [0 if k_idx == 0 else min((k_idx + 1) * seg_len - 1, seq_len - 1) for k_idx in range(m)],
            device=x.device,
        ).unsqueeze(0)
        causal_ok = slot_end <= t_pos
        scores = torch.einsum("bthd,bhmd->bthm", q_proj.float(), k_ring.float()) * (1.0 / math.sqrt(32.0))
        if gumbel_temp > 0.0:
            scores = scores + float(gumbel_temp) * gumbel_23bit_finite_torch(tuple(scores.shape), device=x.device, seed=step_seed)
        scores = scores.masked_fill(~causal_ok.unsqueeze(0).unsqueeze(2), -1e4)
        idx = scores.argmax(dim=-1)
        oh = F.one_hot(idx, num_classes=m).to(v_ring.dtype).unsqueeze(-1)
        v_sel = safe_unit_norm((oh * v_ring.unsqueeze(1)).sum(dim=-2), dim=-1, eps=1e-12)
        y_mem = v_sel.reshape(bsz, seq_len, d).to(x.dtype)
        mem_feat = self.w_mem_out(y_mem) * rg.unsqueeze(-1).expand(bsz, seq_len, h, 32).reshape(bsz, seq_len, d)
        ga = self.alpha_ring.abs().clamp(max=0.95)
        return safe_unit_norm((1.0 - ga) * x + ga * safe_unit_norm(mem_feat, dim=-1, eps=1e-6), dim=-1, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        *,
        gumbel_temp: float = 0.0,
        step_seed: int = 42,
        wb_alpha: float = 0.25,
        gamma: float = 0.92,
        eta: float = 0.15,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, seq_len, d = x.shape
        h_gen = self._feature_space_v_ring(x, gumbel_temp=gumbel_temp, step_seed=step_seed)
        raw_w = self.w_omega(h_gen).view(bsz, seq_len, d // 4, 3)
        w_su2_l = bounded_cayley_omega(raw_w * self.omega_scale.view(1, 1, d // 4, 1), r_max=8.0).view(bsz, seq_len, self.n_heads, 8, 3)
        p_r = self.m2_rotor(h_gen)
        y_cell_f32, s_end, u_end = chunk32_sfast_v6_fp32_reference(
            h_gen.float(), w_su2_l.float(), p_r.float(), self.w_q_fast.float(), gamma=gamma, eta=eta
        )
        h_cell = safe_unit_norm(self.w_cell_out(y_cell_f32.to(x.dtype)), dim=-1, eps=1e-6)
        x_mid = safe_unit_norm(h_gen + self.alpha_cell.abs() * (h_cell - h_gen), dim=-1, eps=1e-6)
        h_mlp = safe_unit_norm(self.ffn(x_mid), dim=-1, eps=1e-6)
        x_out = safe_unit_norm(x_mid + self.alpha_mlp.abs() * (h_mlp - x_mid), dim=-1, eps=1e-6)
        x_out = self.wb(x_out, wb_alpha)
        return x_out, {"s_end": s_end, "u_end": u_end}


class HoloSphereV6Config(_HfPretrainedConfig):
    model_type = "holosphere_v6"

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 16,
        n_layers: int = 6,
        d_ff: int = 800,
        chunk_size: int = 32,
        v_ring_slots: int = 8,
        byte_conv_kernel: int = 4,
        input_vocab_size: int = INPUT_VOCAB_DEFAULT,
        vocab_size: int = VOCAB_OUT_DEFAULT,
        bos_token_id: int = BOS_ID,
        had_mode: int = 1,
        d16_sign_mask: int = D16_SIGN_MASK_DEFAULT,
        dca_k: int = 2,
        dca_floor: float = DCA_FLOOR_DEFAULT,
        s_eta: float = 0.15,
        wb_rank: int = 4,
        wb_alpha: float = 0.25,
        loopcd_w: float = 0.0,
        goodfire_rms_thresh: float = 8.0,
        scale_name: str = "15M",
        **kwargs: Any,
    ) -> None:
        qc = kwargs.pop("quantization_config", None)
        if isinstance(qc, dict) and "had_mode" in qc:
            had_mode = int(qc.get("had_mode", had_mode))
        self.siliquant_config = qc
        if _HAS_TRANSFORMERS:
            super().__init__(bos_token_id=int(bos_token_id), vocab_size=int(vocab_size), **kwargs)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.d_ff = int(d_ff)
        self.chunk_size = int(chunk_size)
        self.v_ring_slots = int(v_ring_slots)
        self.byte_conv_kernel = int(byte_conv_kernel)
        self.input_vocab_size = int(input_vocab_size)
        self.vocab_size = int(vocab_size)
        self.bos_token_id = int(bos_token_id)
        self.had_mode = int(had_mode)
        self.d16_sign_mask = int(d16_sign_mask)
        self.dca_k = int(dca_k)
        self.dca_floor = float(dca_floor)
        self.s_eta = float(s_eta)
        self.wb_rank = int(wb_rank)
        self.wb_alpha = float(wb_alpha)
        self.loopcd_w = float(loopcd_w)
        self.goodfire_rms_thresh = float(goodfire_rms_thresh)
        self.scale_name = str(scale_name)

    @classmethod
    def from_json(cls, path: Path, *, root: Optional[Path] = None) -> "HoloSphereV6Config":
        raw = _read_regular_bytes_safe(path, root or path.parent, max_bytes=MAX_JSON_BYTES)
        obj = json.loads(raw.decode("utf-8"))
        _require(isinstance(obj, dict), "CONFIG_NOT_OBJECT")
        return cls(**obj)


class HoloSphereV6ForCausalLM(_HfPreTrainedModel):
    """Standalone PyTorch & HuggingFace Transformers AutoModel implementation of SiliSphere-2.0 (HoloSphere-V6 15M)."""

    config_class = HoloSphereV6Config
    base_model_prefix = "holosphere_v6"
    _no_split_modules = ["HoloSphereV6Block"]

    def __init__(self, config: Optional[HoloSphereV6Config] = None) -> None:
        c = config or HoloSphereV6Config()
        if _HAS_TRANSFORMERS:
            super().__init__(c)
        else:
            super().__init__()
            self.config = c
        _require(c.d_model == 512 and c.n_heads == 16 and c.n_layers == 6 and c.d_ff == 800, "UNSUPPORTED_CONFIG_SHAPE")
        self.byte_conv = CausalDepthwiseByteConv(c.d_model, c.byte_conv_kernel)
        self.blocks = nn.ModuleList(
            [
                HoloSphereV6Block(
                    c.d_model,
                    c.n_heads,
                    c.d_ff,
                    v_ring_slots=c.v_ring_slots,
                    had_mode=c.had_mode,
                    d16_sign_mask=c.d16_sign_mask,
                )
                for _ in range(c.n_layers)
            ]
        )
        self.dca_logits = nn.Parameter(torch.zeros((c.n_layers, 4), dtype=torch.float32))
        self.register_buffer("layer_gamma", torch.full((c.n_layers,), 0.92, dtype=torch.float32))
        self.register_buffer("monarch_b1_fp16", torch.zeros((16, 16, 32), dtype=torch.float16))
        self.register_buffer("monarch_b2_fp16", torch.zeros((16, 16, 16), dtype=torch.float16))
        self.register_buffer("monarch_b3_fp16", torch.zeros((16, 16, 16), dtype=torch.float16))
        self.register_buffer("byte_bias_fp16", torch.zeros((c.vocab_size,), dtype=torch.float16))

        self.register_buffer("v6_basis", h2_h256_bent4_basis_table(c.d_model, c.input_vocab_size), persistent=False)
        h256_cpu, fwht_cpu = build_h256_and_fwht_bent4_matrices()
        self.register_buffer("h256_mat", h256_cpu, persistent=False)
        self.register_buffer("fwht_mat", fwht_cpu, persistent=False)
        if _HAS_TRANSFORMERS:
            self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        del module

    def verify_all_a16_syndromes(self, *, strict: bool = True) -> Dict[str, int]:
        n_layers = 0
        n_blocks = 0
        n_errs = 0
        for mod in self.modules():
            if isinstance(mod, A16LinearV6):
                errs = mod.verify_and_cache_weight(strict_zero_syndrome=strict)
                n_layers += 1
                n_blocks += int(mod.a16_packed_i64.numel())
                n_errs += int(errs)
        return {"a16_layers": n_layers, "a16_blocks": n_blocks, "syndrome_errors": n_errs}

    def _compute_dca_weights_table(self) -> List[List[float]]:
        out: List[List[float]] = []
        fl = float(self.config.dca_floor)
        for l_idx in range(self.config.n_layers):
            if l_idx == 0:
                out.append([1.0, 0.0, 0.0, 0.0])
            elif l_idx == 1:
                w2 = dca_floor_weights(self.dca_logits[l_idx], 2, floor=fl).detach().cpu().tolist()
                out.append([float(w2[0]), 0.0, float(w2[1]), 0.0])
            else:
                w4 = dca_floor_weights(self.dca_logits[l_idx], 4, floor=fl).detach().cpu().tolist()
                out.append([float(w4[0]), float(w4[1]), float(w4[2]), float(w4[3])])
        return out

    def _compute_monarch3_logits(self, x: torch.Tensor) -> torch.Tensor:
        xu = safe_unit_norm(x, dim=-1, eps=1e-6).float()
        bsz, seq_len, _ = xu.shape
        z1_lo = F.linear(xu[..., :256], self.h256_mat)
        z1_hi = F.linear(xu[..., 256:], self.h256_mat)
        z1_t = torch.cat((z1_lo, z1_hi), dim=-1).view(bsz, seq_len, 32, 16).transpose(-1, -2).contiguous()
        z2 = torch.einsum("grc,bsgc->bsgr", self.monarch_b1_fp16.float(), z1_t)
        z3 = torch.einsum("grc,bsgc->bsgr", self.monarch_b2_fp16.float(), z2.transpose(-1, -2).contiguous())
        z4 = torch.einsum("grc,bsgc->bsgr", self.monarch_b3_fp16.float(), z3.transpose(-1, -2).contiguous()).reshape(
            bsz, seq_len, 256
        )
        return F.linear(z4, self.fwht_mat) + self.byte_bias_fp16.float()

    def _validate_prompt_batch(self, input_ids: torch.Tensor, *, check_bos: bool = True) -> None:
        _require(input_ids.ndim == 2 and input_ids.shape[0] > 0 and input_ids.shape[1] > 0, "INPUT_IDS_SHAPE_2D")
        if input_ids.numel() > 0:
            lo = int(input_ids.min().item())
            hi = int(input_ids.max().item())
            _require(0 <= lo and hi < self.config.input_vocab_size, f"TOKEN_OOB: [{lo}, {hi}]")
        if check_bos:
            bad = (input_ids[:, 0] != BOS_ID).nonzero(as_tuple=False)
            _require(int(bad.numel()) == 0, f"BOS_CONTRACT_VIOLATION: require input_ids[:, 0] == {BOS_ID}")

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        k_passes: int = 1,
        wb_en: bool = True,
        loopcd_w: Optional[float] = None,
        check_bos: bool = True,
        return_dict: Optional[bool] = None,
        **kwargs: Any,
    ) -> Any:
        del kwargs
        self._validate_prompt_batch(input_ids, check_bos=check_bos)
        _require(k_passes in (1, 2), f"k_passes={k_passes} must be 1 or 2")
        x0 = self.byte_conv(h2_h256_bent4_inject_zero_vram(input_ids, self.config.d_model, basis_cache=self.v6_basis))
        wb_alpha = float(self.config.wb_alpha) if wb_en else 0.0
        eff_lcd = float(self.config.loopcd_w) if loopcd_w is None else float(loopcd_w)
        fl = float(self.config.dca_floor)
        eta = float(self.config.s_eta)

        anchor = x0
        mid_sum = torch.zeros_like(x0)
        prev_1 = x0
        prev_2 = x0

        for l_idx in range(self.config.n_layers - 1):
            if l_idx == 0:
                x_in = x0
            elif l_idx == 1:
                w2 = dca_floor_weights(self.dca_logits[l_idx], 2, floor=fl)
                x_in = safe_unit_norm(w2[0] * anchor + w2[1] * prev_1, dim=-1, eps=1e-6)
            else:
                w4 = dca_floor_weights(self.dca_logits[l_idx], 4, floor=fl)
                x_in = safe_unit_norm(
                    w4[0] * anchor + w4[1] * mid_sum + w4[2] * prev_1 + w4[3] * prev_2,
                    dim=-1,
                    eps=1e-6,
                )
            gamma_l = float(self.layer_gamma[l_idx].item())
            y_l, _ = self.blocks[l_idx](x_in, wb_alpha=wb_alpha, gamma=gamma_l, eta=eta)
            if l_idx >= 2:
                mid_sum = safe_unit_norm(mid_sum + prev_2, dim=-1, eps=1e-6)
            prev_2 = prev_1
            prev_1 = y_l

        # Final layer with 2-DCA k=2 routing
        l_last = self.config.n_layers - 1
        w4_last = dca_floor_weights(self.dca_logits[l_last], 4, floor=fl)
        x_last_in = safe_unit_norm(
            w4_last[0] * anchor + w4_last[1] * mid_sum + w4_last[2] * prev_1 + w4_last[3] * prev_2,
            dim=-1,
            eps=1e-6,
        )
        gamma_last = float(self.layer_gamma[l_last].item())
        h_b, aux = self.blocks[l_last](x_last_in, wb_alpha=wb_alpha, gamma=gamma_last, eta=eta)
        if k_passes == 1:
            x_final = h_b
        else:
            h_r, aux = self.blocks[l_last](h_b, wb_alpha=wb_alpha, gamma=gamma_last, eta=eta)
            x_final = loopcd_hidden_torch(h_b, h_r, eff_lcd, outlier_rms_thresh=self.config.goodfire_rms_thresh)
        logits = self._compute_monarch3_logits(x_final)
        if return_dict is True and _HfCausalLMOutput is not None:
            return _HfCausalLMOutput(logits=logits)
        return logits, aux

    def init_step_state(self, batch_size: int, device: torch.device) -> Dict[str, Any]:
        _require(batch_size > 0, "BATCH_SIZE_POS")
        u_id = torch.zeros((self.config.n_layers, batch_size, self.config.n_heads, 8, 4), dtype=torch.float32, device=device)
        u_id[..., 0] = 1.0
        return {
            "step_pos": 0,
            "conv_ring": torch.zeros((batch_size, self.config.d_model, self.config.byte_conv_kernel), dtype=torch.float32, device=device),
            "k_ring": torch.zeros((self.config.n_layers, batch_size, self.config.n_heads, self.config.v_ring_slots, 32), dtype=torch.float32, device=device),
            "v_ring": torch.zeros((self.config.n_layers, batch_size, self.config.n_heads, self.config.v_ring_slots, 32), dtype=torch.float32, device=device),
            "s_fast": torch.zeros((self.config.n_layers, batch_size, self.config.n_heads, 32, 32), dtype=torch.float32, device=device),
            "u_state": u_id,
        }

    def forward_step(
        self,
        tok_ids: torch.Tensor,
        state: Dict[str, Any],
        *,
        k_passes: int = 1,
        wb_en: bool = True,
        loopcd_w: Optional[float] = None,
    ) -> torch.Tensor:
        _require(tok_ids.ndim == 1 and tok_ids.shape[0] > 0, "TOK_IDS_1D")
        lo = int(tok_ids.min().item())
        hi = int(tok_ids.max().item())
        _require(0 <= lo and hi < self.config.input_vocab_size, f"TOKEN_OOB_STEP: [{lo}, {hi}]")
        pos = int(state["step_pos"])
        if pos == 0:
            bad = (tok_ids != BOS_ID).nonzero(as_tuple=False)
            _require(int(bad.numel()) == 0, f"BOS_CONTRACT_VIOLATION_STEP0: require tok_ids == {BOS_ID}")

        bsz = int(tok_ids.shape[0])
        emb = h2_h256_bent4_inject_zero_vram(tok_ids, self.config.d_model, basis_cache=self.v6_basis)
        conv_ring = state["conv_ring"]
        conv_ring[:, :, pos & 3] = emb
        w_conv = self.byte_conv.conv.weight.squeeze(1).float()
        x_acc = torch.zeros_like(emb)
        for k_idx in range(4):
            src_pos = pos - 3 + k_idx
            if src_pos >= 0:
                x_acc = x_acc + conv_ring[:, :, src_pos & 3] * w_conv[:, k_idx].unsqueeze(0)
        x = safe_unit_norm(x_acc, dim=-1, eps=1e-6)

        wb_alpha = float(self.config.wb_alpha) if wb_en else 0.0
        eff_lcd = float(self.config.loopcd_w) if loopcd_w is None else float(loopcd_w)
        slot_cur = 0 if pos == 0 else min(self.config.v_ring_slots - 1, 1 + (pos >> 5))
        t2 = 0.25 * 0.25
        c_st = (1.0 - t2) / (1.0 + t2)
        s_st = (2.0 * 0.25) / (1.0 + t2)
        fl = float(self.config.dca_floor)
        eta = float(self.config.s_eta)

        anchor = x
        mid_sum = torch.zeros_like(x)
        prev_1 = x
        prev_2 = x

        def _run_block_step(l_idx: int, xin: torch.Tensor) -> torch.Tensor:
            blk = self.blocks[l_idx]
            h = self.config.n_heads
            q_p = safe_unit_norm(blk.w_q_ring(xin).view(bsz, h, 32), dim=-1, eps=1e-6)
            k_p = safe_unit_norm(blk.w_k_ring(xin).view(bsz, h, 32), dim=-1, eps=1e-6)
            ctrl = torch.sigmoid(blk.w_ring_ctrl(xin).view(bsz, h, 3))
            wg, vg, rg = ctrl[..., 0], ctrl[..., 1], ctrl[..., 2]
            xh = xin.view(bsz, h, 32)
            state["k_ring"][l_idx, :, :, slot_cur, :] = k_p
            if pos == 0:
                v_prev = xh
            elif (pos & 31) == 0:
                v_prev = xh
                state["v_ring"][l_idx, :, :, slot_cur, :] = xh
            else:
                v_prev = state["v_ring"][l_idx, :, :, slot_cur, :]
            gw = (wg * vg).unsqueeze(-1)
            v_new = safe_unit_norm((1.0 - gw) * v_prev + gw * xh, dim=-1, eps=1e-6)
            state["v_ring"][l_idx, :, :, slot_cur, :] = v_new

            k_all = state["k_ring"][l_idx]
            v_all = state["v_ring"][l_idx]
            sc = torch.einsum("bhd,bhmd->bhm", q_p.float(), k_all.float()) * (1.0 / math.sqrt(32.0))
            slot_ids = torch.arange(self.config.v_ring_slots, device=xin.device).unsqueeze(0)
            sc = sc.masked_fill((slot_ids > slot_cur).unsqueeze(1), -1e4)
            idx = sc.argmax(dim=-1)
            oh = F.one_hot(idx, num_classes=self.config.v_ring_slots).to(v_all.dtype).unsqueeze(-1)
            v_sel = safe_unit_norm((oh * v_all).sum(dim=-2), dim=-1, eps=1e-12).reshape(bsz, self.config.d_model)
            mproj = blk.w_mem_out(v_sel) * rg.unsqueeze(-1).expand(bsz, h, 32).reshape(bsz, self.config.d_model)
            ga = blk.alpha_ring.abs().clamp(max=0.95)
            h_gen = safe_unit_norm((1.0 - ga) * xin + ga * safe_unit_norm(mproj, dim=-1, eps=1e-6), dim=-1, eps=1e-6)

            raw_w = blk.w_omega(h_gen).view(bsz, h, 8, 3)
            w_su2 = bounded_cayley_omega(raw_w * blk.omega_scale.view(1, h, 8, 1), r_max=8.0)
            dq_l = cayley_su2(w_su2.float())
            u_new = safe_unit_norm(quat_mul(dq_l, state["u_state"][l_idx]), dim=-1, eps=1e-12)
            state["u_state"][l_idx] = u_new
            p_r = blk.m2_rotor(h_gen).view(bsz, h, 8, 4)
            xt = quat_mul(quat_conj(u_new), quat_mul(h_gen.float().view(bsz, h, 8, 4), quat_conj(p_r))).reshape(bsz, h, 32)
            xi32 = h_gen.float().view(bsz, h, 32)
            s_cur = state["s_fast"][l_idx]
            s_pred = torch.einsum("bhrc,bhc->bhr", s_cur, xt)
            z_i = torch.einsum("bhd,hed->bhe", xt, blk.w_q_fast.float()) + s_pred
            proj = (z_i * xi32).sum(dim=-1, keepdim=True)
            v_i = z_i - proj * xi32
            v_inv = torch.rsqrt((v_i * v_i).sum(dim=-1, keepdim=True) + 1e-6)
            y_cell = (c_st * xi32 + s_st * (v_i * v_inv)).reshape(bsz, self.config.d_model)
            err_i = y_cell.view(bsz, h, 32) - s_pred
            gamma_eff = min(float(self.layer_gamma[l_idx].item()), mesanet_gamma_cap(eta))
            state["s_fast"][l_idx] = gamma_eff * s_cur + eta * torch.einsum("bhr,bhc->bhrc", err_i, xt)

            h_cell = safe_unit_norm(blk.w_cell_out(y_cell), dim=-1, eps=1e-6)
            x_mid = safe_unit_norm(h_gen + blk.alpha_cell.abs() * (h_cell - h_gen), dim=-1, eps=1e-6)
            h_mlp = safe_unit_norm(blk.ffn(x_mid), dim=-1, eps=1e-6)
            x_out = safe_unit_norm(x_mid + blk.alpha_mlp.abs() * (h_mlp - x_mid), dim=-1, eps=1e-6)
            return blk.wb(x_out, wb_alpha)

        for l_idx in range(self.config.n_layers - 1):
            if l_idx == 0:
                xin_l = x
            elif l_idx == 1:
                w2 = dca_floor_weights(self.dca_logits[l_idx], 2, floor=fl)
                xin_l = safe_unit_norm(w2[0] * anchor + w2[1] * prev_1, dim=-1, eps=1e-6)
            else:
                w4 = dca_floor_weights(self.dca_logits[l_idx], 4, floor=fl)
                xin_l = safe_unit_norm(
                    w4[0] * anchor + w4[1] * mid_sum + w4[2] * prev_1 + w4[3] * prev_2,
                    dim=-1,
                    eps=1e-6,
                )
            y_l = _run_block_step(l_idx, xin_l)
            if l_idx >= 2:
                mid_sum = safe_unit_norm(mid_sum + prev_2, dim=-1, eps=1e-6)
            prev_2 = prev_1
            prev_1 = y_l

        l_last = self.config.n_layers - 1
        w4_last = dca_floor_weights(self.dca_logits[l_last], 4, floor=fl)
        xin_last = safe_unit_norm(
            w4_last[0] * anchor + w4_last[1] * mid_sum + w4_last[2] * prev_1 + w4_last[3] * prev_2,
            dim=-1,
            eps=1e-6,
        )
        h_b = _run_block_step(l_last, xin_last)
        if k_passes == 1:
            x_final = h_b
        else:
            h_r = _run_block_step(l_last, h_b)
            x_final = loopcd_hidden_torch(h_b, h_r, eff_lcd, outlier_rms_thresh=self.config.goodfire_rms_thresh)
        state["step_pos"] = pos + 1
        return self._compute_monarch3_logits(x_final.unsqueeze(1))[:, 0, :]

    @torch.no_grad()
    def generate(
        self,
        prompt_bytes: bytes,
        max_new_tokens: int = 32,
        *,
        temperature: float = 0.0,
        k_passes: int = 1,
        wb_en: bool = True,
        loopcd_w: Optional[float] = None,
        seed: int = 42,
    ) -> bytes:
        _require(max_new_tokens >= 0, "max_new_tokens >= 0")
        dev = self.byte_conv.conv.weight.device
        seq = [BOS_ID] + list(prompt_bytes)
        state = self.init_step_state(1, dev)
        logits_last = None
        for tok in seq:
            logits_last = self.forward_step(
                torch.tensor([tok], dtype=torch.int32, device=dev),
                state,
                k_passes=k_passes,
                wb_en=wb_en,
                loopcd_w=loopcd_w,
            )
        gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
        out = bytearray()
        for _ in range(max_new_tokens):
            _require(logits_last is not None, "EMPTY_LOGITS")
            if temperature <= 0.0:
                nxt = int(logits_last[0].argmax().item())
            else:
                probs = torch.softmax(logits_last[0].float() / float(temperature), dim=-1).cpu()
                nxt = int(torch.multinomial(probs, 1, generator=gen).item())
            out.append(nxt & 0xFF)
            logits_last = self.forward_step(
                torch.tensor([nxt], dtype=torch.int32, device=dev),
                state,
                k_passes=k_passes,
                wb_en=wb_en,
                loopcd_w=loopcd_w,
            )
        return bytes(out)

    @classmethod
    def from_pretrained_dir(cls, release_dir: Path | str, *, device: str = "cpu") -> "HoloSphereV6ForCausalLM":
        rdir = Path(release_dir)
        cfg = HoloSphereV6Config.from_json(rdir / "config.json", root=rdir)
        st_bytes = _read_regular_bytes_safe(rdir / "model.safetensors", rdir, max_bytes=MAX_WEIGHT_BYTES)
        tensors = safetensors_torch.load(st_bytes)
        model = cls(cfg)
        missing, unexpected = model.load_state_dict(tensors, strict=True)
        _require(not missing and not unexpected, f"STATE_DICT_MISMATCH missing={missing} unexpected={unexpected}")
        model.to(device=device)
        syn = model.verify_all_a16_syndromes(strict=True)
        _require(syn["syndrome_errors"] == 0, f"SYNDROME_NONZERO: {syn}")
        model.eval()
        return model

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Path | str,
        *model_args: Any,
        config: Optional[HoloSphereV6Config] = None,
        device_map: Optional[str] = None,
        **kwargs: Any,
    ) -> "HoloSphereV6ForCausalLM":
        del model_args, config
        dev = "cpu"
        if isinstance(device_map, str) and device_map not in ("auto", "balanced"):
            dev = device_map
        elif "device" in kwargs:
            dev = str(kwargs["device"])
        rdir = Path(pretrained_model_name_or_path)
        if rdir.is_dir():
            return cls.from_pretrained_dir(rdir, device=dev)
        from huggingface_hub import snapshot_download
        snap_dir = Path(snapshot_download(repo_id=str(pretrained_model_name_or_path), local_files_only=bool(kwargs.get("local_files_only", False))))
        return cls.from_pretrained_dir(snap_dir, device=dev)


SiliSphereForCausalLM = HoloSphereV6ForCausalLM


def pack_and_export_slhs_v2(
    model: HoloSphereV6ForCausalLM,
    out_path: Path,
    *,
    wb_alpha: Optional[float] = None,
    loopcd_w: Optional[float] = None,
    layer_packed_a16: Optional[Sequence[Dict[str, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Serialize HoloSphereV6ForCausalLM to bare-metal `.slhs` v2 with SECDED72 + CRC32 + IRIS."""
    cfg = model.config
    wb_a = float(cfg.wb_alpha if wb_alpha is None else wb_alpha)
    lcd_w = float(cfg.loopcd_w if loopcd_w is None else loopcd_w)

    payload_parts: List[bytes] = []
    iris_segs: List[Tuple[int, np.ndarray]] = []
    u32_cursor = 25

    def _add_seg(arr: np.ndarray) -> None:
        nonlocal u32_cursor
        c_arr = np.ascontiguousarray(arr)
        raw = c_arr.tobytes()
        _require(len(raw) % 4 == 0, "SEG_NOT_U32_ALIGNED")
        payload_parts.append(raw)
        iris_segs.append((u32_cursor, c_arr))
        u32_cursor += len(raw) // 4

    conv_w = model.byte_conv.conv.weight.detach().cpu().squeeze(1).float().numpy()
    b1 = model.monarch_b1_fp16.detach().cpu().half().numpy()
    b2 = model.monarch_b2_fp16.detach().cpu().half().numpy()
    b3 = model.monarch_b3_fp16.detach().cpu().half().numpy()
    bias = model.byte_bias_fp16.detach().cpu().half().numpy()
    dca_w = np.asarray(model._compute_dca_weights_table(), dtype=np.float32)
    gam_w = np.asarray(
        [min(float(model.layer_gamma[l].item()), mesanet_gamma_cap(float(cfg.s_eta))) for l in range(cfg.n_layers)],
        dtype=np.float32,
    )

    _add_seg(conv_w.astype(np.float32))
    _add_seg(b1.astype(np.float16))
    _add_seg(b2.astype(np.float16))
    _add_seg(b3.astype(np.float16))
    _add_seg(bias.astype(np.float16))
    _add_seg(dca_w.astype(np.float32))
    _add_seg(gam_w.astype(np.float32))
    n_global_segs = len(iris_segs)

    total_a16_blocks = 0
    for l_idx, blk in enumerate(model.blocks):
        _add_seg(blk.omega_scale.detach().cpu().float().numpy().astype(np.float32))
        _add_seg(blk.w_q_fast.detach().cpu().float().numpy().astype(np.float32))
        _add_seg(blk.alpha_cell.detach().cpu().float().numpy().astype(np.float32))
        _add_seg(blk.alpha_ring.detach().cpu().float().numpy().astype(np.float32))
        _add_seg(blk.alpha_mlp.detach().cpu().float().numpy().astype(np.float32))
        _add_seg(blk.wb.wb_a.detach().cpu().half().numpy().astype(np.float16))
        _add_seg(blk.wb.wb_b.detach().cpu().half().numpy().astype(np.float16))
        _add_seg(blk.m2_rotor.m2_b1_fp16.detach().cpu().half().numpy().astype(np.float16))
        _add_seg(blk.m2_rotor.m2_b2_fp16.detach().cpu().half().numpy().astype(np.float16))

        for name in A16_LAYER_ORDER:
            if layer_packed_a16 is not None:
                pk = layer_packed_a16[l_idx][name]
                w_u64_np = np.ascontiguousarray(pk["w_u64_np"], dtype=np.uint64)
                w_sce_np = np.ascontiguousarray(pk["w_sc_ecc_u32_np"], dtype=np.uint32)
            else:
                sub = blk
                for part in name.split("."):
                    sub = getattr(sub, part)
                w_u64_np = np.ascontiguousarray(sub.a16_packed_i64.detach().cpu().numpy().view(np.uint64), dtype=np.uint64)
                ecc_np = secded72_encode_np(w_u64_np).reshape(w_u64_np.shape[0], w_u64_np.shape[1] // 2, 2)
                sc_u16 = sub.a16_scales_fp16.detach().cpu().half().numpy().view(np.uint16).astype(np.uint32)
                w_sce_np = sc_u16 | (ecc_np[..., 0].astype(np.uint32) << np.uint32(16)) | (
                    ecc_np[..., 1].astype(np.uint32) << np.uint32(24)
                )
            total_a16_blocks += int(w_u64_np.size)
            _add_seg(w_u64_np)
            _add_seg(w_sce_np)

    payload_bytes = b"".join(payload_parts)
    payload_crc = crc32_ieee_py(payload_bytes)
    plen = len(payload_bytes)

    def _f32_u32(val: float) -> int:
        return struct.unpack("<I", struct.pack("<f", float(val)))[0]

    meta25 = [
        SLHS_MAGIC,
        SLHS_VERSION,
        FLAG_SECDED72 | FLAG_WOODBURY,
        cfg.d_model,
        cfg.n_heads,
        cfg.n_layers,
        cfg.d_ff,
        cfg.chunk_size,
        cfg.v_ring_slots,
        cfg.byte_conv_kernel,
        cfg.input_vocab_size,
        cfg.vocab_size,
        BOS_ID,
        cfg.had_mode,
        cfg.wb_rank,
        cfg.n_layers * len(A16_LAYER_ORDER),
        _f32_u32(0.25),
        _f32_u32(float(gam_w[0])),
        _f32_u32(cfg.s_eta),
        _f32_u32(wb_a),
        _f32_u32(lcd_w),
        _f32_u32(cfg.goodfire_rms_thresh),
        payload_crc,
        plen & 0xFFFFFFFF,
        (plen >> 32) & 0xFFFFFFFF,
    ]
    iris_golden_crc32 = compute_slhs_iris_crc32_words(meta25)
    iris_step_fmix32 = compute_slhs_step_device_iris_fmix32(meta25, iris_segs[:n_global_segs])
    iris_full_fmix32 = compute_slhs_step_device_iris_fmix32(meta25, iris_segs)

    header_bytes = struct.pack(
        "<16I6fIIQI f 4I",
        SLHS_MAGIC,
        SLHS_VERSION,
        FLAG_SECDED72 | FLAG_WOODBURY,
        cfg.d_model,
        cfg.n_heads,
        cfg.n_layers,
        cfg.d_ff,
        cfg.chunk_size,
        cfg.v_ring_slots,
        cfg.byte_conv_kernel,
        cfg.input_vocab_size,
        cfg.vocab_size,
        BOS_ID,
        cfg.had_mode,
        cfg.wb_rank,
        cfg.n_layers * len(A16_LAYER_ORDER),
        0.25,
        float(gam_w[0]),
        float(cfg.s_eta),
        wb_a,
        lcd_w,
        float(cfg.goodfire_rms_thresh),
        iris_golden_crc32,
        payload_crc,
        plen,
        int(cfg.d16_sign_mask) & 0xFFFFFFFF,
        float(cfg.dca_floor),
        0,
        0,
        0,
        0,
    )
    _require(len(header_bytes) == 128, f"BAD_HEADER_LEN={len(header_bytes)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    o_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, o_flags, 0o644)
    try:
        mv = memoryview(header_bytes + payload_bytes)
        off = 0
        while off < len(mv):
            off += os.write(fd, mv[off:])
    finally:
        os.close(fd)
    os.replace(tmp_path, out_path)
    slhs_sha = hashlib.sha256(header_bytes + payload_bytes).hexdigest()
    return {
        "slhs_bytes": len(header_bytes) + plen,
        "slhs_sha256": slhs_sha,
        "iris_golden_crc32": iris_golden_crc32,
        "iris_step_device_fmix32": iris_step_fmix32,
        "iris_full_device_fmix32": iris_full_fmix32,
        "total_payload_crc32": payload_crc,
        "total_a16_blocks": total_a16_blocks,
    }
