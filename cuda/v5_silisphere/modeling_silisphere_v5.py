#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone PyTorch & SLHS Wire Format Implementation for SiliSphere (HoloSphere-V5 15M).

Architecture invariants:
  - Zero learned HBM embedding table: analytical H_2 x (H_256 x bent4) over tokens [0, 259]
    (260 pairwise orthogonal vectors in R^512, 0/4 aliases for BOS=256..UNK=259; table-free in CUDA,
    532,480 B analytical FP32 basis cache in Python).
  - CausalDepthwiseByteConv(k=4) normalized onto S^511.
  - 6 UnifiedCellOp layers (54 A_16 layers, supporting Block-H4 and Sloane Had.16.3)
    with Cayley-SU(2) (S^3), FP32 S_fast (16x32x32), V_ring (8 slots), SwiGLU (512->800->512),
    and per-layer 256 B hoisted 8x8 Woodbury rank-4 Cayley adapters on S^511.
  - Optional final-block LoopCD-Hidden extrapolator with Goodfire RMS outlier guard.
  - Zero dense 512x256 output projection in HBM: V5B Monarch-3 CTA-SMEM head
    (33,280 B Monarch-3 FP16 head factors streamed to SMEM + FWHT_256 x bent4).
  - Full 64-bit Hamming(72,64) SECDED + on-device Murmur3-fmix32 (sum, xor) IRIS digest
    (with IEEE CRC-32 .slhs header/payload golden checksums) inside `.slhs` v1.
"""
from __future__ import annotations

from dataclasses import dataclass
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

SLHS_MAGIC = 0x534C4853  # "SLHS"
SLHS_VERSION = 1
FLAG_SECDED72 = 1 << 0
FLAG_WOODBURY = 1 << 1

VOCAB_OUT_DEFAULT = 256
INPUT_VOCAB_DEFAULT = 260
BOS_ID = 256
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
EXPECTED_RECEIPT_SCHEMA = "silisphere.v5.hf_release_receipt.v1"
EXPECTED_ENERGY_STATUS = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"


class SiliSphereModelError(RuntimeError):
    """Fail-closed model loading, syndrome, or wire-format error."""


def _require(cond: bool, msg: str) -> None:
    if cond is not True:
        raise SiliSphereModelError(msg)


def _check_no_symlink_ancestors(path: Path) -> None:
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
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(open_path, os.O_RDONLY | o_nofollow)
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
    """Indexed Murmur3-fmix32 (acc_sum, acc_xor) reduction matching on-device CUDA inject_byteconv4_sm86."""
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


def h2_h256_bent4_basis_table(
    d_model: int = 512,
    input_vocab_size: int = INPUT_VOCAB_DEFAULT,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Zero-parameter deterministic H_2 x (H_256 x bent4) basis vectors [input_vocab_size, d_model]."""
    _require(d_model == 512, f"d_model={d_model} must be 512 for V5 H_2 x H_256")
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


def pack_a16_tensor_torch(w_fp32: torch.Tensor, *, had_mode: int = 0) -> Dict[str, Any]:
    """Vectorized [16, 11, 4] Extended Hamming A_16 + 64-bit Hamming(72,64) SECDED packer.

    had_mode=0: Block-H4 (0.5 * H_4)
    had_mode=1: Sloane Had.16.3 (0.25 * H_{16,3})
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
        h16 = get_sloane_had16_3_matrix(dev)
        w_blk16 = wf.reshape(out_dim, in_dim // 16, 16)
        # Forward rotate rows: (0.25 * H16) @ w_col == w_blk16 @ (0.25 * H16^T)
        u_raw16 = 0.25 * torch.matmul(w_blk16, h16.t())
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
    c_valid = torch.stack(c_list, dim=-1).to(torch.int64)  # [out_dim, in_dim // 16, 16]

    # Pack 16 signed 4-bit nibbles into uint64_t (little-endian nibbles 0..15)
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
    w_deq_cpu, syn_errs = verify_and_dequant_a16(packed_u64_t, scales_fp16_t, had_mode=had_mode, strict_zero_syndrome=True)
    _require(syn_errs == 0, f"PACK_SYNDROME_ERR={syn_errs}")
    w_deq = w_deq_cpu.to(device=dev)
    sqnr_db = 10.0 * math.log10(
        float((wf * wf).sum().item()) / max(1e-24, float(((wf - w_deq) ** 2).sum().item()))
    )
    return {
        "packed_u64_i64": packed_u64_t,  # int64 view for torch/safetensors cleanly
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
    had_mode: int = 0,
    strict_zero_syndrome: bool = True,
) -> Tuple[torch.Tensor, int]:
    """Fail-closed Extended Hamming [16, 11, 4] syndrome verifier + dequantizer (Block-H4 or Sloane Had.16.3)."""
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
        h16 = get_sloane_had16_3_matrix(dev)
        # Dequantize columns: (0.25 * H16^T) @ c_col == c_signed @ (0.25 * H16)
        r_unscaled = 0.25 * torch.matmul(c_signed, h16)
        sc_f32 = scales_fp16.to(torch.float32).repeat_interleave(2, dim=1).unsqueeze(-1)
        w_deq = (r_unscaled * sc_f32).reshape(out_dim, in_dim)
    return w_deq, syn_errors


class A16LinearV5(nn.Module):
    def __init__(self, in_features: int, out_features: int, had_mode: int = 0) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.had_mode = int(had_mode)
        self.register_buffer("a16_packed_i64", torch.zeros((out_features, in_features // 16), dtype=torch.int64))
        self.register_buffer("a16_scales_fp16", torch.ones((out_features, in_features // 32), dtype=torch.float16))
        self._cached_w: Optional[torch.Tensor] = None

    def verify_and_cache_weight(self, *, strict_zero_syndrome: bool = True) -> int:
        w_deq, syn_errs = verify_and_dequant_a16(
            self.a16_packed_i64, self.a16_scales_fp16, had_mode=self.had_mode, strict_zero_syndrome=strict_zero_syndrome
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
            u_mat = torch.cat((b, -a), dim=1)  # [D, 8]
            v_mat = torch.cat((a, b), dim=1)   # [D, 8]
            eye8 = torch.eye(2 * self.rank, device=xf.device, dtype=torch.float32)
            m_mat = eye8 - (0.5 * float(wb_alpha)) * (v_mat.transpose(0, 1) @ u_mat)
            p = xf @ v_mat  # [..., 8]
            c = float(wb_alpha) * torch.linalg.solve(m_mat, p.transpose(-1, -2)).transpose(-1, -2)
            return (xf + (c @ u_mat.transpose(0, 1))).to(x.dtype)


def chunk32_sfast_fp32_reference(
    x_seq: torch.Tensor,
    w_su2: torch.Tensor,
    w_q_fast: torch.Tensor,
    *,
    cayley_t: float = 0.25,
    gamma: float = 0.90,
    eta: float = 0.15,
    eps: float = 1e-6,
    s_init: Optional[torch.Tensor] = None,
    u_init: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, d_model = x_seq.shape
    n_heads = d_model // 32
    dev = x_seq.device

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

    du_all = cayley_su2(w_su2.float())
    u_prefix = su2_prefix_left_action(du_all.reshape(bsz, seq_len, n_heads * 8, 4)).reshape(bsz, seq_len, n_heads, 8, 4)
    u_path = safe_unit_norm(quat_mul(u_prefix, u_cur.unsqueeze(1)), dim=-1, eps=1e-12)
    x_h = x_seq.float().view(bsz, seq_len, n_heads, 8, 4)
    xt_all = quat_mul(quat_conj(u_path), x_h).reshape(bsz, seq_len, n_heads, 32)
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
        s_cur = gamma * s_cur + eta * torch.einsum("bhr,bhc->bhrc", err_i, xt)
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


class HoloSphereV5Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, v_ring_slots: int = 8, had_mode: int = 0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.v_ring_slots = int(v_ring_slots)
        self.w_omega = A16LinearV5(d_model, 3 * (d_model // 4), had_mode=had_mode)
        self.omega_scale = nn.Parameter(torch.full((d_model // 4,), 0.20))
        self.w_q_fast = nn.Parameter(torch.zeros((n_heads, 32, 32), dtype=torch.float32))
        self.w_cell_out = A16LinearV5(d_model, d_model, had_mode=had_mode)
        self.w_q_ring = A16LinearV5(d_model, d_model, had_mode=had_mode)
        self.w_k_ring = A16LinearV5(d_model, d_model, had_mode=had_mode)
        self.w_mem_out = A16LinearV5(d_model, d_model, had_mode=had_mode)
        self.w_ring_ctrl = A16LinearV5(d_model, 3 * n_heads, had_mode=had_mode)

        class _FFN(nn.Module):
            def __init__(self, d: int, df: int, hm: int) -> None:
                super().__init__()
                self.w_gate = A16LinearV5(d, df, had_mode=hm)
                self.w_up = A16LinearV5(d, df, had_mode=hm)
                self.w_down = A16LinearV5(df, d, had_mode=hm)

            def forward(self, xin: torch.Tensor) -> torch.Tensor:
                return self.w_down(F.silu(self.w_gate(xin)) * self.w_up(xin))

        self.ffn = _FFN(d_model, d_ff, had_mode)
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
                t0 = 0
                t1 = 0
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
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, seq_len, d = x.shape
        h_gen = self._feature_space_v_ring(x, gumbel_temp=gumbel_temp, step_seed=step_seed)
        raw_w = self.w_omega(h_gen).view(bsz, seq_len, d // 4, 3)
        w_su2 = bounded_cayley_omega(raw_w * self.omega_scale.view(1, 1, d // 4, 1), r_max=8.0).view(bsz, seq_len, self.n_heads, 8, 3)
        y_cell_f32, s_end, u_end = chunk32_sfast_fp32_reference(h_gen.float(), w_su2.float(), self.w_q_fast.float())
        h_cell = safe_unit_norm(self.w_cell_out(y_cell_f32.to(x.dtype)), dim=-1, eps=1e-6)
        x_mid = safe_unit_norm(h_gen + self.alpha_cell.abs() * (h_cell - h_gen), dim=-1, eps=1e-6)
        h_mlp = safe_unit_norm(self.ffn(x_mid), dim=-1, eps=1e-6)
        x_out = safe_unit_norm(x_mid + self.alpha_mlp.abs() * (h_mlp - x_mid), dim=-1, eps=1e-6)
        x_out = self.wb(x_out, wb_alpha)
        return x_out, {"s_end": s_end, "u_end": u_end}


@dataclass(frozen=True)
class HoloSphereV5Config:
    d_model: int = 512
    n_heads: int = 16
    n_layers: int = 6
    d_ff: int = 800
    chunk_size: int = 32
    v_ring_slots: int = 8
    byte_conv_kernel: int = 4
    input_vocab_size: int = INPUT_VOCAB_DEFAULT
    vocab_size: int = VOCAB_OUT_DEFAULT
    had_mode: int = 0
    wb_rank: int = 4
    wb_alpha: float = 0.25
    loopcd_w: float = 0.0
    goodfire_rms_thresh: float = 8.0
    scale_name: str = "15M"

    @classmethod
    def from_json(cls, path: Path, *, root: Optional[Path] = None) -> "HoloSphereV5Config":
        raw_bytes = _read_regular_bytes_safe(path, root if root is not None else path.parent, max_bytes=MAX_JSON_BYTES)
        raw = json.loads(raw_bytes.decode("utf-8"))
        qcfg = raw.get("quantization_config", {})
        return cls(
            d_model=int(raw["d_model"]),
            n_heads=int(raw["n_heads"]),
            n_layers=int(raw["n_layers"]),
            d_ff=int(raw["d_ff"]),
            chunk_size=int(raw.get("chunk_size", 32)),
            v_ring_slots=int(raw.get("v_ring_slots", 8)),
            byte_conv_kernel=int(raw.get("byte_conv_kernel", 4)),
            input_vocab_size=int(raw.get("input_vocab_size", INPUT_VOCAB_DEFAULT)),
            vocab_size=int(raw.get("vocab_size", VOCAB_OUT_DEFAULT)),
            had_mode=int(qcfg.get("had_mode", raw.get("had_mode", 0))),
            wb_rank=int(raw.get("wb_rank", 4)),
            wb_alpha=float(raw.get("wb_alpha", 0.25)),
            loopcd_w=float(raw.get("loopcd_w", 0.0)),
            goodfire_rms_thresh=float(raw.get("goodfire_rms_thresh", 8.0)),
            scale_name=str(raw.get("scale_name", "15M")),
        )


SiliSphereConfig = HoloSphereV5Config


class HoloSphereV5ForCausalLM(nn.Module):
    """Zero-Learned-HBM-Vocab HoloSphere-V5 (SiliSphere) Causal Byte Language Model."""

    def __init__(self, config: HoloSphereV5Config) -> None:
        super().__init__()
        self.config = config
        self.byte_conv = CausalDepthwiseByteConv(config.d_model, kernel_size=config.byte_conv_kernel)
        self.blocks = nn.ModuleList([
            HoloSphereV5Block(config.d_model, config.n_heads, config.d_ff, v_ring_slots=config.v_ring_slots, had_mode=config.had_mode)
            for _ in range(config.n_layers)
        ])
        self.register_buffer("monarch_b1_fp16", torch.zeros((16, 16, 32), dtype=torch.float16))
        self.register_buffer("monarch_b2_fp16", torch.eye(16, dtype=torch.float16).unsqueeze(0).repeat(16, 1, 1).contiguous())
        self.register_buffer("monarch_b3_fp16", torch.eye(16, dtype=torch.float16).unsqueeze(0).repeat(16, 1, 1).contiguous())
        self.register_buffer("byte_bias_fp16", torch.zeros((VOCAB_OUT_DEFAULT,), dtype=torch.float16))
        h256, fwht = build_h256_and_fwht_bent4_matrices()
        self.register_buffer("h256_mat", h256, persistent=False)
        self.register_buffer("fwht_mat", fwht, persistent=False)
        self.register_buffer("v5_basis", h2_h256_bent4_basis_table(config.d_model, config.input_vocab_size), persistent=False)

    def verify_all_a16_syndromes(self, *, strict: bool = True) -> Dict[str, int]:
        total_layers = 0
        total_blocks = 0
        total_errors = 0
        for mod in self.modules():
            if isinstance(mod, A16LinearV5):
                errs = mod.verify_and_cache_weight(strict_zero_syndrome=strict)
                total_layers += 1
                total_blocks += int(mod.a16_packed_i64.numel())
                total_errors += int(errs)
        return {"a16_layers": total_layers, "total_a16_blocks": total_blocks, "syndrome_errors": total_errors}

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, *, device: str = "cpu", strict_syndrome: bool = True) -> "HoloSphereV5ForCausalLM":
        root = Path(model_dir)
        cfg = HoloSphereV5Config.from_json(root / "config.json", root=root)
        model = cls(cfg)
        st_bytes = _read_regular_bytes_safe(root / "model.safetensors", root, max_bytes=MAX_WEIGHT_BYTES)
        state = safetensors_torch.load(st_bytes)
        missing, unexpected = model.load_state_dict(state, strict=True)
        _require(len(missing) == 0 and len(unexpected) == 0, f"State mismatch missing={missing} unexpected={unexpected}")
        model.to(device=device)
        model.verify_all_a16_syndromes(strict=strict_syndrome)
        model.eval()
        return model

    def monarch3_head(self, x_unit: torch.Tensor) -> torch.Tensor:
        bsz, sq, _ = x_unit.shape
        xf = x_unit.float()
        z1_lo = F.linear(xf[..., :256], self.h256_mat)
        z1_hi = F.linear(xf[..., 256:], self.h256_mat)
        z1 = torch.cat((z1_lo, z1_hi), dim=-1)  # [B, S, 512]
        z1_t = z1.view(bsz, sq, 32, 16).transpose(-1, -2).contiguous()  # [B, S, 16, 32]
        z2 = torch.einsum("grc,bsgc->bsgr", self.monarch_b1_fp16.float(), z1_t)
        z3 = torch.einsum("grc,bsgc->bsgr", self.monarch_b2_fp16.float(), z2.transpose(-1, -2).contiguous())
        z4 = torch.einsum("grc,bsgc->bsgr", self.monarch_b3_fp16.float(), z3.transpose(-1, -2).contiguous()).reshape(bsz, sq, 256)
        return F.linear(z4, self.fwht_mat) + self.byte_bias_fp16.float()

    def forward(
        self,
        byte_ids: torch.Tensor,
        *,
        gumbel_temp: float = 0.0,
        step_seed: int = 42,
        k_passes: int = 1,
        wb_en: bool = True,
        loopcd_w: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        _require(byte_ids.ndim == 2 and byte_ids.shape[1] >= 1, f"Expected [B, S>=1] byte_ids, got {tuple(byte_ids.shape)}")
        _require(bool((byte_ids[:, 0] == BOS_ID).all().item()), f"BOS_CONTRACT_VIOLATION: expected {BOS_ID} at position 0 across all batch rows")
        x = self.byte_conv(
            h2_h256_bent4_inject_zero_vram(
                byte_ids, self.config.d_model, input_vocab_size=self.config.input_vocab_size, basis_cache=self.v5_basis
            )
        )
        wb_a = float(self.config.wb_alpha) if wb_en else 0.0
        aux: Dict[str, torch.Tensor] = {}
        n_blk = len(self.blocks)
        for i in range(n_blk - 1):
            x, _ = self.blocks[i](x, gumbel_temp=gumbel_temp, step_seed=step_seed + i * 31, wb_alpha=wb_a)
        h_b, aux = self.blocks[-1](x, gumbel_temp=gumbel_temp, step_seed=step_seed + (n_blk - 1) * 31, wb_alpha=wb_a)
        if k_passes >= 2:
            h_r, aux = self.blocks[-1](h_b, gumbel_temp=gumbel_temp, step_seed=step_seed + n_blk * 31, wb_alpha=wb_a)
            om = float(self.config.loopcd_w if loopcd_w is None else loopcd_w)
            x_out = loopcd_hidden_torch(h_b, h_r, om, self.config.goodfire_rms_thresh)
        else:
            x_out = h_b
        return self.monarch3_head(safe_unit_norm(x_out, dim=-1, eps=1e-6)), aux

    @torch.no_grad()
    def init_step_state(self, batch_size: int, device: torch.device) -> Dict[str, Any]:
        nl, nh, dm = self.config.n_layers, self.config.n_heads, self.config.d_model
        u_st = torch.zeros((nl, batch_size, nh, 8, 4), dtype=torch.float32, device=device)
        u_st[..., 0] = 1.0
        return {
            "t_pos": 0,
            "conv_ring": torch.zeros((batch_size, 4, dm), dtype=torch.float32, device=device),
            "s_fast": torch.zeros((nl, batch_size, nh, 32, 32), dtype=torch.float32, device=device),
            "u_state": u_st,
            "k_ring": torch.zeros((nl, batch_size, nh, self.config.v_ring_slots, 32), dtype=torch.float32, device=device),
            "v_ring": torch.zeros((nl, batch_size, nh, self.config.v_ring_slots, 32), dtype=torch.float32, device=device),
        }

    @torch.no_grad()
    def forward_step(
        self,
        tok_ids: torch.Tensor,  # [B]
        state: Dict[str, Any],
        *,
        k_passes: int = 1,
        wb_en: bool = True,
        loopcd_w: Optional[float] = None,
    ) -> torch.Tensor:
        """Exact token-by-token autoregressive step mirroring bare-metal sm_86 CUDA kernels."""
        _require(tok_ids.ndim == 1 and tok_ids.shape[0] >= 1, f"Expected [B>=1] tok_ids, got {tuple(tok_ids.shape)}")
        bsz = int(tok_ids.shape[0])
        dev = tok_ids.device
        t_pos = int(state["t_pos"])
        if t_pos == 0:
            _require(bool((tok_ids == BOS_ID).all().item()), f"BOS_CONTRACT_VIOLATION: expected {BOS_ID} at t_pos=0 across all batch rows")
        emb = h2_h256_bent4_inject_zero_vram(
            tok_ids, self.config.d_model, input_vocab_size=self.config.input_vocab_size, basis_cache=self.v5_basis
        ).float()
        state["conv_ring"][:, t_pos & 3] = emb
        conv_w = self.byte_conv.conv.weight.squeeze(1).float()  # [512, 4]
        c_out = torch.zeros((bsz, self.config.d_model), dtype=torch.float32, device=dev)
        for tap in range(4):
            age = 3 - tap
            if t_pos >= age:
                c_out = c_out + state["conv_ring"][:, (t_pos - age) & 3] * conv_w[:, tap].unsqueeze(0)
        x = safe_unit_norm(c_out, dim=-1, eps=1e-6)

        c_st = 15.0 / 17.0
        s_st = 8.0 / 17.0
        inv_s32 = 1.0 / math.sqrt(32.0)
        wb_a = float(self.config.wb_alpha) if wb_en else 0.0
        n_heads = self.config.n_heads

        def _run_layer_step(l_i: int, x_in: torch.Tensor) -> torch.Tensor:
            blk = self.blocks[l_i]
            q = safe_unit_norm(blk.w_q_ring(x_in).view(bsz, n_heads, 32), dim=-1, eps=1e-6)
            k = safe_unit_norm(blk.w_k_ring(x_in).view(bsz, n_heads, 32), dim=-1, eps=1e-6)
            ctrl = torch.sigmoid(blk.w_ring_ctrl(x_in).view(bsz, n_heads, 3))
            slot = (t_pos >> 5) & 7
            xh = x_in.view(bsz, n_heads, 32)
            if t_pos == 0 or (t_pos & 31) == 0:
                state["k_ring"][l_i, :, :, slot] = k
                prev_v = xh if t_pos == 0 else state["v_ring"][l_i, :, :, slot]
                gw = (ctrl[:, :, 0] * ctrl[:, :, 1]).unsqueeze(-1)
                vn = (1.0 - gw) * prev_v + gw * xh
                state["v_ring"][l_i, :, :, slot] = safe_unit_norm(vn, dim=-1, eps=1e-6)
            n_val = min(self.config.v_ring_slots, (t_pos >> 5) + 1)
            sc = torch.einsum("bhd,bhmd->bhm", q, state["k_ring"][l_i, :, :, :n_val]) * inv_s32
            best = sc.argmax(dim=-1)
            ymem = torch.gather(state["v_ring"][l_i], 2, best.unsqueeze(-1).unsqueeze(-1).expand(bsz, n_heads, 1, 32)).squeeze(2).reshape(bsz, self.config.d_model)
            mf = blk.w_mem_out(ymem) * ctrl[:, :, 2].unsqueeze(-1).expand(bsz, n_heads, 32).reshape(bsz, self.config.d_model)
            ga = blk.alpha_ring.abs().clamp(max=0.95)
            h_gen = safe_unit_norm((1.0 - ga) * x_in + ga * safe_unit_norm(mf, dim=-1, eps=1e-6), dim=-1, eps=1e-6)

            rw = blk.w_omega(h_gen).view(bsz, n_heads * 8, 3) * blk.omega_scale.view(1, n_heads * 8, 1)
            w_cl = bounded_cayley_omega(rw, r_max=8.0).view(bsz, n_heads, 8, 3)
            dq = cayley_su2(w_cl)
            u_cur = safe_unit_norm(quat_mul(dq, state["u_state"][l_i]), dim=-1, eps=1e-12)
            state["u_state"][l_i] = u_cur
            xt = quat_mul(quat_conj(u_cur), h_gen.view(bsz, n_heads, 8, 4)).reshape(bsz, n_heads, 32)
            z_slow = torch.einsum("hed,bhd->bhe", blk.w_q_fast.float(), xt)
            s_pred = torch.einsum("bhrc,bhc->bhr", state["s_fast"][l_i], xt)
            z_tot = z_slow + s_pred
            hgh = h_gen.view(bsz, n_heads, 32)
            v = z_tot - (z_tot * hgh).sum(dim=-1, keepdim=True) * hgh
            v_inv = torch.rsqrt((v * v).sum(dim=-1, keepdim=True) + 1e-6)
            y_cell = c_st * hgh + s_st * (v * v_inv)
            state["s_fast"][l_i] = 0.90 * state["s_fast"][l_i] + 0.15 * (y_cell - s_pred).unsqueeze(-1) * xt.unsqueeze(-2)

            hc = safe_unit_norm(blk.w_cell_out(y_cell.reshape(bsz, self.config.d_model)), dim=-1, eps=1e-6)
            x_mid = safe_unit_norm(h_gen + blk.alpha_cell.abs() * (hc - h_gen), dim=-1, eps=1e-6)
            hm = safe_unit_norm(blk.ffn(x_mid), dim=-1, eps=1e-6)
            x_res = safe_unit_norm(x_mid + blk.alpha_mlp.abs() * (hm - x_mid), dim=-1, eps=1e-6)
            return blk.wb(x_res, wb_a)

        for l_i in range(self.config.n_layers - 1):
            x = _run_layer_step(l_i, x)
        h_b = _run_layer_step(self.config.n_layers - 1, x)
        if k_passes >= 2:
            h_r = _run_layer_step(self.config.n_layers - 1, h_b)
            om = float(self.config.loopcd_w if loopcd_w is None else loopcd_w)
            x_fin = loopcd_hidden_torch(h_b, h_r, om, self.config.goodfire_rms_thresh)
        else:
            x_fin = h_b
        state["t_pos"] = t_pos + 1
        return self.monarch3_head(x_fin.unsqueeze(1)).squeeze(1)

    @torch.no_grad()
    def generate_bytes(self, prompt: bytes, *, max_new_bytes: int = 24, temperature: float = 0.0, seed: int = 42) -> bytes:
        dev = self.byte_bias_fp16.device
        st = self.init_step_state(1, dev)
        ids = [BOS_ID] + list(prompt)
        last_lg = None
        for tok in ids:
            last_lg = self.forward_step(torch.tensor([tok], dtype=torch.int32, device=dev), st, k_passes=1, wb_en=True)
        out_b: List[int] = []
        for s in range(max_new_bytes):
            _require(last_lg is not None, "EMPTY_GEN_LOGITS")
            v = last_lg[0].float()
            if temperature > 0.0:
                g = gumbel_23bit_finite_torch((VOCAB_OUT_DEFAULT,), device=dev, seed=seed + 1009 * (s + 1))
                nxt = int((v / float(temperature) + g).argmax(dim=-1).item())
            else:
                nxt = int(v.argmax(dim=-1).item())
            out_b.append(nxt)
            last_lg = self.forward_step(torch.tensor([nxt], dtype=torch.int32, device=dev), st, k_passes=1, wb_en=True)
        return bytes(out_b)


SiliSphereForCausalLM = HoloSphereV5ForCausalLM


def serialize_slhs_v1(
    *,
    out_path: Path,
    config: HoloSphereV5Config,
    conv_w_f32: torch.Tensor,
    monarch_b1_f16: torch.Tensor,
    monarch_b2_f16: torch.Tensor,
    monarch_b3_f16: torch.Tensor,
    byte_bias_f16: torch.Tensor,
    layer_scalars: Sequence[Dict[str, torch.Tensor]],
    layer_packed_a16: Sequence[Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Serialize quantized V5 model into binary .slhs v1 with 64-bit Hamming(72,64) SECDED + IRIS."""
    conv_arr = np.ascontiguousarray(conv_w_f32.detach().cpu().squeeze(1).numpy(), dtype=np.float32)
    b1_arr = np.ascontiguousarray(monarch_b1_f16.detach().cpu().half().numpy(), dtype=np.float16)
    b2_arr = np.ascontiguousarray(monarch_b2_f16.detach().cpu().half().numpy(), dtype=np.float16)
    b3_arr = np.ascontiguousarray(monarch_b3_f16.detach().cpu().half().numpy(), dtype=np.float16)
    bias_arr = np.ascontiguousarray(byte_bias_f16.detach().cpu().half().numpy(), dtype=np.float16)
    parts: List[bytes] = [
        conv_arr.tobytes(),
        b1_arr.tobytes(),
        b2_arr.tobytes(),
        b3_arr.tobytes(),
        bias_arr.tobytes(),
    ]
    for l_idx in range(config.n_layers):
        ls = layer_scalars[l_idx]
        for key in ("omega_scale", "w_q_fast", "alpha_cell", "alpha_ring", "alpha_mlp", "wb.wb_a", "wb.wb_b"):
            parts.append(np.ascontiguousarray(ls[key].detach().cpu().numpy(), dtype=np.float32).tobytes())
        lp = layer_packed_a16[l_idx]
        for nm in A16_LAYER_ORDER:
            parts.append(np.ascontiguousarray(lp[nm]["w_u64_np"], dtype=np.uint64).tobytes())
            parts.append(np.ascontiguousarray(lp[nm]["w_sc_ecc_u32_np"], dtype=np.uint32).tobytes())

    payload = b"".join(parts)
    payload_crc = crc32_ieee_py(payload)
    payload_len = len(payload)
    float_bits = struct.unpack(
        "<6I",
        struct.pack("<6f", 0.25, 0.90, 0.15, float(config.wb_alpha), float(config.loopcd_w), float(config.goodfire_rms_thresh)),
    )
    meta25 = [
        SLHS_MAGIC, SLHS_VERSION, FLAG_SECDED72 | FLAG_WOODBURY, config.d_model,
        config.n_heads, config.n_layers, config.d_ff, config.chunk_size,
        config.v_ring_slots, config.byte_conv_kernel, config.input_vocab_size, config.vocab_size,
        BOS_ID, config.had_mode, config.wb_rank, len(A16_LAYER_ORDER),
        *float_bits,
        payload_crc,
        payload_len & 0xFFFFFFFF,
        (payload_len >> 32) & 0xFFFFFFFF,
    ]
    iris_crc = compute_slhs_iris_crc32_words(meta25)
    step_iris_fmix32 = compute_slhs_step_device_iris_fmix32(
        meta25,
        ((25, conv_arr), (2073, b1_arr), (6169, b2_arr), (8217, b3_arr), (10265, bias_arr)),
    )
    header = struct.pack(
        "<16I6f2IQ6I",
        *meta25[:16],
        0.25, 0.90, 0.15, float(config.wb_alpha), float(config.loopcd_w), float(config.goodfire_rms_thresh),
        iris_crc, payload_crc, payload_len,
        0, 0, 0, 0, 0, 0,
    )
    _require(len(header) == 128, f"Header size {len(header)} != 128")
    blob = header + payload
    tmp = out_path.with_suffix(".slhs.tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, out_path)
    os.chmod(out_path, 0o644)
    return {
        "slhs_path": str(out_path.name),
        "slhs_bytes": len(blob),
        "slhs_sha256": hashlib.sha256(blob).hexdigest(),
        "iris_golden_crc32": iris_crc,
        "iris_step_device_fmix32": step_iris_fmix32,
        "payload_crc32": payload_crc,
    }
