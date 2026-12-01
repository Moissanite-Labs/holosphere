#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone End-to-End Verification & Generation CLI for SiliSphere-2.0 (HoloSphere-V6 15M)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import time
from typing import Any, Dict, List, Tuple
import zlib

_HERE = Path(__file__).resolve().parent
_SLHS_MAGIC = 0x534C4853
_SLHS_VERSION = 2
_SLHS_FLAGS_EXPECTED = 3
_MAX_JSON_BYTES = 8 * 1024 * 1024
_MAX_WEIGHT_BYTES = 128 * 1024 * 1024
_EXPECTED_RECEIPT_SCHEMA = "silisphere.v6.hf_release_receipt.v1"
_EXPECTED_ENERGY_STATUS = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
_EXPECTED_GATE_KEYS = frozenset({
    "quality_and_domain_anchor",
    "parity_secded_iris_and_sass",
    "woodbury_and_b16_imma_speedup",
    "throughput_memory_and_100hz_nvml",
    "hygiene_and_staging_parity",
})
_CORE_REQUIRED_GATES = (
    "quality_and_domain_anchor",
    "parity_secded_iris_and_sass",
    "woodbury_and_b16_imma_speedup",
    "hygiene_and_staging_parity",
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX8_RE = re.compile(r"^0x[0-9a-f]{8}$")
_LAYER_OUT_DIMS = (512, 512, 48, 512, 384, 512, 800, 800, 512)
_LAYER_IN_DIMS = (512, 512, 512, 512, 512, 512, 512, 512, 800)


def _expected_slhs_payload_bytes() -> int:
    global_b = (512 * 4 * 4) + (16 * 16 * 32 * 2) + (16 * 16 * 16 * 2) * 2 + (256 * 2) + (6 * 4 * 4) + (6 * 4)
    a16_b = sum(o * (i // 16) * 8 + o * (i // 32) * 4 for o, i in zip(_LAYER_OUT_DIMS, _LAYER_IN_DIMS))
    layer_b = (128 * 4) + (16 * 32 * 32 * 4) + (3 * 512 * 4) + (2 * 512 * 4 * 2) + (16 * 16 * 32 * 2) + (16 * 16 * 16 * 2) + a16_b
    return global_b + 6 * layer_b


class SiliSphereVerifyPreloadError(RuntimeError):
    """Fail-closed pure-stdlib verification error raised before loading model weights."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _require_pre(cond: bool, code: str, msg: str) -> None:
    if cond is not True:
        raise SiliSphereVerifyPreloadError(code, msg)


def _logical_abs_path_pre(path: Path) -> Path:
    _require_pre(".." not in path.parts, "DOTDOT_PATH_FORBIDDEN", str(path))
    if path.is_absolute():
        return path
    pwd_env = os.environ.get("PWD", "")
    cwd = Path.cwd()
    base = cwd
    if pwd_env and pwd_env.startswith("/") and ".." not in Path(pwd_env).parts:
        try:
            if os.path.samefile(pwd_env, cwd):
                base = Path(pwd_env)
        except OSError:
            base = cwd
    for part in path.parts:
        if part and part != ".":
            base = base / part
    return base


def _check_no_symlink_ancestors_pre(path: Path, *, check_self: bool = False) -> Path:
    abs_p = _logical_abs_path_pre(path)
    chain = list(reversed(abs_p.parents))
    if check_self:
        chain.append(abs_p)
    o_dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    for anc in chain:
        try:
            st = os.lstat(anc)
        except OSError as exc:
            raise SiliSphereVerifyPreloadError("MISSING_ANCESTOR", f"{anc.name}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise SiliSphereVerifyPreloadError("SYMLINK_ANCESTOR_FORBIDDEN", anc.name or "/")
        if str(anc) != "/":
            try:
                dfd = os.open(anc, o_dir_flags)
                os.close(dfd)
            except OSError as exc:
                raise SiliSphereVerifyPreloadError("ANCESTOR_NOT_SAFE_DIR", f"{anc.name}: {exc}") from exc
    return abs_p


def _open_regular_safe(path: Path, release_dir: Path, *, max_bytes: int) -> Tuple[int, os.stat_result]:
    abs_p = _check_no_symlink_ancestors_pre(path, check_self=False)
    try:
        st = os.lstat(abs_p)
    except OSError as exc:
        raise SiliSphereVerifyPreloadError("MISSING_FILE", f"{path.name}: {exc}") from exc
    _require_pre(not stat.S_ISLNK(st.st_mode), "SYMLINK_FORBIDDEN", path.name)
    _require_pre(stat.S_ISREG(st.st_mode), "NOT_REGULAR_FILE", path.name)
    _require_pre(st.st_size <= max_bytes, "FILE_TOO_LARGE", f"{path.name}: {st.st_size} > {max_bytes}")
    try:
        fd = os.open(abs_p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise SiliSphereVerifyPreloadError("OPEN_REGULAR_FAILED", f"{path.name}: {exc}") from exc
    try:
        fst = os.fstat(fd)
        _require_pre(stat.S_ISREG(fst.st_mode), "NOT_REGULAR_FD", path.name)
        _require_pre(fst.st_dev == st.st_dev and fst.st_ino == st.st_ino, "TOCTOU_STAT_MISMATCH", path.name)
        _require_pre(fst.st_size <= max_bytes, "FILE_TOO_LARGE_FD", f"{path.name}: {fst.st_size} > {max_bytes}")
        _require_pre(release_dir.is_dir() and not release_dir.is_symlink(), "BAD_RELEASE_DIR", release_dir.name)
    except Exception:
        os.close(fd)
        raise
    return fd, fst


def _read_regular_bytes_pre(path: Path, release_dir: Path, *, max_bytes: int) -> bytes:
    fd, _ = _open_regular_safe(path, release_dir, max_bytes=max_bytes)
    try:
        chunks: List[bytes] = []
        tot = 0
        while True:
            blk = os.read(fd, 1 << 20)
            if not blk:
                break
            tot += len(blk)
            _require_pre(tot <= max_bytes, "FILE_SIZE_GREW", path.name)
            chunks.append(blk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _sha256_and_crc32_regular_file(path: Path, release_dir: Path, *, max_bytes: int) -> Tuple[str, int, bytes]:
    fd, fst = _open_regular_safe(path, release_dir, max_bytes=max_bytes)
    try:
        h = hashlib.sha256()
        head_chunks: List[bytes] = []
        head_len = 0
        payload_crc = 0
        tot = 0
        while True:
            blk = os.read(fd, 1 << 20)
            if not blk:
                break
            tot += len(blk)
            _require_pre(tot <= max_bytes, "FILE_SIZE_GREW", path.name)
            h.update(blk)
            if head_len < 128:
                need = 128 - head_len
                head_chunks.append(blk[:need])
                rem = blk[need:]
                head_len += len(head_chunks[-1])
                if rem:
                    payload_crc = zlib.crc32(rem, payload_crc) & 0xFFFFFFFF
            else:
                payload_crc = zlib.crc32(blk, payload_crc) & 0xFFFFFFFF
        _require_pre(tot == fst.st_size, "FILE_SIZE_CHANGED", path.name)
        return h.hexdigest(), payload_crc, b"".join(head_chunks)
    finally:
        os.close(fd)


def _load_json_strict_pre(path: Path, release_dir: Path) -> Dict[str, Any]:
    raw = _read_regular_bytes_pre(path, release_dir, max_bytes=_MAX_JSON_BYTES)

    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise SiliSphereVerifyPreloadError("JSON_DUP_KEY", f"{path.name}: {k}")
            out[k] = v
        return out

    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup)
    _require_pre(isinstance(obj, dict), "JSON_NOT_OBJECT", path.name)
    return obj


def verify_release_bundle_preload(release_dir: Path, *, allow_partial_gates: bool = False) -> Dict[str, Any]:
    """Verify config.json, receipts, SHA256SUMS, and .slhs v2 header/CRC-32 before torch."""
    abs_dir = _check_no_symlink_ancestors_pre(release_dir, check_self=True)
    cfg = _load_json_strict_pre(abs_dir / "config.json", abs_dir)
    rcpt = _load_json_strict_pre(abs_dir / "verification_receipt.json", abs_dir)
    _require_pre(rcpt.get("schema") == _EXPECTED_RECEIPT_SCHEMA, "BAD_RECEIPT_SCHEMA", str(rcpt.get("schema")))
    overall_pass = rcpt.get("overall_pass")
    status = rcpt.get("status")
    _require_pre(type(overall_pass) is bool, "RECEIPT_OVERALL_PASS_TYPE", str(overall_pass))
    _require_pre(status in ("PASS", "FAIL"), "RECEIPT_STATUS_INVALID", str(status))
    _require_pre(rcpt.get("energy_power_status") == _EXPECTED_ENERGY_STATUS, "BAD_ENERGY_TAG", "energy_power_status")
    gates = rcpt.get("gates")
    _require_pre(
        isinstance(gates, dict) and set(gates.keys()) == _EXPECTED_GATE_KEYS and all(type(v) is bool for v in gates.values()),
        "INVALID_RECEIPT_GATES",
        str(gates),
    )
    _require_pre((status == "PASS") == (overall_pass is True) == all(gates.values()), "RECEIPT_STATUS_GATE_INCONSISTENT", f"status={status} overall_pass={overall_pass}")
    if not allow_partial_gates:
        _require_pre(
            status == "PASS" and overall_pass is True,
            "RECEIPT_STATUS_FAIL",
            f"status={status} overall_pass={overall_pass}; pass --allow-partial-gates to verify partial-gate checkpoints",
        )
    for req_gate in _CORE_REQUIRED_GATES:
        _require_pre(gates.get(req_gate) is True, "RECEIPT_GATE_FALSE", req_gate)

    sums_raw = _read_regular_bytes_pre(abs_dir / "SHA256SUMS", abs_dir, max_bytes=_MAX_JSON_BYTES).decode("utf-8")
    sums_map: Dict[str, str] = {}
    for line in sums_raw.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        _require_pre(len(parts) == 2 and bool(_HEX64_RE.match(parts[0])), "BAD_SHA256SUMS_LINE", s)
        fname = parts[1].lstrip("*").removeprefix("./")
        _require_pre(
            bool(fname)
            and "\x00" not in fname
            and "\\" not in fname
            and "/" not in fname
            and fname not in (".", "..")
            and not Path(fname).is_absolute(),
            "BAD_SHA256SUMS_FILENAME",
            fname,
        )
        _require_pre(fname not in sums_map, "DUP_SHA256SUMS_ENTRY", fname)
        sums_map[fname] = parts[0].lower()

    for req_name in ("config.json", "LICENSE", "README.md", "model.safetensors", "silisphere_v2_15m.slhs"):
        _require_pre(req_name in sums_map, "MISSING_IN_SHA256SUMS", req_name)

    for fname, exp_sha in sorted(sums_map.items()):
        fp = abs_dir / fname
        actual_sha, _, _ = _sha256_and_crc32_regular_file(fp, abs_dir, max_bytes=_MAX_WEIGHT_BYTES)
        _require_pre(actual_sha == exp_sha, "SHA256_MISMATCH", f"{fname}: {actual_sha} != {exp_sha}")

    slhs_path = abs_dir / "silisphere_v2_15m.slhs"
    slhs_fd, slhs_fst = _open_regular_safe(slhs_path, abs_dir, max_bytes=_MAX_WEIGHT_BYTES)
    os.close(slhs_fd)
    slhs_sha, payload_crc, hdr_bytes = _sha256_and_crc32_regular_file(slhs_path, abs_dir, max_bytes=_MAX_WEIGHT_BYTES)
    _require_pre(len(hdr_bytes) == 128, "BAD_SLHS_HDR_LEN", str(len(hdr_bytes)))
    fields = struct.unpack("<16I6fIIQI f 4I", hdr_bytes)
    (
        magic, version, flags, d_model, n_heads, n_layers, d_ff,
        chunk_size, v_ring_slots, byte_conv_kernel, input_vocab_size, vocab_size,
        bos_token_id, had_mode, wb_rank, n_a16_tensors,
    ) = fields[:16]
    cayley_t, s_gamma, s_eta, wb_alpha, loopcd_w, goodfire_rms_thresh = fields[16:22]
    iris_golden_crc32, total_payload_crc32, payload_bytes, d16_mask, dca_floor = fields[22:27]
    _require_pre(magic == _SLHS_MAGIC and version == _SLHS_VERSION, "BAD_SLHS_MAGIC_VER", f"{magic:#x} v{version}")
    _require_pre(flags == _SLHS_FLAGS_EXPECTED, "BAD_SLHS_FLAGS", str(flags))
    _require_pre(
        d_model == 512 and n_heads == 16 and n_layers == 6 and d_ff == 800
        and chunk_size == 32 and v_ring_slots == 8 and byte_conv_kernel == 4
        and input_vocab_size == 260 and vocab_size == 256 and bos_token_id == 256
        and wb_rank == 4 and n_a16_tensors == 54,
        "BAD_SLHS_GEOM",
        str((d_model, n_heads, n_layers, d_ff, chunk_size, v_ring_slots, byte_conv_kernel, input_vocab_size, vocab_size, bos_token_id, wb_rank, n_a16_tensors)),
    )
    _require_pre(had_mode in (0, 1) and had_mode == cfg.get("had_mode"), "BAD_SLHS_HAD_MODE", str(had_mode))
    _require_pre(d16_mask == cfg.get("d16_sign_mask"), "BAD_SLHS_D16_MASK", f"{d16_mask} != {cfg.get('d16_sign_mask')}")
    _require_pre(
        all(math.isfinite(x) for x in (cayley_t, s_gamma, s_eta, wb_alpha, loopcd_w, goodfire_rms_thresh, dca_floor)),
        "BAD_SLHS_NONFINITE_FLOAT",
        "header float",
    )
    gamma_cap = 0.9975 * (1.0 - 0.0025 * s_eta * s_eta)
    _require_pre(s_eta > 0.0 and 0.0 < s_gamma <= gamma_cap + 1e-6, "BAD_SLHS_MESANET_GAMMA", f"{s_gamma} > {gamma_cap}")
    _require_pre(wb_alpha >= 0.0 and goodfire_rms_thresh > 0.0 and dca_floor >= 0.0, "BAD_SLHS_HYPERPARAMS", "hyperparams")
    expected_plen = _expected_slhs_payload_bytes()
    _require_pre(
        payload_bytes == expected_plen and payload_bytes <= _MAX_WEIGHT_BYTES - 128 and slhs_fst.st_size == 128 + payload_bytes,
        "SLHS_SIZE_MISMATCH",
        f"{payload_bytes} vs expected {expected_plen} (file {slhs_fst.st_size})",
    )
    _require_pre(payload_crc == total_payload_crc32, "SLHS_PAYLOAD_CRC_MISMATCH", f"{payload_crc:#x} != {total_payload_crc32:#x}")

    # Recompute header 25-word CRC-32
    f32_words = [struct.unpack("<I", struct.pack("<f", fields[16 + k]))[0] for k in range(6)]
    meta25 = list(fields[:16]) + f32_words + [total_payload_crc32, payload_bytes & 0xFFFFFFFF, (payload_bytes >> 32) & 0xFFFFFFFF]
    hdr_crc = zlib.crc32(struct.pack("<25I", *meta25)) & 0xFFFFFFFF
    _require_pre(hdr_crc == iris_golden_crc32, "SLHS_HDR_IRIS_CRC_MISMATCH", f"{hdr_crc:#x} != {iris_golden_crc32:#x}")
    _require_pre(rcpt.get("slhs_sha256") == slhs_sha, "RECEIPT_SLHS_SHA_MISMATCH", slhs_sha)
    _require_pre(cfg.get("iris_golden_crc32") == f"0x{iris_golden_crc32:08x}", "CONFIG_IRIS_CRC_MISMATCH", str(cfg.get("iris_golden_crc32")))
    _require_pre(
        cfg.get("iris_step_device_fmix32") == rcpt.get("iris_step_device_fmix32")
        and cfg.get("iris_full_device_fmix32") == rcpt.get("iris_full_device_fmix32"),
        "CONFIG_RECEIPT_IRIS_MISMATCH",
        "iris fmix32 mismatch",
    )

    return {
        "verify_preload_ok": True,
        "receipt_status": status,
        "receipt_overall_pass": overall_pass,
        "partial_gate_release": (status != "PASS"),
        "failed_gates": sorted(k for k, v in gates.items() if not v),
        "sha256sums_verified": len(sums_map),
        "slhs_sha256": slhs_sha,
        "slhs_bytes": 128 + payload_bytes,
        "had_mode": had_mode,
        "d16_sign_mask": f"0x{d16_mask:04x}",
        "iris_golden_crc32": f"0x{iris_golden_crc32:08x}",
        "total_payload_crc32": f"0x{total_payload_crc32:08x}",
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SiliSphere-2.0 (HoloSphere-V6 15M) Standalone Verifier & Generator")
    parser.add_argument("--release-dir", type=Path, default=_HERE)
    parser.add_argument("--verify", action="store_true", help="Run fail-closed integrity, syndrome, and inference smoke check.")
    parser.add_argument("--allow-partial-gates", action="store_true", help="Allow status=FAIL receipts only when all core integrity/quality/parity/woodbury/hygiene gates pass.")
    parser.add_argument("--prompt", type=str, default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--k-passes", type=int, default=1, choices=(1, 2))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    release_dir = _check_no_symlink_ancestors_pre(args.release_dir, check_self=True)
    preload = verify_release_bundle_preload(release_dir, allow_partial_gates=args.allow_partial_gates)

    if str(release_dir) not in sys.path:
        sys.path.insert(0, str(release_dir))
    import torch
    import modeling_silisphere_v2 as mod_v6

    dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = mod_v6.HoloSphereV6ForCausalLM.from_pretrained_dir(release_dir, device=dev_str)
    syn = model.verify_all_a16_syndromes(strict=True)

    if args.verify:
        t0 = time.perf_counter()
        prompt_b = args.prompt.encode("utf-8")
        gen_b = model.generate(prompt_b, max_new_tokens=16, temperature=0.0, k_passes=args.k_passes)
        # Verify forward() finite logits, pos=0 forward vs forward_step parity, and batched B=1 vs B=2 step parity
        seq_t = torch.tensor([[mod_v6.BOS_ID] + list(prompt_b)], dtype=torch.long, device=dev_str)
        lg_seq, _ = model(seq_t, k_passes=args.k_passes, wb_en=True)
        _require_pre(bool(torch.isfinite(lg_seq).all().item()), "NONFINITE_FORWARD_LOGITS", "forward")
        stt1 = model.init_step_state(1, torch.device(dev_str))
        stt2 = model.init_step_state(2, torch.device(dev_str))
        step_logits_b1, step_logits_b2 = [], []
        for tok in [mod_v6.BOS_ID] + list(prompt_b):
            lg1 = model.forward_step(torch.tensor([tok], dtype=torch.int32, device=dev_str), stt1, k_passes=args.k_passes, wb_en=True)
            lg2 = model.forward_step(torch.tensor([tok, tok], dtype=torch.int32, device=dev_str), stt2, k_passes=args.k_passes, wb_en=True)
            step_logits_b1.append(lg1)
            step_logits_b2.append(lg2[0:1])
        pos0_err = float((lg_seq[:, 0].float() - step_logits_b1[0].float()).abs().max().item())
        batch_step_err = float((torch.stack(step_logits_b1, dim=1).float() - torch.stack(step_logits_b2, dim=1).float()).abs().max().item())
        _require_pre(pos0_err <= 1e-4 and batch_step_err <= 1e-5, "STEP_PARITY_ERR", f"pos0={pos0_err:.3e} b1_b2={batch_step_err:.3e}")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out = {
            **preload,
            "device": dev_str,
            "a16_layers": syn["a16_layers"],
            "a16_blocks": syn["a16_blocks"],
            "syndrome_errors": syn["syndrome_errors"],
            "pos0_seq_vs_step_max_abs_err": pos0_err,
            "step_b1_vs_b2_max_abs_err": batch_step_err,
            "verify_wall_ms": round(dt_ms, 2),
            "sample_output_hex": gen_b.hex(),
            "verify_pass": True,
        }
        sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
        return 0

    out_b = model.generate(
        args.prompt.encode("utf-8"),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        k_passes=args.k_passes,
    )
    sys.stdout.write(out_b.decode("utf-8", errors="replace") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
