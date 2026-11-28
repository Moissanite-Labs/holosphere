#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone End-to-End Verification & Generation CLI for SiliSphere (HoloSphere-V5 15M)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys
import time
from typing import Any, Dict, List
import zlib

_HERE = Path(__file__).resolve().parent
_SLHS_MAGIC = 0x534C4853
_SLHS_VERSION = 1
_MAX_JSON_BYTES = 8 * 1024 * 1024
_MAX_WEIGHT_BYTES = 128 * 1024 * 1024
_EXPECTED_RECEIPT_SCHEMA = "silisphere.v5.hf_release_receipt.v1"
_EXPECTED_ENERGY_STATUS = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX8_RE = re.compile(r"^0x[0-9a-f]{8}$")


class SiliSphereVerifyPreloadError(RuntimeError):
    """Fail-closed pure-stdlib verification error raised before loading model weights."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _require_pre(cond: bool, code: str, msg: str) -> None:
    if cond is not True:
        raise SiliSphereVerifyPreloadError(code, msg)


def _check_no_symlink_ancestors_pre(path: Path) -> None:
    for anc in path.absolute().parents:
        if anc.is_symlink():
            raise SiliSphereVerifyPreloadError("SYMLINK_ANCESTOR_FORBIDDEN", anc.name)


def _open_regular_safe(path: Path, release_dir: Path, *, max_bytes: int) -> tuple[int, os.stat_result]:
    _check_no_symlink_ancestors_pre(path)
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise SiliSphereVerifyPreloadError("MISSING_FILE", f"{path.name}: {exc}") from exc
    _require_pre(not stat.S_ISLNK(st.st_mode), "SYMLINK_FORBIDDEN", path.name)
    _require_pre(stat.S_ISREG(st.st_mode), "NOT_REGULAR_FILE", path.name)
    _require_pre(st.st_size <= max_bytes, "FILE_TOO_LARGE", f"{path.name}: {st.st_size} > {max_bytes}")
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, os.O_RDONLY | o_nofollow)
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


def _sha256_and_crc32_regular_file(path: Path, release_dir: Path, *, max_bytes: int) -> tuple[str, int, bytes]:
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


def verify_release_bundle_pre_load(release_dir: Path) -> Dict[str, Any]:
    """Fail-closed pure-stdlib verification of receipt, config, safetensors, and .slhs before weight load."""
    _require_pre(release_dir.is_dir() and not release_dir.is_symlink(), "BAD_RELEASE_DIR", str(release_dir))

    rcpt_path = release_dir / "verification_receipt.json"
    if not rcpt_path.exists():
        raise SiliSphereVerifyPreloadError("MISSING_VERIFICATION_RECEIPT", "verification_receipt.json is required for --verify")
    rcpt_raw = _read_regular_bytes_pre(rcpt_path, release_dir, max_bytes=_MAX_JSON_BYTES)
    rcpt = json.loads(rcpt_raw.decode("utf-8"))
    _require_pre(isinstance(rcpt, dict), "BAD_RECEIPT_TYPE", "verification_receipt.json must be a JSON object")
    _require_pre(rcpt.get("schema") == _EXPECTED_RECEIPT_SCHEMA, "BAD_RECEIPT_SCHEMA", str(rcpt.get("schema")))
    _require_pre(rcpt.get("energy_power_status") == _EXPECTED_ENERGY_STATUS, "BAD_ENERGY_STATUS", str(rcpt.get("energy_power_status")))

    gates = rcpt.get("gates")
    _require_pre(isinstance(gates, dict), "MISSING_RECEIPT_GATES", "gates object required in verification_receipt.json")
    for gk in ("g1_build_sass", "g2_quality_ortho_ablation", "g3_parity_secded_iris_woodbury", "g4_nvml_perf_energy", "overall_pass"):
        _require_pre(isinstance(gates.get(gk), bool), "BAD_GATE_BOOL", f"gates.{gk} must be bool")
    _require_pre(isinstance(gates.get("status"), str) and bool(gates.get("status")), "BAD_GATE_STATUS", "gates.status required")
    _require_pre(rcpt.get("overall_pass") is gates["overall_pass"], "RECEIPT_OVERALL_MISMATCH", "overall_pass != gates.overall_pass")
    _require_pre(rcpt.get("status") == gates["status"], "RECEIPT_STATUS_MISMATCH", "status != gates.status")

    exp_st_sha = rcpt.get("model_safetensors_sha256")
    _require_pre(isinstance(exp_st_sha, str) and bool(_HEX64_RE.fullmatch(exp_st_sha)), "MISSING_OR_BAD_ST_SHA256", str(exp_st_sha))
    exp_slhs_sha = rcpt.get("slhs_sha256")
    _require_pre(isinstance(exp_slhs_sha, str) and bool(_HEX64_RE.fullmatch(exp_slhs_sha)), "MISSING_SLHS_SHA256", "slhs_sha256 required in receipt")

    exp_step_iris = rcpt.get("iris_step_device_fmix32")
    _require_pre(isinstance(exp_step_iris, str) and bool(_HEX8_RE.fullmatch(exp_step_iris)), "MISSING_IRIS_STEP_FMIX32", str(exp_step_iris))

    st_path = release_dir / "model.safetensors"
    if not st_path.exists():
        raise SiliSphereVerifyPreloadError("MISSING_SAFETENSORS", "model.safetensors is required for --verify")
    st_sha, _, _ = _sha256_and_crc32_regular_file(st_path, release_dir, max_bytes=_MAX_WEIGHT_BYTES)
    _require_pre(st_sha == exp_st_sha, "SAFETENSORS_SHA256_MISMATCH", f"actual={st_sha} expected={exp_st_sha}")
    if "model_safetensors_bytes" in rcpt:
        _require_pre(st_path.stat().st_size == int(rcpt["model_safetensors_bytes"]), "SAFETENSORS_BYTES_MISMATCH", str(st_path.stat().st_size))

    slhs_path = release_dir / "silisphere_v5_15m.slhs"
    if not slhs_path.exists():
        raise SiliSphereVerifyPreloadError("MISSING_SLHS", "silisphere_v5_15m.slhs is required for --verify")
    slhs_sha, slhs_payload_crc, slhs_hdr = _sha256_and_crc32_regular_file(slhs_path, release_dir, max_bytes=_MAX_WEIGHT_BYTES)
    _require_pre(slhs_sha == exp_slhs_sha, "SLHS_SHA256_MISMATCH", f"actual={slhs_sha} expected={exp_slhs_sha}")
    slhs_size = slhs_path.stat().st_size
    if "slhs_bytes" in rcpt:
        _require_pre(slhs_size == int(rcpt["slhs_bytes"]), "SLHS_BYTES_MISMATCH", str(slhs_size))

    _require_pre(len(slhs_hdr) == 128, "SLHS_TRUNCATED_HEADER", str(len(slhs_hdr)))
    unpacked = struct.unpack("<16I6f2IQ6I", slhs_hdr)
    magic, version = unpacked[0], unpacked[1]
    iris_golden_crc32, total_payload_crc32, payload_bytes = unpacked[22], unpacked[23], unpacked[24]
    _require_pre(magic == _SLHS_MAGIC and version == _SLHS_VERSION, "SLHS_BAD_MAGIC_OR_VERSION", f"magic=0x{magic:08x} ver={version}")
    _require_pre(slhs_size == 128 + int(payload_bytes), "SLHS_PAYLOAD_SIZE_MISMATCH", f"{slhs_size} != {128 + int(payload_bytes)}")
    meta25 = list(unpacked[:16]) + list(struct.unpack("<6I", slhs_hdr[64:88])) + [
        total_payload_crc32,
        int(payload_bytes) & 0xFFFFFFFF,
        (int(payload_bytes) >> 32) & 0xFFFFFFFF,
    ]
    calc_golden_crc = zlib.crc32(struct.pack("<25I", *meta25)) & 0xFFFFFFFF
    _require_pre(calc_golden_crc == iris_golden_crc32, "SLHS_IRIS_GOLDEN_CRC32_MISMATCH", f"0x{calc_golden_crc:08x} != 0x{iris_golden_crc32:08x}")
    _require_pre(slhs_payload_crc == total_payload_crc32, "SLHS_PAYLOAD_CRC32_MISMATCH", f"0x{slhs_payload_crc:08x} != 0x{total_payload_crc32:08x}")

    cfg_path = release_dir / "config.json"
    if not cfg_path.exists():
        raise SiliSphereVerifyPreloadError("MISSING_CONFIG", "config.json is required for --verify")
    cfg_obj = json.loads(_read_regular_bytes_pre(cfg_path, release_dir, max_bytes=_MAX_JSON_BYTES).decode("utf-8"))
    _require_pre(cfg_obj.get("iris_golden_crc32") == f"0x{iris_golden_crc32:08x}", "CONFIG_IRIS_GOLDEN_MISMATCH", str(cfg_obj.get("iris_golden_crc32")))
    _require_pre(cfg_obj.get("iris_step_device_fmix32") == exp_step_iris, "CONFIG_IRIS_STEP_MISMATCH", str(cfg_obj.get("iris_step_device_fmix32")))

    return {
        "model_safetensors_sha256": st_sha,
        "slhs_sha256": slhs_sha,
        "receipt_sha256_match": True,
        "slhs_receipt_sha256_match": True,
        "slhs_header_crc32_ok": True,
        "iris_golden_crc32": f"0x{iris_golden_crc32:08x}",
        "iris_step_device_fmix32": exp_step_iris,
        "receipt_status": rcpt["status"],
        "receipt_overall_pass": rcpt["overall_pass"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SiliSphere (HoloSphere-V5 15M) Inference & Verification CLI")
    parser.add_argument("--model-dir", type=Path, default=_HERE)
    parser.add_argument("--backend", choices=("auto", "pytorch", "cpu"), default="auto")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-manifest-only", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--prompt", type=str, default="The SiliSphere manifold:")
    parser.add_argument("--max-new-bytes", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    release_dir = args.model_dir.resolve()
    need_verify = bool(args.verify or args.verify_manifest_only or not args.generate)

    pre_verify: Dict[str, Any] = {}
    if need_verify:
        pre_verify = verify_release_bundle_pre_load(release_dir)

    if args.verify_manifest_only:
        rep_pre = {
            "model_dir_name": release_dir.name,
            "device": "cpu",
            "energy_power_status": _EXPECTED_ENERGY_STATUS,
            "verify": {**pre_verify, "passed": True},
        }
        sys.stdout.write(json.dumps(rep_pre, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n")
        return 0

    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    import torch
    from modeling_silisphere_v5 import BOS_ID, HoloSphereV5ForCausalLM, SiliSphereModelError

    device = "cuda:0" if (args.backend == "auto" and torch.cuda.is_available()) else "cpu"
    model = HoloSphereV5ForCausalLM.from_pretrained(release_dir, device=device, strict_syndrome=True)

    rep: Dict[str, Any] = {
        "model_dir_name": release_dir.name,
        "device": device,
        "energy_power_status": _EXPECTED_ENERGY_STATUS,
    }
    if need_verify:
        syn = model.verify_all_a16_syndromes(strict=True)
        inp = torch.tensor([[BOS_ID, 83, 105, 108, 105, 83, 112, 104, 101, 114, 101]], dtype=torch.long, device=device)
        with torch.no_grad():
            lg, _ = model(inp, k_passes=1, wb_en=True)
        if not bool(torch.isfinite(lg).all().item()):
            raise SiliSphereModelError("Non-finite logits in smoke forward")
        rep["verify"] = {
            **pre_verify,
            "a16_syndrome_check": syn,
            "smoke_logits_shape": list(lg.shape),
            "smoke_logits_finite": True,
            "passed": True,
        }

    if args.generate:
        t0 = time.perf_counter()
        gen_b = model.generate_bytes(args.prompt.encode("utf-8"), max_new_bytes=args.max_new_bytes, temperature=args.temperature, seed=args.seed)
        dt = max(1e-6, time.perf_counter() - t0)
        rep["generate"] = {
            "prompt": args.prompt,
            "generated_utf8": gen_b.decode("utf-8", errors="replace"),
            "generated_hex": gen_b.hex(),
            "n_bytes": len(gen_b),
            "wall_seconds": round(dt, 4),
            "bytes_per_sec": round(len(gen_b) / dt, 2),
        }

    sys.stdout.write(json.dumps(rep, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
