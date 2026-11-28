#!/usr/bin/env python3
"""Standalone End-to-End Verification & Generation CLI for SiliSphere (HoloSphere-V5 15M)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
from typing import Any, Dict

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from modeling_silisphere_v5 import (
    BOS_ID,
    MAX_JSON_BYTES,
    HoloSphereV5ForCausalLM,
    SiliSphereModelError,
    _read_regular_bytes_safe,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="SiliSphere (HoloSphere-V5 15M) Inference & Verification CLI")
    parser.add_argument("--model-dir", type=Path, default=_HERE)
    parser.add_argument("--backend", choices=("auto", "pytorch", "cpu"), default="auto")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--prompt", type=str, default="The SiliSphere manifold:")
    parser.add_argument("--max-new-bytes", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    release_dir = args.model_dir.resolve()
    device = "cuda:0" if (args.backend == "auto" and torch.cuda.is_available()) else "cpu"
    model = HoloSphereV5ForCausalLM.from_pretrained(release_dir, device=device, strict_syndrome=True)

    rep: Dict[str, Any] = {
        "model_dir_name": release_dir.name,
        "device": device,
        "energy_power_status": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
    }
    if args.verify or not args.generate:
        st_path = release_dir / "model.safetensors"
        st_sha = _sha256_file(st_path)
        rcpt_path = release_dir / "verification_receipt.json"
        if not rcpt_path.is_file():
            raise SiliSphereModelError("MISSING_VERIFICATION_RECEIPT: verification_receipt.json is required for --verify")
        rcpt_raw = _read_regular_bytes_safe(rcpt_path, release_dir, max_bytes=MAX_JSON_BYTES)
        rcpt = json.loads(rcpt_raw.decode("utf-8"))
        rcpt_match = (rcpt.get("model_safetensors_sha256") == st_sha)
        if not rcpt_match:
            raise SiliSphereModelError("model.safetensors SHA-256 mismatch vs verification_receipt.json")
        slhs_path = release_dir / "silisphere_v5_15m.slhs"
        if slhs_path.is_file() and "slhs_sha256" in rcpt:
            if _sha256_file(slhs_path) != rcpt["slhs_sha256"]:
                raise SiliSphereModelError("silisphere_v5_15m.slhs SHA-256 mismatch vs verification_receipt.json")
        syn = model.verify_all_a16_syndromes(strict=True)
        inp = torch.tensor([[BOS_ID, 83, 105, 108, 105, 83, 112, 104, 101, 114, 101]], dtype=torch.long, device=device)
        with torch.no_grad():
            lg, _ = model(inp, k_passes=1, wb_en=True)
        if not bool(torch.isfinite(lg).all().item()):
            raise SiliSphereModelError("Non-finite logits in smoke forward")
        rep["verify"] = {
            "model_safetensors_sha256": st_sha,
            "receipt_sha256_match": rcpt_match,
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
