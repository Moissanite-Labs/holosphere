"""Replay in fresh directories and compare numerical and exact native builds."""

import ctypes
from hashlib import sha256
from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from exact_holonomy.algebra import hamilton, hopf
from exact_holonomy.polytopes import codebook, nearest

REFERENCE = ROOT / "certificates/holonomy.json"
SOURCE = ROOT / "csrc/holosphere_exact_avx512.c"
MODES = (("-I", "-B"), ("-I", "-O", "-B"), ("-I", "-B", "-W", "error"),
         ("-I", "-O", "-B", "-W", "error"))
BUILDS = (("-O3",), ("-O0", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                    "-fno-omit-frame-pointer", "-no-pie"))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(cmd, cwd, status=0):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True)
    if proc.returncode != status or (status == 0 and proc.stderr):
        raise RuntimeError(f"{cmd} exited {proc.returncode}: {proc.stderr!r}")
    return proc


def replay_python():
    expected = REFERENCE.read_bytes()
    for flags in MODES:
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            shutil.copytree(ROOT / "exact_holonomy", work / "exact_holonomy")
            target = work / "input.json"
            target.write_bytes(expected)
            cmd = [sys.executable, *flags, "exact_holonomy/certify.py", "--check", target]
            require(run(cmd, work).stdout == expected, f"different certificate under {flags}")
            if flags == MODES[0]:
                for bad in (expected[:-1], expected.replace(b'"sites": 24', b'"sites": true'),
                            expected.replace(b'"sites": 120,', b''), expected + b'{}'):
                    target.write_bytes(bad)
                    trial = run(cmd, work, 1)
                    require(not trial.stdout and b"certificate mismatch" in trial.stderr,
                            "invalid receipt escaped validation")
    print(f"certificate modes={len(MODES)} sha256={sha256(expected).hexdigest()}")


def replay_native():
    rows = (" ".join(str(x) for coord in p for x in coord) for p in codebook(120))
    expected = ("\n".join(rows) + "\n").encode("ascii")
    outputs = []
    for flags in BUILDS:
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            exe = work / "exact"
            run(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                 *flags, SOURCE, "-o", exe], work)
            require(run([exe, "--sites"], work).stdout == expected, "codebook mismatch")
            scalar = run([exe, "--scalar"], work).stdout
            require(scalar.endswith(b"backend=scalar probes=ok\n"), "scalar dispatch")
            auto = run([exe], work).stdout
            require(auto == scalar or auto.endswith(
                b"backend=avx512f probes=ok max_ulp=0 indices=identical\n"), "dispatch")
            require(b"usage:" in run([exe, "--unknown"], work, 2).stderr, "invalid option")
            outputs.append((auto, scalar))
    require(outputs[0] == outputs[1], "native build disagreement")
    print(f"native sites=120 sha256={sha256(expected).hexdigest()}")
    print(outputs[0][0].decode("ascii"), end="")


def replay_library():
    """Compare FP32 against exact integer rays with no roundoff in the two maps."""
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "exact.so"
        run(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O3", "-ffp-contract=off",
             "-DHOLOSPHERE_LIBRARY", "-shared", "-fPIC", SOURCE, "-o", lib], tmp)
        batch = ctypes.CDLL(str(lib)).holosphere_batch
        fp = ctypes.c_float
        batch.argtypes = (ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(fp),
                          ctypes.POINTER(fp), ctypes.c_void_p, ctypes.c_int)
        batch.restype = ctypes.c_int
        # Replace sqrt(5) by 2 to obtain small integer rays, including six-way ties.
        rays = [tuple(a + 2*b for a, b in p) for p in codebook(120)]
        pairs = list(zip(rays, reversed(rays)))
        expected = [
            [hamilton(p, q) for p, q in pairs],
            [hopf(p) for p in rays],
            [(nearest(p, 24),) for p in rays],
            [(nearest(p, 120),) for p in rays],
        ]

        def planes(rows):
            return tuple(x for plane in zip(*rows, strict=True) for x in plane)

        for n in (1, 15, 16, 17, 120):
            vector = fp * (4*n)
            p, q = (vector(*planes(rows)) for rows in zip(*pairs[:n], strict=True))
            for op, rows in enumerate(expected):
                want = planes(rows[:n])
                output = ((fp if op < 2 else ctypes.c_int32) * len(want))()
                for scalar in (1, 0):
                    require(batch(op, n, p, q if not op else None, output, scalar) == 0,
                            "batch rejected")
                    require(tuple(output) == want, f"integer reference mismatch {op=} {n=}")
        for bad in ((-1, n, p, q, output), (4, n, p, q, output), (0, 0, p, q, output),
                    (0, n, p, None, output), (0, n, None, q, output), (0, n, p, q, None)):
            require(batch(*bad, 0) == 1, "invalid batch accepted")
    print("integer references=120 operations=4 lengths=1,15,16,17,120")


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", WEIGHTS="0")
    replay_python()
    replay_native()
    replay_library()
