"""Run paired, single-edit source mutations in the two exact verifiers."""

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (ROOT / "exact_holonomy/algebra.py", ROOT / "csrc/holosphere_exact_avx512.c")
FLAGS = {
    "optimized": ["-O3"],
    "sanitized": ["-O0", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                  "-fno-omit-frame-pointer", "-no-pie"],
}


def edits(py, c):
    # Match the same mathematical monomials, never an expected answer or test.
    for label, py_start, c_start, size in (
        ("product", "def hamilton(", "static Quat multiply(", 16),
        ("rotation", "def rotation(", "static Mat matrix(", 24),
        ("hopf", "def hopf(", "static Quat project(", 8),
    ):
        regions = []
        for src, start in ((py, py_start), (c, c_start)):
            i = src.index(start)
            j = src.index("\n\n", i)
            terms = list(re.compile(r"\b[wxyz]\*[wxyzabcd]\b").finditer(src, i, j))
            if len(terms) != size:
                raise RuntimeError(f"unexpected {label} term count")
            regions.append(terms)
        for k, (a, b) in enumerate(zip(*regions, strict=True)):
            term = a[0]
            if term != b[0]:
                raise RuntimeError("mismatched term")
            replacements = ["(-" + term + ")"]
            if label == "product":
                replacements.extend(term[:2] + t for t in "abcd" if t != term[-1])
            else:
                replacements.append("0")
            for new in replacements:
                yield (f"{label}/{k}/{term}->{new}",
                       py[:a.start()] + new + py[a.end():],
                       c[:b.start()] + new + c[b.end():])
    for label, line, expr, replacement in (
        ("denominator", '    require(m > 0, "positive denominator required")',
         "m > 0 && inner(p, p) == m*m", "inner(p, p) == m*m"),
        ("unit", '    require(dot(nums, nums) == m*m, "non-unit quaternion")',
         "m > 0 && inner(p, p) == m*m", "(void)p, m > 0"),
    ):
        if py.count(line) != 1 or c.count(expr) != 1:
            raise RuntimeError("missing guard")
        yield "remove/" + label, py.replace(line, ""), c.replace(expr, replacement)


def check_python(src):
    scope = {}
    exec(compile(src, str(SOURCES[0]), "exec"), scope)
    for m in (-1, 2):
        try:
            scope["unit"](scope["ONE"], m)
        except ValueError:
            continue
        return "accepted invalid point"
    try:
        scope["certify_algebra"]()
    except ValueError as error:
        return str(error)
    return None


def check_c(src, directory, flags):
    path, exe = directory / "candidate.c", directory / "candidate"
    path.write_text(src, encoding="utf-8")
    subprocess.run(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DEXACT_ONLY",
                    *flags, str(path), "-o", str(exe)], check=True)
    proc = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    if proc.returncode == 0 and not proc.stderr and proc.stdout.startswith("exact:"):
        return None
    errors = proc.stderr.splitlines()
    if (proc.returncode == 1 and not proc.stdout and errors and
            all(s.startswith("identity failed: ") for s in errors)):
        return errors[0]
    raise RuntimeError(f"invalid experiment: exit {proc.returncode}, {proc.stderr}")


def main():
    py, c = (path.read_text(encoding="utf-8") for path in SOURCES)
    mutants = list(edits(py, c))
    if len(mutants) < 120 or any(len(set(col)) != len(mutants) for col in zip(*mutants)):
        raise RuntimeError("missing or duplicate mutant")
    results = {}
    with TemporaryDirectory() as tmp:
        for mode in ("python", *FLAGS):
            def run(p, s):
                return check_python(p) if mode == "python" else check_c(s, Path(tmp), FLAGS[mode])

            if run(py, c) is not None:
                raise RuntimeError(f"{mode} control failed")
            killed = {}
            for name, p, s in mutants:
                reason = run(p, s)
                if reason is None:
                    raise RuntimeError(f"survivor: {mode} {name}")
                killed[name] = reason
            results[mode] = killed
            print(f"{mode}: {len(killed)}/{len(mutants)} killed", flush=True)
    if results["optimized"] != results["sanitized"]:
        raise RuntimeError("different native refusal sites")
    print("paired edits sha256", sha256(json.dumps(list(results["python"])).encode()).hexdigest())


if __name__ == "__main__":
    main()
