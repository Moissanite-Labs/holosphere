#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

TMPDIR_RUN="$(mktemp -d)"
CLEAN_LAKE=0
cleanup() {
  rm -rf "$TMPDIR_RUN"
  if [ "$CLEAN_LAKE" -eq 1 ]; then
    rm -rf "$ROOT/lean/.lake"
  fi
}
trap cleanup EXIT

EXPECTED_MANIFEST_COUNT=39
EXPECTED_VERDICT_SHA="aaceea2a33b9373bef9224b0ac0dad09f96901aeffca44fa78c2e95c4bb53b04"
EXPECTED_BUNDLE_TREE_SHA="acdecd61e8810e41abfc906840ff51ac1989247998605fd2d7ce3d5db72f0ad1"

echo "=== [1/6] Pre-Python Symlink Ban, Clean-Lake Check, Strict SHA256SUMS (39/39) & Static Hygiene ==="
test -f SHA256SUMS
if [ -L "$ROOT/lean/.lake" ] || [ -e "$ROOT/lean/.lake" ]; then
  echo "FAIL: pre-existing or symlinked lean/.lake forbidden (cold build required)" >&2
  exit 1
fi
CLEAN_LAKE=1

SYMLINKS="$(find . -path './lean/.lake' -prune -o -type l -print)"
if [ -n "$SYMLINKS" ]; then
  echo "FAIL: symlink detected: $SYMLINKS" >&2
  exit 1
fi

if grep -nvE '^[0-9a-f]{64}  [A-Za-z0-9_./-]+$' SHA256SUMS; then
  echo "FAIL: malformed line in SHA256SUMS" >&2
  exit 1
fi
if grep -nE '(^| )\.\./|/\.\./|/\.\.$' SHA256SUMS; then
  echo "FAIL: parent-dir traversal in SHA256SUMS" >&2
  exit 1
fi

TRACKED_COUNT="$(wc -l < SHA256SUMS | tr -d ' ')"
if [ "$TRACKED_COUNT" != "$EXPECTED_MANIFEST_COUNT" ]; then
  echo "FAIL: expected $EXPECTED_MANIFEST_COUNT manifest entries, got $TRACKED_COUNT" >&2
  exit 1
fi

if ! shasum -a 256 --strict -c SHA256SUMS > "$TMPDIR_RUN/sha_check.out" 2>&1; then
  cat "$TMPDIR_RUN/sha_check.out" >&2
  exit 1
fi
cp SHA256SUMS "$TMPDIR_RUN/SHA256SUMS.orig"
TREE_SHA="$(grep -v '  r4\.sh$' SHA256SUMS | LC_ALL=C sort -k2 | shasum -a 256 | awk '{print $1}')"
if [ "$TREE_SHA" != "$EXPECTED_BUNDLE_TREE_SHA" ]; then
  echo "FAIL: bundle tree digest drift: $TREE_SHA != $EXPECTED_BUNDLE_TREE_SHA" >&2
  exit 1
fi

(
  cd "$ROOT"
  find . ! -type d \
    ! -path './SHA256SUMS' \
    ! -path './lean/.lake/*' \
    | sed 's|^\./||' | sort
) > "$TMPDIR_RUN/actual_files.txt"
awk '{print $2}' SHA256SUMS | sort > "$TMPDIR_RUN/manifest_files.txt"
diff -u "$TMPDIR_RUN/manifest_files.txt" "$TMPDIR_RUN/actual_files.txt"
echo "MANIFEST_BIDIRECTIONAL_OK count=$TRACKED_COUNT"

if find "$ROOT" -path "$ROOT/lean/.lake" -prune -o \( -name '__pycache__' -o -name '*.pyc' \) -print | grep -q .; then
  echo "FAIL: __pycache__ or .pyc found" >&2
  exit 1
fi

HOST_RE="$(printf '\x2fUsers\x2f|\x2fhome\x2f')"
while IFS= read -r rel; do
  if grep -q $'\r' "$rel"; then
    echo "FAIL: CRLF in $rel" >&2
    exit 1
  fi
  if grep -q $'\xe2\x80\xa8' "$rel" || grep -q $'\xe2\x80\xa9' "$rel"; then
    echo "FAIL: U+2028/U+2029 in $rel" >&2
    exit 1
  fi
  if grep -qE "$HOST_RE" "$rel"; then
    echo "FAIL: host path leak in $rel" >&2
    exit 1
  fi
done < "$TMPDIR_RUN/manifest_files.txt"

if [ "$(tr -d '\n' < lean/lean-toolchain)" != "leanprover/lean4:v4.36.0" ]; then
  echo "FAIL: unexpected lean-toolchain: $(cat lean/lean-toolchain)" >&2
  exit 1
fi
if [ "$(grep -c 'moreLeanArgs = \["-DwarningAsError=true"\]' lean/lakefile.toml)" != "3" ]; then
  echo "FAIL: warningAsError missing from lean/lakefile.toml targets" >&2
  exit 1
fi

# Recursive Lean source scan (handles nested comments, char literals, raw strings & set_option allowlist)
python3 -I -B -c '
import pathlib, re, sys

def strip_lean_comments_and_strings(text: str) -> str:
    out = []
    i, n = 0, len(text)
    depth = 0
    while i < n:
        if depth > 0:
            if text[i:i+2] == "/-":
                depth += 1
                i += 2
            elif text[i:i+2] == "-/":
                depth -= 1
                i += 2
            else:
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if text[i:i+2] == "/-":
            depth = 1
            out.append(" ")
            i += 2
        elif text[i:i+2] == "--":
            while i < n and text[i] != "\n":
                i += 1
        elif text[i] == "r" and i + 1 < n and text[i+1] in ("#", "\""):
            j = i + 1
            hashes = 0
            while j < n and text[j] == "#":
                hashes += 1
                j += 1
            if j < n and text[j] == "\"":
                end_delim = "\"" + ("#" * hashes)
                k = text.find(end_delim, j + 1)
                if k == -1:
                    raise SystemExit("unterminated Lean raw string")
                out.append(" " + ("\n" * text[i:k+len(end_delim)].count("\n")))
                i = k + len(end_delim)
            else:
                out.append(text[i])
                i += 1
        elif text[i] == "\"":
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == "\"":
                    i += 1
                    break
                else:
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
        elif text[i] == "\x27":
            if i + 2 < n and text[i+1] != "\\" and text[i+2] == "\x27":
                out.append(" ")
                i += 3
            elif i + 3 < n and text[i+1] == "\\" and text[i+3] == "\x27":
                out.append(" ")
                i += 4
            else:
                out.append(text[i])
                i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)

banned_re = re.compile(r"\b(sorry|sorryAx|admit|axiom|native_decide|unsafe|implemented_by|extern|Float|Rat|partial|macro_rules|elab|elab_rules|syntax|addDecl|mkIdent|mkSimple)\b|@\[[^]]*macro")
tactic_macro_re = re.compile(r"^macro\s+\"(zs5|zph|qtc|twr|geo|vring|mring|qring|sring)\".*:\s*tactic\s*=>")
allowed_set_opts = {
    "set_option genInjectivity false",
    "set_option synthInstance.maxSize 100000",
    "set_option synthInstance.maxHeartbeats 4000000",
    "set_option maxHeartbeats 4000000",
    "set_option maxHeartbeats 40000000",
    "set_option maxRecDepth 100000",
    "set_option maxRecDepth 1000000",
}
lean_root = pathlib.Path("lean")
for p in sorted(lean_root.rglob("*.lean")):
    if ".lake" in p.parts:
        continue
    rel = p.as_posix()
    raw = p.read_text(encoding="utf-8")
    code = strip_lean_comments_and_strings(raw)
    m = banned_re.search(code)
    if m:
        raise SystemExit(f"FAIL: banned Lean token {m.group(0)!r} in {rel}")
    for lineno, line in enumerate(code.splitlines(), 1):
        s = line.strip()
        if re.search(r"\bmacro\b", s):
            if rel != "lean/SpinorBarrington/Algebra.lean" or not tactic_macro_re.match(raw.splitlines()[lineno - 1].strip()):
                raise SystemExit(f"FAIL: unauthorized macro in {rel}:{lineno}: {s}")
        if s.startswith("set_option "):
            if s not in allowed_set_opts:
                raise SystemExit(f"FAIL: unauthorized set_option in {rel}:{lineno}: {s}")
        if rel != "lean/KernelAudit.lean" and re.match(r"^(import\s+Lean\b|#eval\b)", s):
            raise SystemExit(f"FAIL: import Lean or #eval forbidden in {rel}:{lineno}")
print("STATIC_HYGIENE_OK=1")
'

echo "=== [2/6] Zero-Float C++20 Dyadic Interval Prover Build & Live Replay ==="
python3 -I -B -c '
import pathlib, re
src = pathlib.Path("src/verify_h1_interval_cover.cpp").read_text(encoding="utf-8")
out = []
i, n = 0, len(src)
while i < n:
    if src[i:i+2] == "//":
        while i < n and src[i] != "\n":
            i += 1
    elif src[i:i+2] == "/*":
        end = src.find("*/", i + 2)
        if end == -1:
            raise SystemExit("unterminated C++ block comment")
        out.append("\n" * src[i:end+2].count("\n"))
        i = end + 2
    elif src[i] == "\"":
        i += 1
        while i < n:
            if src[i] == "\\" and i + 1 < n:
                i += 2
            elif src[i] == "\"":
                i += 1
                break
            else:
                i += 1
        out.append(" ")
    elif src[i] == "\x27":
        i += 1
        while i < n:
            if src[i] == "\\" and i + 1 < n:
                i += 2
            elif src[i] == "\x27":
                i += 1
                break
            else:
                i += 1
        out.append(" ")
    else:
        out.append(src[i])
        i += 1
code = "".join(out)
m = re.search(r"\b(float|double|cmath|math\.h|sin|cos|sqrt|acos|atan2|ldexp|frexp)\b|[0-9]+\.[0-9]+", code)
if m:
    raise SystemExit(f"FAIL: floating-point token {m.group(0)!r} in C++ interval prover")
'
c++ -std=c++20 -O3 -Wall -Wextra -Werror -pthread src/verify_h1_interval_cover.cpp -o "$TMPDIR_RUN/verify_h1_interval_cover"
"$TMPDIR_RUN/verify_h1_interval_cover" --all --threads 6 --write-receipt "$TMPDIR_RUN/interval_live.json" > "$TMPDIR_RUN/interval_live.out" 2> "$TMPDIR_RUN/interval_live.err"
if [ -s "$TMPDIR_RUN/interval_live.err" ]; then
  echo "FAIL: non-empty stderr from C++ interval prover" >&2
  cat "$TMPDIR_RUN/interval_live.err" >&2
  exit 1
fi
grep -qx "INTERVAL_SELFTEST_OK=1" "$TMPDIR_RUN/interval_live.out"
diff -u data/h1_interval_receipt.json "$TMPDIR_RUN/interval_live.json"
echo "CPP_INTERVAL_COVER_REPLAY_OK=1"

echo "=== [3/6] Exact Algebraic Oracle & 25/25 Kind-Pinned Fault Suite (3-Mode -I Parity) ==="
PRE_VERDICT_SHA="$(shasum -a 256 data/h1_counterfactual_verdict.json | awk '{print $1}')"
if [ "$PRE_VERDICT_SHA" != "$EXPECTED_VERDICT_SHA" ]; then
  echo "FAIL: pre-run verdict sha $PRE_VERDICT_SHA != pinned $EXPECTED_VERDICT_SHA" >&2
  exit 1
fi

run_oracle_mode() {
  local tag="$1"
  shift
  if ! python3 "$@" src/verify_h1_stability.py --fault-test > "$TMPDIR_RUN/${tag}.out" 2> "$TMPDIR_RUN/${tag}.err"; then
    echo "FAIL: oracle mode $tag failed:" >&2
    cat "$TMPDIR_RUN/${tag}.err" >&2
    exit 1
  fi
  if [ -s "$TMPDIR_RUN/${tag}.err" ]; then
    echo "FAIL: non-empty stderr in $tag:" >&2
    cat "$TMPDIR_RUN/${tag}.err" >&2
    exit 1
  fi
}

run_oracle_mode m1 -I -B
run_oracle_mode m2 -I -O -B
run_oracle_mode m3 -I -B -W error

POST_VERDICT_SHA="$(shasum -a 256 data/h1_counterfactual_verdict.json | awk '{print $1}')"
if [ "$PRE_VERDICT_SHA" != "$POST_VERDICT_SHA" ]; then
  echo "FAIL: shipped verdict modified during oracle run" >&2
  exit 1
fi

diff -u "$TMPDIR_RUN/m1.out" "$TMPDIR_RUN/m2.out"
diff -u "$TMPDIR_RUN/m1.out" "$TMPDIR_RUN/m3.out"
ORACLE_SHA="$(shasum -a 256 "$TMPDIR_RUN/m1.out" | awk '{print $1}')"
echo "ORACLE_3MODE_PARITY_SHA256=$ORACLE_SHA"

sed '$d' "$TMPDIR_RUN/m1.out" > "$TMPDIR_RUN/live_receipts.json"
diff -u data/h1_exact_receipts.json "$TMPDIR_RUN/live_receipts.json"
python3 -I -B -c '
import json, sys
def no_dupes(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise SystemExit(f"duplicate JSON key: {k}")
        d[k] = v
    return d
doc = json.loads(open(sys.argv[1], encoding="utf-8").read(), object_pairs_hook=no_dupes)
fs = doc["fault_suite"]
cg = doc["counterfactual_verdict_graded"]
sv = doc["shipped_verdict_check"]
if doc["vendored_harness_files_pinned"] != 12:
    raise SystemExit("bad vendor pin count")
if (fs["fault_tests_passed"], fs["fault_tests_total"], fs["distinct_error_kinds"], fs["clean_twins_passed"]) != (25, 25, 25, 25):
    raise SystemExit(f"bad fault counts: {fs}")
if type(cg["all_gates_passed"]) is not bool or cg["all_gates_passed"] is not True:
    raise SystemExit(f"bad all_gates_passed: {cg}")
if cg["final_score"] != "1.000000000000" or type(cg["harness_selftest_passed"]) is not bool or cg["harness_selftest_passed"] is not True:
    raise SystemExit(f"bad counterfactual grade: {cg}")
if sv["shipped_verdict_byte_exact"] is not True or sv["shipped_grade_exact_match"] is not True:
    raise SystemExit(f"bad shipped verdict check: {sv}")
print("ORACLE_PINNED_COUNTS_OK=1")
' "$TMPDIR_RUN/live_receipts.json"

echo "=== [4/6] Direct Vendored counterfactual-harness CLI Replay & Part I FP32 Demo Parity ==="
python3 -I -B -c 'import sys, runpy; sys.path.insert(0, "vendor"); sys.argv = ["counterfactual_harness", "self-test"]; runpy.run_module("counterfactual_harness", run_name="__main__")' > "$TMPDIR_RUN/cf_selftest.json" 2> /dev/null
python3 -I -B -c 'import sys, runpy; sys.path.insert(0, "vendor"); sys.argv = ["counterfactual_harness", "grade", "data/h1_counterfactual_verdict.json"]; runpy.run_module("counterfactual_harness", run_name="__main__")' > "$TMPDIR_RUN/cf_grade.json"
python3 -I -B -c '
import json, sys
def no_dupes(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise SystemExit(f"duplicate JSON key: {k}")
        d[k] = v
    return d
st = json.loads(open(sys.argv[1], encoding="utf-8").read(), object_pairs_hook=no_dupes)
live = json.loads(open(sys.argv[2], encoding="utf-8").read(), object_pairs_hook=no_dupes)
saved = json.loads(open(sys.argv[3], encoding="utf-8").read(), object_pairs_hook=no_dupes)
receipts = json.loads(open(sys.argv[4], encoding="utf-8").read(), object_pairs_hook=no_dupes)
json.loads(open(sys.argv[5], encoding="utf-8").read(), object_pairs_hook=no_dupes)
if type(st.get("all_passed")) is not bool or st.get("all_passed") is not True:
    raise SystemExit("counterfactual_harness self-test failed")
if type(saved.get("all_gates_passed")) is not bool or saved.get("all_gates_passed") is not True:
    raise SystemExit("saved all_gates_passed must be bool True")
expected_vsha = receipts["counterfactual_verdict_graded"]["verdict_sha256"]
live_sha = live.get("verdict_sha256")
if live_sha != expected_vsha:
    raise SystemExit(f"CLI verdict_sha256 {live_sha} != live oracle {expected_vsha}")
def exact_typed_eq(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact_typed_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(exact_typed_eq(x, y) for x, y in zip(a, b))
    return a == b
for k, v in live.items():
    if not exact_typed_eq(saved.get(k), v):
        raise SystemExit(f"CLI grade mismatch on {k}: {v} != {saved.get(k)}")
extra_keys = set(saved.keys()) - set(live.keys())
if extra_keys != {"harness_source", "harness_selftest_passed"}:
    raise SystemExit(f"unexpected extra keys in saved grade: {extra_keys}")
if type(saved["harness_selftest_passed"]) is not bool or saved["harness_selftest_passed"] is not True:
    raise SystemExit("saved harness_selftest_passed is not bool True")
src = saved["harness_source"]
if src != "Foundation-0/counterfactual-harness (vendored, digest-pinned)":
    raise SystemExit(f"unexpected harness_source: {src}")
print("CF_CLI_GRADE_OK score=" + live["final_score"] + " verdict_sha256=" + live["verdict_sha256"])
' "$TMPDIR_RUN/cf_selftest.json" "$TMPDIR_RUN/cf_grade.json" data/h1_counterfactual_grade.json "$TMPDIR_RUN/live_receipts.json" data/h1_counterfactual_verdict.json

python3 -I -B src/run_h1_fp32_demo.py > "$TMPDIR_RUN/fp32_live.json" 2> "$TMPDIR_RUN/fp32_live.err"
if [ -s "$TMPDIR_RUN/fp32_live.err" ]; then
  echo "FAIL: non-empty stderr from Part I FP32 demo" >&2
  cat "$TMPDIR_RUN/fp32_live.err" >&2
  exit 1
fi
diff -u data/h1_part_i_fp32_demo.json "$TMPDIR_RUN/fp32_live.json"
echo "PART_I_FP32_DEMO_REPLAY_OK=1"

echo "=== [5/6] Pure-Init Lean v4.36.0 Build, 149 Signatures, 3,059-Const Kernel Audit, Axiom Diff & leanchecker ==="
(
  cd "$ROOT/lean"
  LEAN_NUM_THREADS=1 lake build
  LEAN_NUM_THREADS=1 lake env lean -DwarningAsError=true CheckSignatures.lean
  echo "LEAN_149_SIGNATURES_OK=1"
  LEAN_NUM_THREADS=1 lake env lean -DwarningAsError=true KernelAudit.lean > "$TMPDIR_RUN/kernel_audit.txt"
  grep -qx "H1_KERNEL_AUDIT_ALL_3059_ZERO_AXIOMS_OK=1" "$TMPDIR_RUN/kernel_audit.txt"
  echo "LEAN_KERNEL_AUDIT_3059_ZERO_AXIOMS_OK=1"
  LEAN_NUM_THREADS=1 lake env lean -DwarningAsError=true VerifyAxioms.lean > "$TMPDIR_RUN/axioms.txt"
  diff -u spinor_barrington_axioms_receipt.txt "$TMPDIR_RUN/axioms.txt"
  ZERO_AX_COUNT="$(grep -c "does not depend on any axioms" "$TMPDIR_RUN/axioms.txt")"
  TOTAL_AX_LINES="$(wc -l < "$TMPDIR_RUN/axioms.txt" | tr -d ' ')"
  if [ "$ZERO_AX_COUNT" != "716" ] || [ "$TOTAL_AX_LINES" != "716" ]; then
    echo "FAIL: expected 716/716 zero-axiom lines, got $ZERO_AX_COUNT/$TOTAL_AX_LINES" >&2
    exit 1
  fi
  echo "LEAN_AXIOM_AUDIT_OK count=$ZERO_AX_COUNT distinct=716 axioms=[]"
  LEAN_NUM_THREADS=1 lake env leanchecker --fresh SpinorBarrington
  LEAN_NUM_THREADS=1 lake env leanchecker --fresh VerifyAxioms
  LEAN_NUM_THREADS=1 lake env leanchecker --fresh CheckSignatures
  echo "LEANCHECKER_FRESH_3OF3_OK=1"
)

echo "=== [6/6] Final Hygiene, Snapshot Manifest Re-Check & Bidirectional File-Set Diff ==="
if find "$ROOT" -path "$ROOT/lean/.lake" -prune -o \( -name '__pycache__' -o -name '*.pyc' \) -print | grep -q .; then
  echo "FAIL: bytecode created during run" >&2
  exit 1
fi
diff -u "$TMPDIR_RUN/SHA256SUMS.orig" SHA256SUMS
shasum -a 256 --strict -c "$TMPDIR_RUN/SHA256SUMS.orig" > /dev/null
POST_SYMLINKS="$(find . -path './lean/.lake' -prune -o -type l -print)"
if [ -n "$POST_SYMLINKS" ]; then
  echo "FAIL: post-run symlink detected: $POST_SYMLINKS" >&2
  exit 1
fi
(
  cd "$ROOT"
  find . ! -type d \
    ! -path './SHA256SUMS' \
    ! -path './lean/.lake/*' \
    | sed 's|^\./||' | sort
) > "$TMPDIR_RUN/actual_post_files.txt"
diff -u "$TMPDIR_RUN/manifest_files.txt" "$TMPDIR_RUN/actual_post_files.txt"
echo "MANIFEST_POST_BIDIRECTIONAL_OK count=$TRACKED_COUNT"
echo "H1_R4_ALL_GREEN=1"
