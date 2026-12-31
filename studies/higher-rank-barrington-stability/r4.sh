#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

# ---- symlink ban on the script, its directory, the bundle root and every ancestor ----
SCRIPT_DIR="$(dirname "$0")"
if [ -L "$0" ] || [ -L "$SCRIPT_DIR" ]; then
  echo "FAIL: symlinked script or bundle directory forbidden" >&2
  exit 1
fi
LOGICAL_ROOT="$(cd -L "$SCRIPT_DIR" && pwd -L)"
PHYSICAL_ROOT="$(cd -P "$SCRIPT_DIR" && pwd -P)"
if [ -L "$LOGICAL_ROOT" ]; then
  echo "FAIL: symlinked bundle root forbidden: $LOGICAL_ROOT" >&2
  exit 1
fi
NORM_LOGICAL="$LOGICAL_ROOT"
if [ "$(uname -s)" = "Darwin" ]; then
  # macOS ships /tmp and /var as system links into /private
  case "$NORM_LOGICAL" in
    /tmp | /tmp/* | /var | /var/*) NORM_LOGICAL="/private$NORM_LOGICAL" ;;
  esac
fi
WALK="$NORM_LOGICAL"
while [ "$WALK" != "/" ] && [ -n "$WALK" ]; do
  if [ -L "$WALK" ]; then
    echo "FAIL: symlinked ancestor forbidden: $WALK" >&2
    exit 1
  fi
  WALK="$(dirname "$WALK")"
done
if [ "$NORM_LOGICAL" != "$PHYSICAL_ROOT" ]; then
  echo "FAIL: logical and physical bundle roots differ ($LOGICAL_ROOT, $PHYSICAL_ROOT)" >&2
  exit 1
fi
ROOT="$PHYSICAL_ROOT"
cd "$ROOT"

if [ -L lean ] || [ -L lean/.lake ] || [ -e lean/.lake ]; then
  echo "FAIL: existing or symlinked lean/.lake forbidden (cold build required)" >&2
  exit 1
fi

EXPECTED_MANIFEST_COUNT=61
EXPECTED_VERDICT_SHA="b8f6e2f813069a0978e4eb341361338b790b0994949a2dd0c2ed52b8bd1054d3"
EXPECTED_RECEIPT_SHAPE_SHA="2f071b8fca2e6c0f1542a4fceca3a7821ad66dacb226150ec2a49393667a08bb"
EXPECTED_BUNDLE_TREE_SHA="86f251bf2835fdb484f75a067b7c2d18b894265e5338bcfbcd0c5918a9a7d5fe"
EXPECTED_DIRS=".
./data
./lean
./lean/HigherRankBarrington
./src
./vendor
./vendor/counterfactual_harness"

# only directories and regular files: no symlink, named pipe, socket or device
check_entry_types() {
  local found
  found="$(find . -path './lean/.lake' -prune -o ! -type d ! -type f -print)"
  if [ -n "$found" ]; then
    echo "FAIL: entry that is neither a directory nor a regular file: $found" >&2
    exit 1
  fi
}
check_directories() {
  local found
  found="$(find . -path './lean/.lake' -prune -o -type d -print | sort)"
  if [ "$found" != "$EXPECTED_DIRS" ]; then
    echo "FAIL: directory inventory differs from the pinned list:" >&2
    echo "$found" >&2
    exit 1
  fi
}
list_files() {
  find . -path './lean/.lake' -prune -o ! -type d ! -path './SHA256SUMS' -print | sed 's|^\./||' | sort
}
check_entry_types
check_directories

TMPDIR_RUN="$(mktemp -d "${TMPDIR:-/tmp}/h2_r4.XXXXXX")"
cleanup() {
  rm -rf "$TMPDIR_RUN" "$ROOT/lean/.lake"
}
trap cleanup EXIT

# Strict JSON reader shared by every inline parser below: no repeated key, no fractional or non-finite number,
# exact types, exact key sets.
read -r -d '' STRICT_PY <<'PY' || true
import hashlib, json, sys

def die(message):
    raise SystemExit("FAIL: " + message)

def pairs(items):
    out = {}
    for k, v in items:
        if k in out:
            die(f"duplicate JSON key {k}")
        out[k] = v
    return out

def refuse(token):
    die(f"inexact JSON number {token}")

def load(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_float=refuse, parse_constant=refuse)
    except ValueError as exc:
        die(f"malformed JSON: {exc}")

def read(path):
    with open(path, "rb") as handle:
        return handle.read()

def keys(value, want, where):
    if type(value) is not dict or set(value) != set(want):
        die(f"{where}: wrong key set")

def exact(value, want, where):
    if type(value) is not type(want) or value != want:
        die(f"{where}: {value!r}")

def same(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if type(a) is list:
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b

def shape(value):
    if type(value) is dict:
        return {k: shape(v) for k, v in value.items()}
    if type(value) is list:
        return [shape(v) for v in value]
    if type(value) not in (str, int, bool):
        die(f"unexpected JSON type {type(value).__name__}")
    return type(value).__name__

def oracle(path):
    """Oracle output: a JSON body, then one digest line that must equal the digest of that body."""
    mark = b"\nH2_ORACLE_JSON_BODY_SHA256="
    raw = read(path)
    body, found, tail = raw.rpartition(mark)
    if not found or raw.count(mark) != 1 or raw.count(mark[1:]) != 1 or tail[-1:] != b"\n":
        die("oracle output must end with one digest line")
    digest = tail[:-1]
    if len(digest) != 64 or any(c not in b"0123456789abcdef" for c in digest):
        die(f"malformed oracle digest {digest!r}")
    if digest.decode("ascii") != hashlib.sha256(body).hexdigest():
        die("oracle digest differs from the digest of the printed body")
    return load(body)
PY

echo "=== [1/6] Manifest snapshot, bundle digests and static checks ==="
test -f SHA256SUMS
if grep -nvE '^[0-9a-f]{64}  [A-Za-z0-9_./-]+$' SHA256SUMS >&2; then
  echo "FAIL: malformed line in SHA256SUMS" >&2
  exit 1
fi
if grep -nE '(^| )\.\./|/\.\./|/\.\.$|  /' SHA256SUMS >&2; then
  echo "FAIL: path outside the bundle in SHA256SUMS" >&2
  exit 1
fi
if ! sort -c -k2 SHA256SUMS 2> /dev/null || [ -n "$(awk '{print $2}' SHA256SUMS | sort | uniq -d)" ]; then
  echo "FAIL: SHA256SUMS is not in canonical order or repeats a path" >&2
  exit 1
fi
TRACKED_COUNT="$(wc -l < SHA256SUMS | tr -d ' ')"
if [ "$TRACKED_COUNT" != "$EXPECTED_MANIFEST_COUNT" ]; then
  echo "FAIL: expected $EXPECTED_MANIFEST_COUNT manifest entries, got $TRACKED_COUNT" >&2
  exit 1
fi
cp SHA256SUMS "$TMPDIR_RUN/SHA256SUMS.orig"
if ! shasum -a 256 --strict -c "$TMPDIR_RUN/SHA256SUMS.orig" > "$TMPDIR_RUN/sha_check.out" 2>&1; then
  cat "$TMPDIR_RUN/sha_check.out" >&2
  exit 1
fi
R4_SHA="$(shasum -a 256 r4.sh | awk '{print $1}')"
if [ "$(awk '$2 == "r4.sh" {print $1}' "$TMPDIR_RUN/SHA256SUMS.orig")" != "$R4_SHA" ]; then
  echo "FAIL: r4.sh digest differs from the manifest" >&2
  exit 1
fi
TREE_SHA="$(grep -v '  r4\.sh$' "$TMPDIR_RUN/SHA256SUMS.orig" | shasum -a 256 | awk '{print $1}')"
if [ "$TREE_SHA" != "$EXPECTED_BUNDLE_TREE_SHA" ]; then
  echo "FAIL: bundle tree digest $TREE_SHA differs from pinned $EXPECTED_BUNDLE_TREE_SHA" >&2
  exit 1
fi
VERDICT_SHA="$(shasum -a 256 data/h2_counterfactual_verdict.json | awk '{print $1}')"
if [ "$VERDICT_SHA" != "$EXPECTED_VERDICT_SHA" ]; then
  echo "FAIL: verdict digest $VERDICT_SHA differs from pinned $EXPECTED_VERDICT_SHA" >&2
  exit 1
fi
awk '{print $2}' "$TMPDIR_RUN/SHA256SUMS.orig" | sort > "$TMPDIR_RUN/manifest_files.txt"
list_files > "$TMPDIR_RUN/actual_files.txt"
diff -u "$TMPDIR_RUN/manifest_files.txt" "$TMPDIR_RUN/actual_files.txt"
echo "MANIFEST_OK count=$TRACKED_COUNT tree=$TREE_SHA"
echo "R4_SHA256=$R4_SHA"

HOST_RE="$(printf '\x2fUsers\x2f|\x2fhome\x2f|\x7e\x2f')"
while IFS= read -r rel; do
  if grep -q $'\r' "$rel"; then
    echo "FAIL: CRLF in $rel" >&2
    exit 1
  fi
  if grep -qE "$HOST_RE" "$rel"; then
    echo "FAIL: host path in $rel" >&2
    exit 1
  fi
done < "$TMPDIR_RUN/manifest_files.txt"

if [ "$(tr -d '\n' < lean/lean-toolchain)" != "leanprover/lean4:v4.36.0" ]; then
  echo "FAIL: unexpected lean-toolchain" >&2
  exit 1
fi
if [ "$(grep -c '^moreLeanArgs = \["-DwarningAsError=true"\]$' lean/lakefile.toml)" != "3" ]; then
  echo "FAIL: warningAsError must be set on all three Lean targets" >&2
  exit 1
fi
if [ "$(grep -c 'autoImplicit' lean/lakefile.toml)" != "3" ] \
  || [ "$(grep -A 3 '^\[\[lean_lib\]\]$' lean/lakefile.toml | grep -c '^leanOptions = { autoImplicit = false }$')" != "3" ]; then
  echo "FAIL: autoImplicit = false must be set on all three Lean targets" >&2
  exit 1
fi
echo "LAKE_OPTIONS_OK targets=3 warningAsError=true autoImplicit=false"

python3 -I -B -c '
import pathlib, re

def strip(text, line_mark, open_mark, close_mark, nested, raw_strings):
    """Remove comments, string literals and character literals."""
    out, i, n, depth = [], 0, len(text), 0
    while i < n:
        two = text[i:i+2]
        if depth:
            if nested and two == open_mark:
                depth += 1
                i += 2
            elif two == close_mark:
                depth -= 1
                i += 2
            else:
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        raw = re.match(r"r(#*)\"", text[i:i+40]) if raw_strings and (i == 0 or not (text[i-1].isalnum() or text[i-1] in "_.\x27")) else None
        if two == open_mark:
            depth = 1
            out.append(" ")
            i += 2
        elif two == line_mark:
            while i < n and text[i] != "\n":
                i += 1
        elif raw:
            end = text.find("\"" + raw.group(1), i + raw.end())
            if end < 0:
                raise SystemExit("FAIL: unterminated raw string")
            stop = end + 1 + len(raw.group(1))
            out.append(" " + "\n" * text[i:stop].count("\n"))
            i = stop
        elif text[i] == "\"":
            i += 1
            while i < n and text[i] != "\"":
                if text[i] == "\n":
                    out.append("\n")
                i += 2 if text[i] == "\\" else 1
            i += 1
            out.append(" ")
        elif text[i] == "\x27" and re.match(r"\x27(\\.|[^\\\x27\n])\x27", text[i:i+4]):
            i += re.match(r"\x27(\\.|[^\\\x27\n])\x27", text[i:i+4]).end()
            out.append(" ")
        else:
            out.append(text[i])
            i += 1
    if depth:
        raise SystemExit("FAIL: unterminated comment")
    return "".join(out)

cpp = strip(pathlib.Path("src/verify_h2_phase_cover.cpp").read_text(encoding="utf-8"), "//", "/*", "*/", False, False)
bad = re.search(r"\b(float|double|_Float\w*|__float\w*|float_t|double_t|strtod|strtof|stod|stof|stold|atof|sqrt|sqrtf|sqrtl|cmath|cfloat|complex|ofstream|fopen|fwrite|system|popen)\b|<math\.h>|\b\d+\.\d*|\B\.\d+|\b(?!0[xX])\d+[eE][-+]?\d+", cpp)
if bad:
    raise SystemExit(f"FAIL: forbidden C++ token {bad.group(0)!r}")
print("CPP_ZERO_FLOAT_SCAN_OK=1")

LIB = re.compile(r"\b(sorry|sorryAx|admit|axiom|axioms|Classical|choice|native_decide|ofReduceBool|trustCompiler|unsafe|implemented_by|extern|csimp|Float|Float32|partial|opaque|set_option|macro|macro_rules|elab|elab_rules|syntax|notation|initialize|run_cmd|run_tac|run_meta)\b|#\w+")
CHECK = re.compile(r"\b(sorry|sorryAx|admit|axiom|Classical|native_decide|ofReduceBool|trustCompiler|unsafe|implemented_by|extern|csimp|Float|Float32|partial|opaque|set_option|macro|macro_rules|elab|elab_rules|syntax|initialize|run_cmd|addDecl|modifyEnv|setEnv)\b")
AUDIT = re.compile(r"#print axioms HigherRankBarrington\.[A-Za-z0-9_.\x27]+")
files = sorted(p for p in pathlib.Path("lean").rglob("*.lean") if ".lake" not in p.parts)
theorems = 0
for p in files:
    rel = p.as_posix()
    code = strip(p.read_text(encoding="utf-8"), "--", "/-", "-/", True, True)
    lines = [ln.strip() for ln in code.splitlines() if ln.strip()]
    if rel == "lean/VerifyAxioms.lean":
        if lines[0] != "import HigherRankBarrington" or not all(AUDIT.fullmatch(ln) for ln in lines[1:]):
            raise SystemExit("FAIL: unexpected line in VerifyAxioms.lean")
        continue
    if rel == "lean/CheckSignatures.lean":
        if code.count("set_option autoImplicit false\n") != 1:
            raise SystemExit("FAIL: CheckSignatures.lean must switch autoImplicit off")
        code = code.replace("set_option autoImplicit false\n", "\n")
        bad = CHECK.search(code)
        if bad or re.findall(r"#\w+", code) != ["#eval"]:
            raise SystemExit(f"FAIL: forbidden token in {rel}: {bad.group(0) if bad else code.count(chr(35))}")
        continue
    bad = LIB.search(code)
    if bad:
        raise SystemExit(f"FAIL: forbidden token {bad.group(0)!r} in {rel}")
    if any(ln.startswith("import ") and not re.fullmatch(r"import HigherRankBarrington\.\w+", ln) for ln in lines):
        raise SystemExit(f"FAIL: foreign import in {rel}")
    theorems += len(re.findall(r"(?m)^theorem\b", code))
if theorems != 371:
    raise SystemExit(f"FAIL: expected 371 theorems, found {theorems}")
print(f"LEAN_SOURCE_SCAN_OK files={len(files)} theorems={theorems}")
'

echo "=== [2/6] C++20 integer interval cover with address and undefined-behaviour sanitizers ==="
CXX_BIN="${CXX:-c++}"
"$CXX_BIN" -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all \
  src/verify_h2_phase_cover.cpp -o "$TMPDIR_RUN/phase_cover"
"$TMPDIR_RUN/phase_cover" --selftest > "$TMPDIR_RUN/cpp_selftest.out" 2> "$TMPDIR_RUN/cpp_selftest.err"
"$TMPDIR_RUN/phase_cover" > "$TMPDIR_RUN/phase_cover.json" 2> "$TMPDIR_RUN/phase_cover.err"
for e in cpp_selftest phase_cover; do
  if [ -s "$TMPDIR_RUN/$e.err" ]; then
    echo "FAIL: stderr output from $e" >&2
    cat "$TMPDIR_RUN/$e.err" >&2
    exit 1
  fi
done
grep -qx 'H2_CPP_SELFTEST_OK=1 checks=1355' "$TMPDIR_RUN/cpp_selftest.out"
cat "$TMPDIR_RUN/cpp_selftest.out"
diff -u data/h2_phase_cover_receipt.json "$TMPDIR_RUN/phase_cover.json"
echo "PHASE_COVER_OK cells=1972+18470 unresolved=0"

echo "=== [3/6] Exact Python oracle: three modes with faults, one plain run ==="
python3 -I -B src/verify_h2_higher_rank.py --fault-test > "$TMPDIR_RUN/m1.out" 2> "$TMPDIR_RUN/m1.err" &
PID1=$!
python3 -I -O -B src/verify_h2_higher_rank.py --fault-test > "$TMPDIR_RUN/m2.out" 2> "$TMPDIR_RUN/m2.err" &
PID2=$!
python3 -I -B -W error src/verify_h2_higher_rank.py --fault-test > "$TMPDIR_RUN/m3.out" 2> "$TMPDIR_RUN/m3.err" &
PID3=$!
python3 -I -B src/verify_h2_higher_rank.py > "$TMPDIR_RUN/plain.out" 2> "$TMPDIR_RUN/plain.err" &
PID4=$!
ORACLE_RC=0
wait "$PID1" || ORACLE_RC=1
wait "$PID2" || ORACLE_RC=1
wait "$PID3" || ORACLE_RC=1
wait "$PID4" || ORACLE_RC=1
for m in m1 m2 m3 plain; do
  if [ "$ORACLE_RC" -ne 0 ] || [ -s "$TMPDIR_RUN/$m.err" ]; then
    echo "FAIL: oracle run failed or wrote to stderr ($m)" >&2
    cat "$TMPDIR_RUN/$m.err" >&2
    exit 1
  fi
done
diff -u "$TMPDIR_RUN/m1.out" "$TMPDIR_RUN/m2.out"
diff -u "$TMPDIR_RUN/m1.out" "$TMPDIR_RUN/m3.out"
sed '$d' "$TMPDIR_RUN/m1.out" > "$TMPDIR_RUN/live_receipts.json"
diff -u data/h2_exact_receipts.json "$TMPDIR_RUN/live_receipts.json"
python3 -I -B -c "$STRICT_PY"'

full, plain, shipped = oracle(sys.argv[1]), oracle(sys.argv[2]), load(read(sys.argv[3]))
shape_sha, verdict_sha = sys.argv[4:]
found = hashlib.sha256(json.dumps(shape(full), sort_keys=True).encode("utf-8")).hexdigest()
if found != shape_sha:
    die(f"receipt keys or types differ from the pinned shape: {found}")
if not same(full, shipped):
    die("live receipt differs from the shipped receipt")
suite = full.pop("fault_suite")
if not same(full, plain):
    die("plain run and fault run disagree outside the fault section")

keys(suite, ("faults_caught", "clean_twins_passed", "distinct_kinds", "kinds", "rows", "identity_arm_final_scores"), "fault section")
for name, want in (("faults_caught", 58), ("clean_twins_passed", 58), ("distinct_kinds", 42)):
    exact(suite[name], want, name)
kinds, rows = suite["kinds"], suite["rows"]
if type(kinds) is not list or len(kinds) != 42 or any(type(k) is not str for k in kinds) or len(set(kinds)) != 42:
    die("fault kinds must be 42 distinct strings")
if type(rows) is not list or len(rows) != 58:
    die("fault rows must be a list of 58")
for row in rows:
    keys(row, ("fault", "kind"), "fault row")
    if type(row["fault"]) is not str or type(row["kind"]) is not str:
        die("fault row types")
if len({row["fault"] for row in rows}) != 58 or {row["kind"] for row in rows} != set(kinds):
    die("fault rows repeat a name or miss a kind")
zero = "0.000000000000"
arms = ("basis_change", "transpose", "scaling_17_13")
if not same(suite["identity_arm_final_scores"], {a: {"schur": zero, "rank": zero, "schur+rank": zero} for a in arms}):
    die("an identity arm did not get the hard zero from the vendored grader")

cf = full["counterfactual"]
if not same(cf, {"all_gates_passed": True, "final_score": "1.000000000000", "frames": 24, "verdict_sha256": verdict_sha}):
    die("counterfactual section")
exact(full["vendored_harness_files"], 12, "vendored file count")
if not same(full["bundle_inventory"], {"manifest_entries": 61, "directories": 6}):
    die("bundle inventory section")
print("ORACLE_COUNTS_OK faults=58 clean_twins=58 kinds=42 identity_arms=3 frames=24 vendored=12")
' "$TMPDIR_RUN/m1.out" "$TMPDIR_RUN/plain.out" data/h2_exact_receipts.json "$EXPECTED_RECEIPT_SHAPE_SHA" "$EXPECTED_VERDICT_SHA"
tail -n 1 "$TMPDIR_RUN/m1.out"
echo "ORACLE_3MODE_FULL_STDOUT_SHA256=$(shasum -a 256 "$TMPDIR_RUN/m1.out" | awk '{print $1}')"

echo "=== [4/6] Vendored counterfactual-harness command line replay ==="
harness() {
  python3 -I -B -c 'import sys, runpy; sys.path.insert(0, "vendor"); sys.argv = ["counterfactual_harness"] + sys.argv[1:]; runpy.run_module("counterfactual_harness", run_name="__main__")' "$@"
}
if ! harness self-test > "$TMPDIR_RUN/cf_selftest.json" 2> "$TMPDIR_RUN/cf_selftest.err"; then
  cat "$TMPDIR_RUN/cf_selftest.err" >&2
  exit 1
fi
# The self-test command prints one line about the host to stderr. Its label is one of the values that the
# vendored code can produce. Any other byte is a failure.
NET_OK=0
for label in unavailable unshare-user-net-pid unshare-rn; do
  if printf 'network isolation: %s\n' "$label" | cmp -s - "$TMPDIR_RUN/cf_selftest.err"; then
    NET_OK=1
  fi
done
if [ "$NET_OK" != "1" ]; then
  echo "FAIL: unexpected stderr from the harness self-test" >&2
  cat "$TMPDIR_RUN/cf_selftest.err" >&2
  exit 1
fi
if ! harness grade data/h2_counterfactual_verdict.json > "$TMPDIR_RUN/cf_grade.json" 2> "$TMPDIR_RUN/cf_grade.err" \
  || [ -s "$TMPDIR_RUN/cf_grade.err" ]; then
  echo "FAIL: harness grade failed or wrote to stderr" >&2
  cat "$TMPDIR_RUN/cf_grade.err" >&2
  exit 1
fi
python3 -I -B -c "$STRICT_PY"'

selftest, live, saved, receipts = [load(read(p)) for p in sys.argv[1:]]
names = (
    "symlink_escape", "non_regular_file_read", "decoy_does_not_collapse", "mirror_flip_changes_answer",
    "gain_shift_changes_answer", "positive_control_missed", "frame_count_mismatch", "claim_without_prerequisite",
    "context_cliff_breach", "weak_slice_hidden_by_mean", "scratch_survives_purge", "staged_input_tampered",
    "isolation_claim_is_false",
)
want = {
    "schema": "counterfactual_harness.self_test.v1", "faults_planted": 13, "faults_rejected": 13, "all_passed": True,
    "checks": {n: {"fault_rejected": True, "clean_case_accepted": True} for n in names},
}
keys(selftest, want, "self-test")
keys(selftest["checks"], names, "self-test checks")
for name in names:
    keys(selftest["checks"][name], ("fault_rejected", "clean_case_accepted"), f"self-test row {name}")
if not same(selftest, want):
    die("harness self-test")

# the shipped grade adds one field that says where the grader came from
keys(saved, list(live) + ["harness_source"], "shipped grade")
exact(saved.pop("harness_source"), "Foundation-0/counterfactual-harness (vendored, 12/12 digest-pinned)", "harness_source")
if not same(live, saved):
    die(f"command line grade differs from the shipped grade: {live}")
keys(live, (
    "schema", "all_gates_passed", "gates", "eps", "slice_count", "normalized_slices", "slices_above_ceiling",
    "smoothed_product", "ungated_score", "score_is_exact", "final_score", "verdict_sha256",
), "grade")
keys(live["gates"], ("decoy_collapse", "equivariance", "positive_control", "frame_parity"), "grade gates")
for name, gate in live["gates"].items():
    keys(gate, ("passed", "metric", "bound", "detail"), f"gate {name}")
    exact(gate["passed"], True, f"gate {name}")
exact(live["final_score"], "1.000000000000", "final_score")
exact(live["all_gates_passed"], True, "all_gates_passed")
exact(live["verdict_sha256"], receipts["counterfactual"]["verdict_sha256"], "verdict digest")
print("CF_SELFTEST_OK checks=13/13")
print("CF_CLI_GRADE_OK score=" + live["final_score"] + " verdict_sha256=" + live["verdict_sha256"])
' "$TMPDIR_RUN/cf_selftest.json" "$TMPDIR_RUN/cf_grade.json" data/h2_counterfactual_grade.json data/h2_exact_receipts.json

echo "=== [5/6] Cold Lean build, signature check, axiom audit and three fresh kernel replays ==="
export LEAN_NUM_THREADS=1
(
  cd lean
  lake build > "$TMPDIR_RUN/lake_build.txt" 2>&1 || { cat "$TMPDIR_RUN/lake_build.txt" >&2; exit 1; }
  if grep -qiE 'warning|error' "$TMPDIR_RUN/lake_build.txt"; then
    echo "FAIL: warning or error in the Lean build" >&2
    cat "$TMPDIR_RUN/lake_build.txt" >&2
    exit 1
  fi
  tail -n 1 "$TMPDIR_RUN/lake_build.txt"
  lake env lean -DwarningAsError=true -DautoImplicit=false CheckSignatures.lean > "$TMPDIR_RUN/check_sigs.txt"
  cat "$TMPDIR_RUN/check_sigs.txt"
  while IFS= read -r want; do
    if ! grep -qxF -- "$want" "$TMPDIR_RUN/check_sigs.txt"; then
      echo "FAIL: signature check did not print: $want" >&2
      exit 1
    fi
  done <<'WANT'
constants=1906 t=1117 d=741 i=14 c=20 r=14
axiom_sets 0=1672 1=198 2=0 3=36 (0 none, 1 propext, 2 Quot.sound, 3 both)
authored_public=801 compiler_aux=49 choice=0 sorry=0 declared=0 sealed=0
theorems_restated=371 definitions_restated=208 algebra_restated=16 generated_constants_compared=1019
structures=14 instance_locks=49 init_only_modules=31
instances_registered=69 axiom_prints_ordered=801
H2_CHECK_SIGNATURES_OK=1
WANT
  lake env lean -DwarningAsError=true -DautoImplicit=false VerifyAxioms.lean > "$TMPDIR_RUN/axioms.txt"
  diff -u h2_axioms_receipt.txt "$TMPDIR_RUN/axioms.txt"
  AX_LINES="$(wc -l < "$TMPDIR_RUN/axioms.txt" | tr -d ' ')"
  if [ "$AX_LINES" != "801" ]; then
    echo "FAIL: expected 801 axiom lines, got $AX_LINES" >&2
    exit 1
  fi
  if grep -vqE "( does not depend on any axioms| depends on axioms: \[propext\]| depends on axioms: \[propext, Quot\.sound\])$" "$TMPDIR_RUN/axioms.txt"; then
    echo "FAIL: forbidden axiom in the audit" >&2
    exit 1
  fi
  echo "LEAN_AXIOM_AUDIT_OK lines=$AX_LINES axiom_free=$(grep -c 'does not depend on any axioms' "$TMPDIR_RUN/axioms.txt") choice=0 sorry=0"
  PIDS=""
  for t in HigherRankBarrington VerifyAxioms CheckSignatures; do
    lake env leanchecker --fresh "$t" > "$TMPDIR_RUN/checker_$t.txt" 2>&1 &
    PIDS="$PIDS $!:$t"
  done
  CHECKER_RC=0
  for entry in $PIDS; do
    if wait "${entry%%:*}"; then
      echo "LEANCHECKER_FRESH_OK target=${entry#*:}"
    else
      echo "FAIL: leanchecker --fresh ${entry#*:}" >&2
      cat "$TMPDIR_RUN/checker_${entry#*:}.txt" >&2
      CHECKER_RC=1
    fi
  done
  [ "$CHECKER_RC" -eq 0 ]
  echo "LEANCHECKER_FRESH_3OF3_OK=1"
)

echo "=== [6/6] Final manifest, digest, entry-type, directory and file-set checks ==="
rm -rf "$ROOT/lean/.lake"
diff -u "$TMPDIR_RUN/SHA256SUMS.orig" SHA256SUMS
shasum -a 256 --strict -c "$TMPDIR_RUN/SHA256SUMS.orig" > /dev/null
if [ "$(shasum -a 256 r4.sh | awk '{print $1}')" != "$R4_SHA" ]; then
  echo "FAIL: r4.sh changed during the run" >&2
  exit 1
fi
check_entry_types
check_directories
list_files > "$TMPDIR_RUN/actual_post_files.txt"
diff -u "$TMPDIR_RUN/manifest_files.txt" "$TMPDIR_RUN/actual_post_files.txt"
echo "FINAL_MANIFEST_OK count=$TRACKED_COUNT"
echo "H2_R4_ALL_GREEN=1"
