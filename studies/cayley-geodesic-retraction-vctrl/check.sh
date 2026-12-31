#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
tmp=$(mktemp -d "$root/.check.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT

oracle="$root/python/verify_cayley_retraction.py"
python3 -I -B "$oracle" > "$tmp/reference"
python3 -I -O -B "$oracle" > "$tmp/optimized"
python3 -I -B -W error "$oracle" > "$tmp/warnings"
sha256sum -c certificate.sha256
(cd "$tmp" && python3 -I -B "$oracle" --write > generated)
cmp certificate.json "$tmp/certificate.json"
cmp certificate.sha256 "$tmp/certificate.sha256"

flags=(-std=c11 -Wall -Wextra -Werror -pedantic)
src=src/cayley_retraction_cert.c
gcc "${flags[@]}" -O3 "$src" -o "$tmp/fast"
gcc "${flags[@]}" -O1 -g -fsanitize=address,undefined "$src" -o "$tmp/sanitized"
"$tmp/fast" > "$tmp/c11"
UBSAN_OPTIONS=halt_on_error=1 "$tmp/sanitized" > "$tmp/sanitizer"
for result in optimized warnings generated c11 sanitizer; do
    cmp "$tmp/reference" "$tmp/$result"
done
cat "$tmp/reference"
"$tmp/fast" --bench

# Force an independent clean build without touching any local build cache.
mkdir "$tmp/lean"
cp lean/{Cayley.lean,lakefile.toml,lake-manifest.json,lean-toolchain} "$tmp/lean/"
cd "$tmp/lean"
lean --version | grep -F 'version 4.36.0,'
lake build > build.log 2>&1 || { cat build.log; exit 1; }
sed -n 's/^theorem \([^ ]*\).*/\1/p' Cayley.lean | sort > declared
sed -n 's/^#print axioms //p' Cayley.lean | sort > requested
sed -n "s/^.*'Cayley\\.\\([^.']*\\.\\)\\{0,1\\}\\([^.']*\\)' does not depend on any axioms$/\\2/p" build.log | sort > checked
cmp declared requested
cmp declared checked
count=$(wc -l < checked)
test "$count" -ge 45
echo "$count theorems with empty axiom lists"
checker="$HOME/.local/bin/leanchecker"
if [[ ! -x "$checker" ]]; then checker=$(command -v leanchecker); fi
LEAN_PATH=.lake/build/lib/lean python3 -I -B - "$checker" <<'PY'
import resource
import subprocess
import sys

subprocess.run([sys.argv[1], "--fresh", "-v"], check=True)
peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
print("Fresh replay peak RSS (KiB)", peak)
if peak >= 200 * 1024:
    raise SystemExit("Replay exceeded memory budget")
PY
