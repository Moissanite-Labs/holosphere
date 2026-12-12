# Exact quaternion certificates and CPU kernels

Read the [derivations and scope](../WHY_ANALYSIS.md) and the
[canonical certificate](../certificates/holonomy.json). The Python verifier
uses the standard library. The independent C11 verifier uses signed
`__int128` on a bounded set of integer inputs. Neither imports the tensor
implementation. The full repository tests also need the existing CPU dependencies.

## Reproduce from the repository root

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 WEIGHTS=0
python3 -I -B exact_holonomy/certify.py --check certificates/holonomy.json
python3 -I -B -W error tests/replay_exact.py
python3 -I -B -W error tests/mutate_exact.py
make test-3mode
sha256sum -c SHA256SUMS
```

Replay regenerates the complete report in four fresh directories. It checks
byte equality, rejects malformed receipts, compares all coordinates in order
and runs optimized, sanitized and forced scalar native checks. The additional
shared-library test compares both dispatch paths to exact integer results on
batches of 1, 15, 16, 17 and 120 rays. The full suite uses the repository's
three isolated interpreter modes. On a memory-constrained host, bound each
suite process tree with a memory controller and allow swap for the tensor
runtime. The recorded runs used a 128 MiB memory cgroup per suite.

Mutation testing recompiles each edited exact verifier separately. For each
of the 16 Hamilton terms it negates the term or replaces its second factor
by each of the three other coordinates. It negates or drops each of 24
matrix terms and eight Hopf terms. Finally it removes each of the positive
denominator and unit norm checks. This gives 130 distinct paired changes.
Every change must fail a mathematical test after the unchanged control passes.
A build failure, timeout, crash or sanitizer diagnostic aborts the experiment.
The C runs use `-DEXACT_ONLY` to omit the numerical path, with `-O3` and
with `-O0 -fsanitize=address,undefined`. Both must report the same failed
identity for every edit. This measures the listed faults, without claiming
coverage of every possible defect.

## Use the native path

```sh
work=$(mktemp -d)
gcc -std=c11 -O3 -Wall -Wextra -Werror -ffp-contract=off \
    csrc/holosphere_exact_avx512.c -o "$work/exact"
"$work/exact" --exact
"$work/exact" --scalar
"$work/exact" --bench
```

With no argument the executable verifies the algebra and checks numerical
parity. `--sites` prints the integer pairs for $(a+b\sqrt5)/4$.
To link the four kernels directly, compile with `-DHOLOSPHERE_LIBRARY`
to omit the command-line entry point.

```c
int holosphere_batch(int operation, size_t n, const float *p, const float *q,
                     void *output, int force_scalar);
```

Use nonempty batches of bounded, finite binary32 coordinates, with disjoint
input and output arrays. Each array stores one plane of length `n` per
coordinate, scalar first. Return code zero means success. Only operation
zero reads `q`. A nonzero final argument forces the scalar path.

| Operation | Result | Output storage |
|---|---|---|
| 0 | $pq$ | `4*n` floats |
| 1 | $h(p)$ | `3*n` floats |
| 2 | nearest Hurwitz unit | `n` signed 32-bit indices |
| 3 | nearest binary icosahedral unit | `n` signed 32-bit indices |

Indices start at zero. The first maximum wins. The exact Python
`polytopes.nearest` accepts nonzero integer rays. In binary32 a sufficiently
close comparison can round to a tie. Zero ULP describes scalar/vector
agreement on the tested batches. It gives no margin guarantee against a
real-valued decision boundary.

## Measured CPU performance

Both the runtime feature check and the flags in `/proc/cpuinfo` must
allow AVX-512F. Otherwise dispatch uses scalar arithmetic. The build targets
the baseline instruction set outside the vector function. Separate multiply
and add steps preserve evaluation order. All product and projection bytes
and all indices matched across both paths, including ties and a 13-item tail.

The [five recorded runs](../benchmarks/exact_holonomy.csv) used one logical
CPU on a shared x86-64 host. Each run alternates execution order across five
wall-clock samples and reports their median. Each sample processes 1,048,576
quaternions for the two maps or one batch for a search. Times below are
medians across runs in milliseconds per batch. Rates are billion quaternions
per second. Speedup divides the scalar median by the vector median. Input
generation, codebook setup, dispatch and checking are outside the timing.
Host contention varied during measurement.

| Kernel | N | Scalar ms | Scalar Gquat/s | AVX-512F ms | AVX-512F Gquat/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Hamilton | 65,536 | 0.3069 | 0.21358 | 0.1044 | 0.62788 | 2.94× |
| Hopf | 65,536 | 0.1700 | 0.38549 | 0.0680 | 0.96325 | 2.50× |
| Nearest 24 | 65,536 | 2.6292 | 0.02493 | 0.2692 | 0.24347 | 9.77× |
| Nearest 120 | 65,536 | 13.7077 | 0.00478 | 1.1107 | 0.05900 | 12.34× |
| Hamilton | 131,072 | 0.8008 | 0.16367 | 0.1963 | 0.66755 | 4.08× |
| Hopf | 131,072 | 0.3097 | 0.42321 | 0.1355 | 0.96729 | 2.29× |
| Nearest 24 | 131,072 | 5.7995 | 0.02260 | 0.5490 | 0.23874 | 10.56× |
| Nearest 120 | 131,072 | 34.1025 | 0.00384 | 2.1258 | 0.06166 | 16.04× |
| Hamilton | 262,144 | 1.8420 | 0.14232 | 0.8778 | 0.29862 | 2.10× |
| Hopf | 262,144 | 0.8019 | 0.32690 | 0.2678 | 0.97897 | 2.99× |
| Nearest 24 | 262,144 | 13.5243 | 0.01938 | 1.1101 | 0.23615 | 12.18× |
| Nearest 120 | 262,144 | 67.8545 | 0.00386 | 4.3377 | 0.06043 | 15.64× |
