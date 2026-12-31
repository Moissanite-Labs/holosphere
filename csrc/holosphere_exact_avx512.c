#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

/* Closed, bounded verifier. No external coordinates or unchecked parsing.
   Chart parameters have magnitude <= 64, so m <= 2^14. Products use
   denominator m1*m2 <= 2^28. The largest degree-six determinant monomials
   are on SINGLE points, <= 2^84. The matrix products are degree four.
   All sums fit signed 128 bits. Golden coordinates have magnitude <= 4
   in each coefficient and only enter pairwise products. */
typedef __int128 Z;
typedef struct { Z v[4]; } Quat;
typedef struct { Z v[3][3]; } Mat;
typedef struct { Quat a, b; } Golden;  /* a + sqrt(5) b, scale specified by caller */

#define CHECK(test) do { if (!(test)) { \
    fprintf(stderr, "identity failed: %s\n", #test); return 1; \
} } while (0)

static bool equal(Quat p, Quat q)
{
    for (int i = 0; i < 4; ++i)
        if (p.v[i] != q.v[i]) return false;
    return true;
}

static Quat combine(Z r, Quat p, Z s, Quat q)
{
    for (int i = 0; i < 4; ++i) p.v[i] = r*p.v[i] + s*q.v[i];
    return p;
}

static Z inner(Quat p, Quat q)
{
    Z t = 0;
    for (int i = 0; i < 4; ++i) t += p.v[i]*q.v[i];
    return t;
}

static Quat multiply(Quat p, Quat q)
{
    Z w = p.v[0], x = p.v[1], y = p.v[2], z = p.v[3];
    Z a = q.v[0], b = q.v[1], c = q.v[2], d = q.v[3];
    return (Quat){{
        w*a - x*b - y*c - z*d,
        w*b + x*a + y*d - z*c,
        w*c - x*d + y*a + z*b,
        w*d + x*c - y*b + z*a
    }};
}

static Mat matrix(Quat p)
{
    Z w = p.v[0], x = p.v[1], y = p.v[2], z = p.v[3];
    return (Mat){{
        {w*w + x*x - y*y - z*z, 2*(x*y - w*z), 2*(x*z + w*y)},
        {2*(x*y + w*z), w*w - x*x + y*y - z*z, 2*(y*z - w*x)},
        {2*(x*z - w*y), 2*(y*z + w*x), w*w - x*x - y*y + z*z}
    }};
}

static Quat project(Quat p)
{
    Z w = p.v[0], x = p.v[1], y = p.v[2], z = p.v[3];
    return (Quat){{0, w*w + x*x - y*y - z*z, 2*(x*y + w*z), 2*(x*z - w*y)}};
}

static bool valid(Quat p, Z m)
{
    return m > 0 && inner(p, p) == m*m;
}

static bool rotation_ok(Quat p)
{
    Mat r = matrix(p), opposite = matrix(combine(-1, p, 0, p));
    Z n = inner(p, p), det = 0;
    Quat h = project(p);
    if (inner(h, h) != n*n) return false;
    for (int i = 0; i < 3; ++i) {
        if (r.v[i][0] != h.v[i+1]) return false;
        int j = (i+1)%3, k = (i+2)%3;
        det += r.v[0][i]*(r.v[1][j]*r.v[2][k] - r.v[2][j]*r.v[1][k]);
        for (int col = 0; col < 3; ++col) {
            if (opposite.v[i][col] != r.v[i][col]) return false;
            Z dot = 0;
            for (int t = 0; t < 3; ++t) dot += r.v[t][i]*r.v[t][col];
            if (dot != (i == col ? n*n : 0)) return false;
        }
    }
    return det == n*n*n;
}

static bool composes(Quat p, Quat q)
{
    Quat pq = multiply(p, q);
    if (inner(pq, pq) != inner(p, p)*inner(q, q)) return false;
    Mat a = matrix(p), b = matrix(q), c = matrix(pq);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Z t = 0;
            for (int k = 0; k < 3; ++k) t += a.v[i][k]*b.v[k][j];
            if (t != c.v[i][j]) return false;
        }
    return true;
}

static int rational_checks(void)
{
    const Quat basis[] = {{{1,0,0,0}}, {{0,1,0,0}}, {{0,0,1,0}}, {{0,0,0,1}}};
    CHECK(!valid(basis[0], -1));
    CHECK(!valid(basis[0], 2));
    CHECK(!valid(((Quat){{0}}), 0));
    Quat ij = multiply(basis[1], basis[2]);
    CHECK(equal(ij, basis[3]));
    CHECK(equal(multiply(ij, ij), ((Quat){{-1,0,0,0}})));
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                CHECK(equal(multiply(multiply(basis[i], basis[j]), basis[k]),
                            multiply(basis[i], multiply(basis[j], basis[k]))));

    /* Every product of homogeneous quadratics is determined by the ten
       basis vectors and pair sums (separately in each argument). */
    Quat grid[10];
    int count = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = i; j < 4; ++j)
            grid[count++] = combine(1, basis[i], 1, basis[j]);
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j)
            CHECK(composes(grid[i], grid[j]));
        for (int k = 0; k <= 2; ++k) {
            Quat h = {{k, 2-k, 0, 0}}, image = project(grid[i]);
            CHECK(equal(project(multiply(grid[i], h)), combine(inner(h, h), image, 0, h)));
        }
    }
    /* Integer nodes on the affine simplex determine all homogeneous
       identities through degree six, including the determinant. */
    for (int a = 0; a <= 6; ++a)
        for (int b = 0; b <= 6-a; ++b)
            for (int c = 0; c <= 6-a-b; ++c)
                CHECK(rotation_ok(((Quat){{a,b,c,6-a-b-c}})));

    /* Include a determinant above 64 bits, the pole and a standalone chart. */
    const Quat params[] = {{{64,61,-59,57}}, {{0,1,0,0}}, {{1,0,0,0}},
                           {{2,-3,5,7}}, {{9,1,-8,2}}, {{1,1,1,1}}};
    for (size_t i = 0; i < sizeof params / sizeof *params; ++i) {
        const Z *t = params[i].v;
        Z s = t[0], r = t[1]*t[1] + t[2]*t[2] + t[3]*t[3], m = s*s + r;
        Quat p = {{s*s - r, 2*s*t[1], 2*s*t[2], 2*s*t[3]}};
        CHECK(valid(p, m));
        CHECK(rotation_ok(p));
        for (int u = -3; u <= 3; ++u)
            for (int v = -3; v <= 3; ++v) {
                if (u == 0 && v == 0) continue;
                Quat f = {{u*u - v*v, 2*u*v, 0, 0}};
                Z d = u*u + v*v;
                CHECK(valid(f, d));
                CHECK(composes(p, f));
                CHECK(equal(project(multiply(p, f)), combine(d*d, project(p), 0, p)));
            }
    }
    return 0;
}

static Golden golden_product(Golden x, Golden y)
{
    /* Evaluate the bilinear map on two integer planes, reducing t^2 = 5. */
    return (Golden){
        combine(1, multiply(x.a, y.a), 5, multiply(x.b, y.b)),
        combine(1, multiply(x.a, y.b), 1, multiply(x.b, y.a))
    };
}

static bool same(Golden x, Golden y)
{
    return equal(x.a, y.a) && equal(x.b, y.b);
}

/* Sites scaled by four. Emit the axes, half-units and even permutations
   of the three signed nonzero golden coordinates. */
static int generate(Golden sites[120])
{
    int n = 0;
    for (int j = 0; j < 4; ++j)
        for (int sign = 1; sign >= -1; sign -= 2) {
            Golden p = {0};
            p.a.v[j] = 4*sign;
            sites[n++] = p;
        }
    for (int mask = 0; mask < 16; ++mask) {
        Golden p = {0};
        for (int j = 0; j < 4; ++j) p.a.v[j] = mask & (8 >> j) ? -2 : 2;
        sites[n++] = p;
    }
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b)
            for (int c = 0; c < 4; ++c) {
                if (a == b || a == c || b == c) continue;
                int d = 6-a-b-c;
                if ((b-a)*(c-a)*(d-a)*(c-b)*(d-b)*(d-c) < 0) continue;
                const int perm[] = {a,b,c,d};
                for (int mask = 0; mask < 8; ++mask) {
                    Golden p = {0};
                    const int re[] = {0,2,-1,1}, im[] = {0,0,1,1};
                    for (int j = 0; j < 4; ++j) {
                        int k = perm[j], sign = mask & (8 >> k) ? -1 : 1;
                        p.a.v[j] = sign*re[k];
                        p.b.v[j] = sign*im[k];
                    }
                    if (n >= 120) return -1;
                    sites[n++] = p;
                }
            }
    return n;
}

/* Count ordered pairs at each dot, at denominator 16. Also require every
   left action to permute the codebook. No rounded membership decisions. */
static int group_checks(const Golden *sites, int n)
{
    const int re[] = {-16,-4,-8,4,0,-4,8,4,16};
    const int im[] = {0,-4,0,-4,0,4,0,4,0};
    const int small[] = {1,0,8,0,6,0,8,0,1};
    const int large[] = {1,12,20,12,30,12,20,12,1};
    Golden scaled[120];
    for (int i = 0; i < n; ++i) {
        Golden p = sites[i];
        scaled[i].a = combine(4, p.a, 0, p.b);
        scaled[i].b = combine(4, p.b, 0, p.a);
    }
    for (int i = 0; i < n; ++i) {
        int hist[9] = {0};
        bool seen[120] = {0};
        for (int j = 0; j < n; ++j) {
            Golden p = sites[i], q = sites[j], pq = golden_product(p, q);
            int k = 0;
            while (k < n && !same(scaled[k], pq)) ++k;
            CHECK(k < n && !seen[k]);
            seen[k] = true;
            Z r = inner(p.a, q.a) + 5*inner(p.b, q.b);
            Z s = inner(p.a, q.b) + inner(p.b, q.a);
            if (i == j) CHECK(r == 16 && s == 0);
            int bin = 0;
            while (bin < 9 && (r != re[bin] || s != im[bin])) ++bin;
            CHECK(bin < 9);
            ++hist[bin];
        }
        for (int j = 0; j < 9; ++j) CHECK(hist[j] == (n == 24 ? small[j] : large[j]));
    }
    return 0;
}

int holosphere_verify(bool dump)
{
    Golden sites[120];
    CHECK(rational_checks() == 0);
    CHECK(generate(sites) == 120);
    CHECK(group_checks(sites, 24) == 0);
    CHECK(group_checks(sites, 120) == 0);
    if (dump) {
        for (int i = 0; i < 120; ++i)
            for (int j = 0; j < 4; ++j)
                printf("%d %d%c", (int)sites[i].a.v[j], (int)sites[i].b.v[j], j == 3 ? '\n' : ' ');
    } else {
        puts("exact: SU(2) SO(3) Hopf 2T=576 2I=14400 products and spectra passed");
    }
    return 0;
}

#ifdef EXACT_ONLY
int main(void) { return holosphere_verify(false); }
#else
static bool fill_codebook(float points[120][4])
{
    Golden sites[120];
    if (generate(sites) != 120) return false;
    const double sqrt5 = 0x1.1e3779b97f4a8p+1;
    for (int i = 0; i < 120; ++i)
        for (int j = 0; j < 4; ++j)
            points[i][j] = (float)((sites[i].a.v[j] + sqrt5*sites[i].b.v[j])*0.25);
    return true;
}

/* The numerical path compares binary32 results, separate from the exact proof.
   Inputs and floating outputs use contiguous coordinate planes of n values.
   Nearest returns zero-based int32_t indices, breaking ties by first occurrence. */
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

_Static_assert(sizeof(float) == sizeof(int32_t) && FLT_RADIX == 2 && FLT_MANT_DIG == 24,
               "binary32 required");

typedef enum { HAMILTON, HOPF, NEAREST24, NEAREST120 } Operation;
typedef struct {
    size_t n;
    const float *p, *q;
    const float (*points)[4];
} Batch;
typedef void (*BatchFn)(const Batch *, Operation, size_t, void *);

/* Keep each multiply and add separately rounded even when FMA is available. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
__attribute__((optimize("no-tree-vectorize")))
#endif
static void scalar_batch(const Batch *batch, Operation op, size_t first, void *restrict result)
{
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    const size_t n = batch->n;
    const float *p = batch->p, *q = batch->q;
    float *out = result;
    int32_t *index = result;
#ifdef __clang__
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (size_t i = first; i < n; ++i) {
        float w = p[i], x = p[n+i], y = p[2*n+i], z = p[3*n+i];
        if (op == HAMILTON) {
            float a = q[i], b = q[n+i], c = q[2*n+i], d = q[3*n+i];
            out[i]     = w*a - x*b - y*c - z*d;
            out[n+i]   = w*b + x*a + y*d - z*c;
            out[2*n+i] = w*c - x*d + y*a + z*b;
            out[3*n+i] = w*d + x*c - y*b + z*a;
        } else if (op == HOPF) {
            out[i]     = w*w + x*x - y*y - z*z;
            out[n+i]   = 2.0f * (x*y + w*z);
            out[2*n+i] = 2.0f * (x*z - w*y);
        } else {
            int count = op == NEAREST24 ? 24 : 120;
            float best = -FLT_MAX;
            int winner = 0;
            for (int j = 0; j < count; ++j) {
                const float *v = batch->points[j];
                float score = w*v[0] + x*v[1] + y*v[2] + z*v[3];
                if (score > best) {
                    best = score;
                    winner = j;
                }
            }
            index[i] = winner;
        }
    }
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx512f")))
static void vector_batch(const Batch *batch, Operation op, size_t first, void *restrict result)
{
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    const size_t n = batch->n;
    const float *p = batch->p, *q = batch->q;
    float *out = result;
    int32_t *index = result;
    size_t i = first;
    for (; n - i >= 16; i += 16) {
        __m512 w = _mm512_loadu_ps(p+i),     x = _mm512_loadu_ps(p+n+i);
        __m512 y = _mm512_loadu_ps(p+2*n+i), z = _mm512_loadu_ps(p+3*n+i);
        if (op == HAMILTON) {
            __m512 a = _mm512_loadu_ps(q+i),     b = _mm512_loadu_ps(q+n+i);
            __m512 c = _mm512_loadu_ps(q+2*n+i), d = _mm512_loadu_ps(q+3*n+i);
            _mm512_storeu_ps(out+i,     w*a - x*b - y*c - z*d);
            _mm512_storeu_ps(out+n+i,   w*b + x*a + y*d - z*c);
            _mm512_storeu_ps(out+2*n+i, w*c - x*d + y*a + z*b);
            _mm512_storeu_ps(out+3*n+i, w*d + x*c - y*b + z*a);
        } else if (op == HOPF) {
            __m512 two = _mm512_set1_ps(2.0f);
            _mm512_storeu_ps(out+i,     w*w + x*x - y*y - z*z);
            _mm512_storeu_ps(out+n+i,   two * (x*y + w*z));
            _mm512_storeu_ps(out+2*n+i, two * (x*z - w*y));
        } else {
            int count = op == NEAREST24 ? 24 : 120;
            __m512 best = _mm512_set1_ps(-FLT_MAX);
            __m512i winner = _mm512_setzero_si512();
            for (int j = 0; j < count; ++j) {
                const float *v = batch->points[j];
                __m512 score = w*_mm512_set1_ps(v[0]) + x*_mm512_set1_ps(v[1])
                             + y*_mm512_set1_ps(v[2]) + z*_mm512_set1_ps(v[3]);
                __mmask16 improve = _mm512_cmp_ps_mask(score, best, _CMP_GT_OQ);
                best = _mm512_mask_mov_ps(best, improve, score);
                winner = _mm512_mask_mov_epi32(winner, improve, _mm512_set1_epi32(j));
            }
            _mm512_storeu_si512(index+i, winner);
        }
    }
    if (i < n) scalar_batch(batch, op, i, result);
}
#endif
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

static BatchFn select_batch(int force_scalar)
{
#if defined(__x86_64__) || defined(__i386__)
    if (force_scalar || !__builtin_cpu_supports("avx512f")) return scalar_batch;
    FILE *cpu = fopen("/proc/cpuinfo", "r");
    if (!cpu) return scalar_batch;
    char line[8192];
    int available = 0;
    while (fgets(line, sizeof line, cpu)) {
        if (strncmp(line, "flags", 5) != 0) continue;
        available = 0;
        char *state = NULL;
        for (char *s = strtok_r(line, " \t:\n", &state); s; s = strtok_r(NULL, " \t:\n", &state))
            if (strcmp(s, "avx512f") == 0) available = 1;
        if (!available) break;
    }
    if (ferror(cpu)) available = 0;
    fclose(cpu);
    if (available) return vector_batch;
#else
    (void)force_scalar;
#endif
    return scalar_batch;
}

/* Reusable CPU entry point. Operation 0 takes two inputs, the others use p
   only. The caller provides disjoint, finite binary32 planes and room for
   4n floats, 3n floats, n int32_t or n int32_t, respectively. */
int holosphere_batch(int operation, size_t n, const float *p, const float *q,
                     void *output, int force_scalar)
{
    if (operation < HAMILTON || operation > NEAREST120 || !n ||
        n > SIZE_MAX/(4*sizeof(float)) || !p || !output ||
        (operation == HAMILTON && !q)) return 1;
    float points[120][4];
    if (operation >= NEAREST24 && !fill_codebook(points)) return 1;
    Batch batch = {n, p, q, points};
    select_batch(force_scalar)(&batch, (Operation)operation, 0, output);
    return 0;
}

/* Stereographic inputs, with a fixed integer stream and one division per coordinate. */
static void make_batch(float *p, size_t n, uint32_t seed)
{
    for (size_t i = 0; i < n; ++i) {
        int v[3], r = 0;
        for (int k = 0; k < 3; ++k) {
            seed = 1664525u * seed + 1013904223u;
            v[k] = (int)(seed >> 23) - 256;
            r += v[k] * v[k];
        }
        float m = (float)(65536 + r);
        p[i] = (65536 - r) / m;
        for (size_t k = 0; k < 3; ++k) p[(k+1)*n+i] = 512 * v[k] / m;
    }
}

/* Exercise both signs of ij, a nonzero tie, the zero vector, and every site. */
static void add_probes(float *p, float *q, size_t n, const float points[120][4])
{
    static const float probes[4][4] = {{0,1,0,0}, {0,0,1,0}, {1,1,0,0}, {0,0,0,0}};
    for (size_t k = 0; k < 4; ++k) {
        for (size_t i = 0; i < 4; ++i) {
            p[k*n+i] = probes[i][k];
            q[k*n+i] = probes[i^1][k];
        }
        for (size_t j = 0; j < 120; ++j) p[k*n+4+j] = points[j][k];
        p[k*n+124] = 0.5f;
        p[k*n+125] = k == 0 ? 0.5f : -0.5f;
        q[k*n+124] = k == 1 ? 1.0f : 0.0f;
    }
}

static int probes_ok(const Batch *batch, Operation op, const void *result)
{
    const float *out = result;
    const int32_t *index = result;
    size_t n = batch->n;
    if (op == HAMILTON)
        return out[3*n] == 1 && out[3*n+1] == -1 && out[124] == -0.5f &&
               out[n+124] == 0.5f && out[2*n+124] == 0.5f && out[3*n+124] == -0.5f;
    if (op == HOPF)
        return out[0] == 1 && out[1] == -1 && out[2] == 2 &&
               out[n+124] == 1 && out[2*n+125] == 1;
    int count = op == NEAREST24 ? 24 : 120;
    int first = 0, ties = 0;
    float best = -FLT_MAX;
    for (int j = 0; j < count; ++j) {
        if (index[4+j] != j) return 0;
        float score = batch->points[j][0] + batch->points[j][1];
        if (score > best) {
            best = score;
            first = j;
            ties = 0;
        }
        ties += score == best;
    }
    return ties >= 2 && index[2] == first && index[3] == 0;
}

static double time_batch(BatchFn volatile run, const Batch *b, Operation op, void *out)
{
    struct timespec start, end;
    size_t reps = op == HAMILTON || op == HOPF ? 1048576 / b->n : 1;
    if (clock_gettime(CLOCK_MONOTONIC, &start)) return -1;
    for (size_t i = 0; i < reps; ++i) run(b, op, 0, out);
    if (clock_gettime(CLOCK_MONOTONIC, &end)) return -1;
    return (1e3 * (end.tv_sec - start.tv_sec) + 1e-6 * (end.tv_nsec - start.tv_nsec)) / reps;
}

/* Median of five per-call times, alternating order to limit timing bias. */
static int measure_batch(BatchFn selected, const Batch *b, Operation op, void *out)
{
    static const char *names[] = {"hamilton", "hopf", "nearest24", "nearest120"};
    BatchFn methods[] = {scalar_batch, selected};
    int count = selected == scalar_batch ? 1 : 2;
    double samples[2][5];
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < count; ++j) {
            int k = (i+j) % count;
            double t = time_batch(methods[k], b, op, out);
            if (t <= 0) return 1;
            int pos = i;
            while (pos && samples[k][pos-1] > t) {
                samples[k][pos] = samples[k][pos-1];
                --pos;
            }
            samples[k][pos] = t;
        }
    }
    double scalar_ms = samples[0][2];
    printf("op=%s n=%zu scalar_ms=%.6f scalar_Gquat_s=%.6f", names[op], b->n,
           scalar_ms, 1e-6 * b->n / scalar_ms);
    if (count == 2) {
        double vector_ms = samples[1][2];
        printf(" avx512f_ms=%.6f avx512f_Gquat_s=%.6f speedup=%.3f",
               vector_ms, 1e-6 * b->n / vector_ms, scalar_ms / vector_ms);
    }
    putchar('\n');
    return 0;
}

int kernel_check(int force_scalar, int benchmark)
{
    const size_t sizes[] = {141, 65536, 131072, 262144};
    const size_t capacity = 4 * 262144;
    float points[120][4];
    CHECK(fill_codebook(points));
    BatchFn selected = select_batch(force_scalar);
    float *arena = malloc(4 * capacity * sizeof(float));
    if (!arena) return 1;
    float *p = arena, *q = arena + capacity;
    void *ref = arena + 2*capacity, *out = arena + 3*capacity;
    for (size_t s = 0; s < sizeof sizes / sizeof *sizes; ++s) {
        const size_t n = sizes[s];
        make_batch(p, n, 17);
        make_batch(q, n, 59);
        if (!s) add_probes(p, q, n, points);
        Batch batch = {n, p, q, points};
        for (Operation op = HAMILTON; op <= NEAREST120; ++op) {
            size_t width = op == HAMILTON ? 4 : op == HOPF ? 3 : 1;
            size_t bytes = width * n * sizeof(float);
            memset(out, 0xa5, bytes);
            scalar_batch(&batch, op, 0, ref);
            if (!s) {
                if (holosphere_batch(op, n, p, op == HAMILTON ? q : NULL, out, force_scalar)) {
                    free(arena);
                    return 1;
                }
            } else {
                selected(&batch, op, 0, out);
            }
            if (memcmp(ref, out, bytes) || (!s && !probes_ok(&batch, op, out))) {
                fprintf(stderr, "kernel mismatch op=%d n=%zu\n", op, n);
                free(arena);
                return 1;
            }
            if (benchmark && s && measure_batch(selected, &batch, op, out)) {
                free(arena);
                return 1;
            }
        }
    }
    free(arena);
    puts(selected == scalar_batch ? "backend=scalar probes=ok" :
         "backend=avx512f probes=ok max_ulp=0 indices=identical");
    return 0;
}

#ifndef HOLOSPHERE_LIBRARY
int main(int argc, char **argv)
{
    const char *mode = argc == 2 ? argv[1] : "";
    if (argc == 1) return holosphere_verify(false) || kernel_check(0, 0);
    if (!strcmp(mode, "--exact")) return holosphere_verify(false);
    if (!strcmp(mode, "--sites")) return holosphere_verify(true);
    if (!strcmp(mode, "--scalar")) return holosphere_verify(false) || kernel_check(1, 0);
    if (!strcmp(mode, "--bench")) return holosphere_verify(false) || kernel_check(0, 1);
    fputs("usage: holosphere_exact [--exact|--sites|--scalar|--bench]\n", stderr);
    return 2;
}
#endif
#endif
