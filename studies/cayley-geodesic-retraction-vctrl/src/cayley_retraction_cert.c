/* C11 replay. Small steps use checked wide integers. Composed frames use
   signed base-10^9 limbs with the same checked accumulators. */
#include <float.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

__extension__ typedef __int128 I;
enum { LIMBS = 96, BASE = 1000000000, STEPS = 64, PATHS = 5, CLASSES = 10 };
static const int grids[] = {16, 64, 256};
static const int scales[] = {4, 6, 5, 7, 4, 5, 6, 5};

static _Noreturn void reject(const char *message) {
    fprintf(stderr, "rejected: %s\n", message);
    exit(EXIT_FAILURE);
}

static void check(bool ok, const char *message) {
    if (!ok) reject(message);
}

static I add(I a, I b) {
    I out;
    check(!__builtin_add_overflow(a, b, &out), "addition overflow");
    return out;
}

static I sub(I a, I b) {
    I out;
    check(!__builtin_sub_overflow(a, b, &out), "subtraction overflow");
    return out;
}

static I mul(I a, I b) {
    I out;
    check(!__builtin_mul_overflow(a, b, &out), "product overflow");
    return out;
}

static I sq(I x) { return mul(x, x); }
static I neg(I x) { return sub(0, x); }
static I magnitude(I x) { return x < 0 ? neg(x) : x; }

typedef struct {
    int len, sign;
    int limb[LIMBS];
} Big;

static Big big(I x) {
    Big z = {.sign = (x > 0) - (x < 0)};
    for (x = magnitude(x); x; x /= BASE)
        z.limb[z.len++] = (int)(x % BASE);
    return z;
}

static Big opposite(Big x) { x.sign = -x.sign; return x; }

static int compare(Big a, Big b) {
    if (a.sign != b.sign) return a.sign - b.sign;
    if (a.len != b.len) return a.sign * (a.len - b.len);
    for (int i = a.len - 1; i >= 0; --i)
        if (a.limb[i] != b.limb[i]) return a.sign * (a.limb[i] - b.limb[i]);
    return 0;
}

static Big sum(Big a, Big b) {
    if (!a.sign) return b;
    if (!b.sign) return a;
    int direction = a.sign * b.sign;
    if (direction < 0 && compare(a, opposite(b)) * a.sign < 0)
        return sum(b, a);
    Big z = {.sign = a.sign, .len = a.len > b.len ? a.len : b.len};
    I carry = 0;
    for (int i = 0; i < z.len; ++i) {
        I v = add(add(a.limb[i], mul(direction, b.limb[i])), carry);
        carry = v < 0 ? -1 : (v >= BASE);
        z.limb[i] = (int)sub(v, mul(carry, BASE));
    }
    if (carry) {
        check(carry == 1 && z.len < LIMBS, "limb carry");
        z.limb[z.len++] = 1;
    }
    while (z.len && !z.limb[z.len - 1]) --z.len;
    if (!z.len) z.sign = 0;
    return z;
}

static Big product(Big a, Big b) {
    if (!a.sign || !b.sign) return big(0);
    Big z = {.sign = a.sign * b.sign, .len = a.len + b.len};
    check(z.len <= LIMBS, "limb capacity");
    for (int i = 0; i < a.len; ++i) {
        I carry = 0;
        for (int j = 0; j < b.len; ++j) {
            I v = add(add(z.limb[i+j], carry), mul(a.limb[i], b.limb[j]));
            z.limb[i+j] = (int)(v % BASE);
            carry = v / BASE;
        }
        z.limb[i + b.len] = (int)carry;
    }
    if (!z.limb[z.len - 1]) --z.len;
    return z;
}

static Big square(Big x) { return product(x, x); }

typedef struct { I v[4][4]; } Mat;
typedef struct { int n, t, s, u[6]; } Input;
#define H (1 << 27)
static const Input probes[] = {
    {3,0,1,{0}}, {3,0,7,{2,-3,5}}, {3,0,2,{-11,13,-19}}, {4,0,1,{0}},
    {4,0,1,{2,-3,5,7,11,-13}}, {4,0,9,{-2,4,3,-5,6,8}},
    {4,0,1,{H,H,H,H,0,-H}}
};

static Mat skew(Input a) {
    Mat w = {0};
    int k = 0;
    for (int i = 0; i < a.n; ++i)
        for (int j = i+1; j < a.n; ++j) {
            w.v[i][j] = a.u[k++];
            w.v[j][i] = neg(w.v[i][j]);
        }
    return w;
}

static Mat minor_of(Mat a, int n, int row, int col) {
    Mat out = {0};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (i != row && j != col)
                out.v[i-(i>row)][j-(j>col)] = a.v[i][j];
    return out;
}

static I det(Mat a, int n) {
    if (n == 1) return a.v[0][0];
    I d = 0;
    for (int j = 0; j < n; ++j) {
        I v = mul(a.v[0][j], det(minor_of(a, n, 0, j), n-1));
        d = add(d, j%2 ? neg(v) : v);
    }
    return d;
}

static Big wide_det(Mat a, int n) {
    if (n == 1) return big(a.v[0][0]);
    Big d = big(0);
    for (int j = 0; j < n; ++j) {
        Big v = product(big(a.v[0][j]), wide_det(minor_of(a, n, 0, j), n-1));
        d = sum(d, j%2 ? opposite(v) : v);
    }
    return d;
}

static I entry(Mat a, Mat b, int n, int i, int j) {
    I v = 0;
    for (int k = 0; k < n; ++k) v = add(v, mul(a.v[i][k], b.v[k][j]));
    return v;
}

static Mat transpose(Mat a) {
    Mat b;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) b.v[j][i] = a.v[i][j];
    return b;
}

typedef struct { Mat c, e; I d, drift; } Step;

/* The independent construction is 2s adj(sI+W) - det(sI+W) I.
   In three dimensions the common factor s is removed exactly. */
static Step retract(Input a) {
    int n = a.n, s = a.s;
    Mat w = skew(a), plus = w;
    for (int i = 0; i < n; ++i) plus.v[i][i] = s;
    I d = det(plus, n), u = 0;
    for (int i = 0; i < n*(n-1)/2; ++i) u = add(u, sq(a.u[i]));
    I p = add(sub(mul(a.u[0], a.u[5]), mul(a.u[1], a.u[4])), mul(a.u[2], a.u[3]));
    I base = add(sq(s), u);
    check(d > 0 && d == (n == 3 ? mul(s, base) : add(mul(sq(s), base), sq(p))), "det plus");
    int factor = n == 3 ? s : 1;
    Step z = {.d = d / factor};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            I adj = det(minor_of(plus, n, j, i), n-1);
            if ((i+j)%2) adj = neg(adj);
            I v = sub(mul(mul(2, s), adj), i == j ? d : 0);
            check(v % factor == 0, "exact cancellation");
            z.c.v[i][j] = v / factor;
            z.e.v[i][j] = sub(i == j ? s : 0, mul(2, w.v[i][j]));
        }
    return z;
}

static void identities(Input a, Step *z) {
    int n = a.n, s = a.s;
    I d = z->d, drift = 0, gram = 0;
    Mat w = skew(a), plus = w, diff = {0}, c = z->c, ct = transpose(c);
    Big power = big(1);
    for (int i = 0; i < n; ++i) {
        plus.v[i][i] = s;
        power = product(power, big(d));
        for (int j = 0; j < n; ++j)
            diff.v[i][j] = sub(mul(s, c.v[i][j]), mul(d, z->e.v[i][j]));
    }
    check(!compare(wide_det(c, n), power), "orientation");
    for (int i = 0; i < n; ++i) {
        if (n == 3) {
            I axis[] = {neg(a.u[2]), a.u[1], neg(a.u[0])}, v = 0;
            for (int k = 0; k < 3; ++k) v = add(v, mul(c.v[i][k], axis[k]));
            check(v == mul(d, axis[i]), "axis");
        }
        for (int j = 0; j < n; ++j) {
            I target = mul(d, plus.v[j][i]);
            check(entry(c, plus, n, i, j) == target && entry(plus, c, n, i, j) == target, "inverse");
            target = i == j ? sq(d) : 0;
            check(entry(ct, c, n, i, j) == target && entry(c, ct, n, i, j) == target, "Gram");
            I g = entry(transpose(w), w, n, i, j);
            I h = sub(entry(transpose(z->e), z->e, n, i, j), i == j ? sq(s) : 0);
            check(h == mul(4, g), "drift entry");
            gram = add(gram, sq(g));
            drift = add(drift, sq(h));
            check(entry(diff, plus, n, i, j) == mul(mul(2, d), entry(w, w, n, i, j)), "tangent");
        }
    }
    bool nonzero = false;
    for (int i = 0; i < n*(n-1)/2; ++i) nonzero |= a.u[i] != 0;
    check(drift == mul(16, gram) && (drift > 0) == nonzero, "drift norm");
    z->drift = drift;
}

static I nearest(I x, I d) {
    I q = magnitude(x) / d, r = mul(2, magnitude(x) % d);
    if (r > d || (r == d && q%2)) q = add(q, 1);
    return x < 0 ? neg(q) : q;
}

typedef struct { Big m[4][4], den, norm, defect; } Frame;
typedef struct { Frame path[PATHS]; } State;

static Frame advance(const Frame *prev, Mat step, I scale, int n, int path) {
    Frame f = {.den = product(prev->den, big(scale))};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k)
                f.m[i][j] = sum(f.m[i][j], product(big(step.v[i][k]), prev->m[k][j]));
    Big d2 = square(f.den);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            Big v = i == j ? opposite(d2) : big(0);
            for (int k = 0; k < n; ++k)
                v = sum(v, product(f.m[k][i], f.m[k][j]));
            if (!i && !j) f.norm = v;
            f.defect = sum(f.defect, square(v));
        }
    if (!path) check(!f.norm.sign && !f.defect.sign, "exact path");
    else if (path == 1) {
        Big old = sum(square(prev->den), prev->norm);
        check(compare(product(big(500), sum(d2, f.norm)),
                      product(old, big(mul(501, sq(scale))))) > 0, "norm growth");
        check(compare(product(big(20), f.defect),
                      product(prev->defect, big(mul(21, sq(sq(scale)))))) > 0, "defect growth");
    } else {
        Big twice = sum(f.norm, f.norm);
        check(compare(twice, d2) < 0 && compare(opposite(twice), d2) < 0 &&
              compare(f.defect, square(d2)) < 0, "quantized path");
    }
    return f;
}

/* Consume a canonical JSON record. Only the fixed schedule and probe inputs
   are trusted. Claim tokens must equal independently computed decimals. */
typedef struct { char *p; bool ok; char *mark[CLASSES]; } Cursor;

static void token(Cursor *r, const char *s) {
    size_t len = strlen(s);
    if (!r->ok || strncmp(r->p, s, len)) r->ok = false;
    else r->p += len;
}

static int input_int(Cursor *r) {
    if (!r->ok) return 0;
    bool negative = *r->p == '-';
    if (negative) ++r->p;
    char *start = r->p;
    int v = 0;
    while (*r->p >= '0' && *r->p <= '9') {
        if (r->p - start == 9) { r->ok = false; return 0; }
        v = 10*v + (*r->p++ - '0');
    }
    if (r->p == start || (*start == '0' && (negative || r->p-start != 1))) r->ok = false;
    return negative ? -v : v;
}

static void decimal(Cursor *r, Big z) {
    char buf[16];
    if (!z.len) { token(r, "0"); return; }
    if (z.sign < 0) token(r, "-");
    for (int i = z.len-1; i >= 0; --i) {
        snprintf(buf, sizeof buf, i == z.len-1 ? "%d" : "%09d", z.limb[i]);
        token(r, buf);
    }
}

static void number(Cursor *r, I x) { decimal(r, big(x)); }

static void matrix(Cursor *r, Mat m, int n, int mark) {
    token(r, "[");
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            if (i || j) token(r, ",");
            if (!i && j == 1 && mark >= 0) r->mark[mark] = r->p;
            number(r, m.v[i][j]);
        }
    token(r, "]");
}

static Input schedule(int n, int t) {
    Input a = {.n=n, .t=t, .s=scales[t%8]};
    int plane = t/8 % 3;
    a.u[plane] = t < STEPS/2 ? 1 : -1;
    if (n == 4) a.u[5-plane] = plane%2 ? -a.u[plane] : a.u[plane];
    return a;
}

static bool parse(Cursor *r, Input spec, bool path, Input *a) {
    token(r, "[");
    a->n = input_int(r);
    token(r, ",");
    if (path) {
        a->t = input_int(r);
        token(r, ",");
    }
    r->mark[0] = r->p;
    a->s = input_int(r);
    token(r, ",[");
    r->mark[1] = r->p;
    for (int i = 0; i < spec.n*(spec.n-1)/2; ++i) {
        if (i) token(r, ",");
        a->u[i] = input_int(r);
        if (a->u[i] != spec.u[i]) return false;
    }
    token(r, "],");
    return r->ok && a->n == spec.n && a->s == spec.s && a->t == spec.t;
}

static Mat quantize(Cursor *r, Step z, int n, int g) {
    Mat q = {0};
    int b = grids[g];
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            I x = mul(b, z.c.v[i][j]);
            q.v[i][j] = nearest(x, z.d);
            I err = sub(mul(z.d, q.v[i][j]), x);
            check(mul(2, magnitude(err)) <= z.d, "rounding");
        }
    I local = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            I h = sub(entry(transpose(q), q, n, i, j), i == j ? sq(b) : 0);
            local = add(local, sq(h));
        }
    I eps = mul(sq(sq(n)), sq(add(mul(4, b), 1)));
    check(mul(16, local) <= eps, "quantization bound");
    token(r, ",["); number(r, b); token(r, ",");
    matrix(r, q, n, g == 0 ? 5 : -1);
    token(r, ",");
    if (g == 1) r->mark[6] = r->p;
    number(r, local); token(r, ",");
    if (g == 2) r->mark[7] = r->p;
    number(r, eps); token(r, ","); number(r, mul(16, sq(sq(b))));
    token(r, "]");
    return q;
}

static bool verify(Cursor *r, Input spec, const State *prev, State *out, bool last) {
    Input a = {0};
    if (!parse(r, spec, prev != NULL, &a)) return false;
    Step z = retract(a);
    identities(a, &z);
    r->mark[2] = r->p;
    number(r, z.d); token(r, ",");
    matrix(r, z.c, a.n, 3);
    token(r, ","); r->mark[4] = r->p;
    number(r, z.drift);
    if (prev) {
        Mat m[PATHS] = {z.c, z.e};
        I scale[PATHS] = {z.d, a.s};
        for (int k = 2; k < PATHS; ++k) {
            m[k] = quantize(r, z, a.n, k-2);
            scale[k] = grids[k-2];
        }
        for (int k = 0; k < PATHS && r->ok; ++k) {
            Frame *f = &out->path[k];
            *f = advance(&prev->path[k], m[k], scale[k], a.n, k);
            token(r, ",["); decimal(r, f->den); token(r, ",");
            if (k == 1) r->mark[9] = r->p;
            decimal(r, f->norm); token(r, ",");
            if (!k) r->mark[8] = r->p;
            decimal(r, f->defect); token(r, "]");
        }
    }
    token(r, last ? "]\n" : "],\n");
    return r->ok && !*r->p;
}

static int mutants(Cursor *r, char *line, Input a, const State *prev) {
    State scratch;
    int count = 0;
    for (int i = 0; i < CLASSES; ++i) {
        char *p = r->mark[i];
        if (!p) reject("mutant field");
        if (*p == '-') ++p;
        while (p[1] >= '0' && p[1] <= '9') ++p;
        char save = *p;
        *p = save == '9' ? '8' : (char)(save+1);
        Cursor bad = {.p=line, .ok=true};
        check(!verify(&bad, a, prev, &scratch, false), "accepted forgery");
        *p = save;
        ++count;
    }
    return count;
}

/* This control is the sole floating-point calculation. Round after every
   elementary operation, including every term of the cofactor expansion. */
_Static_assert(FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "binary64 required");
typedef struct { double v[4][4]; } Floats;

static Floats cut(Floats a, int n, int row, int col) {
    Floats b = {0};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (i != row && j != col) b.v[i-(i>row)][j-(j>col)] = a.v[i][j];
    return b;
}

static double laplace(Floats a, int n) {
    if (n == 1) return a.v[0][0];
    volatile double d = 0;
    for (int j = 0; j < n; ++j) {
        volatile double v = a.v[0][j] * laplace(cut(a, n, 0, j), n-1);
        d = j%2 ? d-v : d+v;
    }
    return d;
}

static Floats transposed_product(Floats a, Floats b) {
    Floats c;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            volatile double x = 0;
            for (int k = 0; k < 4; ++k) {
                volatile double term = a.v[k][i] * b.v[k][j];
                x = x + term;
            }
            c.v[i][j] = x;
        }
    return c;
}

static void negative_control(Input probe) {
    Mat w = skew(probe);
    Floats a, inv;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            a.v[i][j] = i == j ? 1 : (double)w.v[i][j];
    volatile double d = laplace(a, 4);
    check(d != 0, "control determinant");
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            volatile double x = laplace(cut(a, 4, j, i), 3) / d;
            inv.v[i][j] = (i+j)%2 ? -x : x;
        }
    Floats y = transposed_product(a, inv), g = transposed_product(y, y);
    volatile double defect = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            volatile double x = g.v[i][j] - (i == j);
            volatile double term = x*x;
            defect = defect + term;
        }
    check(defect > 0.5 && defect < DBL_MAX, "negative control");
    check(defect < 1000000, "control range");
    printf("binary64 defect2_ppm %" PRId64 "\n", (int64_t)(defect * 1000000));
}

static int64_t ppm(Big x, Big y) {
    Big scaled = product(x, big(1000000));
    int64_t lo = 0, hi = INT64_MAX;
    check(x.sign >= 0 && y.sign > 0 && compare(product(y, big(hi)), scaled) > 0, "ratio");
    while (hi - lo > 1) {
        int64_t mid = lo + (hi-lo)/2;
        if (compare(product(y, big(mid)), scaled) <= 0) lo = mid;
        else hi = mid;
    }
    return lo;
}

static void report(int n, const State *st) {
    for (int k = 0; k < PATHS; ++k) {
        const Frame *f = &st->path[k];
        Big d2 = square(f->den);
        printf("%d ", n);
        if (k < 2) printf("%s", k ? "euclid" : "exact");
        else printf("%d", grids[k-2]);
        printf(" norm2_ppm %" PRId64 " defect2_ppm %" PRId64 "\n",
               ppm(sum(d2, f->norm), d2), ppm(f->defect, square(d2)));
    }
}

static int benchmark(void) {
    const int runs = 100000;
    volatile I sink = 0;
    clock_t start = clock();
    for (int i = 0; i < runs; ++i) {
        Step z = retract(schedule(3+i%2, i%STEPS));
        sink = add(sink, z.c.v[i%3][i%3]);
    }
    clock_t end = clock();
    check(start != (clock_t)-1 && end > start && sink != 0, "timer");
    printf("%" PRId64 " retractions/s\n", (int64_t)(mul(runs, CLOCKS_PER_SEC) / (end-start)));
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--bench")) return benchmark();
    check(argc == 1, "usage: cayley [--bench]");
    check(nearest(1,2) == 0 && nearest(3,2) == 2 && nearest(-5,2) == -2, "ties to even");
    FILE *file = fopen("certificate.json", "rb");
    if (!file) reject("open");
    char line[16384];
    check(fgets(line, sizeof line, file) && !strcmp(line, "{\"probes\":[\n"), "header");
    size_t count = sizeof probes / sizeof *probes;
    for (size_t i = 0; i < count; ++i) {
        check(fgets(line, sizeof line, file) != NULL, "probe");
        Cursor r = {.p=line, .ok=true};
        check(verify(&r, probes[i], NULL, NULL, i+1 == count), "probe fields");
    }
    negative_control(probes[count-1]);
    check(fgets(line, sizeof line, file) && !strcmp(line, "],\"steps\":[\n"), "steps");
    int kills = 0, steps = 0;
    for (int n = 3; n <= 4; ++n) {
        State st = {0}, next;
        for (int k = 0; k < PATHS; ++k) {
            st.path[k].den = big(1);
            for (int i = 0; i < n; ++i) st.path[k].m[i][i] = big(1);
        }
        for (int t = 0; t < STEPS; ++t) {
            Input a = schedule(n, t);
            check(fgets(line, sizeof line, file) != NULL, "step");
            Cursor r = {.p=line, .ok=true};
            check(verify(&r, a, &st, &next, n == 4 && t == STEPS-1), "step fields");
            if (t%8 == 7 && t < 55) kills += mutants(&r, line, a, &st);
            st = next;
            ++steps;
        }
        report(n, &st);
    }
    check(fgets(line, sizeof line, file) && !strcmp(line, "]}\n"), "footer");
    check(fgetc(file) == EOF && !ferror(file) && !fclose(file), "trailing data");
    printf("probes %zu steps %d mutants_rejected %d\n", count, steps, kills);
    return 0;
}
