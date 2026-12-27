// Track H2, Theorem H2.1: global cover of the two SU(2) contraction diagrams.
//
// Integer-only outward-rounded interval prover (C++20, __int128, 38 fractional bits).
// Every endpoint is a multiple of 2^-38. Products, quotients and square roots round outward.
// The program has no fractional literal and no rounding-mode dependence.
//
// Setting. Fix a closure branch sign (d > 0 or d < 0), the scalar c and the gauge difference
// delta = t - u. Put y = sin(delta), D = det S = h y with h = 8 c s / (1 + c). For the gauge vector
// v = (cos t, sin t) the pair (tr S, e2 S) is affine: (T, E) = base + M v. The closed Schur
// triangle at determinant D has vertices
//   V0 = (D + 2, 1 + 2 D),  V1 = (D - 2, 1 - 2 D),  V2 = (-D, -1).
// With p_i = adj(M)(V_i - base) put H_ij = p_i . p_j - det(M)^2. All six H_ij > 0 excludes the
// closed triangle, and two diagonal entries of opposite sign force the ellipse through the open one.
//
// Modes: no argument prints the JSON receipt, --selftest runs the arithmetic and rejection tests.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Wide = __int128;
using Fix = std::int64_t;

constexpr int FRAC_BITS = 38;
constexpr Fix ONE = Fix(1) << FRAC_BITS;
constexpr Fix LIMIT = Fix(1) << 61;
constexpr Fix GRID = Fix(1) << 15;       // endpoint grid 1/32768
constexpr int MAX_DEPTH = 64;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }
void need(bool ok, const char* what) { if (!ok) fail(what); }

// Floor and ceiling division for any sign of the numerator and a positive denominator.
Wide div_floor(Wide n, Wide d) {
    need(d > 0, "div_floor: denominator must be positive");
    Wide q = n / d;
    return (n % d < 0) ? q - 1 : q;
}
Wide div_ceil(Wide n, Wide d) {
    need(d > 0, "div_ceil: denominator must be positive");
    Wide q = n / d;
    return (n % d > 0) ? q + 1 : q;
}
Fix narrow(Wide v) {
    need(-Wide(LIMIT) < v && v < Wide(LIMIT), "overflow guard: value leaves the 61-bit range");
    return Fix(v);
}
// Integer square roots of a nonnegative argument below 2^120.
Wide isqrt_floor(Wide n) {
    need(n >= 0, "isqrt: negative argument");
    need(n < (Wide(1) << 120), "isqrt: argument too large");
    Wide lo = 0, hi = Wide(1) << 60;
    while (lo + 1 < hi) {
        Wide mid = (lo + hi) / 2;
        if (mid * mid <= n) lo = mid; else hi = mid;
    }
    return lo;
}
Wide isqrt_ceil(Wide n) {
    Wide r = isqrt_floor(n);
    return r * r == n ? r : r + 1;
}

// Integers k with |k| * 2^38 < LIMIT. The range test runs before the scaling, so no product can overflow.
constexpr Fix INT_LIMIT = LIMIT / ONE;
constexpr bool int_in_range(int k) { return -INT_LIMIT < Fix(k) && Fix(k) < INT_LIMIT; }
static_assert(INT_LIMIT == Fix(1) << 23 && int_in_range((1 << 23) - 1) && int_in_range(1 - (1 << 23)));
static_assert(!int_in_range(1 << 23) && !int_in_range(-(1 << 23)) && !int_in_range(1 << 25));
static_assert(!int_in_range(INT32_MAX) && !int_in_range(INT32_MIN));
Fix scaled(int k) {
    need(int_in_range(k), "overflow guard: integer leaves the 61-bit range");
    return Fix(k) * ONE;
}

struct Iv {
    Fix lo, hi;
    Iv(int k = 0) : lo(scaled(k)), hi(lo) {}
    Iv(Fix a, Fix b) : lo(a), hi(b) {
        need(a <= b, "interval endpoints out of order");
        need(-LIMIT < a && b < LIMIT, "overflow guard: interval leaves the 61-bit range");
    }
    bool positive() const { return lo > 0; }
    bool negative() const { return hi < 0; }
};
Iv iv(Wide a, Wide b) { return Iv(narrow(a), narrow(b)); }
Iv operator-(const Iv& a) { return iv(-Wide(a.hi), -Wide(a.lo)); }
Iv operator+(const Iv& a, const Iv& b) { return iv(Wide(a.lo) + b.lo, Wide(a.hi) + b.hi); }
Iv operator-(const Iv& a, const Iv& b) { return iv(Wide(a.lo) - b.hi, Wide(a.hi) - b.lo); }
Iv operator*(const Iv& a, const Iv& b) {
    const std::array<Wide, 4> p{Wide(a.lo) * b.lo, Wide(a.lo) * b.hi, Wide(a.hi) * b.lo, Wide(a.hi) * b.hi};
    const auto [mn, mx] = std::minmax_element(p.begin(), p.end());
    return iv(div_floor(*mn, ONE), div_ceil(*mx, ONE));
}
Iv inverse(const Iv& a) {
    if (a.hi < 0) return -inverse(-a);
    need(a.lo > 0, "inverse: interval contains zero");
    return iv(div_floor(Wide(ONE) * ONE, a.hi), div_ceil(Wide(ONE) * ONE, a.lo));
}
Iv operator/(const Iv& a, const Iv& b) { return a * inverse(b); }
// Square root of the nonnegative part. A negative lower end is clipped: callers only use values
// known to be nonnegative on the closure window.
Iv root(const Iv& a) {
    need(a.hi >= 0, "root: interval is negative");
    return iv(isqrt_floor(Wide(std::max<Fix>(0, a.lo)) * ONE), isqrt_ceil(Wide(a.hi) * ONE));
}

// First-order jets in the determinant variable D.
struct Jet {
    Iv v, d;
    Jet(const Iv& value = Iv(0), const Iv& slope = Iv(0)) : v(value), d(slope) {}
};
Jet operator+(const Jet& a, const Jet& b) { return {a.v + b.v, a.d + b.d}; }
Jet operator-(const Jet& a, const Jet& b) { return {a.v - b.v, a.d - b.d}; }
Jet operator*(const Jet& a, const Jet& b) { return {a.v * b.v, a.v * b.d + a.d * b.v}; }

// Entries 0,1,2 are the diagonal H_00, H_11, H_22. Entries 3,4,5 are H_01, H_12, H_20.
using Six = std::array<Jet, 6>;

struct Gate {
    Iv base_trace, h, e2_sine, tr_t, tr_u, tr_s, e2_t, e2_u, ratio;
    Gate(const Iv& c, int branch) {
        const Iv f = 1 + c, g = 1 - c, s = root(g * f);
        const Iv d = Iv(branch) * root(1 - inverse(2 * g * f * f));
        const Iv q = root((1 - d) / 2);
        h = 8 * c * s / f;
        base_trace = 4 * c / f;
        e2_sine = 2 * s * (c * c * (2 * c + 3) / f - g * (2 * c + 1) * d) / f;
        tr_t = 2 * q * s * (c * (2 * c * c + c - 2) / f - g * (2 * c + 1) * d);
        tr_u = 2 * q * s * (c * (c + 2) / f - g * d);
        tr_s = 2 * q * g * f * (1 + d);
        const Iv raw_t = 8 * q * s * ((2 * c * c * c + c * c - c - 1) / f - g * (2 * c + 1) * d);
        const Iv raw_u = -8 * q * s * ((c * c - c - 1) / f - g * d);
        // The combination e2 - base_trace * trace has no sin(t), sin(u) part.
        e2_t = raw_t - base_trace * tr_t;
        e2_u = raw_u - base_trace * tr_u;
        ratio = 1 + 2 * c;
    }
    Six quadratic(const Iv& det, const Iv& y, int cosine_sign, bool with_slope = false) const {
        const Iv x = Iv(cosine_sign) * root(1 - y * y);
        const Jet sine(y, with_slope ? inverse(h) : Iv(0));
        const Jet cosine(x, with_slope ? -y / (h * x) : Iv(0));
        const Jet D(det, Iv(with_slope ? 1 : 0));
        const Jet a = Jet(tr_t) + Jet(tr_u) * cosine + Jet(tr_s) * sine;
        const Jet b = Jet(tr_s * ratio) + Jet(tr_u) * sine - Jet(tr_s) * cosine;
        const Jet p = Jet(e2_t) + Jet(e2_u) * cosine;
        const Jet q = Jet(e2_u) * sine;
        const Jet det_m = a * q - b * p;
        const Jet one(Iv(1)), two(Iv(2)), k(base_trace);
        const std::array<Jet, 3> trace{D + two, D - two, Jet() - D};
        const std::array<Jet, 3> second{one + two * D, one - two * D, Jet() - one};
        std::array<Jet, 3> px, py;
        for (std::size_t i = 0; i < 3; ++i) {
            const Jet r = trace[i] - k;
            const Jet w = second[i] - Jet(e2_sine) * sine - k * r;
            px[i] = q * r - b * w;
            py[i] = a * w - p * r;
        }
        Six out;
        for (std::size_t i = 0; i < 3; ++i) {
            const std::size_t j = (i + 1) % 3;
            out[i] = px[i] * px[i] + py[i] * py[i] - det_m * det_m;
            out[3 + i] = px[i] * px[j] + py[i] * py[j] - det_m * det_m;
        }
        return out;
    }
};

Iv half(const Iv& x, int side) {
    const Fix mid = narrow(div_floor(Wide(x.lo) + x.hi, 2));
    need(x.lo < mid && mid < x.hi, "subdivision exhausted the dyadic grid");
    return side ? Iv(mid, x.hi) : Iv(x.lo, mid);
}

// Is this c-interval disjoint from the closure window 2(1 - c)(1 + c)^2 >= 1?
bool outside_window(const Iv& c) { return (2 * (1 - c) * (1 + c) * (1 + c)).hi < ONE; }

struct Tally { long cells = 0; long unresolved = 0; int depth = 0; };

// Exclusion on [c] x [D]: all six forms positive, or five positive and the active diagonal form
// strictly monotone up to D = eps where it is nonnegative.
void exterior(const Iv& c, const Iv& det, int branch, int eps, int cosine, bool local, int depth, Tally& out) {
    if (outside_window(c)) return;
    out.depth = std::max(out.depth, depth);
    if (depth > MAX_DEPTH) { ++out.unresolved; return; }
    const Gate gate(c, branch);
    const std::size_t active = eps < 0 ? 1 : 0;
    if (gate.h.lo > ONE || gate.h.hi < -ONE) {
        const Six form = gate.quadratic(det, det / gate.h, cosine);
        bool others = true;
        for (std::size_t j = 0; j < 6; ++j) if (j != active && !form[j].v.positive()) others = false;
        if (others) {
            if (form[active].v.positive()) { ++out.cells; return; }
            const Iv sweep = eps < 0 ? Iv(-ONE, det.hi) : Iv(det.lo, ONE);
            const Iv sine = sweep / gate.h;
            if (cosine < 0 && (1 - sine * sine).positive()
                && (Iv(-eps) * gate.quadratic(sweep, sine, cosine, true)[active].d).positive()
                && (local || gate.quadratic(Iv(eps), Iv(eps) / gate.h, cosine)[active].v.positive())) {
                ++out.cells;
                return;
            }
        }
    }
    const bool cut_c = Wide(c.hi - c.lo) * 40 > Wide(det.hi - det.lo);
    for (int side : {0, 1})
        exterior(cut_c ? half(c, side) : c, cut_c ? det : half(det, side), branch, eps, cosine, local, depth + 1, out);
}

// Existence on [c]: one gauge difference with two diagonal forms of opposite strict sign.
void interior(const Iv& c, int branch, int depth, Tally& out) {
    out.depth = std::max(out.depth, depth);
    if (depth > MAX_DEPTH) { ++out.unresolved; return; }
    if (c.hi - c.lo <= ONE / 32) {
        const Gate gate(c, branch);
        for (int j = -12; j <= 12; ++j) {
            Iv det, y;
            if (j == -12 || j == 12) {
                if (gate.h.lo <= ONE && gate.h.hi >= -ONE) continue;
                det = Iv(j < 0 ? -1 : 1);
                y = det / gate.h;
            } else {
                y = Iv(j) / 11;
                det = y * gate.h;
                if (det.lo <= -ONE || det.hi >= ONE) continue;
            }
            for (int cosine : {-1, 1}) {
                const Six form = gate.quadratic(det, y, cosine);
                bool neg = false, pos = false;
                for (std::size_t k = 0; k < 3; ++k) { neg |= form[k].v.negative(); pos |= form[k].v.positive(); }
                if (neg && pos) { ++out.cells; return; }
            }
        }
    }
    interior(half(c, 0), branch, depth + 1, out);
    interior(half(c, 1), branch, depth + 1, out);
}

Fix grid(Fix j) { return j * (ONE / GRID); }

// Certify the sign change of the active form across the bracket (j - 1, j + 1) / 32768.
void certify_bracket(Fix j, int branch, int eps) {
    const Iv local(grid(j - 1), grid(j + 1));
    const std::size_t active = eps < 0 ? 1 : 0, opposite = eps < 0 ? 0 : 1;
    for (Fix v : {local.lo, local.hi}) {
        const Gate gate(Iv(v, v), branch);
        const Iv value = gate.quadratic(Iv(eps), Iv(eps) / gate.h, -1)[active].v;
        const int expected = (v == local.lo) ? -eps : eps;
        need((Iv(expected) * value).positive(), "endpoint bracket: no certified sign change");
    }
    const Gate gate(local, branch);
    need(gate.h.lo > ONE || gate.h.hi < -ONE, "endpoint bracket: |h| > 1 not certified");
    need(gate.quadratic(Iv(eps), Iv(eps) / gate.h, -1)[opposite].v.positive(), "endpoint bracket: opposite vertex");
}

struct Branch { int sign; Fix left, right; };
constexpr std::array<Branch, 2> BRANCHES{Branch{1, -12542, 27680}, Branch{-1, -11624, 20230}};

int prove() {
    std::string body;
    long grand = 0;
    for (const Branch& b : BRANCHES) {
        long total = 0;
        std::string rows;
        for (int eps : {-1, 1}) {
            const Fix j = eps < 0 ? b.left : b.right;
            certify_bracket(j, b.sign, eps);
            const Iv local(grid(j - 1), grid(j + 1));
            const Iv outer = eps < 0 ? Iv(-413 * (ONE / 1024), local.lo) : Iv(local.hi, 876 * (ONE / 1024));
            for (int cosine : {1, -1}) {
                Tally t;
                exterior(local, Iv(-ONE, ONE), b.sign, eps, cosine, true, 0, t);
                exterior(outer, Iv(-ONE, ONE), b.sign, eps, cosine, false, 0, t);
                need(t.unresolved == 0, "exterior cover has unresolved cells");
                total += t.cells;
                rows += "        {\"cells\": " + std::to_string(t.cells) + ", \"cosine_sign\": " + std::to_string(cosine)
                      + ", \"determinant_sign\": " + std::to_string(eps) + ", \"max_depth\": " + std::to_string(t.depth) + "}"
                      + ((eps == 1 && cosine == -1) ? "\n" : ",\n");
            }
        }
        Tally in;
        interior(Iv(grid(b.left + 1), grid(b.right - 1)), b.sign, 0, in);
        need(in.unresolved == 0, "interior cover has unresolved cells");
        total += in.cells;
        grand += total;
        body += "    {\n      \"d_sign\": " + std::to_string(b.sign)
              + ",\n      \"exterior\": [\n" + rows + "      ],\n      \"interior_cells\": " + std::to_string(in.cells)
              + ",\n      \"left_j\": " + std::to_string(b.left) + ",\n      \"right_j\": " + std::to_string(b.right)
              + ",\n      \"total_cells\": " + std::to_string(total) + ",\n      \"unresolved\": 0\n    }"
              + (b.sign == 1 ? ",\n" : "\n");
    }
    std::cout << "{\n  \"branches\": [\n" << body << "  ],\n  \"fraction_bits\": " << FRAC_BITS
              << ",\n  \"grid_denominator\": " << GRID << ",\n  \"status\": \"PROVED\",\n  \"total_cells\": " << grand
              << ",\n  \"track\": \"H2_higher_rank_barrington\",\n  \"unresolved\": 0\n}\n";
    return 0;
}

// Necessary closed-disk tests for a real monic cubic X^3 - T X^2 + E X - D.
bool rejects_closed_disk(const Iv& T, const Iv& E, const Iv& D) {
    const Iv three(3), one(1);
    if ((T - three).positive() || (-T - three).positive()) return true;   // |T| > 3
    if ((D - one).positive() || (-D - one).positive()) return true;       // |D| > 1
    if ((T + D - one - E).positive() || (-T - D - one - E).positive()) return true;
    return (E - one - D * T + D * D).positive();
}

int selftest() {
    int checks = 0;
    const auto ok = [&](bool p, const char* what) { need(p, what); ++checks; };
    const auto throws = [&](auto&& f, const char* what) {
        bool caught = false;
        try { f(); } catch (const std::runtime_error&) { caught = true; }
        need(caught, what);
        ++checks;
    };
    ok(div_floor(-7, 2) == -4 && div_ceil(-7, 2) == -3, "negative odd division");
    ok(div_floor(7, 2) == 3 && div_ceil(7, 2) == 4, "positive odd division");
    ok(div_floor(-8, 2) == -4 && div_ceil(-8, 2) == -4, "exact negative division");
    ok(div_floor(-1, ONE) == -1 && div_ceil(-1, ONE) == 0, "tiny negative division");
    ok(div_floor(1, ONE) == 0 && div_ceil(1, ONE) == 1, "tiny positive division");
    for (int n = -50; n <= 50; ++n)
        for (int d = 1; d <= 9; ++d) {
            const Wide lo = div_floor(n, d), hi = div_ceil(n, d);
            ok(lo * d <= n && n < (lo + 1) * d && (hi - 1) * d < n && n <= hi * d, "division sweep");
        }
    for (int n = 0; n <= 400; ++n) {
        const Wide lo = isqrt_floor(n), hi = isqrt_ceil(n);
        ok(lo * lo <= n && n < (lo + 1) * (lo + 1) && hi * hi >= n && (hi == 0 || (hi - 1) * (hi - 1) < n), "isqrt sweep");
    }
    const Iv third = inverse(Iv(3));
    ok(third.lo < third.hi && Wide(third.lo) * 3 < ONE && Wide(third.hi) * 3 > ONE, "outward reciprocal");
    const Iv m = -third * third;
    ok(m.lo < m.hi && Wide(m.lo) * 9 < -Wide(ONE) && Wide(m.hi) * 9 > -Wide(ONE), "outward negative product");
    const Iv r2 = root(Iv(2));
    ok(Wide(r2.lo) * r2.lo < Wide(2) * ONE * ONE && Wide(r2.hi) * r2.hi > Wide(2) * ONE * ONE, "outward square root");
    ok(root(Iv(4)).lo == 2 * ONE && root(Iv(4)).hi == 2 * ONE, "exact square root");
    throws([] { (void)div_floor(1, 0); }, "zero denominator accepted");
    throws([] { (void)div_ceil(1, -3); }, "negative denominator accepted");
    throws([] { (void)inverse(Iv(-ONE, ONE)); }, "inverse through zero accepted");
    throws([] { (void)root(Iv(-1)); }, "root of a negative accepted");
    throws([] { (void)isqrt_floor(-1); }, "isqrt of a negative accepted");
    throws([] { (void)narrow(Wide(LIMIT)); }, "overflow accepted");
    throws([] { const Iv big(LIMIT - 1, LIMIT - 1); (void)(big * big); }, "product overflow accepted");
    throws([] { const Iv big(LIMIT - 1, LIMIT - 1); (void)(big + big); }, "sum overflow accepted");
    throws([] { (void)Iv(1, 0); }, "reversed interval accepted");
    throws([] { (void)half(Iv(0, 1), 0); }, "subdivision below the grid accepted");
    // |T| > 3 rejection and the Schur triangle.
    ok(rejects_closed_disk(Iv(4), Iv(3), Iv(1)), "T = 4 not rejected");
    ok(rejects_closed_disk(Iv(-4), Iv(3), Iv(-1)), "T = -4 not rejected");
    ok(rejects_closed_disk(Iv(3 * ONE + 1, 3 * ONE + 2), Iv(3), Iv(1)), "T just above 3 not rejected");
    ok(!rejects_closed_disk(Iv(3), Iv(3), Iv(1)), "triple root 1 rejected");
    ok(!rejects_closed_disk(Iv(-3), Iv(3), Iv(-1)), "triple root -1 rejected");
    ok(!rejects_closed_disk(Iv(0), Iv(0), Iv(0)), "nilpotent rejected");
    ok(rejects_closed_disk(Iv(0), Iv(0), Iv(2)), "D = 2 not rejected");
    // Exterior and interior boundary behaviour.
    ok(outside_window(Iv(-ONE, -5 * (ONE / 8))), "c = -5/8 kept in the closure window");
    ok(outside_window(Iv(15 * (ONE / 16), ONE)), "c = 15/16 kept in the closure window");
    ok(!outside_window(Iv(0)), "c = 0 dropped from the closure window");
    for (const Branch& b : BRANCHES) {
        certify_bracket(b.left, b.sign, -1);
        certify_bracket(b.right, b.sign, 1);
        checks += 2;
        throws([&] { certify_bracket(b.left - 40, b.sign, -1); }, "shifted left bracket accepted");
        throws([&] { certify_bracket(b.right + 40, b.sign, 1); }, "shifted right bracket accepted");
        throws([&] { certify_bracket(b.left, b.sign, 1); }, "wrong determinant sign accepted");
        // Outside its interval no contracting gauge difference exists, inside one does.
        const auto witness = [&](Fix j) {
            const Gate gate(Iv(grid(j), grid(j)), b.sign);
            const Six form = gate.quadratic(Iv(j < 0 ? -1 : 1), Iv(j < 0 ? -1 : 1) / gate.h, -1);
            return form[j < 0 ? 1 : 0].v;
        };
        ok(witness(b.left - 8).positive() && witness(b.left + 8).negative(), "left endpoint orientation");
        ok(witness(b.right + 8).positive() && witness(b.right - 8).negative(), "right endpoint orientation");
        Tally t;
        interior(Iv(grid(-64), grid(64)), b.sign, 0, t);
        ok(t.cells > 0 && t.unresolved == 0, "interior cover around c = 0");
    }
    std::cout << "H2_CPP_SELFTEST_OK=1 checks=" << checks << "\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc == 1) return prove();
        if (argc == 2 && std::string(argv[1]) == "--selftest") return selftest();
        std::cerr << "usage: verify_h2_phase_cover [--selftest]\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
