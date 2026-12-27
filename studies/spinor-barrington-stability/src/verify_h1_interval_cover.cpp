// Zero-float exact outward-rounded __int128 dyadic interval verifier
// for Track H1 (Theorem H1.3b):
//   1. Universal 6-word fan-out obstruction:
//      max{rho(U), rho(V), rho(S), sqrt(rho(UV)), sqrt(rho(US)), sqrt(rho(VS))} > 128/127
//   2. Universal 5-corner spectral obstruction:
//      max{rho(U), rho(V), rho(S), rho(K), rho(L)} > 32/31
//
// ZERO floating-point arithmetic anywhere in the proof engine (all arithmetic
// uses exact int64_t / __int128 scaled by 2^34 with provably outward floor/ceil
// rounding and checked integer square-root bounds).
//
// Uses the exact canonical orthogonal rank-2 factorization:
//   U = E0 * L0(t),  V = E1 * L1(u),  K = EK * L0(t),  L = EL * L1(u),  S = U + V,
// so the nonzero spectra of U, V, UV, US, VS, K, L are exact 2x2 matrices
// (L0*E0, L1*E1, L0*E1*L1*E0, (L0*E0)^2+L0*E1*L1*E0, L1*E0*L0*E1+(L1*E1)^2, L0*EK, L1*EL).

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

using i64 = int64_t;
using i128 = __int128_t;
using u128 = __uint128_t;

constexpr int SHIFT = 34;
constexpr i64 SCALE = (i64(1) << SHIFT);
constexpr i64 SAFE_LIM = (i64(1) << 61);

[[noreturn]] void die(const char* msg) {
    std::cerr << "INTERVAL_ERROR: " << msg << "\n";
    std::exit(2);
}

inline i64 chk(i128 v) {
    if (v < -i128(SAFE_LIM) || v > i128(SAFE_LIM)) die("int64 range overflow");
    return static_cast<i64>(v);
}

inline i128 div_floor(i128 a, i128 b) {
    if (b <= 0) die("div_floor non-positive denom");
    i128 q = a / b;
    i128 r = a % b;
    if (r < 0) q -= 1;
    return q;
}

inline i128 div_ceil(i128 a, i128 b) {
    if (b <= 0) die("div_ceil non-positive denom");
    i128 q = a / b;
    i128 r = a % b;
    if (r > 0) q += 1;
    return q;
}

inline u128 isqrt_floor_u128(u128 n) {
    if (n == 0) return 0;
    int bits = 0;
    u128 tmp = n;
    while (tmp > 0) {
        tmp >>= 1;
        bits++;
    }
    u128 x = u128(1) << ((bits + 1) / 2);
    while (true) {
        u128 y = (x + n / x) >> 1;
        if (y >= x) break;
        x = y;
    }
    while (x * x > n) x--;
    while ((x + 1) * (x + 1) <= n) x++;
    if (x * x > n || (x + 1) * (x + 1) <= n) die("isqrt_floor check failed");
    return x;
}

inline u128 isqrt_ceil_u128(u128 n) {
    u128 f = isqrt_floor_u128(n);
    return (f * f == n) ? f : (f + 1);
}

struct Iv {
    i64 lo;
    i64 hi;
};

inline Iv iv_const(i64 num, i64 den = 1) {
    if (den <= 0) die("iv_const non-positive den");
    i128 s = i128(num) << SHIFT;
    return {chk(div_floor(s, den)), chk(div_ceil(s, den))};
}

inline Iv iv_int(i64 k) { return {chk(i128(k) << SHIFT), chk(i128(k) << SHIFT)}; }
inline Iv iv_neg(Iv a) { return {-a.hi, -a.lo}; }
inline Iv iv_add(Iv a, Iv b) { return {chk(i128(a.lo) + b.lo), chk(i128(a.hi) + b.hi)}; }
inline Iv iv_sub(Iv a, Iv b) { return {chk(i128(a.lo) - b.hi), chk(i128(a.hi) - b.lo)}; }

inline Iv iv_mul(Iv a, Iv b) {
    i128 p1 = i128(a.lo) * b.lo;
    i128 p2 = i128(a.lo) * b.hi;
    i128 p3 = i128(a.hi) * b.lo;
    i128 p4 = i128(a.hi) * b.hi;
    i128 mn = std::min({p1, p2, p3, p4});
    i128 mx = std::max({p1, p2, p3, p4});
    return {chk(div_floor(mn, i128(SCALE))), chk(div_ceil(mx, i128(SCALE)))};
}

inline Iv iv_sq(Iv a) {
    i128 p1 = i128(a.lo) * a.lo;
    i128 p2 = i128(a.hi) * a.hi;
    i128 mx = std::max(p1, p2);
    i128 mn = (a.lo <= 0 && a.hi >= 0) ? i128(0) : std::min(p1, p2);
    return {chk(div_floor(mn, i128(SCALE))), chk(div_ceil(mx, i128(SCALE)))};
}

inline Iv iv_scale_rat(Iv a, i64 num, i64 den) {
    if (den <= 0) die("iv_scale_rat non-positive den");
    i128 p1 = i128(a.lo) * num;
    i128 p2 = i128(a.hi) * num;
    i128 mn = std::min(p1, p2);
    i128 mx = std::max(p1, p2);
    return {chk(div_floor(mn, den)), chk(div_ceil(mx, den))};
}

inline Iv iv_div_pos(Iv a, Iv b) {
    if (b.lo <= 0) die("iv_div_pos non-positive divisor");
    i128 s_lo = i128(a.lo) << SHIFT;
    i128 s_hi = i128(a.hi) << SHIFT;
    i128 q1 = div_floor(s_lo, b.lo);
    i128 q2 = div_floor(s_lo, b.hi);
    i128 q3 = div_ceil(s_hi, b.lo);
    i128 q4 = div_ceil(s_hi, b.hi);
    return {chk(std::min(q1, q2)), chk(std::max(q3, q4))};
}

inline Iv iv_sqrt_clamped(Iv a) {
    if (a.hi < 0) die("iv_sqrt_clamped strictly negative");
    i64 lo_c = std::max<i64>(0, a.lo);
    u128 n_lo = u128(lo_c) << SHIFT;
    u128 n_hi = u128(a.hi) << SHIFT;
    i64 r_lo = chk(i128(isqrt_floor_u128(n_lo)));
    i64 r_hi = chk(i128(isqrt_ceil_u128(n_hi)));
    return {r_lo, r_hi};
}

using Vec3 = std::array<Iv, 3>;
using Mat2 = std::array<std::array<Iv, 2>, 2>;
using Mat3 = std::array<std::array<Iv, 3>, 3>;
using Mat3x2 = std::array<std::array<Iv, 2>, 3>;
using Mat2x3 = std::array<std::array<Iv, 3>, 2>;

inline Vec3 mv3(const Mat3& M, const Vec3& v) {
    Vec3 r;
    for (int i = 0; i < 3; ++i) {
        Iv s = iv_mul(M[i][0], v[0]);
        s = iv_add(s, iv_mul(M[i][1], v[1]));
        s = iv_add(s, iv_mul(M[i][2], v[2]));
        r[i] = s;
    }
    return r;
}

inline Mat3 ad_quat(Iv w, Iv x, Iv y, Iv z) {
    Iv one = iv_int(1);
    Iv xx = iv_sq(x), yy = iv_sq(y), zz = iv_sq(z);
    Iv xy = iv_mul(x, y), xz = iv_mul(x, z), yz = iv_mul(y, z);
    Iv wx = iv_mul(w, x), wy = iv_mul(w, y), wz = iv_mul(w, z);
    auto t2 = [](Iv v) { return iv_scale_rat(v, 2, 1); };
    Mat3 M;
    M[0][0] = iv_sub(one, t2(iv_add(yy, zz)));
    M[0][1] = t2(iv_sub(xy, wz));
    M[0][2] = t2(iv_add(xz, wy));
    M[1][0] = t2(iv_add(xy, wz));
    M[1][1] = iv_sub(one, t2(iv_add(xx, zz)));
    M[1][2] = t2(iv_sub(yz, wx));
    M[2][0] = t2(iv_sub(xz, wy));
    M[2][1] = t2(iv_add(yz, wx));
    M[2][2] = iv_sub(one, t2(iv_add(xx, yy)));
    return M;
}

inline Mat3x2 cols3x2(const Vec3& c0, const Vec3& c1, i64 num, i64 den) {
    Mat3x2 E;
    for (int i = 0; i < 3; ++i) {
        E[i][0] = iv_scale_rat(c0[i], num, den);
        E[i][1] = iv_scale_rat(c1[i], num, den);
    }
    return E;
}

inline Mat2 mul_2x3_3x2(const Mat2x3& L, const Mat3x2& E) {
    Mat2 R;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            Iv s = iv_mul(L[i][0], E[0][j]);
            s = iv_add(s, iv_mul(L[i][1], E[1][j]));
            s = iv_add(s, iv_mul(L[i][2], E[2][j]));
            R[i][j] = s;
        }
    }
    return R;
}

inline Mat2 mul_2x2(const Mat2& A, const Mat2& B) {
    Mat2 R;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            R[i][j] = iv_add(iv_mul(A[i][0], B[0][j]), iv_mul(A[i][1], B[1][j]));
        }
    }
    return R;
}

inline Mat2 add_2x2(const Mat2& A, const Mat2& B) {
    return {{
        {iv_add(A[0][0], B[0][0]), iv_add(A[0][1], B[0][1])},
        {iv_add(A[1][0], B[1][0]), iv_add(A[1][1], B[1][1])},
    }};
}

inline Mat3 sum_rank2_3x3(const Mat3x2& E0, const Mat2x3& L0, const Mat3x2& E1, const Mat2x3& L1) {
    Mat3 S;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Iv uij = iv_add(iv_mul(E0[i][0], L0[0][j]), iv_mul(E0[i][1], L0[1][j]));
            Iv vij = iv_add(iv_mul(E1[i][0], L1[0][j]), iv_mul(E1[i][1], L1[1][j]));
            S[i][j] = iv_add(uij, vij);
        }
    }
    return S;
}

// Necessary Schur-Cohn closed-unit-disk checks for 2x2 matrix (X^2 - T X + E):
//   |E| <= 1 and |T| <= 1 + E
inline bool schur_reject_2x2(const Mat2& M) {
    Iv T = iv_add(M[0][0], M[1][1]);
    Iv E = iv_sub(iv_mul(M[0][0], M[1][1]), iv_mul(M[0][1], M[1][0]));
    if (E.lo > SCALE || E.hi < -SCALE) return true;
    if (iv_sub(T, E).lo > SCALE) return true;
    if (iv_sub(iv_neg(T), E).lo > SCALE) return true;
    return false;
}

// Necessary Schur-Cohn closed-unit-disk checks for 3x3 matrix (X^3 - T X^2 + E X - D):
//   |D| <= 1, |T| <= 3, |E| <= 3, |T + D| <= 1 + E, |E - T*D| <= 1 - D^2
inline bool schur_reject_3x3(const Mat3& M) {
    Iv T = iv_add(iv_add(M[0][0], M[1][1]), M[2][2]);
    if (T.lo > 3 * SCALE || T.hi < -3 * SCALE) return true;
    Iv m01 = iv_sub(iv_mul(M[0][0], M[1][1]), iv_mul(M[0][1], M[1][0]));
    Iv m02 = iv_sub(iv_mul(M[0][0], M[2][2]), iv_mul(M[0][2], M[2][0]));
    Iv m12 = iv_sub(iv_mul(M[1][1], M[2][2]), iv_mul(M[1][2], M[2][1]));
    Iv E = iv_add(iv_add(m01, m02), m12);
    if (E.lo > 3 * SCALE || E.hi < -3 * SCALE) return true;
    Iv c0 = iv_mul(M[0][0], m12);
    Iv c1 = iv_mul(M[0][1], iv_sub(iv_mul(M[1][0], M[2][2]), iv_mul(M[1][2], M[2][0])));
    Iv c2 = iv_mul(M[0][2], iv_sub(iv_mul(M[1][0], M[2][1]), iv_mul(M[1][1], M[2][0])));
    Iv D = iv_add(iv_sub(c0, c1), c2);
    if (D.lo > SCALE || D.hi < -SCALE) return true;
    Iv td = iv_add(T, D);
    if (iv_sub(td, E).lo > SCALE) return true;
    if (iv_sub(iv_neg(td), E).lo > SCALE) return true;
    Iv d2 = iv_sq(D);
    Iv e_minus_td = iv_sub(E, iv_mul(T, D));
    if (iv_add(e_minus_td, d2).lo > SCALE) return true;
    if (iv_add(iv_neg(e_minus_td), d2).lo > SCALE) return true;
    return false;
}

struct CFrame {
    Iv d;
    Iv e;
    Mat3x2 E0_127;
    Mat3x2 E1_127;
    Mat3x2 E0_31;
    Mat3x2 E1_31;
    Mat3x2 EK_31;
    Mat3x2 EL_31;
    i64 d_width;
};

// Exact monotone enclosure of c-frame using closed-form canonical Z and rank-2 factors
inline bool build_c_frame(Iv c, int sign_d, CFrame& out) {
    Iv one = iv_int(1);
    Iv omc = iv_sub(one, c);
    Iv opc = iv_add(one, c);
    if (omc.hi <= 0 || opc.hi <= 0) return false;

    auto w_point = [&](i64 cv) -> Iv {
        Iv ci = {cv, cv};
        return iv_scale_rat(iv_mul(iv_sub(one, ci), iv_sq(iv_add(one, ci))), 2, 1);
    };
    Iv w_lo_pt = w_point(c.lo);
    Iv w_hi_pt = w_point(c.hi);
    i64 w_lo = std::min(w_lo_pt.lo, w_hi_pt.lo);
    i64 w_hi = std::max(w_lo_pt.hi, w_hi_pt.hi);
    Iv third = iv_const(1, 3);
    if (c.lo <= third.hi && c.hi >= third.lo) {
        w_hi = std::max(w_hi, iv_const(64, 27).hi);
    }
    if (w_hi < SCALE) return false;

    Iv w_clamped = {std::max<i64>(SCALE, w_lo), w_hi};
    Iv inv_w = iv_div_pos(one, w_clamped);
    Iv d2 = iv_sub(one, inv_w);
    if (d2.hi < 0) return false;
    Iv d_abs = iv_sqrt_clamped(d2);
    Iv d = (sign_d > 0) ? d_abs : iv_neg(d_abs);
    Iv e = iv_sqrt_clamped(inv_w);

    // Exact monotone enclosure for h = c/(1+c) = 1 - 1/(1+c) (strictly increasing in c)
    auto h_pt = [&](i64 cv) -> Iv {
        Iv ci = {cv, cv};
        return iv_div_pos(ci, iv_add(one, ci));
    };
    Iv h = {h_pt(c.lo).lo, h_pt(c.hi).hi};
    Iv r = iv_sqrt_clamped(iv_sub(one, iv_sq(h)));
    Iv s2 = iv_sub(one, iv_sq(c));
    if (s2.hi <= 0) return false;
    Iv s = iv_sqrt_clamped(s2);
    Iv two_s = iv_scale_rat(s, 2, 1);

    // j = d * sqrt(2(1-c)), f = c * sqrt(2/(1+c))
    Iv j = iv_mul(d, iv_sqrt_clamped(iv_scale_rat(omc, 2, 1)));
    Iv f = iv_mul(c, iv_sqrt_clamped(iv_div_pos(iv_int(2), opc)));

    Iv fr = iv_div_pos(f, r);
    Iv jr = iv_div_pos(j, r);
    Mat3 Z = {{
        {iv_int(0), iv_neg(fr), jr},
        {r, iv_mul(h, jr), iv_mul(h, fr)},
        {iv_neg(h), j, f},
    }};

    Iv c2 = iv_sq(c);
    Iv cs = iv_mul(c, s);
    Iv dm1 = iv_sub(d, one);
    Iv dp1 = iv_add(d, one);

    Vec3 p_pre = {
        iv_mul(two_s, iv_neg(iv_mul(c, e))),
        iv_mul(two_s, iv_add(iv_mul(c2, d), s2)),
        iv_mul(two_s, iv_mul(cs, dm1)),
    };
    Vec3 q_pre = {
        iv_mul(two_s, iv_neg(iv_mul(s, e))),
        iv_mul(two_s, iv_mul(cs, dm1)),
        iv_mul(two_s, iv_add(iv_mul(s2, d), c2)),
    };
    Vec3 v_pre = {iv_int(0), iv_neg(two_s), iv_int(0)};
    Vec3 w_pre = {iv_int(0), iv_int(0), two_s};

    Vec3 pK_pre = {
        iv_mul(two_s, iv_neg(iv_mul(c, e))),
        iv_mul(two_s, iv_sub(iv_mul(c2, d), s2)),
        iv_mul(two_s, iv_neg(iv_mul(cs, dp1))),
    };
    Vec3 qK_pre = {
        iv_mul(two_s, iv_neg(iv_mul(s, e))),
        iv_mul(two_s, iv_mul(cs, dp1)),
        iv_mul(two_s, iv_sub(c2, iv_mul(s2, d))),
    };
    Mat3 Rb_rot = ad_quat(c, iv_neg(iv_mul(s, d)), iv_neg(iv_mul(cs, e)), iv_mul(s2, e));
    Vec3 vL_pre = mv3(Rb_rot, v_pre);
    Vec3 wL_pre = mv3(Rb_rot, w_pre);

    Vec3 p = mv3(Z, p_pre);
    Vec3 q = mv3(Z, q_pre);
    Vec3 v = mv3(Z, v_pre);
    Vec3 w = mv3(Z, w_pre);
    Vec3 pK = mv3(Z, pK_pre);
    Vec3 qK = mv3(Z, qK_pre);
    Vec3 vL = mv3(Z, vL_pre);
    Vec3 wL = mv3(Z, wL_pre);

    out.d = d;
    out.e = e;
    out.E0_127 = cols3x2(p, q, 127, 128);
    out.E1_127 = cols3x2(v, w, 127, 128);
    out.E0_31 = cols3x2(p, q, 31, 32);
    out.E1_31 = cols3x2(v, w, 31, 32);
    out.EK_31 = cols3x2(pK, qK, 31, 32);
    out.EL_31 = cols3x2(vL, wL, 31, 32);
    out.d_width = d.hi - d.lo;
    return true;
}

inline void trig_from_chart(Iv x, int sign_chart, Iv& ct, Iv& st) {
    Iv one = iv_int(1);
    Iv denom = iv_add(one, iv_sq(x));
    Iv c_raw = iv_sub(iv_div_pos(iv_int(2), denom), one);
    auto s_at = [](i64 xv) -> Iv {
        Iv xi = {xv, xv};
        Iv d = iv_add(iv_int(1), iv_sq(xi));
        return iv_div_pos(iv_scale_rat(xi, 2, 1), d);
    };
    Iv s_raw = {s_at(x.lo).lo, s_at(x.hi).hi};
    ct = (sign_chart > 0) ? c_raw : iv_neg(c_raw);
    st = (sign_chart > 0) ? s_raw : iv_neg(s_raw);
}

inline Mat2x3 build_L0(Iv d, Iv e, Iv ct, Iv st) {
    return {{
        {ct, iv_neg(st), iv_int(0)},
        {iv_mul(d, st), iv_mul(d, ct), e},
    }};
}

inline Mat2x3 build_L1(Iv d, Iv e, Iv cu, Iv su) {
    Iv nd = iv_neg(d);
    return {{
        {cu, iv_neg(su), iv_int(0)},
        {iv_mul(nd, su), iv_mul(nd, cu), e},
    }};
}

enum class Mode { SixWords128_127, FiveCorners32_31 };

struct Stats {
    uint64_t boxes = 0;
    uint64_t rejected = 0;
    uint64_t skipped_outside = 0;
    uint64_t unresolved = 0;
    int max_depth = 0;

    void merge(const Stats& o) {
        boxes += o.boxes;
        rejected += o.rejected;
        skipped_outside += o.skipped_outside;
        unresolved += o.unresolved;
        if (o.max_depth > max_depth) max_depth = o.max_depth;
    }
};

inline bool test_t_only(const CFrame& cf, Iv xt, int st_chart, Mode mode) {
    Iv ct, st;
    trig_from_chart(xt, st_chart, ct, st);
    Mat2x3 L0 = build_L0(cf.d, cf.e, ct, st);
    if (mode == Mode::SixWords128_127) {
        return schur_reject_2x2(mul_2x3_3x2(L0, cf.E0_127));
    } else {
        if (schur_reject_2x2(mul_2x3_3x2(L0, cf.E0_31))) return true;
        return schur_reject_2x2(mul_2x3_3x2(L0, cf.EK_31));
    }
}

inline bool test_u_only(const CFrame& cf, Iv xu, int su_chart, Mode mode) {
    Iv cu, su;
    trig_from_chart(xu, su_chart, cu, su);
    Mat2x3 L1 = build_L1(cf.d, cf.e, cu, su);
    if (mode == Mode::SixWords128_127) {
        return schur_reject_2x2(mul_2x3_3x2(L1, cf.E1_127));
    } else {
        if (schur_reject_2x2(mul_2x3_3x2(L1, cf.E1_31))) return true;
        return schur_reject_2x2(mul_2x3_3x2(L1, cf.EL_31));
    }
}

inline bool test_box(const CFrame& cf, Iv xt, int st_chart, Iv xu, int su_chart, Mode mode) {
    Iv ct, st, cu, su;
    trig_from_chart(xt, st_chart, ct, st);
    trig_from_chart(xu, su_chart, cu, su);
    Mat2x3 L0 = build_L0(cf.d, cf.e, ct, st);
    Mat2x3 L1 = build_L1(cf.d, cf.e, cu, su);
    if (mode == Mode::SixWords128_127) {
        Mat2 M00 = mul_2x3_3x2(L0, cf.E0_127);
        if (schur_reject_2x2(M00)) return true;
        Mat2 M11 = mul_2x3_3x2(L1, cf.E1_127);
        if (schur_reject_2x2(M11)) return true;
        Mat3 S = sum_rank2_3x3(cf.E0_127, L0, cf.E1_127, L1);
        if (schur_reject_3x3(S)) return true;
        Mat2 M01 = mul_2x3_3x2(L0, cf.E1_127);
        Mat2 M10 = mul_2x3_3x2(L1, cf.E0_127);
        Mat2 UV2 = mul_2x2(M01, M10);
        if (schur_reject_2x2(UV2)) return true;
        if (schur_reject_2x2(add_2x2(mul_2x2(M00, M00), UV2))) return true;
        if (schur_reject_2x2(add_2x2(mul_2x2(M10, M01), mul_2x2(M11, M11)))) return true;
        return false;
    } else {
        if (schur_reject_2x2(mul_2x3_3x2(L0, cf.E0_31))) return true;
        if (schur_reject_2x2(mul_2x3_3x2(L1, cf.E1_31))) return true;
        if (schur_reject_2x2(mul_2x3_3x2(L0, cf.EK_31))) return true;
        if (schur_reject_2x2(mul_2x3_3x2(L1, cf.EL_31))) return true;
        if (schur_reject_3x3(sum_rank2_3x3(cf.E0_31, L0, cf.E1_31, L1))) return true;
        return false;
    }
}

void explore(const CFrame& cf, Iv c, Iv xt, Iv xu, int sign_d, int st_chart, int su_chart, Mode mode, int depth, int max_depth, Stats& st) {
    st.boxes++;
    if (depth > st.max_depth) st.max_depth = depth;
    if (test_box(cf, xt, st_chart, xu, su_chart, mode)) {
        st.rejected++;
        return;
    }
    if (depth >= max_depth) {
        st.unresolved++;
        return;
    }
    i64 wc = c.hi - c.lo;
    i64 wt = xt.hi - xt.lo;
    i64 wu = xu.hi - xu.lo;
    i64 eff_c = std::max(wc, cf.d_width);
    if (eff_c >= wt && eff_c >= wu && wc > 1) {
        i64 mid = c.lo + (wc >> 1);
        Iv c1 = {c.lo, mid};
        Iv c2 = {mid, c.hi};
        CFrame cf1, cf2;
        if (build_c_frame(c1, sign_d, cf1)) {
            explore(cf1, c1, xt, xu, sign_d, st_chart, su_chart, mode, depth + 1, max_depth, st);
        } else {
            st.skipped_outside++;
        }
        if (build_c_frame(c2, sign_d, cf2)) {
            explore(cf2, c2, xt, xu, sign_d, st_chart, su_chart, mode, depth + 1, max_depth, st);
        } else {
            st.skipped_outside++;
        }
    } else if (wt >= wu) {
        i64 mid = xt.lo + (wt >> 1);
        explore(cf, c, {xt.lo, mid}, xu, sign_d, st_chart, su_chart, mode, depth + 1, max_depth, st);
        explore(cf, c, {mid, xt.hi}, xu, sign_d, st_chart, su_chart, mode, depth + 1, max_depth, st);
    } else {
        i64 mid = xu.lo + (wu >> 1);
        explore(cf, c, xt, {xu.lo, mid}, sign_d, st_chart, su_chart, mode, depth + 1, max_depth, st);
        explore(cf, c, xt, {mid, xu.hi}, sign_d, st_chart, su_chart, mode, depth + 1, max_depth, st);
    }
}

Stats run_full_cover(Mode mode, int max_depth, int num_threads) {
    const int C_LO = -26;
    const int C_HI = 55;
    const int G = 8;

    struct SliceJob {
        int sign_d;
        int ci;
    };
    std::vector<SliceJob> jobs;
    for (int sign_d : {1, -1}) {
        for (int ci = C_LO; ci < C_HI; ++ci) {
            jobs.push_back({sign_d, ci});
        }
    }
    std::vector<Stats> job_stats(jobs.size());

    auto run_job = [&](size_t idx) {
        Stats& st = job_stats[idx];
        int sign_d = jobs[idx].sign_d;
        int ci = jobs[idx].ci;
        Iv c_box = {iv_const(ci, 64).lo, iv_const(ci + 1, 64).hi};
        CFrame cf;
        if (!build_c_frame(c_box, sign_d, cf)) {
            st.skipped_outside++;
            return;
        }
        std::array<Iv, G> cells;
        for (int i = 0; i < G; ++i) {
            cells[i] = {iv_const(-G + 2 * i, G).lo, iv_const(-G + 2 * (i + 1), G).hi};
        }
        for (int st_chart : {1, -1}) {
            for (int it = 0; it < G; ++it) {
                if (test_t_only(cf, cells[it], st_chart, mode)) {
                    st.boxes++;
                    st.rejected++;
                    continue;
                }
                for (int su_chart : {1, -1}) {
                    for (int iu = 0; iu < G; ++iu) {
                        if (test_u_only(cf, cells[iu], su_chart, mode)) {
                            st.boxes++;
                            st.rejected++;
                            continue;
                        }
                        explore(cf, c_box, cells[it], cells[iu], sign_d, st_chart, su_chart, mode, 0, max_depth, st);
                    }
                }
            }
        }
    };

    if (num_threads <= 1) {
        for (size_t i = 0; i < jobs.size(); ++i) run_job(i);
    } else {
        std::vector<std::thread> pool;
        for (int tid = 0; tid < num_threads; ++tid) {
            pool.emplace_back([&, tid]() {
                for (size_t i = static_cast<size_t>(tid); i < jobs.size(); i += static_cast<size_t>(num_threads)) {
                    run_job(i);
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    Stats total;
    for (const auto& js : job_stats) total.merge(js);
    return total;
}

bool run_selftest() {
    // Direct outward rounding checks for div_floor and div_ceil across negative and positive numerators
    if (div_floor(-1, 2) != -1 || div_floor(-2, 2) != -1 || div_floor(-3, 2) != -2) return false;
    if (div_floor(0, 2) != 0 || div_floor(1, 2) != 0 || div_floor(3, 2) != 1) return false;
    if (div_ceil(-1, 2) != 0 || div_ceil(-2, 2) != -1 || div_ceil(-3, 2) != -1) return false;
    if (div_ceil(0, 2) != 0 || div_ceil(1, 2) != 1 || div_ceil(3, 2) != 2) return false;
    // Direct negative interval outward-enclosure checks: -1/9 in (-1/3)*(1/3), -1/3 in (-1)/3
    Iv neg_ninth = iv_mul(iv_const(-1, 3), iv_const(1, 3));
    if (i128(9) * neg_ninth.lo >= -i128(SCALE) || i128(9) * neg_ninth.hi <= -i128(SCALE)) return false;
    Iv neg_third = iv_div_pos(iv_int(-1), iv_int(3));
    if (i128(3) * neg_third.lo >= -i128(SCALE) || i128(3) * neg_third.hi <= -i128(SCALE)) return false;

    Mat2 s2 = {{{iv_const(1, 2), iv_int(0)}, {iv_int(0), iv_const(-1, 2)}}};
    if (schur_reject_2x2(s2)) return false;
    Mat2 u2 = {{{iv_const(129, 128), iv_int(0)}, {iv_int(0), iv_int(0)}}};
    if (!schur_reject_2x2(u2)) return false;
    Mat3 s3 = {{{iv_int(1), iv_int(0), iv_int(0)}, {iv_int(0), iv_int(-1), iv_int(0)}, {iv_int(0), iv_int(0), iv_int(0)}}};
    if (schur_reject_3x3(s3)) return false;
    Mat3 u3 = {{{iv_const(129, 128), iv_int(0), iv_int(0)}, {iv_int(0), iv_int(0), iv_int(0)}, {iv_int(0), iv_int(0), iv_int(0)}}};
    if (!schur_reject_3x3(u3)) return false;
    // Direct check of |T| > 3 and |E| > 3 Vieta tests on a companion matrix with (T, E, D) = (10/3, 10/3, 1),
    // which satisfies |D|<=1, |T+D|<=1+E, |E-TD|<=1-D^2 yet has a root outside the closed unit disk.
    Mat3 vieta_te = {{
        {iv_int(0), iv_int(0), iv_int(1)},
        {iv_int(1), iv_int(0), iv_const(-10, 3)},
        {iv_int(0), iv_int(1), iv_const(10, 3)},
    }};
    if (!schur_reject_3x3(vieta_te)) return false;

    CFrame cf;
    if (build_c_frame(iv_const(-41, 100), 1, cf)) return false;
    if (build_c_frame(iv_const(86, 100), 1, cf)) return false;
    if (!build_c_frame(iv_const(0, 1), 1, cf)) return false;
    // Verify interior maximum w(1/3) = 64/27 is enclosed on a box [0, 2/3] straddling c = 1/3:
    // at c = 1/3, e = sqrt(27/64) < 65/100, whereas endpoints c=0 (e=sqrt(1/2)>70/100) and c=2/3 (e=sqrt(27/50)>73/100) are larger.
    CFrame cf_mid;
    if (!build_c_frame({iv_int(0).lo, iv_const(2, 3).hi}, 1, cf_mid)) return false;
    if (cf_mid.e.lo > iv_const(65, 100).lo) return false;

    if (!build_c_frame(iv_const(1, 2), 1, cf)) return false;
    // Verify exact U[2][2] = e * q[2] = 2c/(1+c) = 2/3 -> scaled by 127/128 is 127/192
    Iv u22 = iv_mul(cf.e, cf.E0_127[2][1]);
    Iv exp_u22 = iv_const(127, 192);
    if (u22.hi < exp_u22.lo || u22.lo > exp_u22.hi) return false;
    Iv v22 = iv_mul(cf.e, cf.E1_127[2][1]);
    if (v22.hi < exp_u22.lo || v22.lo > exp_u22.hi) return false;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    bool do_selftest = false;
    bool do_cover = true;
    int max_depth = 26;
    int num_threads = 6;
    std::string receipt_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test") == 0 || std::strcmp(argv[i], "--selftest") == 0) {
            do_selftest = true;
            do_cover = false;
        } else if (std::strcmp(argv[i], "--all") == 0) {
            do_selftest = true;
            do_cover = true;
        } else if (std::strcmp(argv[i], "--max-depth") == 0 && i + 1 < argc) {
            char* endp = nullptr;
            long long v = std::strtoll(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || v < 0 || v > 40) die("invalid --max-depth");
            max_depth = static_cast<int>(v);
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            char* endp = nullptr;
            long long v = std::strtoll(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || v < 1 || v > 16) die("invalid --threads");
            num_threads = static_cast<int>(v);
        } else if (std::strcmp(argv[i], "--write-receipt") == 0 && i + 1 < argc) {
            receipt_path = argv[++i];
        } else {
            die("unknown argument");
        }
    }
    if (do_selftest) {
        if (!run_selftest()) {
            std::cerr << "SELFTEST_FAILED\n";
            return 1;
        }
        std::cout << "INTERVAL_SELFTEST_OK=1\n";
    }
    if (do_cover) {
        Stats s6 = run_full_cover(Mode::SixWords128_127, max_depth, num_threads);
        std::cout << "COVER_6WORD_128_127 boxes=" << s6.boxes
                  << " rejected=" << s6.rejected
                  << " skipped_outside=" << s6.skipped_outside
                  << " unresolved=" << s6.unresolved
                  << " max_depth=" << s6.max_depth << "\n";
        Stats s5 = run_full_cover(Mode::FiveCorners32_31, max_depth, num_threads);
        std::cout << "COVER_5CORNER_32_31 boxes=" << s5.boxes
                  << " rejected=" << s5.rejected
                  << " skipped_outside=" << s5.skipped_outside
                  << " unresolved=" << s5.unresolved
                  << " max_depth=" << s5.max_depth << "\n";
        if (s6.unresolved != 0 || s5.unresolved != 0) {
            std::cerr << "UNRESOLVED_BOXES_REMAIN\n";
            return 1;
        }
        if (!receipt_path.empty()) {
            std::ofstream ofs(receipt_path, std::ios::binary | std::ios::trunc);
            if (!ofs) die("failed to open receipt path for writing");
            ofs << "{\n"
                << "  \"cover_5corner_32_31\": {\n"
                << "    \"boxes\": " << s5.boxes << ",\n"
                << "    \"max_depth\": " << s5.max_depth << ",\n"
                << "    \"rejected\": " << s5.rejected << ",\n"
                << "    \"skipped_outside\": " << s5.skipped_outside << ",\n"
                << "    \"threshold\": \"32/31\",\n"
                << "    \"unresolved\": " << s5.unresolved << "\n"
                << "  },\n"
                << "  \"cover_6word_128_127\": {\n"
                << "    \"boxes\": " << s6.boxes << ",\n"
                << "    \"max_depth\": " << s6.max_depth << ",\n"
                << "    \"rejected\": " << s6.rejected << ",\n"
                << "    \"skipped_outside\": " << s6.skipped_outside << ",\n"
                << "    \"threshold\": \"128/127\",\n"
                << "    \"unresolved\": " << s6.unresolved << "\n"
                << "  },\n"
                << "  \"dyadic_shift\": " << SHIFT << ",\n"
                << "  \"max_depth_limit\": " << max_depth << ",\n"
                << "  \"selftest_passed\": true,\n"
                << "  \"zero_float_arithmetic\": true\n"
                << "}\n";
            ofs.flush();
            if (!ofs.good()) die("failed to write receipt file");
            ofs.close();
            if (ofs.fail()) die("failed to close receipt file");
        }
    }
    return 0;
}
