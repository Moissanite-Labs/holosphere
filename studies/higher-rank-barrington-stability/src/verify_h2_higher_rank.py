#!/usr/bin/env python3
"""
Independent exact verification oracle for Track H2:
  Higher-Rank Spinor-Barrington Commutator Stability (Theorems H2.1 to H2.4).

Contract:
- Python 3 standard library only. Read-only in both modes: no file, directory or link is created, changed or
  removed, in the bundle or in a scratch directory. The vendored self-test writes scratch files, so it is not
  called here. The runner script calls it separately.
- The bundle is closed: every file must be listed in SHA256SUMS with its digest, and nothing else may be there.
- Every number is an `int` or a `fractions.Fraction`. The Krawczyk certificate uses integer
  endpoints at a fixed dyadic scale with outward rounding.
- The script scans its own syntax tree against a closed allowlist on every run.
- `--fault-test` runs native production-validator faults, each paired with a repaired clean twin.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.dont_write_bytecode = True                              # importing the vendored package must not leave a cache


class VerificationError(Exception):
    """Typed failure carrying the fault kind used by the mutation tests."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"[{kind}] {message}")
        self.kind = kind
        self.message = message


def require(cond: bool, kind: str, message: str) -> None:
    if not cond:
        raise VerificationError(kind, message)


LIVE: Dict[str, int] = {"schur_forms": 0, "exact_rank": 0}


def exact_typed_eq(a: Any, b: Any) -> bool:
    """Recursive equality that also compares types, so True never equals 1."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact_typed_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(exact_typed_eq(x, y) for x, y in zip(a, b))
    return bool(a == b)


def only_exact_scalars(v: Any) -> bool:
    """Every leaf is exactly str, int, bool or None. No subclass and no other number type."""
    if type(v) is dict:
        return all(type(k) is str and only_exact_scalars(v[k]) for k in v)
    if type(v) is list:
        return all(only_exact_scalars(x) for x in v)
    return type(v) is str or type(v) is int or type(v) is bool or v is None


def _strict_no_dupes_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerificationError("JSON_DUPLICATE_KEY", f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_float(token: str) -> Any:
    raise VerificationError("FLOAT_FORBIDDEN", f"binary fraction token refused: {token!r}")


def _reject_const(token: str) -> Any:
    raise VerificationError("NONFINITE_FORBIDDEN", f"non-finite JSON constant refused: {token!r}")


def parse_strict_json(raw_bytes: bytes) -> Any:
    """Strict UTF-8 JSON: no duplicate keys, no fractional or non-finite number tokens."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerificationError("JSON_INVALID", f"invalid UTF-8: {exc}") from None
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_no_dupes_hook,
            parse_float=_reject_float,
            parse_constant=_reject_const,
        )
    except VerificationError:
        raise
    except ValueError as exc:
        raise VerificationError("JSON_INVALID", f"malformed JSON: {exc}") from None


# ---------------------------------------------------------------------------
# 1. Exact arithmetic kernel
# ---------------------------------------------------------------------------

def int_gcd(a: int, b: int) -> int:
    x, y = abs(a), abs(b)
    while y:
        x, y = y, x % y
    return x


def ipow(base: Any, n: int, one: Any = 1) -> Any:
    """Nonnegative integer power by repeated multiplication."""
    r = one
    for _ in range(n):
        r = r * base
    return r


def modpow(b: int, n: int, p: int) -> int:
    r, b = 1, b % p
    while n:
        if n & 1:
            r = r * b % p
        b = b * b % p
        n >>= 1
    return r


def isqrt_floor(n: int) -> int:
    require(n >= 0, "ISQRT_NEGATIVE", "square root of a negative integer")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


def finv(x: Fraction) -> Fraction:
    require(x != 0, "ZERO_DIVISION", "inverse of zero in Q")
    return Fraction(x.denominator, x.numerator)


# --- univariate polynomials over Q, ascending coefficient lists ---

def utrim(p: List[Any]) -> List[Any]:
    q = list(p)
    while q and q[-1] == 0:
        q.pop()
    return q


def uadd(p: List[Any], q: List[Any]) -> List[Any]:
    n = max(len(p), len(q))
    return utrim([(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)])


def uscale(k: Any, p: List[Any]) -> List[Any]:
    return utrim([k * a for a in p])


def usub(p: List[Any], q: List[Any]) -> List[Any]:
    return uadd(p, uscale(-1, q))


def umul(p: List[Any], q: List[Any]) -> List[Any]:
    if not p or not q:
        return []
    r = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a != 0:
            for j, b in enumerate(q):
                r[i + j] += a * b
    return utrim(r)


def uprod(factors: List[Tuple[List[Any], int]]) -> List[Any]:
    r: List[Any] = [1]
    for p, n in factors:
        for _ in range(n):
            r = umul(r, p)
    return r


def ueval(p: List[Any], x: Any) -> Any:
    r: Any = 0
    for a in reversed(p):
        r = r * x + a
    return r


def udivmod(p: List[Any], q: List[Any]) -> Tuple[List[Fraction], List[Fraction]]:
    r = [Fraction(a) for a in p]
    require(len(q) > 0, "ZERO_DIVISION", "division by the zero polynomial")
    lead = finv(Fraction(q[-1]))
    quo = [Fraction(0)] * max(0, len(r) - len(q) + 1)
    while len(r) >= len(q):
        k = r[-1] * lead
        n = len(r) - len(q)
        quo[n] = k
        if k != 0:
            for i in range(len(q)):
                r[n + i] -= k * q[i]
        r.pop()
    return utrim(quo), utrim(r)


def ugcd(p: List[Any], q: List[Any]) -> List[Fraction]:
    a, b = [Fraction(x) for x in p], [Fraction(x) for x in q]
    while b:
        a, b = b, udivmod(a, b)[1]
    return uscale(finv(a[-1]), a) if a else []


def uderiv(p: List[Any]) -> List[Any]:
    return utrim([i * p[i] for i in range(1, len(p))])


def sign(x: Any) -> int:
    return (x > 0) - (x < 0)


def sturm_count(p: List[Any], a: Fraction, b: Fraction) -> int:
    """Number of distinct real roots of a squarefree p in (a, b]. Endpoints must not be roots."""
    require(ueval(p, a) != 0 and ueval(p, b) != 0, "STURM_ENDPOINT_ROOT", "endpoint is a root")
    chain = [[Fraction(x) for x in p], [Fraction(x) for x in uderiv(p)]]
    while True:
        r = udivmod(chain[-2], chain[-1])[1]
        if not r:
            break
        k = finv(abs(r[-1]))
        chain.append([-k * x for x in r])
    require(len(chain[-1]) == 1, "STURM_NOT_SQUAREFREE", "polynomial has a repeated factor")

    def changes(x: Fraction) -> int:
        v = [sign(ueval(q, x)) for q in chain]
        v = [y for y in v if y != 0]
        return sum(1 for y, z in zip(v, v[1:]) if y != z)

    return changes(a) - changes(b)


def descartes_bound(p: List[int], a: Fraction, b: Fraction) -> int:
    """Sign changes of the Moebius transform of p on (a, b). Values 0 and 1 are exact root counts."""
    n = len(p) - 1
    ad, bd = a.denominator, b.denominator
    den = ad * bd
    a0, b0 = a.numerator * bd, b.numerator * ad
    lin_num, lin_den = [b0, a0], [den, den]
    total: List[Any] = []
    top: List[Any] = [1]
    dens: List[List[Any]] = [[1]]
    for _ in range(n):
        dens.append(umul(dens[-1], lin_den))
    for i, k in enumerate(p):
        if k != 0:
            total = uadd(total, uscale(k, umul(top, dens[n - i])))
        top = umul(top, lin_num)
    v = [sign(x) for x in total if x != 0]
    return sum(1 for y, z in zip(v, v[1:]) if y != z)


# --- irreducibility over Q through a prime ---

def _pmod_mul(a: List[int], b: List[int], f: List[int], p: int) -> List[int]:
    n = len(f) - 1
    r = [0] * (2 * n - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] += x * y
    for k in range(2 * n - 2, n - 1, -1):
        t = r[k] % p
        if t:
            for j in range(n):
                r[k - n + j] -= t * f[j]
    return [x % p for x in r[:n]]


def _pmod_gcd_is_one(a: List[int], b: List[int], p: int) -> bool:
    def trim(v: List[int]) -> List[int]:
        w = [x % p for x in v]
        while w and w[-1] == 0:
            w.pop()
        return w

    u, v = trim(a), trim(b)
    while v:
        k = modpow(v[-1], p - 2, p)
        r = list(u)
        while len(r) >= len(v):
            t = r[-1] * k % p
            n = len(r) - len(v)
            for i in range(len(v)):
                r[n + i] = (r[n + i] - t * v[i]) % p
            r.pop()
        u, v = v, trim(r)
    return len(u) == 1


def irreducible_mod_prime(coeffs: List[int], p: int) -> bool:
    """Rabin test. Irreducible modulo p with p not dividing the leading coefficient gives
    irreducibility over Q for a primitive integer polynomial."""
    n = len(coeffs) - 1
    if coeffs[-1] % p == 0:
        return False
    k = modpow(coeffs[-1], p - 2, p)
    f = [x * k % p for x in coeffs]
    x_poly = [0, 1] + [0] * (n - 2)
    prime_divisors = [q for q in range(2, n + 1) if n % q == 0 and all(q % r for r in range(2, q))]
    checkpoints = {n // q for q in prime_divisors}
    h = list(x_poly)
    for step in range(1, n + 1):
        base, e, acc = h, p, [1] + [0] * (n - 1)
        while e:
            if e & 1:
                acc = _pmod_mul(acc, base, f, p)
            base = _pmod_mul(base, base, f, p)
            e >>= 1
        h = acc
        if step in checkpoints:
            diff = [(a - b) % p for a, b in zip(h, x_poly)]
            if not _pmod_gcd_is_one(f, diff, p):
                return False
    return h == x_poly


# --- sparse multivariate polynomials with packed exponents ---

BITS = 12
MASK = (1 << BITS) - 1


class Poly:
    """Sparse polynomial. The key packs 12-bit exponents, the value is an int or a Fraction."""

    __slots__ = ("t",)

    def __init__(self, t: Any = 0) -> None:
        if isinstance(t, dict):
            self.t = t
        elif isinstance(t, Poly):
            self.t = t.t
        else:
            self.t = {0: t} if t != 0 else {}

    def __add__(self, o: Any) -> "Poly":
        r = dict(self.t)
        for k, v in Poly(o).t.items():
            w = r.get(k, 0) + v
            if w == 0:
                r.pop(k)
            else:
                r[k] = w
        return Poly(r)

    __radd__ = __add__

    def __neg__(self) -> "Poly":
        return Poly({k: -v for k, v in self.t.items()})

    def __sub__(self, o: Any) -> "Poly":
        return self + (-Poly(o))

    def __rsub__(self, o: Any) -> "Poly":
        return Poly(o) - self

    def __mul__(self, o: Any) -> "Poly":
        b = Poly(o).t
        r: Dict[int, Any] = {}
        for k, v in self.t.items():
            for m, w in b.items():
                n = k + m
                r[n] = r.get(n, 0) + v * w
        return Poly({k: v for k, v in r.items() if v != 0})

    __rmul__ = __mul__

    def __eq__(self, o: Any) -> bool:
        return self.t == Poly(o).t

    def __hash__(self) -> int:
        return hash(frozenset(self.t.items()))

    def zero(self) -> bool:
        return not self.t

    def split(self, var: int) -> List["Poly"]:
        """Coefficients in one variable, ascending."""
        out: List[Dict[int, Any]] = []
        sh = BITS * var
        for k, v in self.t.items():
            e = (k >> sh) & MASK
            while len(out) <= e:
                out.append({})
            out[e][k - (e << sh)] = v
        return [Poly(x) for x in out]

    def subst(self, var: int, value: Any) -> "Poly":
        r = Poly(0)
        for coeff in reversed(self.split(var)):
            r = r * value + coeff
        return r

    def square_rule(self, var: int, value: Any) -> "Poly":
        """Normal form under var^2 = value, where value does not contain var."""
        parts = self.split(var)
        even, odd = Poly(0), Poly(0)
        for i in range(len(parts) - 1, -1, -1):
            if i % 2 == 0:
                even = even * value + parts[i]
            else:
                odd = odd * value + parts[i]
        return even + odd * gen(var)

    def exact_div(self, o: "Poly") -> "Poly":
        """Exact division, lexicographic in the packed key. Raises if there is a remainder."""
        lead = max(o.t)
        lc = o.t[lead]
        rem = dict(self.t)
        quo: Dict[int, Any] = {}
        while rem:
            k = max(rem)
            diff = k - lead
            require(diff >= 0 and all(((k >> (BITS * i)) & MASK) >= ((lead >> (BITS * i)) & MASK) for i in range(10)),
                    "POLY_NOT_DIVISIBLE", "nonzero remainder in exact division")
            q = Fraction(rem[k]) * finv(Fraction(lc))
            quo[diff] = q
            for m, w in o.t.items():
                n = diff + m
                v = rem.get(n, 0) - q * w
                if v == 0:
                    rem.pop(n)
                else:
                    rem[n] = v
        return Poly({k: (v.numerator if v.denominator == 1 else v) for k, v in quo.items()})

    def univariate(self, var: int) -> List[Any]:
        out: List[Any] = []
        for c in self.split(var):
            require(all(k == 0 for k in c.t), "POLY_NOT_UNIVARIATE", "unexpected variable")
            out.append(c.t.get(0, 0))
        return utrim(out)


def gen(i: int) -> Poly:
    return Poly({1 << (BITS * i): 1})


# --- simple algebraic extensions Q[t]/(m) ---

class NumberField:
    def __init__(self, modulus: List[Any]) -> None:
        k = finv(Fraction(modulus[-1]))
        self.m = [Fraction(c) * k for c in modulus]
        self.n = len(modulus) - 1

    def __call__(self, coeffs: List[Any]) -> "Alg":
        return Alg(self, self.reduce([Fraction(c) for c in coeffs]))

    def reduce(self, p: List[Fraction]) -> Tuple[Fraction, ...]:
        p = list(p)
        while len(p) > self.n:
            c = p.pop()
            if c != 0:
                k = len(p) - self.n
                for i in range(self.n):
                    p[k + i] -= c * self.m[i]
        return tuple(p + [Fraction(0)] * (self.n - len(p)))


class Alg:
    __slots__ = ("f", "c")

    def __init__(self, f: NumberField, c: Tuple[Fraction, ...]) -> None:
        self.f = f
        self.c = c

    def lift(self, o: Any) -> "Alg":
        return o if isinstance(o, Alg) else self.f([o])

    def __add__(self, o: Any) -> "Alg":
        if isinstance(o, Quad):
            return NotImplemented
        o = self.lift(o)
        return Alg(self.f, tuple(a + b for a, b in zip(self.c, o.c)))

    __radd__ = __add__

    def __neg__(self) -> "Alg":
        return Alg(self.f, tuple(-a for a in self.c))

    def __sub__(self, o: Any) -> "Alg":
        if isinstance(o, Quad):
            return NotImplemented
        o = self.lift(o)
        return Alg(self.f, tuple(a - b for a, b in zip(self.c, o.c)))

    def __rsub__(self, o: Any) -> "Alg":
        return self.lift(o) - self

    def __mul__(self, o: Any) -> "Alg":
        if isinstance(o, Quad):
            return NotImplemented
        o = self.lift(o)
        r = [Fraction(0)] * (2 * self.f.n - 1)
        for i, a in enumerate(self.c):
            if a != 0:
                for j, b in enumerate(o.c):
                    if b != 0:
                        r[i + j] += a * b
        return Alg(self.f, self.f.reduce(r))

    __rmul__ = __mul__

    def __eq__(self, o: Any) -> bool:
        return self.c == self.lift(o).c

    def __hash__(self) -> int:
        return hash(self.c)

    def inv(self) -> "Alg":
        a: List[Fraction] = [Fraction(x) for x in self.f.m]
        b: List[Fraction] = utrim(list(self.c))
        s0: List[Fraction] = []
        s1: List[Fraction] = [Fraction(1)]
        require(len(b) > 0, "ZERO_DIVISION", "inverse of zero in a number field")
        while len(b) > 1:
            q, r = udivmod(a, b)
            a, b = b, r
            s0, s1 = s1, usub(s0, umul(q, s1))
            require(len(b) > 0, "FIELD_NOT_UNIT", "non-unit in a number field")
        k = finv(b[0])
        return self.f(uscale(k, s1) or [0])


# --- multiquadratic extensions over any base ring ---

class Quad:
    """Element of R[e_1, ..., e_n]/(e_i^2 - r_i), indexed by bit masks. `sq` maps masks to products."""

    __slots__ = ("sq", "v")

    def __init__(self, sq: List[Any], v: List[Any]) -> None:
        self.sq = sq
        self.v = v

    def lift(self, o: Any) -> "Quad":
        if isinstance(o, Quad):
            return o
        return Quad(self.sq, [o] + [0] * (len(self.sq) - 1))

    def __add__(self, o: Any) -> "Quad":
        o = self.lift(o)
        return Quad(self.sq, [a + b for a, b in zip(self.v, o.v)])

    __radd__ = __add__

    def __neg__(self) -> "Quad":
        return Quad(self.sq, [-a for a in self.v])

    def __sub__(self, o: Any) -> "Quad":
        return self + (-self.lift(o))

    def __rsub__(self, o: Any) -> "Quad":
        return self.lift(o) - self

    def __mul__(self, o: Any) -> "Quad":
        if not isinstance(o, Quad):
            return Quad(self.sq, [a * o for a in self.v])
        r: List[Any] = [0] * len(self.sq)
        for i, a in enumerate(self.v):
            if a != 0:
                for j, b in enumerate(o.v):
                    if b != 0:
                        r[i ^ j] = r[i ^ j] + a * b * self.sq[i & j]
        return Quad(self.sq, r)

    __rmul__ = __mul__

    def __eq__(self, o: Any) -> bool:
        return all(a == b for a, b in zip(self.v, self.lift(o).v))

    def inv(self) -> "Quad":
        """Multiply through by the sign conjugates, one generator at a time."""
        x: Quad = self
        acc = self.lift(1)
        bit = 1
        while bit < len(self.sq):
            conj = Quad(self.sq, [-a if m & bit else a for m, a in enumerate(x.v)])
            acc = acc * conj
            x = x * conj
            bit <<= 1
        require(all(a == 0 for a in x.v[1:]), "FIELD_NOT_UNIT", "conjugate product is not in the base ring")
        return acc * scalar_inv(x.v[0])

    def __hash__(self) -> int:
        return hash(tuple(self.v))


def quad_units(squares: List[Any]) -> List[Quad]:
    """The generators e_1, ..., e_n with e_i^2 = squares[i]."""
    n = len(squares)
    sq: List[Any] = [1] * (1 << n)
    for m in range(1, 1 << n):
        for i in range(n):
            if m >> i & 1:
                sq[m] = sq[m] * squares[i]
    out = []
    for i in range(n):
        v: List[Any] = [0] * (1 << n)
        v[1 << i] = 1
        out.append(Quad(sq, v))
    return out


# --- rational functions in one variable with a fixed list of allowed denominators ---

class LocalRing:
    """Q[x] localised at a finite list of integer polynomials."""

    def __init__(self, primes: List[List[int]]) -> None:
        self.primes = primes

    def poly(self, coeffs: List[Any]) -> "Loc":
        return Loc(self, [Fraction(c) for c in coeffs], [0] * len(self.primes))


class Loc:
    __slots__ = ("r", "n", "e")

    def __init__(self, r: LocalRing, n: List[Fraction], e: List[int]) -> None:
        n = utrim(n)
        e = list(e) if n else [0] * len(e)
        for i, p in enumerate(r.primes):
            while e[i] > 0 and n:
                q, rem = udivmod(n, p)
                if rem:
                    break
                n = q
                e[i] -= 1
        self.r = r
        self.n = n
        self.e = e

    def lift(self, o: Any) -> "Loc":
        return o if isinstance(o, Loc) else self.r.poly([o])

    def __add__(self, o: Any) -> "Loc":
        if isinstance(o, Quad):
            return NotImplemented
        o = self.lift(o)
        top = [max(a, b) for a, b in zip(self.e, o.e)]
        x, y = self.n, o.n
        for i, p in enumerate(self.r.primes):
            for _ in range(top[i] - self.e[i]):
                x = umul(x, p)
            for _ in range(top[i] - o.e[i]):
                y = umul(y, p)
        return Loc(self.r, uadd(x, y), top)

    __radd__ = __add__

    def __neg__(self) -> "Loc":
        return Loc(self.r, uscale(-1, self.n), self.e)

    def __sub__(self, o: Any) -> "Loc":
        if isinstance(o, Quad):
            return NotImplemented
        return self + (-self.lift(o))

    def __rsub__(self, o: Any) -> "Loc":
        return self.lift(o) - self

    def __mul__(self, o: Any) -> "Loc":
        if isinstance(o, Quad):
            return NotImplemented
        o = self.lift(o)
        return Loc(self.r, umul(self.n, o.n), [a + b for a, b in zip(self.e, o.e)])

    __rmul__ = __mul__

    def __eq__(self, o: Any) -> bool:
        return not (self - o).n

    def __hash__(self) -> int:
        return hash((tuple(self.n), tuple(self.e)))

    def inv(self) -> "Loc":
        n = self.n
        require(len(n) > 0, "ZERO_DIVISION", "inverse of zero in a localised ring")
        down = [0] * len(self.e)
        for i, p in enumerate(self.r.primes):
            while True:
                q, rem = udivmod(n, p)
                if rem or not q:
                    break
                n = q
                down[i] += 1
        require(len(n) == 1, "LOCAL_NOT_UNIT", "element is not a unit of the localised ring")
        out: List[Any] = [finv(n[0])]
        for i, p in enumerate(self.r.primes):
            for _ in range(self.e[i]):
                out = umul(out, p)
        return Loc(self.r, out, down)


# --- matrices over any of the rings above ---

Mat = List[List[Any]]


def mmul(A: Mat, B: Mat) -> Mat:
    n, m = len(B), len(B[0])
    out: Mat = []
    for row in A:
        acc: List[Any] = [0] * m
        for k in range(n):
            a = row[k]
            if a != 0:
                bk = B[k]
                acc = [x if y == 0 else (a * y if type(x) is int and x == 0 else x + a * y) for x, y in zip(acc, bk)]
        out.append(acc)
    return out


def mchain(ms: List[Mat]) -> Mat:
    r = ms[0]
    for m in ms[1:]:
        r = mmul(r, m)
    return r


def madd(A: Mat, B: Mat) -> Mat:
    return [[x + y for x, y in zip(r, s)] for r, s in zip(A, B)]


def msub(A: Mat, B: Mat) -> Mat:
    return [[x - y for x, y in zip(r, s)] for r, s in zip(A, B)]


def mscale(k: Any, A: Mat) -> Mat:
    return [[k * x for x in r] for r in A]


def mT(A: Mat) -> Mat:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def meye(n: int) -> Mat:
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def mtrace(A: Mat) -> Any:
    r = A[0][0]
    for i in range(1, len(A)):
        r = r + A[i][i]
    return r


def mzero(A: Mat) -> bool:
    return all(x == 0 for r in A for x in r)


def mequal(A: Mat, B: Mat) -> bool:
    return mzero(msub(A, B))


def mcol(vectors: List[List[Any]]) -> Mat:
    return mT(vectors)


def cross(u: List[Any], v: List[Any]) -> List[Any]:
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]


def dot(u: List[Any], v: List[Any]) -> Any:
    r: Any = 0
    for a, b in zip(u, v):
        r = r + a * b
    return r


def det_laplace(M: Mat) -> Any:
    """Determinant without division, by subset expansion along rows."""
    n = len(M)
    table: Dict[int, Any] = {0: 1}
    for i in range(n):
        nxt: Dict[int, Any] = {}
        for mask, val in table.items():
            if val == 0:
                continue
            for j in range(n):
                if not (mask >> j & 1) and not (M[i][j] == 0):
                    above = sum(1 for k in range(j + 1, n) if mask >> k & 1)
                    term = val * M[i][j]
                    key = mask | (1 << j)
                    if above % 2:
                        term = -term
                    nxt[key] = nxt[key] + term if key in nxt else term
        table = nxt
    return table.get((1 << n) - 1, 0)


def scalar_inv(x: Any) -> Any:
    return finv(Fraction(x)) if isinstance(x, (int, Fraction)) else x.inv()


def exact_rank(M: Mat) -> int:
    LIVE["exact_rank"] += 1
    M = [list(r) for r in M]
    r = 0
    for c in range(len(M[0])):
        p = next((i for i in range(r, len(M)) if not (M[i][c] == 0)), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        k = scalar_inv(M[r][c])
        M[r] = [x * k for x in M[r]]
        for i in range(r + 1, len(M)):
            if not (M[i][c] == 0):
                q = M[i][c]
                M[i] = [x - q * y for x, y in zip(M[i], M[r])]
        r += 1
        if r == len(M):
            break
    return r


def minv(A: Mat) -> Mat:
    n = len(A)
    M = [list(r) + e for r, e in zip(A, meye(n))]
    for i in range(n):
        p = next((r for r in range(i, n) if not (M[r][i] == 0)), None)
        require(p is not None, "MATRIX_SINGULAR", "singular matrix")
        M[i], M[p] = M[p], M[i]
        k = scalar_inv(M[i][i])
        M[i] = [x * k for x in M[i]]
        for r in range(n):
            if r != i and not (M[r][i] == 0):
                q = M[r][i]
                M[r] = [x - q * y for x, y in zip(M[r], M[i])]
    return [r[n:] for r in M]


def adjoint9(A: Mat, Ainv: Optional[Mat] = None) -> Mat:
    """Matrix of X -> A X A^-1 on 3 x 3 matrices, row-major basis."""
    B = Ainv if Ainv is not None else minv(A)
    n = len(A)
    return [[A[i][k] * B[m][j] for k in range(n) for m in range(n)] for i in range(n) for j in range(n)]


# ---------------------------------------------------------------------------
# 2. Suite 1 (H2.1): SU(2) determinant law, nilpotent locus and contraction intervals
# ---------------------------------------------------------------------------

N9: List[int] = [-1, -3, 28, 44, -200, 20, 260, -124, -96, 64]
CLOSURE: List[int] = [1, 2, -2, -2]                 # 2 (1 - c)(1 + c)^2 - 1
N9_BRACKETS: List[Tuple[int, int, int]] = [(-271, -270, 1), (-184, -183, -1), (252, 253, -1), (608, 609, 1)]
N9_IRREDUCIBLE_PRIME = 7
DEG37_IRREDUCIBLE_PRIMES: Dict[int, int] = {1: 47, -1: 227}
BRANCH_J: Dict[int, Tuple[int, int]] = {1: (-12542, 27680), -1: (-11624, 20230)}


def _su2_normal_form(p: Poly) -> Poly:
    """Reduce by s^2 = 1 - c^2 and P^2 = 1 - Q^2 (variables c, s, P, Q in slots 0 to 3)."""
    c, q = gen(0), gen(3)
    return p.square_rule(1, 1 - c * c).square_rule(2, 1 - q * q)


def _su2_closure_zero(p: Poly) -> bool:
    """Is p zero modulo the gate relations, including 8 (1 - c)(1 + c)^2 P^2 Q^2 = 1?

    With P^2 = 1 - Q^2 the closure relation reads w Q^4 = w Q^2 - 1, w = 8 (1 - c)(1 + c)^2.
    Multiplying by w (nonzero on the window) before each substitution keeps integers."""
    c, q = gen(0), gen(3)
    w = 8 * (1 - c) * (1 + c) * (1 + c)
    p = _su2_normal_form(Poly(p))
    while True:
        parts = p.split(3)
        n = len(parts) - 1
        if n < 4:
            return p.zero()
        low = Poly(0)
        for i in range(n - 1, -1, -1):
            low = low * q + parts[i]
        p = low * w + parts[n] * (w * q * q - 1) * ipow(q, n - 4, Poly(1))


def _quat_mul(a: List[Any], b: List[Any]) -> List[Any]:
    return [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]


def _quat_conj(a: List[Any]) -> List[Any]:
    return [a[0], -a[1], -a[2], -a[3]]


def _quat_rot(q: List[Any]) -> Mat:
    """Rotation matrix of v -> q v q^-1 for a unit quaternion."""
    w, x, y, z = q
    return [
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w + y * y - x * x - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w + z * z - x * x - y * y],
    ]


def verify_su2_gate_formulas(tamper_det: int = 0) -> Dict[str, Any]:
    """Exact symbolic proof of the closed forms of tr S, e2 S and det S for every SU(2) gate.

    The raw gate is built from quaternions in Z[c, s, P, Q] with axes A = (P, Q, 0), B = (P, -Q, 0),
    d = A . B = P^2 - Q^2. Gauges are symbolic: C, S, K, L = cos t, sin t, cos u, sin u (slots 4 to 7)."""
    c, s, P, Q, C, S, K, L = [gen(i) for i in range(8)]
    zero, one = Poly(0), Poly(1)
    qa, qb = [c, s * P, s * Q, zero], [c, s * P, -s * Q, zero]
    g = _quat_mul(_quat_mul(qa, qb), _quat_mul(_quat_conj(qa), _quat_conj(qb)))
    require(_su2_closure_zero(g[0] - c), "SU2_CLOSURE_FAIL", "Re [a, b] != c")
    z = [_su2_normal_form(x.exact_div(s)) if not x.zero() else zero for x in g[1:]]
    require(z[0].zero(), "SU2_AXIS_FAIL", "axis of g is not perpendicular to e1")
    require(_su2_closure_zero(dot(z, z) - 1), "SU2_AXIS_FAIL", "axis of g is not a unit vector")
    A, B, n, x = [P, Q, zero], [P, -Q, zero], [zero, zero, one], [one, zero, zero]
    frame_g = mcol([x, cross(z, x), z])
    fa, fb = mcol([n, cross(A, n), A]), mcol([n, cross(B, n), B])

    def nf(M: Mat) -> Mat:
        return [[_su2_normal_form(Poly(e)) for e in r] for r in M]

    Ra, Rb = nf(_quat_rot(qa)), nf(_quat_rot(qb))
    for f in (fa, fb):
        require(mzero(nf(msub(mmul(mT(f), f), meye(3)))), "SU2_FRAME_FAIL", "target frame is not orthonormal")
    require(
        all(_su2_closure_zero(e) for r in msub(mmul(mT(frame_g), frame_g), meye(3)) for e in r),
        "SU2_FRAME_FAIL",
        "source frame is not orthonormal",
    )
    ba = nf(mmul(Rb, Ra))
    mu = nf(msub(mmul(ba, mT(Rb)), ba))
    mv = nf(msub(ba, Rb))
    U = nf(mchain([mT(frame_g), mu, fa]))
    V = nf(mchain([mT(frame_g), mv, fb]))
    M: Mat = []
    for i in range(3):
        M.append([
            C * U[i][0] + S * U[i][1] + K * V[i][0] + L * V[i][1],
            C * U[i][1] - S * U[i][0] + K * V[i][1] - L * V[i][0],
            U[i][2] + V[i][2],
        ])

    def gauge_nf(e: Poly) -> Poly:
        return e.square_rule(5, 1 - C * C).square_rule(7, 1 - K * K)

    trace = mtrace(M)
    second = zero
    for i, j in ((0, 1), (0, 2), (1, 2)):
        second = second + M[i][i] * M[j][j] - M[i][j] * M[j][i]
    det = det_laplace(M)
    f, d, m = 1 + c, P * P - Q * Q, c - 1
    # closed forms, multiplied by (1 + c) or (1 + c)^2
    t_form = 4 * c + Q * (
        s * ((2 * c * (2 * c * c + c - 2) + 2 * m * (2 * c + 1) * d * f) * C + (2 * c * (c + 2) + 2 * m * d * f) * K)
        - 2 * m * f * f * (1 + d) * ((2 * c + 1) * S - L))
    e_form = 8 * Q * f * (
        s * ((2 * c * c * c + c * c - c - 1 + m * (2 * c + 1) * d * f) * C - (c * c - c - 1 + m * d * f) * K)
        - f * c * m * (1 + d) * ((2 * c + 1) * S - L)
    ) + s * (2 * c * c * (2 * c + 3) + 2 * m * (2 * c + 1) * f * d) * (S * K - C * L)
    d_form = (8 + tamper_det) * c * s * (S * K - C * L)
    checks = [
        ("SU2_TRACE_FORM_FAIL", trace * f - t_form),
        ("SU2_SECOND_FORM_FAIL", second * f * f - e_form),
        ("SU2_DET_FORM_FAIL", det * f - d_form),
    ]
    for kind, diff in checks:
        coeffs: Dict[int, Dict[int, Any]] = {}
        for k, v in gauge_nf(diff).t.items():
            low = k & ((1 << (4 * BITS)) - 1)
            coeffs.setdefault(k - low, {})[low] = v
        for part in coeffs.values():
            require(_su2_closure_zero(Poly(part)), kind, "closed form differs from the raw gate")
    return {
        "raw_gate_identities": ["trace", "second_symmetric", "determinant"],
        "det_formula": "det S = 8 c s sin(t - u) / (1 + c)",
    }


def verify_nilpotent_locus(tamper_n9: int = 0) -> Dict[str, Any]:
    """Elimination to N_9, its four isolated window roots, branch signs, and the c = 0 split."""
    c, s, d, Q = gen(0), gen(1), gen(2), gen(3)
    f, m = 1 + c, c - 1

    def relations(p: Poly) -> Poly:
        return p.square_rule(3, Fraction(1, 2) * (1 - d)).square_rule(1, 1 - c * c)

    def closed(p: Poly) -> bool:
        """Zero modulo d^2 = 1 - 1/w0 with w0 = 2 (1 - c)(1 + c)^2, clearing w0."""
        w0 = 2 * (1 - c) * f * f
        parts = relations(p).split(2)
        n = len(parts)
        even, odd = Poly(0), Poly(0)
        for i in range(n - 1, -1, -1):
            j = i // 2
            scale = ipow(w0 - 1, j, Poly(1)) * ipow(w0, n - j, Poly(1))
            if i % 2 == 0:
                even = even + parts[i] * scale
            else:
                odd = odd + parts[i] * scale
        return even.zero() and odd.zero()

    # rows of the affine map v -> (T, E), u = t (sigma = 1) and u = t + pi (sigma = -1), cleared by f, f^2
    def rows(sigma: int) -> Tuple[Poly, Poly, Poly, Poly]:
        tc = Q * s * (2 * c * (2 * c * c + c - 2) + 2 * m * (2 * c + 1) * d * f + sigma * (2 * c * (c + 2) + 2 * m * d * f))
        ts = -2 * m * f * f * (1 + d) * (2 * c + 1 - sigma) * Q
        ec = 8 * Q * f * s * (2 * c * c * c + c * c - c - 1 + m * (2 * c + 1) * d * f - sigma * (c * c - c - 1 + m * d * f))
        es = -8 * Q * f * f * c * m * (1 + d) * (2 * c + 1 - sigma)
        return tc, ts, ec, es

    tc, ts, ec, es = rows(1)
    require(closed(ts * ec - tc * es), "NILPOTENT_SAME_ANGLE_FAIL", "rows are not parallel at u = t")
    require(closed(ec * ec + es * es + 64 * c * c * m * (2 * c + 1) * (1 - d) * f * f), "NILPOTENT_SAME_ANGLE_FAIL", "|F|^2")
    tc, ts, ec, es = rows(-1)
    norm = 64 * (1 - c) * (1 + d)
    require(closed(ec * ec + es * es - norm * ipow(f, 4, Poly(1))), "NILPOTENT_NORM_FAIL", "|F|^2 at u = t + pi")
    f0 = 16 * ipow(c, 5, Poly(1)) + 8 * ipow(c, 4, Poly(1)) - 30 * c * c * c - 14 * c * c + 10 * c + 3
    f1 = 4 * ipow(c, 4, Poly(1)) - 2 * c * c * c - 6 * c * c + 2 * c + 1
    w = ts * ec - tc * es
    phi = 16 * c * c * (ec * ec + es * es) - w * w
    require(closed(phi - ipow(f, 4, Poly(1)) * (128 * m * f0 + 512 * m * f1 * d * f)), "NILPOTENT_PHI_FAIL", "Phi = f0 + f1 d")
    n9 = Poly(0)
    for k in reversed(N9):
        n9 = n9 * c + k
    n9 = n9 + tamper_n9
    lhs = 2 * (1 - c) * (f0 * f0) - 16 * f1 * f1 * (2 * (1 - c) * f * f - 1)
    # f0^2 - 16 (1 + c)^2 f1^2 d^2 = (N_9) / (1 - c) after clearing 2 (1 - c)
    require((lhs + 2 * n9).zero(), "NILPOTENT_N9_FAIL", "elimination does not give N_9")
    require(irreducible_mod_prime(N9, N9_IRREDUCIBLE_PRIME), "N9_REDUCIBLE", "N_9 irreducibility certificate failed")
    lo, hi = Fraction(-4031, 10000), Fraction(8547, 10000)
    require(sturm_count(N9, lo, hi) == 4, "N9_ROOT_COUNT_FAIL", "N_9 root count on the window")
    require(
        ueval(CLOSURE, lo) < 0 < ueval(CLOSURE, Fraction(-4030, 10000)) and ueval(CLOSURE, hi) < 0 < ueval(CLOSURE, Fraction(8546, 10000)),
        "WINDOW_BRACKET_FAIL",
        "closure window brackets",
    )
    u0, u1 = f0.univariate(0), umul([1, 1], f1.univariate(0))
    roots = []
    for a, b, branch in N9_BRACKETS:
        x, y = Fraction(a, 1000), Fraction(b, 1000)
        require(ueval(N9, x) * ueval(N9, y) < 0 and sturm_count(N9, x, y) == 1, "N9_BRACKET_FAIL", f"bracket {a}, {b}")
        require(ueval(CLOSURE, x) > 0 and ueval(CLOSURE, y) > 0, "N9_BRACKET_FAIL", "bracket leaves the window")
        for poly in (u0, u1):
            require(descartes_bound([int(t) for t in poly], x, y) == 0, "N9_BRANCH_FAIL", "sign of d is not constant")
        require(all(-ueval(u0, t) * ueval(u1, t) * branch > 0 for t in (x, y)), "N9_BRANCH_FAIL", f"branch of {a}")
        roots.append({"bracket_thousandths": [a, b], "d_sign": branch, "gauges": 1})

    # c = 0: T = 4 q cos m (-d s cos h + (1 + d) sin h), E = 4 s sin h (4 q (1 + d) sin m - d cos h)
    cm, sm, ch, sh, dd, ss, qq = [gen(i) for i in range(7)]
    t2 = [cm * ch - sm * sh, sm * ch + cm * sh]
    u2 = [cm * ch + sm * sh, sm * ch - cm * sh]
    trace0 = qq * (ss * (-2 * dd * t2[0] - 2 * dd * u2[0]) + 2 * (1 + dd) * (t2[1] - u2[1]))
    second0 = 8 * qq * ss * ((-1 - dd) * t2[0] + (1 + dd) * u2[0]) - 2 * ss * dd * (t2[1] * u2[0] - t2[0] * u2[1])
    want_t = 4 * qq * cm * ((1 + dd) * sh - dd * ss * ch)
    want_e = 4 * ss * sh * (4 * qq * (1 + dd) * sm - dd * ch)
    pyth = second0 - want_e
    require((trace0 - want_t).zero(), "C_ZERO_SPLIT_FAIL", "trace factorisation at c = 0")
    require(pyth.square_rule(1, 1 - cm * cm).zero(), "C_ZERO_SPLIT_FAIL", "second coefficient factorisation at c = 0")
    # explicit extra solutions: p^2 = (1 + d)/2, q = |d|/(2p), cos h = p, sin h = d/(2p), sin m = sign(d)/4
    count = 0
    for branch in (1, -1):
        dp, pp, rr = gen(0), gen(1), gen(2)

        def rel(e: Poly) -> Poly:
            return e.square_rule(2, 15).square_rule(1, Fraction(1, 2) * (1 + dp)).square_rule(0, Fraction(1, 2))

        half_inv_p = (2 * dp - 1) * pp                          # d / (2 p)
        require(rel(2 * pp * half_inv_p - dp).zero(), "C_ZERO_SPLIT_FAIL", "half-angle inverse")
        for eps in (1, -1):
            vals = [Fraction(eps, 4) * rr, Poly(Fraction(branch, 4)), pp, half_inv_p, dp, Poly(1), branch * half_inv_p]
            for want in (want_t, want_e):
                e = want
                shift = 3
                moved = Poly({k << (BITS * shift): v for k, v in e.t.items()})
                for i, val in enumerate(vals):
                    moved = moved.subst(i + shift, val)
                require(rel(moved).zero(), "C_ZERO_SPLIT_FAIL", "explicit c = 0 gauge")
            count += 1
        count += 2                                              # the pair t = u = +-pi/2 with sin h = cos m = 0
    require(count == 8, "C_ZERO_SPLIT_FAIL", f"c = 0 gauge count {count}")
    return {
        "n9_irreducible_mod": N9_IRREDUCIBLE_PRIME,
        "nonzero_roots": roots,
        "gauges_at_c_zero": count,
        "nilpotent_gates_total": count + len(roots),
    }


def _poly_from_decimal_strings(v: Any, kind: str) -> List[int]:
    require(type(v) is list and all(type(x) is int for x in v), kind, "coefficients must be plain integers")
    return list(v)


def verify_endpoint_polynomials(study_dir: Path, tamper: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """Degree-37 endpoint polynomials: product identity, irreducibility and unique roots in brackets."""
    path = study_dir.joinpath("data", "h2_deg37_polys.json")
    require(path.is_file() and not path.is_symlink(), "DEG37_DATA_FAIL", "h2_deg37_polys.json missing")
    doc = parse_strict_json(path.read_bytes())
    require(type(doc) is dict and only_exact_scalars(doc), "DEG37_DATA_FAIL", "bad document")
    require(set(doc.keys()) == {"schema", "source_sha256", "grid_denominator", "polynomials"}, "DEG37_DATA_FAIL", "keys")
    require(doc["schema"] == "h2.deg37.v1" and doc["grid_denominator"] == 32768, "DEG37_DATA_FAIL", "schema")
    require(
        doc["source_sha256"] == "22f898e99a2128e246d790bb77684a62b56fb0bb9c1a28b41c31736569b1c550",
        "DEG37_DATA_FAIL",
        "source digest",
    )
    entries = doc["polynomials"]
    require(type(entries) is list and len(entries) == 2, "DEG37_DATA_FAIL", "two polynomials expected")
    out: Dict[str, Any] = {}
    for entry in entries:
        require(set(entry.keys()) == {"triple_root", "coefficients_ascending", "roots"}, "DEG37_DATA_FAIL", "entry keys")
        eps = entry["triple_root"]
        require(type(eps) is int and eps in (1, -1) and str(eps) not in out, "DEG37_DATA_FAIL", "triple_root")
        coeffs = _poly_from_decimal_strings(entry["coefficients_ascending"], "DEG37_DATA_FAIL")
        if tamper is not None and tamper[0] == eps:
            coeffs[0] += tamper[1]
        require(len(coeffs) == 38 and coeffs[-1] > 0, "DEG37_DATA_FAIL", "degree")
        g = 0
        for a in coeffs:
            g = int_gcd(g, a)
        require(g == 1, "DEG37_DATA_FAIL", "not primitive")
        require(entry["roots"] == [{"d_sign": b, "j": BRANCH_J[b][0 if eps < 0 else 1]} for b in (1, -1)], "DEG37_DATA_FAIL", "roots")
        _verify_endpoint_product(eps, coeffs)
        prime = DEG37_IRREDUCIBLE_PRIMES[eps]
        require(irreducible_mod_prime(coeffs, prime), "DEG37_REDUCIBLE", f"P_{eps} irreducibility certificate failed")
        isolated = []
        for b in (1, -1):
            j = BRANCH_J[b][0 if eps < 0 else 1]
            lo, hi = Fraction(j - 1, 32768), Fraction(j + 1, 32768)
            require(ueval(coeffs, lo) * ueval(coeffs, hi) < 0, "DEG37_ISOLATION_FAIL", "no sign change")
            require(descartes_bound(coeffs, lo, hi) == 1, "DEG37_ISOLATION_FAIL", "root is not unique in its bracket")
            isolated.append({"d_sign": b, "j": j, "decimal": _root_decimal(coeffs, lo, hi)})
        out[str(eps)] = {"degree": 37, "irreducible_mod": prime, "roots": isolated}
    return out


def _root_decimal(p: List[int], lo: Fraction, hi: Fraction) -> str:
    """Truncated 15-digit decimal of the isolated root, by bisection on integers."""
    scale = 1000000000000000
    a, b = lo.numerator * scale // lo.denominator, -(-hi.numerator * scale // hi.denominator)
    sa = sign(ueval(p, lo))
    while b - a > 1:
        m = (a + b) // 2
        if sign(ueval(p, Fraction(m, scale))) == sa:
            a = m
        else:
            b = m
    m = a if a >= 0 else b
    return f"{'-' if m < 0 else ''}0.{abs(m):015d}"


def _verify_endpoint_product(eps: int, coeffs: List[int]) -> None:
    """Product of the active form over both cosine signs and both d signs equals
    -P_eps(c) / (2^24 c^12 (1 + c)^14), as an identity of rational functions of c."""
    ring = LocalRing([[0, 1], [1, 1], [-1, 1]])
    c = ring.poly([0, 1])
    f = 1 + c
    fi, g = f.inv(), 1 - c
    s2 = g * f
    d2 = 1 - (2 * g * f * f).inv()
    # Q(c)[d] / (d^2 - d2). The product s q never appears to an odd power below.
    d = quad_units([d2])[0]
    one = d.lift(1)
    q2 = (one - d) * Fraction(1, 2)
    k = 4 * c * fi
    # sin(delta) = eps (1 + c)/(8 c s) = eps y0 / s with y0 = (1 + c)/(8 c)
    y0 = f * (8 * c).inv()
    y2 = y0 * y0 * s2.inv()
    # rows (cos t, sin t) of T and of E at u = t - delta, scaled by 1/(q s): T_C + T_K cos(delta), ...
    tc = d * (-2 * g * (2 * c + 1)) + one * (2 * c * (2 * c * c + c - 2) * fi)
    tk = d * (-2 * g) + one * (2 * c * (c + 2) * fi)
    ts = (one + d) * (2 * g * f)                          # coefficient of (2c+1) S - L, carries q not q s
    ec = (d * (-g * (2 * c + 1)) + one * ((2 * c * c * c + c * c - c - 1) * fi)) * 8
    ek = (d * (-g) + one * ((c * c - c - 1) * fi)) * (-8)
    es = (one + d) * (8 * c * g)
    # Subtract k T from E: the sine parts cancel, k ts = es.
    require((ts * k - es) == 0, "DEG37_PRODUCT_FAIL", "sine row does not cancel")
    ec, ek = ec - tc * k, ek - tk * k
    # cos u = C x + S y, sin u = S x - C y with x = cos(delta), y = sin(delta) = eps y0 / s.
    # Every row below is written as row = q (s row1 + row0) with row1, row0 in Q(c)[d][x].
    yy = eps * y0                                        # s y
    r = 3 * eps - k
    # E - k T target: 3 - e_sine y - k r with e_sine = s (2 c^2 (2c+3)/f^2 - 2 g (2c+1) d / f)
    w = one * (3 - k * r) - (one * (2 * c * c * (2 * c + 3) * fi * fi) - d * (2 * g * (2 * c + 1) * fi)) * yy
    # s-weighted rows: multiply sine-type entries by s to share the factor q, use s^2 = s2.
    # a = q (s tc + s tk x + ts y),  b = q (ts (2c+1) + s tk y - ts x)
    # p = q (s ec + s ek x),         z = q (s ek y)
    # s a / q = s2 tc + ts yy + s2 tk x,   b / q = ts (2c+1) + tk yy - ts x
    a0, a1 = tc * s2 + ts * yy, tk * s2
    b0, b1 = ts * (2 * c + 1) + tk * yy, -ts
    p0, p1 = ec * s2, ek * s2                            # s p / q
    z0 = ek * yy                                         # z / q
    x2 = 1 - y2

    def mul(u: Tuple[Any, Any], v: Tuple[Any, Any]) -> Tuple[Any, Any]:
        return u[0] * v[0] + u[1] * v[1] * x2, u[0] * v[1] + u[1] * v[0]

    def add(u: Tuple[Any, Any], v: Tuple[Any, Any], m: Any = 1) -> Tuple[Any, Any]:
        return u[0] + v[0] * m, u[1] + v[1] * m

    zz = one * 0
    A, B, PP, ZZ = (a0, a1), (b0, b1), (p0, p1), (z0, zz)
    si = s2.inv()
    # det M = a z - b p = q^2 (A Z - B P) / s, and |adj(M) target|^2 with target (r, w)
    detm = add(mul(A, ZZ), mul(B, PP), -1)
    v1 = add((ZZ[0] * r, ZZ[1] * r), mul(B, (w, zz)), -1)                 # / q
    v2 = add(mul(A, (w, zz)), (PP[0] * r, PP[1] * r), -1)                 # s / q
    h = add(mul(v1, v1), mul(v2, v2), si)
    dd = mul(detm, detm)
    form = (h[0] * q2 - dd[0] * q2 * q2 * si, h[1] * q2 - dd[1] * q2 * q2 * si)
    psi = form[0] * form[0] - form[1] * form[1] * x2
    norm = psi.v[0] * psi.v[0] - psi.v[1] * psi.v[1] * d2
    want = ring.poly([-a for a in coeffs]) * (ring.poly([1 << 24]) * ipow(c, 12, ring.poly([1])) * ipow(f, 14, ring.poly([1]))).inv()
    require(norm == want, "DEG37_PRODUCT_FAIL", "endpoint product identity")


def verify_phase_cover_receipt(study_dir: Path, override: Optional[bytes] = None) -> Dict[str, Any]:
    """Strict reconciliation of the C++20 global cover receipt."""
    path = study_dir.joinpath("data", "h2_phase_cover_receipt.json")
    require(path.is_file() and not path.is_symlink(), "PHASE_RECEIPT_FAIL", "receipt missing")
    doc = parse_strict_json(override if override is not None else path.read_bytes())
    require(type(doc) is dict and only_exact_scalars(doc), "PHASE_RECEIPT_FAIL", "bad document")
    require(
        set(doc.keys()) == {"branches", "fraction_bits", "grid_denominator", "status", "total_cells", "track", "unresolved"},
        "PHASE_RECEIPT_FAIL",
        "keys",
    )
    head = {k: doc[k] for k in ("fraction_bits", "grid_denominator", "status", "total_cells", "track", "unresolved")}
    want_head = {"fraction_bits": 38, "grid_denominator": 32768, "status": "PROVED", "total_cells": 20442,
                 "track": "H2_higher_rank_barrington", "unresolved": 0}
    require(exact_typed_eq(head, want_head), "PHASE_RECEIPT_FAIL", f"header {head}")
    cells = {1: ([146, 165, 148, 1373], 140, 1972), -1: ([197, 312, 3811, 13790], 360, 18470)}
    signs = [(-1, 1), (-1, -1), (1, 1), (1, -1)]
    require(type(doc["branches"]) is list and [b.get("d_sign") for b in doc["branches"]] == [1, -1], "PHASE_RECEIPT_FAIL", "branches")
    for b in doc["branches"]:
        ext, inner, total = cells[b["d_sign"]]
        require(
            set(b.keys()) == {"d_sign", "exterior", "interior_cells", "left_j", "right_j", "total_cells", "unresolved"},
            "PHASE_RECEIPT_FAIL",
            "branch keys",
        )
        require(exact_typed_eq([b["left_j"], b["right_j"]], list(BRANCH_J[b["d_sign"]])), "PHASE_RECEIPT_FAIL", "endpoint grid indices")
        require(exact_typed_eq([b["interior_cells"], b["total_cells"], b["unresolved"]], [inner, total, 0]), "PHASE_RECEIPT_FAIL", "cells")
        require(type(b["exterior"]) is list and len(b["exterior"]) == 4, "PHASE_RECEIPT_FAIL", "exterior rows")
        for row, n, (det_sign, cosine) in zip(b["exterior"], ext, signs):
            require(set(row.keys()) == {"cells", "cosine_sign", "determinant_sign", "max_depth"}, "PHASE_RECEIPT_FAIL", "row keys")
            require(exact_typed_eq([row["cells"], row["cosine_sign"], row["determinant_sign"]], [n, cosine, det_sign]), "PHASE_RECEIPT_FAIL", "row")
            require(type(row["max_depth"]) is int and 0 < row["max_depth"] <= 64, "PHASE_RECEIPT_FAIL", "depth")
        require(sum(ext) + inner == total, "PHASE_RECEIPT_FAIL", "sum of cells")
    return {"cells_d_positive": 1972, "cells_d_negative": 18470, "unresolved": 0}


def run_suite1(study_dir: Path) -> Dict[str, Any]:
    return {
        "gate_formulas": verify_su2_gate_formulas(),
        "nilpotent_locus": verify_nilpotent_locus(),
        "endpoint_polynomials": verify_endpoint_polynomials(study_dir),
        "phase_cover": verify_phase_cover_receipt(study_dir),
    }


# ---------------------------------------------------------------------------
# 3. Suite 2 (H2.2): universal SU(n) lower bound and the SU(3) pointwise failure
# ---------------------------------------------------------------------------

def verify_universal_bound(num: int = 1038449, den: int = 1000000) -> Dict[str, Any]:
    """From 4 x (1 - x^2) >= 1 with x = sin(phi/4) to spectral diameter > num/den."""
    x = gen(0)
    big = x * x                                          # X = x^2, c = 1 - 2 X
    c = 1 - 2 * big
    lhs = 4 * x * (1 - big)
    require((lhs * lhs - 2 * (1 - c) * (1 + c) * (1 + c)).zero(), "BOUND_IDENTITY_FAIL", "closure identity in x")
    # Diameter^2 = 16 X (1 - X), and at the root of 16 X (1 - X)^2 = 1 it equals 1/(1 - X) = sec(theta_+/2)^2
    sq = Poly(16) * big * (1 - big)
    require((sq * (1 - big) - lhs * lhs).zero(), "BOUND_IDENTITY_FAIL", "diameter at the closure root")
    cubic = [-1, 16, -32, 16]                            # 16 X (1 - X)^2 - 1
    require(sturm_count(cubic, Fraction(0), Fraction(1, 2)) == 1 and ueval(cubic, Fraction(1, 2)) > 0, "BOUND_ROOT_FAIL", "one root on (0, 1/2)")
    k = Fraction(num, den)
    # sec(theta_+/2) > k iff c_+ < b = 2/k^2 - 1
    b = 2 * finv(k * k) - 1
    require(0 < b < 1, "BOUND_CONSTANT_FAIL", "constant outside the usable range")
    require(ueval(CLOSURE, b) < 0 and sturm_count(CLOSURE, b, Fraction(1)) == 0, "BOUND_CONSTANT_FAIL", f"{num}/{den} is not below sec(theta_+/2)")
    sharp = 2 * finv(Fraction(num + 1, den) * Fraction(num + 1, den)) - 1
    require(ueval(CLOSURE, sharp) > 0, "BOUND_CONSTANT_FAIL", "constant is not sharp in its last digit")
    require(3 * den * den > num * num, "BOUND_WIDE_ARC_FAIL", "sqrt(3) case")
    return {"strict_lower_bound": f"{num}/{den}", "last_digit_sharp": True, "wide_arc_square": 3}


def verify_transported_counterexample(claim_raw_fails: bool = True) -> Dict[str, Any]:
    """SO(3) gate at c = 1/8 on both closure branches, over Q(sqrt 7, sqrt 311)."""
    r7, r311 = quad_units([Fraction(7), Fraction(311)])
    c = Fraction(1, 8)
    s, e = r7 * Fraction(3, 8), r7 * Fraction(16, 63)
    require(s * s == 1 - c * c, "B1_FIELD_FAIL", "sin")
    n_mat = [[Fraction(-1, 3), 0, 0], [0, Fraction(-1, 3), 0], [0, 0, Fraction(2, 3)]]

    def conj(M: Mat, X: Mat) -> Mat:
        return mchain([M, X, mT(M)])

    def norm2(X: Mat) -> Any:
        r: Any = 0
        for row in X:
            for v in row:
                r = r + v * v
        return r * Fraction(3, 2)

    out: Dict[str, Any] = {}
    for branch in (1, -1):
        d = r7 * r311 * Fraction(branch, 63)
        require(d * d == 1 - Fraction(1, 2) * finv((1 - c) * (1 + c) * (1 + c)) and d * d + e * e == 1, "B1_FIELD_FAIL", "closure")
        zero = s * 0
        a, b = _quat_rot([zero + c, s, zero, zero]), _quat_rot([zero + c, s * d, s * e, zero])
        g = mchain([a, b, mT(a), mT(b)])
        require(mtrace(g) == mtrace(a) and mtrace(a) == mtrace(b), "B1_GATE_FAIL", "traces differ")
        ba = mmul(b, a)

        def dual_squares(Z: Mat) -> Tuple[Any, Any]:
            t = conj(mT(ba), Z)
            w = conj(mT(b), Z)
            return norm2(msub(conj(b, t), t)), norm2(msub(conj(mT(a), w), w))

        moved = dual_squares(conj(ba, n_mat))
        raw = dual_squares(n_mat)
        require(moved[0] == Fraction(189, 1024) and moved[1] == Fraction(189, 1024), "B1_TRANSPORTED_FAIL", "transported squares")
        raw_ok = raw[0] == (r7 * r311 * (branch * 34180755) + 2153519277) * Fraction(1, 2147483648) and raw[1] == Fraction(8085, 16384)
        require(raw_ok, "B1_RAW_FAIL", "raw squares")
        # raw squares exceed 1/4: compare 34180755 sqrt(2177) with integers
        margin = 2153519277 - 536870912
        raw_large = margin * margin > 34180755 * 34180755 * 2177 and Fraction(8085, 16384) > Fraction(1, 4)
        require(raw_large == claim_raw_fails, "B1_RAW_DIRECTION_FAIL", "untransported direction does not beat 1")
        eye9 = meye(9)
        ta, tb = msub(eye9, adjoint9(mT(a), a)), msub(eye9, adjoint9(mT(b), b))
        require(exact_rank(madd(ta, tb)) == 8, "B1_REDUCIBLE", "commutant of the pair is not scalar")
        out["d_positive" if branch == 1 else "d_negative"] = {
            "transported_squares": ["189/1024", "189/1024"],
            "raw_squares": [f"(2153519277 {'+' if branch == 1 else '-'} 34180755*sqrt(2177))/2147483648", "8085/16384"],
        }
    # sum^2 = 4 * 189/1024 < 1, sum of squares 189/512 < 1, and the general law 4 sqrt(3) |c| sqrt(1 - c^2)
    require(4 * Fraction(189, 1024) == Fraction(189, 256) < 1 and 48 * c * c * (1 - c * c) == Fraction(189, 256), "B1_SUM_FAIL", "sum")
    cc, ss, pp, qq = [gen(i) for i in range(4)]
    zero = Poly(0)
    h = [[Poly(-1), zero, zero], [zero, Poly(-1), zero], [zero, zero, Poly(2)]]
    for sg in (1, -1):
        rot = _quat_rot([cc, ss * pp, sg * ss * qq, zero])
        diff = msub(mchain([rot, h, mT(rot)]), h)
        total = Poly(0)
        for row in diff:
            for v in row:
                total = total + v * v
        # |H - rotated H|^2 = (3/2)(1/9) total = 12 c^2 (1 - c^2)
        require(_su2_normal_form(total - 72 * cc * cc * (1 - cc * cc)).zero(), "B1_GENERAL_LAW_FAIL", "general norm law")
    out["sum_squared"] = "189/256"
    out["sum_of_squares"] = "189/512"
    return out


def run_suite2() -> Dict[str, Any]:
    return {"universal_bound": verify_universal_bound(), "so3_counterexample": verify_transported_counterexample()}


# ---------------------------------------------------------------------------
# 4. Suite 3 (H2.3): complete finite scans over A_5, PSL(2,7), 3.A_6 and the 2I x U(1) doublet
# ---------------------------------------------------------------------------

Pair = Tuple[int, int]                                   # a + b w in a quadratic order


class Order:
    """Z[w] with w^2 = u + v w. (1, 1) is Z[phi] and (-2, -1) is Z[(-1 + sqrt(-7))/2]."""

    def __init__(self, u: int, v: int) -> None:
        self.u, self.v = u, v

    def mul(self, a: Pair, b: Pair) -> Pair:
        t = a[1] * b[1]
        return a[0] * b[0] + self.u * t, a[0] * b[1] + a[1] * b[0] + self.v * t


GOLD = Order(1, 1)
SEVEN = Order(-2, -1)


def gold_sign(a: Pair) -> int:
    """Exact sign of a + b phi. 2 (a + b phi) = (2 a + b) + b sqrt 5."""
    x, y = 2 * a[0] + a[1], a[1]
    if x >= 0 and y >= 0:
        return 1 if x > 0 or y > 0 else 0
    if x <= 0 and y <= 0:
        return -1
    big = x * x > 5 * y * y
    return (1 if big else -1) if x > 0 else (-1 if big else 1)


def schur_stable(p: List[Pair]) -> bool:
    """Exact Schur-Cohn recursion for a real polynomial over Z[phi], leading coefficient first."""
    p = list(p)
    while len(p) > 1:
        a, b = p[0], p[-1]
        x, y = GOLD.mul(a, a), GOLD.mul(b, b)
        if gold_sign((x[0] - y[0], x[1] - y[1])) <= 0:
            return False
        nxt = []
        n = len(p)
        for i in range(n - 1):
            s, t = GOLD.mul(a, p[i]), GOLD.mul(b, p[n - 1 - i])
            nxt.append((s[0] - t[0], s[1] - t[1]))
        p = nxt
    return True


def classify_radius(p: List[Pair]) -> str:
    """'strict' (radius < 1), 'expanding' (radius >= 1001/1000) or 'boundary' (in between)."""
    if schur_stable(p):
        return "strict"
    n = len(p) - 1
    scaled = []
    for j, v in enumerate(p):
        k = ipow(1001, n - j) * ipow(1000, j)
        scaled.append((v[0] * k, v[1] * k))
    return "boundary" if schur_stable(scaled) else "expanding"


def require_unit_radius(p: List[Pair]) -> None:
    """Peel every exact root +1 and -1. The rest must be strictly stable, so the radius is exactly 1."""
    t = list(p)
    for root in (-1, 1):
        while len(t) > 1:
            q = [t[0]]
            for c in t[1:]:
                last = q[-1]
                q.append((c[0] + root * last[0], c[1] + root * last[1]))
            if q[-1] != (0, 0):
                break
            t = q[:-1]
    require(len(t) < len(p) and schur_stable(t), "SPECTRUM_UNCLASSIFIED", "boundary spectrum is not a unit root")


def newton_charpoly(traces: List[Pair], order: Order) -> Tuple[Pair, ...]:
    co: List[Pair] = [(1, 0)]
    for k in range(1, len(traces) + 1):
        x, y = 0, 0
        for j in range(1, k + 1):
            m = order.mul(co[k - j], traces[j - 1])
            x += m[0]
            y += m[1]
        require(x % k == 0 and y % k == 0, "NEWTON_NOT_INTEGRAL", "Newton identity left the order")
        co.append((-(x // k), -(y // k)))
    return tuple(co)


class FiniteGroup:
    """Cayley table with identity 0, inverses and the right-division columns used by the scan."""

    def __init__(self, table: List[List[int]], order: int, kind: str) -> None:
        n = len(table)
        require(n == order, kind, f"group order {n} != {order}")
        require(table[0] == list(range(n)) and all(table[i][0] == i for i in range(n)), kind, "identity")
        self.m = table
        self.n = n
        self.inv = [row.index(0) for row in table]
        require(all(table[self.inv[i]][i] == 0 for i in range(n)), kind, "inverses")
        self.right = [[table[x][self.inv[y]] for x in range(n)] for y in range(n)]

    def element_order(self, g: int) -> int:
        x, k = g, 1
        while x != 0:
            x = self.m[x][g]
            k += 1
        return k

    def conjugators(self, g: int) -> Dict[int, List[int]]:
        out: Dict[int, List[int]] = {}
        for h in range(self.n):
            out.setdefault(self.m[self.m[h][g]][self.inv[h]], []).append(h)
        return out


def scan_gates(G: FiniteGroup, chars: List[Tuple[List[Pair], int, Order]], g: int) -> Tuple[int, int, Dict[Any, int]]:
    """All gates over one target g: (pairs, gates, histogram of joint characteristic polynomials).

    S acts in every representation as bab^-1 P - ba P + ba Q - b Q in the integral group ring."""
    m, inv, right = G.m, G.inv, G.right
    conj = G.conjugators(g)
    pairs, gates = 0, 0
    hist: Dict[Any, int] = {}
    top = max(d for _, d, _ in chars)
    for a in conj:
        for b in conj:
            if m[m[m[a][b]][inv[a]]][inv[b]] != g:
                continue
            pairs += 1
            ba = m[b][a]
            bab = m[ba][inv[b]]
            for p in conj[a]:
                c1, c2 = right[m[bab][p]], right[m[ba][p]]
                for q in conj[b]:
                    gates += 1
                    c3, c4 = right[m[ba][q]], right[m[b][q]]
                    cols = list(zip(c1, c2, c3, c4))
                    v = [0] * G.n
                    v[0] = 1
                    traces: List[List[Pair]] = [[] for _ in chars]
                    for k in range(1, top + 1):
                        v = [v[i] - v[j] + v[x] - v[y] for i, j, x, y in cols]
                        for idx, (chi, dim, _) in enumerate(chars):
                            if k <= dim:
                                t0, t1 = 0, 0
                                for w, (x0, x1) in zip(v, chi):
                                    if w:
                                        t0 += w * x0
                                        t1 += w * x1
                                traces[idx].append((t0, t1))
                    key = tuple(newton_charpoly(t, chars[i][2]) for i, t in enumerate(traces))
                    hist[key] = hist.get(key, 0) + 1
    return pairs, gates, hist


def permutation_group(gens: List[Tuple[int, ...]]) -> Tuple[List[Tuple[int, ...]], List[List[int]]]:
    e = tuple(range(len(gens[0])))
    elems, index = [e], {e: 0}
    for x in elems:
        for g in gens:
            y = tuple(x[i] for i in g)
            if y not in index:
                index[y] = len(elems)
                elems.append(y)
    return elems, [[index[tuple(x[i] for i in y)] for y in elems] for x in elems]


def _class_representatives(G: FiniteGroup) -> List[Tuple[int, int, int]]:
    seen, out = {0}, []
    for g in range(1, G.n):
        if g not in seen:
            cl = G.conjugators(g)
            seen.update(cl)
            out.append((g, G.element_order(g), len(cl)))
    return out


def _check_character(G: FiniteGroup, chi: List[Pair], dim: int, order: Order, conj: Callable[[Pair], Pair], kind: str) -> None:
    require(chi[0] == (dim, 0), kind, "character degree")
    x, y = 0, 0
    for v in chi:
        t = order.mul(v, conj(v))
        x += t[0]
        y += t[1]
    require((x, y) == (G.n, 0), kind, "character is not irreducible")


def verify_a5_scan(expected_total: int = 7080) -> Dict[str, Any]:
    """Every A_5 gate, in both three-dimensional representations and in spin 2."""
    _, table = permutation_group([(1, 2, 3, 4, 0), (1, 2, 0, 3, 4)])
    G = FiniteGroup(table, 60, "A5_GROUP_FAIL")
    reps = _class_representatives(G)
    five = [g for g, o, _ in reps if o == 5]
    require(sorted((o, s) for _, o, s in reps) == [(2, 15), (3, 20), (5, 12), (5, 12)], "A5_GROUP_FAIL", "class sizes")
    in_first = G.conjugators(five[0])
    chi3: List[Pair] = []
    chi3b: List[Pair] = []
    chi5: List[Pair] = []
    for g in range(60):
        o = G.element_order(g)
        base = {1: (3, 0), 2: (-1, 0), 3: (0, 0)}
        chi3.append(base[o] if o != 5 else ((0, 1) if g in in_first else (1, -1)))
        chi3b.append(base[o] if o != 5 else ((1, -1) if g in in_first else (0, 1)))
        chi5.append({1: (5, 0), 2: (1, 0), 3: (-1, 0), 5: (0, 0)}[o])
    for chi, dim in ((chi3, 3), (chi3b, 3), (chi5, 5)):
        _check_character(G, chi, dim, GOLD, lambda v: v, "A5_CHARACTER_FAIL")
    for g in range(60):                                      # spin 2 = Sym^2(spin 1) - 1
        s = GOLD.mul(chi3[g], chi3[g])
        w = chi3[table[g][g]]
        require((s[0] + w[0] - 2, s[1] + w[1]) == (2 * chi5[g][0], 2 * chi5[g][1]), "A5_CHARACTER_FAIL", "spin 2")
    spin2_blocked = ((1, 0), (-1, 0), (3, 0), (0, 0), (0, 0), (0, 0))        # X^3 (X^2 - X + 3)
    nil5 = ((1, 0),) + ((0, 0),) * 5
    dual3 = ((1, 0), (0, 0), (-4, 0), (0, 0))                                 # X (X^2 - 4)
    total, contracting3, nil_count, rows = 0, 0, 0, []
    for g, o, size in reps:
        pairs, gates, hist = scan_gates(G, [(chi3, 3, GOLD), (chi3b, 3, GOLD), (chi5, 5, GOLD)], g)
        total += gates * size
        nil_here = 0
        for (p3, p3b, p5), count in hist.items():
            st5 = schur_stable(list(p5))
            for q in (p3, p3b):
                if schur_stable(list(q)):
                    require(p5 == spin2_blocked, "A5_SPIN2_FAIL", f"unexpected spin-2 polynomial {p5}")
                    contracting3 += count * size
            if st5:
                require(p5 == nil5 and p3 == dual3 and p3b == dual3, "A5_SPIN2_FAIL", "spin-2 contraction that is not the X^5 family")
                nil_here += count
        if gates:
            rows.append({"order": o, "pairs": pairs, "gates": gates})
            require(nil_here == (0 if o == 3 else 5), "A5_SPIN2_FAIL", f"nilpotent count {nil_here}")
        nil_count += nil_here * size
    rows.sort(key=lambda r: (r["order"], r["gates"]))
    require(rows == [{"order": 3, "pairs": 6, "gates": 54}, {"order": 5, "pairs": 10, "gates": 250}, {"order": 5, "pairs": 10, "gates": 250}],
            "A5_COUNT_FAIL", f"{rows}")
    require(total == expected_total, "A5_COUNT_FAIL", f"total {total} != {expected_total}")
    # X^2 - X + 3 has complex roots of squared modulus 3, X^2 - 4 has roots +-2
    require(1 - 4 * 3 < 0, "A5_SPIN2_FAIL", "discriminant")
    return {"classes": rows, "total_gates": total, "contracting_on_all_of_su3": 0,
            "spin1_contracting": contracting3, "spin2_nilpotent": nil_count}


def verify_psl27_scan(expected_unit: int = 144) -> Dict[str, Any]:
    """Every PSL(2,7) gate on the 8-dimensional adjoint representation."""
    shift = tuple((x + 1) % 7 for x in range(7)) + (7,)
    flip = tuple([7] + [(-modpow(x, 5, 7)) % 7 for x in range(1, 7)] + [0])
    _, table = permutation_group([shift, flip])
    G = FiniteGroup(table, 168, "PSL_GROUP_FAIL")
    reps = _class_representatives(G)
    require(sorted((o, s) for _, o, s in reps) == [(2, 21), (3, 56), (4, 42), (7, 24), (7, 24)], "PSL_GROUP_FAIL", "class sizes")
    seven = G.conjugators([g for g, o, _ in reps if o == 7][0])

    def bar(v: Pair) -> Pair:
        return v[0] - v[1], -v[1]

    chi3: List[Pair] = []
    for g in range(168):
        o = G.element_order(g)
        chi3.append({1: (3, 0), 2: (-1, 0), 3: (0, 0), 4: (1, 0)}[o] if o != 7 else ((0, 1) if g in seven else (-1, -1)))
    _check_character(G, chi3, 3, SEVEN, bar, "PSL_CHARACTER_FAIL")
    adj: List[Pair] = []
    for v in chi3:
        t = SEVEN.mul(v, bar(v))
        require(t[1] == 0, "PSL_CHARACTER_FAIL", "adjoint character is not rational")
        adj.append((t[0] - 1, 0))
    _check_character(G, adj, 8, GOLD, lambda v: v, "PSL_CHARACTER_FAIL")
    unit_polys = {
        (1, 0, 0, 0, 0, 0, -1, 0, 0): 64,                 # X^2 (X^6 - 1)
        (1, 0, -3, 0, 3, 0, -1, 0, 0): 64,                # X^2 (X^2 - 1)^3
        (1, 0, -1, 0, -1, 0, 1, 0, 0): 16,                # X^2 (X^2 - 1)^2 (X^2 + 1)
    }
    total, rows, unit, nilpotent = 0, [], 0, 0
    for g, o, size in reps:
        pairs, gates, hist = scan_gates(G, [(adj, 8, GOLD)], g)
        total += gates * size
        for (p,), count in hist.items():
            kind = classify_radius(list(p))
            require(kind != "strict", "PSL_CONTRACTION_FOUND", f"contracting polynomial {p}")
            if all(v == (0, 0) for v in p[1:]):
                nilpotent += count
            if kind == "boundary":                            # products of cyclotomic factors, radius 1
                key = tuple(v[0] for v in p)
                require(o == 2 and unit_polys.get(key) == count, "PSL_UNIT_FAIL", f"unit-radius polynomial {key} x {count}")
                unit += count
        if gates:
            rows.append({"order": o, "pairs": pairs, "gates": gates})
        else:
            require(o == 7, "PSL_COUNT_FAIL", f"order {o} has no gates")
    rows.sort(key=lambda r: r["order"])
    require(rows == [{"order": 2, "pairs": 8, "gates": 512}, {"order": 3, "pairs": 12, "gates": 108}, {"order": 4, "pairs": 16, "gates": 256}],
            "PSL_COUNT_FAIL", f"{rows}")
    require(total == 27552 and nilpotent == 0, "PSL_COUNT_FAIL", f"total {total}")
    require(unit == expected_unit, "PSL_UNIT_FAIL", f"unit count {unit} != {expected_unit}")
    return {"classes": rows, "total_gates": total, "unit_radius_per_involution": unit, "nilpotent": 0,
            "all_other_radii_at_least": "1001/1000"}


# 3.A_6 entries are doubled elements of Z[phi, omega] stored as (a0, a1, b0, b1) = a + omega b, omega^2 = -1 - omega.
Quadruple = Tuple[int, int, int, int]


def _zw_mul(x: Quadruple, y: Quadruple) -> Quadruple:
    a, b, c, d = x[:2], x[2:], y[:2], y[2:]
    ac, bd, ad, bc = GOLD.mul(a, c), GOLD.mul(b, d), GOLD.mul(a, d), GOLD.mul(b, c)
    return ac[0] - bd[0], ac[1] - bd[1], ad[0] + bc[0] - bd[0], ad[1] + bc[1] - bd[1]


def _zw_bar(x: Quadruple) -> Quadruple:
    return x[0] - x[2], x[1] - x[3], -x[2], -x[3]


def _zw_halve(x: List[int], n: int) -> Quadruple:
    require(all(t % n == 0 for t in x), "VALENTINER_NOT_INTEGRAL", "coefficient not divisible")
    return x[0] // n, x[1] // n, x[2] // n, x[3] // n


def verify_valentiner_scan(expected_unit: int = 1008) -> Dict[str, Any]:
    """Every 3.A_6 gate on su(3), exact over Z[phi, omega], through the quotient A_6 of order 360."""
    def ent(v: Any) -> Quadruple:
        return (v, 0, 0, 0) if type(v) is int else v

    def times(A: Any, B: Any) -> Any:
        out = []
        for i in range(3):
            for j in range(3):
                acc = [0, 0, 0, 0]
                for k in range(3):
                    t = _zw_mul(A[3 * i + k], B[3 * k + j])
                    acc = [p + q for p, q in zip(acc, t)]
                out.append(_zw_halve(acc, 2))
        return tuple(out)

    def dagger(A: Any) -> Any:
        return tuple(_zw_bar(A[i + 3 * j]) for i in range(3) for j in range(3))

    a, b = (-1, 1, 0, 0), (0, -1, 0, 0)
    gens = [
        [2, 0, 0, 0, -2, 0, 0, 0, -2],
        [0, 2, 0, 0, 0, 2, 2, 0, 0],
        [-1, b, a, b, a, -1, a, -1, b],
        [-2, 0, 0, 0, 0, (0, 0, -2, 0), 0, (2, 0, 2, 0), 0],
    ]
    gens_m = [tuple(ent(v) for v in g) for g in gens]
    one = tuple(ent(v) for v in (2, 0, 0, 0, 2, 0, 0, 0, 2))
    for X in gens_m:
        require(times(X, dagger(X)) == one, "VALENTINER_GROUP_FAIL", "generator is not unitary")
        acc = [0, 0, 0, 0]
        for i, j, k, sg in ((0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)):
            t = _zw_mul(X[i], _zw_mul(X[3 + j], X[6 + k]))
            acc = [p + sg * q for p, q in zip(acc, t)]
        require(_zw_halve(acc, 8) == (1, 0, 0, 0), "VALENTINER_GROUP_FAIL", "generator determinant")
    elems, index, edges, paths = [one], {one: 0}, [], [(0, 0)]
    for i, X in enumerate(elems):
        row = []
        for k, Y in enumerate(gens_m):
            Z = times(X, Y)
            if Z not in index:
                index[Z] = len(elems)
                elems.append(Z)
                paths.append((i, k))
            row.append(index[Z])
        edges.append(row)
    require(len(elems) == 1080, "VALENTINER_GROUP_FAIL", f"order {len(elems)}")
    table = []
    for i in range(1080):
        row = [i]
        for j, k in paths[1:]:
            row.append(edges[row[j]][k])
        table.append(row)
    chi: List[Pair] = []
    for X in elems:
        t = [X[0][i] + X[4][i] + X[8][i] for i in range(4)]
        n = _zw_halve(list(_zw_mul((t[0], t[1], t[2], t[3]), _zw_bar((t[0], t[1], t[2], t[3])))), 4)
        require(n[2:] == (0, 0), "VALENTINER_GROUP_FAIL", "|trace|^2 is not real")
        chi.append((n[0] - 1, n[1]))
    center = [i for i in range(1080) if chi[i] == (8, 0)]
    require(len(center) == 3, "VALENTINER_GROUP_FAIL", "center order")
    rep = [min(row[z] for z in center) for row in table]
    cosets = sorted(set(rep))
    slot = {r: i for i, r in enumerate(cosets)}
    require(len(cosets) == 360, "VALENTINER_GROUP_FAIL", "quotient order")
    proj = FiniteGroup([[slot[rep[table[x][y]]] for y in cosets] for x in cosets], 360, "VALENTINER_GROUP_FAIL")
    adj = [chi[r] for r in cosets]
    _check_character(proj, adj, 8, GOLD, lambda v: v, "VALENTINER_CHARACTER_FAIL")
    big = FiniteGroup(table, 1080, "VALENTINER_GROUP_FAIL")
    # S depends only on the images in A_6. Closure [a, b] = g is tested in 3.A_6 itself.
    expected = {2: [(8, 4608)], 3: [(54, 4374), (54, 4374)], 5: [(40, 9000), (40, 9000)]}
    found: Dict[int, List[Tuple[int, int]]] = {}
    unit = 0
    for g, _, _ in _class_representatives(big):
        if chi[g] == (8, 0):
            continue
        conj = big.conjugators(g)
        lifted = [(a, b) for a in conj for b in conj
                  if table[table[table[a][b]][big.inv[a]]][big.inv[b]] == g]
        if not lifted:
            continue
        cent = len(conj[g])
        pairs, gates, hist = _scan_projective(proj, slot, rep, big, lifted, conj, adj)
        require(gates * 9 == len(lifted) * cent * cent, "VALENTINER_COUNT_FAIL", "central lifts")
        o = big.element_order(g)
        found.setdefault(o, []).append((pairs, gates * 9))
        for p, count in hist.items():
            kind = classify_radius(list(p))
            require(kind != "strict", "VALENTINER_CONTRACTION_FOUND", f"contracting polynomial {p}")
            if kind == "boundary":
                require(o == 2, "VALENTINER_UNIT_FAIL", "unit radius outside involutions")
                require_unit_radius(list(p))
                unit += 9 * count
    require(found == expected, "VALENTINER_COUNT_FAIL", f"{found}")
    require(unit == expected_unit, "VALENTINER_UNIT_FAIL", f"unit count {unit} != {expected_unit}")
    return {
        "classes": [{"order": o, "pairs": p, "gates": n} for o in (2, 3, 5) for p, n in found[o]],
        "unit_radius_per_involution": unit,
        "all_other_radii_at_least": "1001/1000",
        "contracting": 0,
    }


def _scan_projective(
    proj: FiniteGroup, slot: Dict[int, int], rep: List[int], big: FiniteGroup,
    lifted: List[Tuple[int, int]], conj: Dict[int, List[int]], adj: List[Pair],
) -> Tuple[int, int, Dict[Any, int]]:
    m, right = big.m, proj.right
    hist: Dict[Any, int] = {}
    gates = 0
    images = {a: sorted({rep[p] for p in conj[a]}) for a in conj}
    for a, b in lifted:
        ba = m[b][a]
        bab = m[ba][big.inv[b]]
        for p in images[a]:
            c1, c2 = right[slot[rep[m[bab][p]]]], right[slot[rep[m[ba][p]]]]
            for q in images[b]:
                gates += 1
                c3, c4 = right[slot[rep[m[ba][q]]]], right[slot[rep[m[b][q]]]]
                cols = list(zip(c1, c2, c3, c4))
                v = [0] * proj.n
                v[0] = 1
                traces: List[Pair] = []
                for _ in range(8):
                    v = [v[i] - v[j] + v[x] - v[y] for i, j, x, y in cols]
                    t0, t1 = 0, 0
                    for w, (x0, x1) in zip(v, adj):
                        if w:
                            t0 += w * x0
                            t1 += w * x1
                    traces.append((t0, t1))
                key = newton_charpoly(traces, GOLD)
                hist[key] = hist.get(key, 0) + 1
    return len(lifted), gates, hist


def verify_doublet_obstruction(tamper_ratio: int = 0) -> Dict[str, Any]:
    """2I x U(1) blocks: every so(3)-contracting 2I gate has an unstable doublet for all central phases.

    On the doublet S = mu X + nu Y with quaternions X = (b a b^-1 - b a) p and Y = (b a - b) q and
    |mu| = |nu| = 1. The contracting gates all satisfy N(X) = N(Y) = D0, <X, Y> = 0, Re Y = 0 and
    2 Re X = +-phi (or the mirror case), so tau = +-phi mu and D = D0 (mu^2 + nu^2)."""
    def qmul2(x: Tuple[Pair, ...], y: Tuple[Pair, ...]) -> Tuple[Pair, ...]:
        """Product of doubled quaternions, returned doubled."""
        def mm(i: int, j: int) -> Pair:
            return GOLD.mul(x[i], y[j])

        def comb(terms: List[Tuple[int, int, int]]) -> Pair:
            u, v = 0, 0
            for sg, i, j in terms:
                t = mm(i, j)
                u += sg * t[0]
                v += sg * t[1]
            require(u % 2 == 0 and v % 2 == 0, "DOUBLET_GROUP_FAIL", "icosian not integral")
            return u // 2, v // 2

        return (comb([(1, 0, 0), (-1, 1, 1), (-1, 2, 2), (-1, 3, 3)]),
                comb([(1, 0, 1), (1, 1, 0), (1, 2, 3), (-1, 3, 2)]),
                comb([(1, 0, 2), (-1, 1, 3), (1, 2, 0), (1, 3, 1)]),
                comb([(1, 0, 3), (1, 1, 2), (-1, 2, 1), (1, 3, 0)]))

    zero: Pair = (0, 0)
    half = ((1, 0), (1, 0), (1, 0), (1, 0))
    gold = ((0, 1), (1, 0), (-1, 1), zero)                   # (phi, 1, 1/phi, 0) / 2
    identity = ((2, 0), zero, zero, zero)
    elems, index = [identity], {identity: 0}
    for x in elems:
        for g in (half, gold):
            y = qmul2(x, g)
            if y not in index:
                index[y] = len(elems)
                elems.append(y)
    G = FiniteGroup([[index[qmul2(x, y)] for y in elems] for x in elems], 120, "DOUBLET_GROUP_FAIL")
    sigma3: List[Pair] = []
    for x in elems:                                          # spin-1 character 4 w^2 - 1
        t = GOLD.mul(x[0], x[0])
        sigma3.append((t[0] - 1, t[1]))
    m, inv = G.m, G.inv
    phi: Pair = (0, 1)
    results: Dict[str, int] = {}
    classes = 0
    for g, o, size in _class_representatives(G):
        conj = G.conjugators(g)
        contracting = 0
        kinds = set()
        for a in conj:
            for b in conj:
                if m[m[m[a][b]][inv[a]]][inv[b]] != g:
                    continue
                ba = m[b][a]
                bab = m[ba][inv[b]]
                for p in conj[a]:
                    for q in conj[b]:
                        words = (m[bab][p], m[ba][p], m[ba][q], m[b][q])
                        cols = list(zip(G.right[words[0]], G.right[words[1]], G.right[words[2]], G.right[words[3]]))
                        v = [0] * 120
                        v[0] = 1
                        traces = []
                        for _ in range(3):
                            v = [v[i] - v[j] + v[x] - v[y] for i, j, x, y in cols]
                            t0 = sum(w * c[0] for w, c in zip(v, sigma3) if w)
                            t1 = sum(w * c[1] for w, c in zip(v, sigma3) if w)
                            traces.append((t0, t1))
                        if not schur_stable(list(newton_charpoly(traces, GOLD))):
                            continue
                        contracting += 1
                        e = [elems[w] for w in words]
                        X = [(e[0][i][0] - e[1][i][0], e[0][i][1] - e[1][i][1]) for i in range(4)]
                        Y = [(e[2][i][0] - e[3][i][0], e[2][i][1] - e[3][i][1]) for i in range(4)]
                        kinds.add(_doublet_case(X, Y, phi, tamper_ratio))
        if contracting:
            classes += 1
            require(len(kinds) == 1, "DOUBLET_OBSTRUCTION_FAIL", "mixed determinant laws in one class")
            results[f"order_{o}_size_{size}_{min(kinds)}"] = contracting
    require(classes == 2 and sorted(results.values()) == [12, 20], "DOUBLET_COUNT_FAIL", f"{results}")
    return {"contracting_spin1_gates": results, "stable_doublets_for_any_phase": 0}


def _doublet_case(X: List[Pair], Y: List[Pair], phi: Pair, tamper: int) -> str:
    def norm(u: List[Pair], v: List[Pair]) -> Pair:
        s, t = 0, 0
        for p, q in zip(u, v):
            w = GOLD.mul(p, q)
            s += w[0]
            t += w[1]
        return s, t

    nx, ny, ip = norm(X, X), norm(Y, Y), norm(X, Y)          # four times the true values
    require(ip == (0, 0) and nx == ny, "DOUBLET_OBSTRUCTION_FAIL", "blocks are not orthogonal of equal norm")
    if X[0] == (0, 0):                                       # exchange the roles of mu and nu
        X, Y = Y, X
    require(Y[0] == (0, 0) and X[0] in (phi, (0, -1)), "DOUBLET_OBSTRUCTION_FAIL", f"trace {X[0]}, {Y[0]}")
    phi2: Pair = (1, 1)
    if nx == (4, 0):
        # D = mu^2 (1 + r^2), tau - conj(tau) D = -+phi mu r^2, modulus phi > 1 >= 1 - |D|^2
        gap: Pair = (0 - tamper, 1)
        require(gold_sign((gap[0] - 1, gap[1])) > 0, "DOUBLET_OBSTRUCTION_FAIL", "phi <= 1")
        return "D_mu2_plus_nu2"
    require(nx == (4 * phi2[0], 4 * phi2[1]), "DOUBLET_OBSTRUCTION_FAIL", f"norm {nx}")
    # D = phi^2 mu^2 (1 + r^2), tau - conj(tau) D = -+phi^2 mu (1 + phi r^2), modulus >= phi^2 (phi - 1) = phi
    low = GOLD.mul(phi2, (-1, 1))
    require(gold_sign((low[0] - 1 - tamper, low[1])) > 0, "DOUBLET_OBSTRUCTION_FAIL", "phi^2 (phi - 1) <= 1")
    return "D_phi2_mu2_plus_nu2"


def run_suite3() -> Dict[str, Any]:
    return {
        "A5": verify_a5_scan(),
        "PSL27": verify_psl27_scan(),
        "3A6": verify_valentiner_scan(),
        "2I_x_U1_doublet": verify_doublet_obstruction(),
    }


# ---------------------------------------------------------------------------
# 5. Suite 4 (H2.4), exact part: refresh depth, rank witnesses, swap elimination, nonswap exclusions
# ---------------------------------------------------------------------------

def gate_operator(a: Mat, b: Mat, P: Mat, Q: Mat) -> Mat:
    """S = Ad(bab^-1 P) - Ad(ba P) + Ad(ba Q) - Ad(b Q) on 3 x 3 matrices, any field."""
    ba = mmul(b, a)
    bab = mmul(ba, minv(b))
    parts = [adjoint9(mmul(X, Y)) for X, Y in ((bab, P), (ba, P), (ba, Q), (b, Q))]
    return madd(msub(parts[0], parts[1]), msub(parts[2], parts[3]))


def core_operator(a: Mat, W: Mat) -> Tuple[Mat, Mat, Mat, Mat]:
    """b = W^-1 a W, T_a = I - Ad(a^-1), T_b, Ad W. The core T_a - T_b Ad W has the rank of S."""
    ai, wi = minv(a), minv(W)
    b = mchain([wi, a, W])
    I9 = meye(9)
    return b, msub(I9, adjoint9(ai, a)), msub(I9, adjoint9(minv(b), b)), adjoint9(W, wi)


def half_turn_field() -> Tuple[Any, Any, Any, Any]:
    """Q(x), x = sqrt(2 + sqrt 2): returns one, cos(pi/8), sin(pi/8), sqrt(2)/2."""
    K = NumberField([2, 0, -4, 0, 1])
    h = Fraction(1, 2)
    return K([1]), K([0, h]), K([0, Fraction(-3, 2), 0, h]), K([-1, 0, h])


def build_half_turn_gate(gauge_swapped: bool = True) -> Tuple[Mat, Mat, Mat, Mat, Mat]:
    one, co, si, r2 = half_turn_field()
    zero = one * 0
    require(co * co + si * si == 1 and r2 * r2 == Fraction(1, 2) and 2 * co * si == r2, "HALF_TURN_FIELD_FAIL", "constants")

    def rod(n: List[Any]) -> Mat:
        return [[2 * n[i] * n[j] - (1 if i == j else 0) for j in range(3)] for i in range(3)]

    A, B, z = [one, zero, zero], [r2, r2, zero], [zero, zero, one]
    x, y = (si, co) if gauge_swapped else (co, si)
    R = [[x, -y, zero], [y, x, zero], [zero, zero, one]]
    a, b = rod(A), rod(B)
    P = mmul(mcol([z, cross(A, z), A]), R)
    Q = mmul(mcol([z, cross(B, z), B]), R)
    return a, b, P, Q, mchain([a, b, a, b])


def verify_half_turn_depth(gauge_swapped: bool = True) -> Dict[str, Any]:
    """Exact S^4 = 0, S^3 != 0 over Q(sqrt(2 + sqrt 2)), and the plane identities behind S^3 != 0."""
    a, b, P, Q, g = build_half_turn_gate(gauge_swapped)
    I3 = meye(3)
    require(mequal(mmul(P, mT(P)), I3) and mequal(mmul(Q, mT(Q)), I3), "HALF_TURN_GATE_FAIL", "gauges are not orthogonal")
    require(mequal(mchain([P, g, mT(P)]), a) and mequal(mchain([Q, g, mT(Q)]), b) and not mequal(g, I3),
            "HALF_TURN_GATE_FAIL", "gate does not close")
    S = gate_operator(a, b, P, Q)
    S2 = mmul(S, S)
    S3, S4 = mmul(S2, S), mmul(S2, S2)
    require(not mzero(S3), "HALF_TURN_DEPTH_FAIL", "S^3 vanishes")
    require(mzero(S4), "HALF_TURN_DEPTH_FAIL", "S^4 does not vanish")
    ranks = [exact_rank(S), exact_rank(S2), exact_rank(S3)]
    # images of the two real plane directions under L (integer matrices)
    L = [[-1, 1], [1, 1]]
    R = [[0, 1], [1, 0]]

    def image(X: Mat) -> Mat:
        u, v = mchain([L, X, mT(L)]), mchain([R, X, mT(R)])
        return [[p // 2 + q for p, q in zip(r, s)] for r, s in zip(u, v)]

    H, J = image([[0, 1], [1, 0]]), image([[0, 1], [-1, 0]])
    require(H == [[-1, 1], [1, 1]] and J == [[0, -2], [2, 0]], "HALF_TURN_PLANE_FAIL", "plane images")
    two = meye(2)
    require(mmul(H, H) == mscale(2, two) and mmul(J, J) == mscale(-4, two) and mzero(madd(mmul(H, J), mmul(J, H))),
            "HALF_TURN_PLANE_FAIL", "anticommutation")
    require(L[0][0] * R[1][0] - L[1][0] * R[0][0] != 0, "HALF_TURN_PLANE_FAIL", "cross directions dependent")
    return {"minimum_index": 4, "ranks_of_powers": ranks, "anticommuting_squares": [2, 4]}


def rational_swap_data() -> Tuple[Mat, Mat]:
    """a = diag(u, 1/u, 1), u = (-3 + 4 i)/5, |w|^2 = (25, 5, 2)/32, W = 2 w w* - 1 up to a diagonal change of basis."""
    K = NumberField([1, 0, 1])
    u, v = K([Fraction(-3, 5), Fraction(4, 5)]), K([Fraction(-3, 5), Fraction(-4, 5)])
    zero, one = K([0]), K([1])
    w2 = [Fraction(25, 32), Fraction(5, 32), Fraction(2, 32)]
    W = [[K([2 * w2[r] - (1 if r == c else 0)]) for c in range(3)] for r in range(3)]
    return [[u, zero, zero], [zero, v, zero], [zero, zero, one]], W


def sixty_degree_data() -> Tuple[Mat, Mat]:
    """a = diag(u, 1/u, 1) with 4 u^4 + 2 u^3 - 3 u^2 + 2 u + 4 = 0, W the 60 degree turn about (1, 1, 1)."""
    K = NumberField([4, 2, -3, 2, 4])
    u = K([0, 1])
    v = u.inv()
    zero, one = K([0]), K([1])
    c2 = u + v
    require(4 * c2 * c2 + 2 * c2 - 11 == 0, "SIXTY_DEGREE_FAIL", "2 cos(theta) = (-1 +- 3 sqrt 5)/4")
    t = Fraction(2, 3)
    W = [[K([t - (1 if (r - 1) % 3 == c else 0)]) for c in range(3)] for r in range(3)]
    return [[u, zero, zero], [zero, v, zero], [zero, zero, one]], W


def order_three_data() -> Tuple[Mat, Mat]:
    """Off-closure control: order-3 a and an order-3 reflection W, core rank 4."""
    K = NumberField([1, 1, 1])
    w = K([0, 1])
    zero, one = K([0]), K([1])
    W = [[(w - 1) * Fraction(1, 3) + (1 if r == c else 0) for c in range(3)] for r in range(3)]
    return [[w, zero, zero], [zero, w * w, zero], [zero, zero, one]], W


def verify_rank_witness(name: str, data: Tuple[Mat, Mat], closed: bool, rank: int, swap: bool) -> Dict[str, Any]:
    a, W = data
    b, ta, tb, aw = core_operator(a, W)
    g = mchain([a, b, minv(a), minv(b)])
    is_closed = mtrace(g) == mtrace(a) and mtrace(minv(g)) == mtrace(minv(a))
    require(is_closed == closed, "RANK_CLOSURE_FAIL", f"{name}: closure flag")
    require(exact_rank(ta) == 6, "RANK_REGULAR_FAIL", f"{name}: a is not regular")
    require(exact_rank(madd(ta, tb)) == 8, "RANK_IRREDUCIBLE_FAIL", f"{name}: commutant is not scalar")
    core = msub(ta, mmul(tb, aw))
    r = exact_rank(core)
    require(r == rank, "RANK_VALUE_FAIL", f"{name}: rank {r} != {rank}")
    is_swap = mequal(mmul(aw, aw), meye(9))
    require(is_swap == swap, "RANK_SWAP_FAIL", f"{name}: swap flag")
    out: Dict[str, Any] = {"closed": closed, "rank": r, "swap": swap}
    if swap:
        proj = msub(meye(9), aw)
        require(mequal(core, mmul(proj, ta)), "RANK_FACTOR_FAIL", f"{name}: core != (1 - Ad W) T_a")
        require(exact_rank(proj) == 4 and exact_rank(ta) - r == 2, "RANK_FACTOR_FAIL", f"{name}: dim(k cap a_perp)")
        out["dim_k_cap_a_perp"] = 2
    return out


def rank_two_square_gate() -> Mat:
    """Full gate operator at u = i, x = 1/4, y = (2 - sqrt 3)/4, phi = -pi/4 over Q(i, sqrt 3) = Q(zeta_12)."""
    K = NumberField([1, 0, -1, 0, 1])
    t = K([0, 1])
    i, zero, one = t * t * t, K([0]), K([1])
    r3 = 2 * t - i
    require(i * i == -1 and r3 * r3 == 3, "RANK_TWO_FIELD_FAIL", "constants")
    x, y = K([Fraction(1, 4)]), (2 - r3) * Fraction(1, 4)
    z = 1 - x - y
    k = (r3 + 1) * (1 - i) * Fraction(1, 2)                  # sqrt(x/y) e^{-i pi/4}
    require(k * k * y == -i * x, "RANK_TWO_FIELD_FAIL", "gauge ratio")
    a = [[i, zero, zero], [zero, -i, zero], [zero, zero, one]]
    W = [[2 * p - (1 if r == c else 0) for c, p in enumerate((x, y, z))] for r in range(3)]
    b = mchain([W, a, W])
    g = mchain([a, b, minv(a), minv(b)])
    require(mtrace(g) == mtrace(a), "RANK_TWO_CLOSURE_FAIL", "closure")
    ba = mmul(b, a)
    rows: Mat = []
    eig = [i, -i, one]
    for n in range(3):
        o = [eig[j] for j in range(3) if j != n]
        E = mmul([[g[r][c] - (o[0] if r == c else 0) for c in range(3)] for r in range(3)],
                 [[g[r][c] - (o[1] if r == c else 0) for c in range(3)] for r in range(3)])
        row = next(r for r in E if not mzero([r]))
        if n < 2:
            v = mmul([row], ba)[0]
            scale = (one if n == 0 else k) * (v[0] + v[1] + v[2]).inv()
            row = [e * scale for e in row]
        rows.append(row)
    Q = mmul(W, rows)
    require(mequal(mchain([rows, g, minv(rows)]), a) and mequal(mchain([Q, g, minv(Q)]), b), "RANK_TWO_CLOSURE_FAIL", "gauges")
    return gate_operator(a, b, rows, Q)


def verify_rank_two_square(claim: int = 2) -> Dict[str, Any]:
    S = rank_two_square_gate()
    r1, r2 = exact_rank(S), exact_rank(mmul(S, S))
    require(r1 == 4, "RANK_TWO_VALUE_FAIL", f"rank S = {r1}")
    require(r2 == claim, "RANK_TWO_VALUE_FAIL", f"rank S^2 = {r2} != {claim}")
    return {"rank_S": r1, "rank_S_squared": r2}


# --- swap elimination, step 1: the locus where the compression has rank at most two ---

QUINTIC: List[int] = [-8, 97, -400, 744, -648, 216]
QUARTIC: List[int] = [1293586841, -7835725264, 17141405032, -16327627656, 5760371736]
F12: List[int] = [4, -7, -72, 224, 1920, -160, -14336, -18176, 20736, 66304, 61440, 25600, 4096]
F13: List[int] = [4, 9, 8, 98, 672, -512, -8864, -13856, 11712, 57984, 73984, 47104, 15360, 2048]
SEXTIC_IRREDUCIBLE_PRIME = 11
SEXTIC: List[int] = [-1, -8, 5, 111, -72, -243, 216]


def _strip(p: Poly, factors: List[Poly]) -> Poly:
    """Divide out every listed factor as often as possible."""
    for f in factors:
        while True:
            try:
                p = p.exact_div(f)
            except VerificationError as exc:
                if exc.kind != "POLY_NOT_DIVISIBLE":
                    raise
                break
    return p


def _closure_poly(s: Any, q: Any, T: Any) -> Any:
    """(T + 1)^3 times (swap closure equation), with cos(theta) = (T - 1)/(T + 1)."""
    p, m = T + 1, 1 - 2 * s
    return 2 * (8 * s * (1 - s) * m * m * p * p + 256 * T * p * s * s * q
                - 128 * T * (2 * T + 4) * s * q + 64 * T * (2 * T + 4) * q - 512 * T * T * q * q) - p * p * p


def _swap_rows() -> Tuple[List[Poly], Poly]:
    """The four scalar rank conditions, in A, s, q, N = n t, J = n / t, V = 1 / t^2 (slots 0 to 5).

    x, y = (s +- e)/2 with e^2 = s^2 - 4 q. Every row is symmetric, so e drops out."""
    A, s, q, N, J, V, e = [gen(i) for i in range(7)]
    h = Fraction(1, 2)
    m, z = h * (A - s), 1 - s
    X = [h * (s + e), h * (s - e), z]
    P = [s - X[0] + (1 - 2 * X[0]) * (h - A), s - X[1] + (1 - 2 * X[1]) * (h - A), 2 * A * z]
    R = [(4 * A - 2) * q - 2 * X[0] * (m + N), (4 * A - 2) * q - 2 * X[1] * (m + N),
         (4 * A - 4) * q + (1 - 2 * s) * (m + h * (N - J))]
    I = [(4 * A - 2) * q + 2 * X[0] * (J - m), (4 * A - 2) * q + 2 * X[1] * (J - m),
         -h * (4 * A - 4) * q * (1 - V) + (1 - 2 * s) * (J - h * (1 - V) * m)]

    def total(weights: List[Poly], values: List[Poly]) -> Poly:
        r = Poly(0)
        for w, v in zip(weights, values):
            r = r + w * v
        r = r.square_rule(6, s * s - 4 * q)
        require(len(r.split(6)) == 1, "SWAP_ROWS_FAIL", "row is not symmetric")
        return r

    wx, wp = [1 - 2 * v for v in X], [1 - 2 * v for v in P]
    rows = [total(P, R), total([a * b * c for a, b, c in zip(P, wx, wp)], R),
            total([a * b for a, b in zip(P, wx)], I), total([a * b for a, b in zip(P, wp)], I)]
    pair = total([4 * P[0]], [P[1]])
    return rows, pair


def _gcd_over(K: NumberField, p: List[Alg], q: List[Alg]) -> List[Alg]:
    a, b = utrim(p), utrim(q)
    while b:
        k = b[-1].inv()
        r = list(a)
        while len(r) >= len(b):
            t = r[-1] * k
            n = len(r) - len(b)
            for i in range(len(b)):
                r[n + i] = r[n + i] - t * b[i]
            r.pop()
        a, b = b, utrim(r)
    k = a[-1].inv()
    return [x * k for x in a]


def verify_swap_rank_locus(tamper_row: int = 0) -> Dict[str, Any]:
    """Rank at most two forces A = 1/2 and 4 n t = 2 s - 1, or a zero coordinate of v.

    Standing nonzero quantities: q, A, 1 - s, P_1 P_2 (all coordinates of w and v), t. All arguments are
    exact. Real positivity of T = t^2 is used only where the comment says so."""
    A, s, q = gen(0), gen(1), gen(2)
    rows, pair = _swap_rows()
    rows[0] = rows[0] + tamper_row
    h = Fraction(1, 2)
    m = h * (A - s)
    n2 = q - m * m                                           # n^2 = N J

    def linear(p: Poly, one: int, two: int) -> Tuple[Poly, Poly, Poly]:
        """p = first * x_one + second * x_two + rest."""
        a, b = p.split(one), p.split(two)
        first = a[1] if len(a) > 1 else Poly(0)
        second = b[1] if len(b) > 1 else Poly(0)
        rest = p - first * gen(one) - second * gen(two)
        for part in (first, second, rest):
            require(all(len(part.split(v)) == 1 for v in (3, 4, 5)), "SWAP_ROWS_FAIL", "row is not linear")
        return first, second, rest

    a, c, e = linear(rows[0], 3, 4)
    g, f, j = linear(rows[1], 3, 4)
    D, Ln, Bn = a * f - c * g, c * j - e * f, e * g - a * j   # D N = Ln, D J = Bn

    def imag(p: Poly) -> Poly:
        """N times an imaginary row, times D: rest Ln + jcoef n^2 D + vcoef Bn."""
        jc, vc, rest = linear(p, 4, 5)
        return rest * Ln + jc * n2 * D + vc * Bn

    raw = [Ln * Bn - D * D * n2, imag(rows[2]), imag(rows[3])]
    safe = [q, A, s - 1, pair, 2 * A - 1, 2 * s - 1, 4 * q - s * s]
    F, G, H = [_strip(p, safe) for p in raw]
    g_parts = G.split(2)
    require(len(g_parts) == 2 and len(F.split(2)) == 3 and len(H.split(2)) == 3, "SWAP_LOCUS_FAIL", "degrees in q")
    g0, g1 = g_parts

    def eliminate(p: Poly) -> Poly:
        p0, p1, p2 = p.split(2)
        return _strip(p2 * g0 * g0 - p1 * g0 * g1 + p0 * g1 * g1, [A, s - 1, 2 * A - 1, 2 * s - 1, 2 * A - 2 * s - 1])

    fa, ga = eliminate(F), eliminate(H)
    fc, gc = fa.split(0), ga.split(0)
    nf, ng = len(fc) - 1, len(gc) - 1
    size = nf + ng
    syl: Mat = []
    for i in range(ng):
        syl.append([Poly(0)] * i + list(reversed(fc)) + [Poly(0)] * (size - nf - 1 - i))
    for i in range(nf):
        syl.append([Poly(0)] * i + list(reversed(gc)) + [Poly(0)] * (size - ng - 1 - i))
    projection = det_laplace(syl)
    require(not projection.zero(), "SWAP_LOCUS_FAIL", "projection vanishes")

    def spoly(cs: List[int]) -> Poly:
        r = Poly(0)
        for k in reversed(cs):
            r = r * s + k
        return r

    cases = [[-5, 6], [1, -6, 6], [1, -14, 16], SEXTIC]
    left = _strip(projection, [s, s - 1, 2 * s - 1] + [spoly(v) for v in cases])
    require(left.t.keys() == {0}, "SWAP_LOCUS_FAIL", "unexpected factor in the projection")
    require(irreducible_mod_prime(SEXTIC, SEXTIC_IRREDUCIBLE_PRIME), "SWAP_LOCUS_FAIL", "sextic factor")

    def at(p: Poly, K: NumberField, av: Alg, sv: Alg, qv: Alg) -> Alg:
        r = K([0])
        for k, v in p.t.items():
            r = r + v * ipow(av, k & MASK) * ipow(sv, (k >> BITS) & MASK) * ipow(qv, (k >> (2 * BITS)) & MASK)
        return r

    verdicts = []
    for v in cases:
        K = NumberField(v)
        sv = K([0, 1]) if len(v) > 2 else K([Fraction(-v[0], v[1])])
        none = K([0])

        def coeffs(p: Poly) -> List[Alg]:
            return [at(cf, K, none, sv, none) for cf in p.split(0)]

        common = _gcd_over(K, coeffs(fa), coeffs(ga))
        require(len(common) == 2, "SWAP_LOCUS_FAIL", "common factor is not linear in A")
        av = -common[0]
        if 2 * av - 2 * sv - 1 == 0:
            verdicts.append("A = s + 1/2")
            continue
        qv = -at(g0, K, av, sv, none) * at(g1, K, av, sv, none).inv()
        require(all(at(p, K, av, sv, qv) == 0 for p in (F, G, H)), "SWAP_LOCUS_FAIL", "back substitution")
        if at(pair, K, av, sv, qv) == 0:
            verdicts.append("P1 P2 = 0")
        elif 4 * qv - sv * sv == 0:
            verdicts.append("x = y")
        else:
            dv = at(D, K, av, sv, qv)
            nv, jv = at(Ln, K, av, sv, qv) * dv.inv(), at(Bn, K, av, sv, qv) * dv.inv()
            tv = nv * jv.inv()
            require(not (_closure_poly(sv, qv, tv) == 0), "SWAP_LOCUS_FAIL", "sextic branch closes")
            verdicts.append("not closed")
    require(verdicts == ["P1 P2 = 0", "x = y", "A = s + 1/2", "not closed"], "SWAP_LOCUS_FAIL", f"{verdicts}")

    # branch A = s + 1/2: G gives 16 s^2 - 14 s + 1 = 0, then F and H are linear in q and disagree
    fs, gs, hs = [_strip(p.subst(0, s + h), [q, 2 * s - 1]) for p in (F, G, H)]
    require(_strip(gs, [spoly([1, -14, 16])]).t.keys() == {0}, "SWAP_LOCUS_FAIL", "branch A = s + 1/2")
    K = NumberField([1, -14, 16])
    sv, none = K([0, 1]), K([0])
    (f0, f1), (h0, h1) = fs.split(2), hs.split(2)
    mix = at(f0 * h1 - f1 * h0, K, none, sv, none)
    require(not (mix == 0) and not (at(f1, K, none, sv, none) == 0), "SWAP_LOCUS_FAIL", "branch A = s + 1/2 is consistent")

    # branch s = 1/2 (A != 1 because 4 P1 P2 = 16 q (A - 1)^2): the rows give 2 A (8 A^2 - 12 A + 7) = 0
    N, J, V = gen(3), gen(4), gen(5)
    half_rows = [_strip(p.subst(1, h), [q, A - 1]) for p in rows]
    require(_proportional(half_rows[0], A + 2 * N), "SWAP_LOCUS_FAIL", "s = 1/2 first row")
    b2 = 2 * A - 1
    # with N = -A/2, J = -A V/2 the imaginary rows read 16 q b2 = b2 - 2 A V and 16 q b2 (A - 1) = -b2 - A V
    r3 = half_rows[2].subst(4, -h * A * V)
    r4 = half_rows[3].subst(4, -h * A * V)
    require(_proportional(r3, 16 * q * b2 - b2 + 2 * A * V), "SWAP_LOCUS_FAIL", "s = 1/2 third row")
    require(_proportional(r4, 16 * q * b2 * (A - 1) + b2 + A * V), "SWAP_LOCUS_FAIL", "s = 1/2 fourth row")
    # combining: (2 A - 3) V = b2, and 16 q b2 = -3 V. Then N J = n^2 becomes 2 A (8 A^2 - 12 A + 7) V = 0
    comb = (16 * q * b2 * (A - 1) + b2 + A * V) - (A - 1) * (16 * q * b2 - b2 + 2 * A * V)
    require((comb - A * (b2 - (2 * A - 3) * V)).zero(), "SWAP_LOCUS_FAIL", "s = 1/2 combination")
    law = 16 * (N * J - (q - ipow(h * (A - h), 2, Poly(1))))
    law = law.subst(3, -h * A).subst(4, -h * A * V)
    # b2 * law with 16 q b2 = b2 - 2 A V, then b2 = (2 A - 3) V in the inhomogeneous places
    reduced = (law + 16 * q) * b2 - (b2 - 2 * A * V)
    target = 2 * A * (8 * A * A - 12 * A + 7) * V
    defect = b2 - (2 * A - 3) * V
    require((reduced - (b2 * b2 - 1) * defect - target).zero(), "SWAP_LOCUS_FAIL", "s = 1/2 norm relation")
    require(12 * 12 - 4 * 8 * 7 < 0, "SWAP_LOCUS_FAIL", "8 A^2 - 12 A + 7 has a real root")

    # branch A = 1/2 with 4 N != 2 s - 1: with r = 4 N/(1 - 2 s) the rows force 12 r (r + 1)^2 = 0, r = -1
    b = 1 - 2 * s
    first = 16 * N * J - b + 4 * J * (1 + b)
    second = 3 * ipow(b, 4, Poly(1)) - 256 * N * N * J * J - 32 * N * J * b * (b + 2) - 16 * J * b * b * (1 + b)
    third = 16 * N * J - b * b - 8 * N * b
    for p, want in zip(rows, (first, second, third)):
        moved = p.subst(0, h).subst(4, N * V)
        moved = moved.subst(2, N * N * V + ipow(h * (h - s), 2, Poly(1)))      # q = n^2 + m^2
        require(_proportional(_strip(moved, [b + 4 * N, s - 1, V]), want.subst(4, N * V)),
                "SWAP_LOCUS_FAIL", "A = 1/2 rows")
    # set N = r b/4 and J = b y: rows become 4 r y = 1 + 2 r, 4 y (r b + 1 + b) = 1, and the quartic row
    r, y = gen(6), gen(7)
    sub = [p.subst(3, h * h * r * b).subst(4, b * y) for p in (first, third, second)]
    lin1 = (4 * r * y * b + 4 * y * (1 + b) - 1) * b
    lin2 = (4 * r * y - 1 - 2 * r) * b * b
    require((sub[0] - lin1).zero() and (sub[1] - lin2).zero(), "SWAP_LOCUS_FAIL", "A = 1/2 scaling")
    # b (1 + r)(1 + 2 r) = -(1 + r), so b = -1/(1 + 2 r) unless r = -1. The quartic row then gives r (r + 1)^2 = 0
    k = 1 + 2 * r
    ident = ipow(b, 3, Poly(1)) * (b * (3 - 16 * r * r * y * y - 8 * r * y - 16 * y) - 16 * r * y - 16 * y)
    require((sub[2] - ident).zero(), "SWAP_LOCUS_FAIL", "A = 1/2 quartic row")
    final = (3 * r - r * k * k - 2 * r * k - 4 * k) + 4 * (r + 1) * k * k
    require((final - 12 * r * (r + 1) * (r + 1)).zero(), "SWAP_LOCUS_FAIL", "A = 1/2 final identity")
    _swap_equal_weights(rows, pair)
    return {"projection_factors_checked": len(cases) + 3, "surviving_curve": "A = 1/2, 4 n t = 2 s - 1"}


def _swap_equal_weights(rows: List[Poly], pair: Poly) -> None:
    """x = y, that is q = s^2/4. The imaginary rows alone force A = 1/2 (or s = 1/2, treated above)."""
    A, s, J, V = gen(0), gen(1), gen(4), gen(5)
    quarter = Fraction(1, 4)
    gate = 2 * A * s - 2 * A + 1                              # 2 P1 = 2 P2, nonzero
    require((pair.subst(2, s * s * quarter) - gate * gate).zero(), "SWAP_EQUAL_FAIL", "pair")
    lin = []
    for p in rows[2:]:
        p = p.subst(2, s * s * quarter)
        cj, cv = p.split(4)[1], p.split(5)[1]
        lin.append((cj, cv, p - cj * J - cv * V))
    (a, b, c), (f, g, k) = lin
    kappa = 2 * A * s * s - 2 * A * s + A - s
    safe = [A, s, s - 1, 2 * A - 1, gate]
    det = a * g - b * f
    require(_proportional(_strip(det, safe), kappa), "SWAP_EQUAL_FAIL", "determinant")
    # J^2 = V n^2 with n^2 = A (2 s - A)/4, after Cramer: a nonzero multiple of kappa, so kappa = 0
    jn, vn = b * k - c * g, c * f - a * k
    norm = jn * jn - vn * det * A * (2 * s - A) * quarter
    require(_proportional(_strip(norm, safe), kappa), "SWAP_EQUAL_FAIL", "norm relation")
    # on A = s/e, e = 2 s^2 - 2 s + 1 > 0, both rows involve J only and give s (2 s - 1)(2 s^2 - 4 s + 1) = 0
    e = 2 * s * s - 2 * s + 1

    def on_curve(p: Poly) -> Poly:
        parts = p.split(0)
        n = len(parts) - 1
        out = Poly(0)
        for i, cf in enumerate(parts):
            out = out + cf * ipow(s, i, Poly(1)) * ipow(e, n - i, Poly(1))
        return _strip(out, [e]) if not out.zero() else out

    require(on_curve(b).zero() and on_curve(g).zero(), "SWAP_EQUAL_FAIL", "V does not drop out")
    r1, r2 = [_strip(on_curve(p.subst(2, s * s * quarter)), [s, s - 1, 2 * s - 1, e]) for p in rows[2:]]
    (u0, u1), (w0, w1) = r1.split(4), r2.split(4)
    last = _strip(u0 * w1 - u1 * w0, [s, s - 1, 2 * s - 1, e])
    root = 2 * s * s - 4 * s + 1
    require(_proportional(last, root), "SWAP_EQUAL_FAIL", "final factor")
    require((2 * s - e + root).zero(), "SWAP_EQUAL_FAIL", "2 A - 1 = -(2 s^2 - 4 s + 1)/e")


def _coordinate_matrix(x: Any, y: Any, k: Any) -> Mat:
    """Coordinate test for the image of the four complexified directions, entries polynomial in u."""
    u = gen(3)
    z = 1 - x - y
    p = [x, y, z]
    W = [[2 * p[c] - (1 if r == c else 0) for c in range(3)] for r in range(3)]
    ratio: Mat = [[0] * 3 for _ in range(3)]
    # u^2 (1 - a_c/a_r) for a = diag(u, 1/u, 1)
    exps = [1, -1, 0]
    u2 = u * u
    for r in range(3):
        for c in range(3):
            ratio[r][c] = u2 - ipow(u, 2 + exps[c] - exps[r], Poly(1))

    def unit(i: int, j: int, s: Any) -> Mat:
        return [[s if (r, c) == (i, j) else 0 for c in range(3)] for r in range(3)]

    dirs = [madd(unit(0, 0, 1), unit(1, 1, -1)), madd(unit(0, 1, 1), unit(1, 0, -k * k)),
            madd(unit(0, 2, 1), unit(1, 2, k)), madd(unit(2, 0, k), unit(2, 1, 1))]
    cols = []
    for d in dirs:
        X = mchain([W, d, W])
        Y = [[Poly(X[r][c]) * ratio[r][c] for c in range(3)] for r in range(3)]
        col = [Y[r][0] + Y[r][1] + Y[r][2] for r in range(3)]
        row = [p[0] * Y[0][c] + p[1] * Y[1][c] + p[2] * Y[2][c] for c in range(3)]
        cols.append([e.exact_div(u - 1) for e in
                     (col[0] - col[2], col[1] - col[2], z * row[0] - x * row[2], z * row[1] - y * row[2])])
    return mT(cols)


def _minor(M: Mat, i: int, j: int) -> Any:
    n = len(M)
    return det_laplace([[M[r][c] for c in range(n) if c != j] for r in range(n) if r != i])


def verify_zero_coordinates(tamper_quintic: int = 0) -> Dict[str, Any]:
    """Zero coordinates of v: the third one leads to the quintic f_5, the isolated cases have rank at least three."""
    s, u = gen(1), gen(3)
    half = Fraction(1, 2)
    M = _coordinate_matrix(half * s, half * s, Poly(-1))
    want = half * u * u * (s - 1) * (u - 1) * (u + 1) * (s * u - s + 2) * (s * u * u + 4 * s * u + s - 2 * u)
    require((_minor(M, 2, 2) - want).zero(), "ZERO_COORDINATE_FAIL", "minor for x = y, k = -1")
    # the last factor gives C = 1/s - 2, that is T = (1 - s)/(3 s - 1)
    ring = LocalRing([[-1, 3]])
    x = ring.poly([0, 1])
    inv = ring.poly([-1, 3]).inv()
    quintic = list(QUINTIC)
    quintic[0] += tamper_quintic
    lhs = _closure_poly(x, x * x * Fraction(1, 4), (1 - x) * inv)
    require(lhs == ring.poly(quintic) * x * x * (-8) * inv * inv * inv, "ZERO_COORDINATE_FAIL", "closure quintic")
    exps = []
    for xv, yv, kv in ((Fraction(1, 6), Fraction(2, 3), half), (Fraction(1, 4), Fraction(1, 4), Fraction(1))):
        Z = _coordinate_matrix(xv, yv, kv)
        g: List[Any] = []
        for i in range(4):
            for j in range(4):
                g = ugcd(g, Poly(_minor(Z, i, j)).univariate(3)) if g else Poly(_minor(Z, i, j)).univariate(3)
        require(len([c for c in g if c != 0]) == 1, "ZERO_COORDINATE_FAIL", "isolated case is not monomial")
        exps.append(len(utrim(g)) - 1)
    require(exps == [3, 4], "ZERO_COORDINATE_FAIL", f"{exps}")
    return {"quintic_degree": 5, "isolated_minor_gcd_exponents": exps}


def _gauge_resultant(x: Any, y: Any, C: Any, Y: Any, yy: Any, k: Any, ki: Any) -> Tuple[Any, Any]:
    """Resultant in the last gauge of the first two elementary coefficients of the 4 x 4 compression.

    u = C + Y, 1/u = C - Y with Y^2 = C^2 - 1 = yy. Returns (resultant, product of extreme trace coefficients)."""
    U, V, z = C + Y, C - Y, 1 - x - y
    p, w = [x, y, z], [1, 1, 1]
    a, ai = [U, V, U * V], [V, U, U * V]
    require(U * V == 1, "GAUGE_FAIL", "u is not a unit phase")
    W = [[2 * p[c] - (1 if r == c else 0) for c in range(3)] for r in range(3)]

    def scaled(A: Mat, left: List[Any], right: List[Any]) -> Mat:
        return [[left[i] * A[i][j] * right[j] for j in range(3)] for i in range(3)]

    h = mmul(scaled(mmul(mmul(W, scaled(W, ai, a)), W), ai, a), W)
    hw = [r[0] + r[1] + r[2] for r in h]
    require(dot(p, hw) == C, "GAUGE_FAIL", "closure")
    hi = mchain([W, h, W])
    yi = Y * scalar_inv(yy)
    v = [(e - C) * yi for e in hw]
    t = [(C * p[j] - dot(p, [r[j] for r in hi])) * yi for j in range(3)]
    n, m = cross(p, t), cross(w, v)
    require(mequal(mmul([p, t, m], mT([w, v, n])), meye(3)), "GAUGE_FAIL", "dual bases")
    half = Fraction(1, 2)
    r, j, e = [1, k, 0], [1, -k, 0], [0, 0, 1]
    rd, jd = [half, ki * half, 0], [half, -ki * half, 0]
    H = mmul(mT([r, j, e]), [p, t, m])
    require(mequal(mmul(H, mmul(mT([w, v, n]), [rd, jd, e])), meye(3)), "GAUGE_FAIL", "inverse frame")
    require(mequal(mmul(H, h), [[a[i] * H[i][c] for c in range(3)] for i in range(3)]), "GAUGE_FAIL", "intertwining")

    def column(left: List[Any], right: List[Any]) -> List[Any]:
        X = mchain([W, [[a0 * b0 for b0 in right] for a0 in left], W])
        X = msub(X, scaled(X, ai, a))
        return [2 * dot(f, [dot(row, c) for row in X]) for f, c in ((p, v), (t, w), (p, n), (m, w))]

    L = mT([column(r, jd), column(j, rd), column(r, e), column(e, rd)])
    require(all(_minor(L, i, c) == 0 for i in range(4) for c in range(4)), "GAUGE_FAIL", "compression has rank above two")
    wt = [0, 0, -1, 1]
    T: List[Any] = [0, 0, 0]
    E: List[Any] = [0, 0, 0]
    for i in range(4):
        T[1 + wt[i]] = T[1 + wt[i]] + L[i][i]
        for c in range(i):
            q = 1 + wt[i] + wt[c]
            E[q] = E[q] + L[i][i] * L[c][c] - L[i][c] * L[c][i]
    return det_laplace([T + [0], [0] + T, E + [0], [0] + E]), T[0] * T[2]


def verify_gauge_elimination(tamper_factor: int = 0) -> Dict[str, Any]:
    """No gauge kills trace and second coefficient together, on the curve and on the quintic. Hence S^4 != 0."""
    h = Fraction(1, 2)
    ring = LocalRing([[0, 1], [3, 2], [1, 1], [-1, 2]])
    d = ring.poly([0, 1])
    b = h * (d * (2 * d + 3)).inv()
    s, C = h * (1 - b), 1 - 2 * d * d * (2 * d + 3)
    require(C == 1 - d * b.inv() and 1 + C == -2 * (d + 1) * (d + 1) * (2 * d - 1), "GAUGE_FAIL", "curve parameter")
    qd = b * b * (8 * (1 + C)).inv()
    disc, yy = s * s - 4 * qd, C * C - 1
    X, Y = quad_units([disc, yy])
    x, y = (s + X) * h, (s - X) * h
    kq = b * (4 * (1 + C) * qd).inv()
    k, ki = (1 + C - Y) * x * kq, (1 + C + Y) * y * kq
    require(k * ki == 1, "GAUGE_FAIL", "phase ratio")
    require(k * k * y * (C + Y) == x, "GAUGE_FAIL", "phase of the gauge ratio")
    res, ends = _gauge_resultant(x, y, C, Y, yy, k, ki)
    require(all(e == 0 for e in res.v[1:]) and not (ends == 0), "GAUGE_FAIL", "resultant is not rational")
    f12 = list(F12)
    f12[0] += tamper_factor
    num = uprod([([1, 6, 4], 2), (f12, 1), (F13, 1)])
    den = (2 * d + 3) * (2 * d + 3) * ipow(d + 1, 3, ring.poly([1]))
    quotient = res.v[0] * den
    require(not any(quotient.e), "GAUGE_FAIL", "unexpected denominator")
    top = quotient.n[-1] * finv(Fraction(num[-1]))
    require(quotient.n == uscale(top, num), "GAUGE_FAIL", "resultant factorisation")
    lo, hi = Fraction(-3, 2), h
    require(sturm_count(F13, lo, hi) == 0 and sturm_count(F12, lo, hi) == 1, "GAUGE_FAIL", "root count")
    require(sturm_count(F12, Fraction(-114, 100), Fraction(-113, 100)) == 1, "GAUGE_FAIL", "root bracket")
    # (x - y)^2 is negative on that bracket, and z = (4 d^2 + 6 d + 1) b is nonzero
    dn = umul([-1, 2, 4], [-4, 3, 10, 4])
    want = ring.poly(dn) * (16 * d * (2 * d - 1) * (2 * d + 3) * (d + 1) * (d + 1)).inv()
    require(disc == want and 1 - s == h * b * ring.poly([1, 6, 4]), "GAUGE_FAIL", "discriminant")
    a0, a1 = Fraction(-114, 100), Fraction(-113, 100)
    for f in ([-1, 2, 4], [-4, 3, 10, 4], [0, 1], [-1, 2], [3, 2], [1, 1]):
        require(sturm_count(f, a0, a1) == 0 and ueval(f, a0) != 0, "GAUGE_FAIL", "sign change on the bracket")
    require(ueval(dn, a0) * a0 * (2 * a0 - 1) * (2 * a0 + 3) < 0, "GAUGE_FAIL", "discriminant sign")
    # quintic branch
    K = NumberField(QUINTIC)
    sv = K([0, 1])
    Cq = sv.inv() - 2
    yq = Cq * Cq - 1
    (Yq,) = quad_units([yq])
    half_s = Yq.lift(sv * h)
    res5, ends5 = _gauge_resultant(half_s, half_s, Cq, Yq, yq, Yq.lift(K([-1])), Yq.lift(K([-1])))
    require(res5.v[1] == 0 and not (ends5 == 0), "GAUGE_FAIL", "quintic resultant is not rational")
    require(res5.v[0] == K([Fraction(-c, 288) for c in QUARTIC]), "GAUGE_FAIL", "quintic resultant value")
    require(len(ugcd(QUARTIC, QUINTIC)) == 1, "GAUGE_FAIL", "quartic and quintic share a root")
    return {"curve_root_counts": {"f12": 1, "f13": 0}, "quintic_coprime": True}


# --- nonswap exclusions ---

REPEATED_QUARTIC: List[int] = [3, 4, -4, -4, 2]


def _block_test_matrix(D: Mat, Di: Mat, idx: List[int], lam: List[Poly]) -> Mat:
    """Rows: 3 diagonal and 6 off-diagonal entries. Columns: the 6 off-diagonal units in row-major order."""
    pairs = [(j, k) for j in range(3) for k in range(3) if j != k]
    t = [lam[j] for j in idx]
    return [[(1 if (j, k) == (p, q) else 0) * (t[j] - t[k]) * lam[p] - t[j] * D[j][p] * Di[q][k] * (lam[p] - lam[q])
             for p, q in pairs] for j, k in [(j, j) for j in range(3)] + pairs]


def _imaginary(p: Any) -> Poly:
    return Poly(p).square_rule(3, Poly(-1))


def verify_nonswap_exclusions(tamper_quartic: int = 0) -> Dict[str, Any]:
    """Minor identities for W^2 permuting the eigenlines of a, and the repeated-W quartic."""
    h, u, v, i = gen(0), gen(1), gen(2), gen(3)
    half, one = Fraction(1, 2), Poly(1)

    def imul(A: Mat, B: Mat) -> Mat:
        return [[_imaginary(e) for e in r] for r in mmul(A, B)]

    D = [[half * (h + i), half * (h - i), one], [half * (h - i), half * (h + i), one],
         [half * (1 - h * h), half * (1 - h * h), -h]]
    D2 = imul(D, D)
    require(all((D2[r][c] - (1 if (r, c) in ((0, 1), (1, 0), (2, 2)) else 0)).zero() for r in range(3) for c in range(3)),
            "BLOCK_MINOR_FAIL", "D^2 is not the transposition")
    Di = imul(D2, D)
    M = [[_imaginary(e) for e in r] for r in _block_test_matrix(D, Di, [1, 0, 2], [u, v, one])]

    def minor(A: Mat, rows: List[int], cols: List[int]) -> Poly:
        return _imaginary(det_laplace([[A[r][c] for c in cols] for r in rows]))

    base = u * v * (u - 1) * (u - v) * (u - v) * (v - 1)
    hh = h * h - 1
    first = half * base * u * u * v * (h * (u + v - 2) - i * (u - v))
    require((minor(M, [0, 1, 4, 5, 6], [0, 1, 2, 4, 5]) - first).zero(), "BLOCK_MINOR_FAIL", "transposition 01456")
    second = Fraction(1, 16) * base * hh * hh * hh * (h * (2 * u * v - u - v) + i * (u - v))
    require((minor(M, [0, 1, 3, 7, 8], [0, 1, 2, 3, 4]) - second).zero(), "BLOCK_MINOR_FAIL", "transposition 01378")
    # u v = 1, u = (h + i)/(h - i) = (h + i)^2/(h^2 + 1): homogenise by (h^2 + 1)^2
    n = h * h + 1
    up, vp = _imaginary((h + i) * (h + i)), _imaginary((h - i) * (h - i))

    def special(p: Poly) -> Poly:
        out = Poly(0)
        for a, pu in enumerate(p.split(1)):
            for b, puv in enumerate(pu.split(2)):
                require(a + b <= 2 or puv.zero(), "BLOCK_MINOR_FAIL", "degree in the eigenvalues")
                if not puv.zero():
                    out = out + puv * ipow(up, a, one) * ipow(vp, b, one) * ipow(n, 2 - a - b, one)
        return _imaginary(out)

    third = 256 * ipow(h, 3, one) * hh * hh * hh * ipow(n, 4, one) * (h - i)
    got = minor([[special(e) for e in r] for r in M], [0, 1, 3, 4, 5], [0, 1, 2, 3, 5])
    require((got - _imaginary(third)).zero(), "BLOCK_MINOR_FAIL", "transposition 01345")

    third_part = Fraction(1, 3)
    refl = [[2 * third_part - (1 if r == c else 0) for c in range(3)] for r in range(3)]
    D = [refl[2], refl[0], refl[1]]
    M = [[Poly(e) for e in r] for r in _block_test_matrix(D, mT(D), [1, 2, 0], [u, v, one])]
    require(mequal(mmul(D, mT(D)), meye(3)), "BLOCK_MINOR_FAIL", "three-cycle matrix is not orthogonal")
    ninth = Fraction(4, 81)
    fourth = -ninth * u * v * (u - 1) * (u - v) * (u - v) * (u * v - 1) * (2 * u * u - u - v)
    require((minor(M, [0, 1, 6, 7, 8], [0, 1, 2, 3, 4]) - fourth).zero(), "BLOCK_MINOR_FAIL", "three-cycle 01678")
    fifth = ninth * u * v * (u - 1) * (u - 1) * (u - v * v) * (v - 1) * (u - 2 * v * v + v)
    require((minor(M, [0, 1, 3, 5, 8], [0, 1, 2, 3, 4]) - fifth).zero(), "BLOCK_MINOR_FAIL", "three-cycle 01358")
    K = NumberField([1, 1, 1])
    w = K([0, 1])
    a = [[w * w, 0, 0], [0, w, 0], [0, 0, K([1])]]
    b = mchain([D, a, mT(D)])
    trace = mtrace(mchain([a, b, a, a, b, b]))
    require(trace == -1 and mtrace(a) == 0, "BLOCK_MINOR_FAIL", "three-cycle commutator trace")

    quartic = list(REPEATED_QUARTIC)
    quartic[0] += tamper_quartic
    j = [2, 0, -3, 1]
    one_minus = [-1, 1]
    cube = usub(uprod([(one_minus, 3)]), uscale(3, one_minus))
    lhs = usub(uadd(uadd([1], umul(j, j)), umul(j, cube)), [0, 0, 1])
    require(lhs == umul(umul([-3, 1], [-1, 1]), quartic), "REPEATED_W_FAIL", "trace identity")
    require(sturm_count(quartic, Fraction(-1), Fraction(1)) == 0 and ueval(quartic, Fraction(-1)) > 0,
            "REPEATED_W_FAIL", "quartic has a root on [-1, 1]")
    return {"minor_identities": 5, "three_cycle_trace": -1, "quartic_roots_in_unit_interval": 0}


def _proportional(p: Poly, q: Poly) -> bool:
    if p.t.keys() != q.t.keys() or p.zero():
        return False
    k = next(iter(p.t))
    return all(p.t[i] * q.t[k] == q.t[i] * p.t[k] for i in p.t)


# --- integer dyadic interval arithmetic: [lo, hi] stands for [lo, hi]/2^PREC, always rounded outward ---

PREC = 320
ONE_FX = 1 << PREC


class Iv:
    __slots__ = ("lo", "hi")

    def __init__(self, lo: int, hi: int) -> None:
        self.lo = lo
        self.hi = hi

    def __add__(self, o: Any) -> "Iv":
        if type(o) is int:
            return Iv(self.lo + (o << PREC), self.hi + (o << PREC))
        return Iv(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self) -> "Iv":
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o: Any) -> "Iv":
        return self + (-o)

    def __rsub__(self, o: Any) -> "Iv":
        return (-self) + o

    def __mul__(self, o: Any) -> "Iv":
        if type(o) is int:
            return Iv(self.lo * o, self.hi * o) if o >= 0 else Iv(self.hi * o, self.lo * o)
        c = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Iv(min(c) >> PREC, -((-max(c)) >> PREC))

    __rmul__ = __mul__

    def inv(self) -> "Iv":
        require(self.lo > 0 or self.hi < 0, "INTERVAL_DIVISION_FAIL", "divisor contains zero")
        top = 1 << (2 * PREC)
        return Iv(top // self.hi, -((-top) // self.lo))

    def sqrt(self) -> "Iv":
        require(self.lo > 0, "INTERVAL_SQRT_FAIL", "radicand is not positive")
        return Iv(isqrt_floor(self.lo << PREC), isqrt_floor(self.hi << PREC) + 1)

    def mag(self) -> int:
        return max(abs(self.lo), abs(self.hi))

    def mig(self) -> int:
        return 0 if self.lo <= 0 <= self.hi else min(abs(self.lo), abs(self.hi))

    def mid(self) -> int:
        return (self.lo + self.hi) >> 1


def iv_ratio(n: int, d: int) -> Iv:
    """Enclosure of n/d for d > 0."""
    return Iv((n << PREC) // d, -((-(n << PREC)) // d))


def iv_cos_sin(x: Iv) -> Tuple[Iv, Iv]:
    """Taylor sums at the midpoint, a tail bound, and the Lipschitz constant 1 for the radius."""
    m = x.mid()
    rad = max(x.hi - m, m - x.lo)
    require(m.bit_length() <= PREC + 2, "INTERVAL_TRIG_FAIL", "argument is not below 4 in size")
    point = Iv(m, m)
    term = Iv(ONE_FX, ONE_FX)
    sums = [Iv(0, 0), Iv(0, 0)]
    n = 0
    while n < 16 or term.mag() > 1:
        sums[n % 2] = sums[n % 2] + (term if n % 4 < 2 else -term)
        n += 1
        term = term * point
        term = Iv(term.lo // n, -((-term.hi) // n))
        require(n < 400, "INTERVAL_TRIG_FAIL", "series did not settle")
    # for n >= 16 and |x| < 4 each further term is at most a quarter of the one before
    pad = 2 * term.mag() + 1 + rad
    return Iv(sums[0].lo - pad, sums[0].hi + pad), Iv(sums[1].lo - pad, sums[1].hi + pad)


class Cx:
    """Complex interval."""

    __slots__ = ("re", "im")

    def __init__(self, re: Iv, im: Iv) -> None:
        self.re = re
        self.im = im

    def __add__(self, o: "Cx") -> "Cx":
        return Cx(self.re + o.re, self.im + o.im)

    def __sub__(self, o: "Cx") -> "Cx":
        return Cx(self.re - o.re, self.im - o.im)

    def __neg__(self) -> "Cx":
        return Cx(-self.re, -self.im)

    def __mul__(self, o: "Cx") -> "Cx":
        return Cx(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    def conj(self) -> "Cx":
        return Cx(self.re, -self.im)


def cx_int(n: int) -> Cx:
    return Cx(Iv(n << PREC, n << PREC), Iv(0, 0))


class Dual:
    """Value and gradient, both complex intervals. A gradient entry None is an exact zero."""

    __slots__ = ("v", "d")

    def __init__(self, v: Cx, d: List[Optional[Cx]]) -> None:
        self.v = v
        self.d = d

    def __add__(self, o: "Dual") -> "Dual":
        return Dual(self.v + o.v, [b if a is None else (a if b is None else a + b) for a, b in zip(self.d, o.d)])

    def __neg__(self) -> "Dual":
        return Dual(-self.v, [None if a is None else -a for a in self.d])

    def __sub__(self, o: "Dual") -> "Dual":
        return self + (-o)

    def __mul__(self, o: "Dual") -> "Dual":
        out: List[Optional[Cx]] = []
        for a, b in zip(self.d, o.d):
            p = None if a is None else a * o.v
            q = None if b is None else self.v * b
            out.append(q if p is None else (p if q is None else p + q))
        return Dual(self.v * o.v, out)

    def conj(self) -> "Dual":
        return Dual(self.v.conj(), [None if a is None else a.conj() for a in self.d])

    def chain(self, v: Cx, slope: Cx) -> "Dual":
        return Dual(v, [None if a is None else a * slope for a in self.d])


UNKNOWNS = 5


def dual_int(n: int) -> Dual:
    return Dual(cx_int(n), [None] * UNKNOWNS)


def real_chain(x: Dual, value: Iv, slope: Iv) -> Dual:
    zero = Iv(0, 0)
    return x.chain(Cx(value, zero), Cx(slope, zero))


def dual_sqrt(x: Dual) -> Dual:
    r = x.v.re.sqrt()
    return real_chain(x, r, (2 * r).inv())


def dual_inv_sqrt(x: Dual) -> Dual:
    i = x.v.re.sqrt().inv()
    cube = i * i * i
    return real_chain(x, i, -Iv(cube.lo >> 1, (cube.hi + 1) >> 1))


def dual_phase(x: Dual) -> Dual:
    """e^{i x} for a real variable x."""
    c, s = iv_cos_sin(x.v.re)
    return x.chain(Cx(c, s), Cx(-s, c))


def _dual_dagger(A: Mat) -> Mat:
    return [[A[c][r].conj() for c in range(3)] for r in range(3)]


def index_five_gate(box: List[Iv]) -> Dict[str, Any]:
    """The swap gate with parameters (theta, x, y, p, q), with first derivatives."""
    var = []
    for i, b in enumerate(box):
        grad: List[Optional[Cx]] = [None] * UNKNOWNS
        grad[i] = cx_int(1)
        var.append(Dual(Cx(b, Iv(0, 0)), grad))
    th, x, y, p, q = var
    one, zero = dual_int(1), dual_int(0)
    z = one - x - y
    w = [dual_sqrt(x), dual_sqrt(y), dual_sqrt(z)]
    W = [[dual_int(2) * w[r] * w[c] - (one if r == c else zero) for c in range(3)] for r in range(3)]
    e = dual_phase(th)
    lam = [e, e.conj(), one]
    a = [[lam[r] if r == c else zero for c in range(3)] for r in range(3)]
    b = mchain([W, a, W])
    g = mchain([a, b, _dual_dagger(a), _dual_dagger(b)])
    frame = []
    for i in range(3):
        o = [lam[j] for j in range(3) if j != i]
        E = mmul([[g[r][c] - o[0] if r == c else g[r][c] for c in range(3)] for r in range(3)],
                 [[g[r][c] - o[1] if r == c else g[r][c] for c in range(3)] for r in range(3)])
        v = [E[r][i] for r in range(3)]
        k = dual_inv_sqrt(v[0] * v[0].conj() + v[1] * v[1].conj() + v[2] * v[2].conj())
        frame.append([k * e for e in v])
    ph = [dual_phase(p), dual_phase(q)]
    ph.append(ph[0].conj() * ph[1].conj())
    P = [[ph[i] * frame[i][j].conj() for j in range(3)] for i in range(3)]
    Q = mmul(W, P)
    ba = mmul(b, a)
    words = [(1, mchain([ba, _dual_dagger(b), P])), (1, mmul(ba, Q)), (-1, mmul(ba, P)), (-1, mmul(b, Q))]
    return {"a": a, "b": b, "g": g, "words": words}


def index_five_system(box: List[Iv]) -> Tuple[List[Iv], List[List[Iv]], List[Mat], Dict[str, Any]]:
    """Equations tr g - tr a = 0 and tr S^k = 0 for k = 1..4, their Jacobian, and the powers of S."""
    gate = index_five_gate(box)
    zero = Iv(0, 0)
    S: Mat = [[None] * 9 for _ in range(9)]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for m in range(3):
                    acc: Any = None
                    for eps, M in gate["words"]:
                        t = M[i][k] * M[j][m].conj()
                        t = t if eps > 0 else -t
                        acc = t if acc is None else acc + t
                    S[3 * i + j][3 * k + m] = acc
    V = [[e.v for e in r] for r in S]
    powers = [V]
    for _ in range(3):
        powers.append(mmul(powers[-1], V))
    diff = mtrace(gate["g"]) - mtrace(gate["a"])
    values = [diff.v.re] + [mtrace(P).re for P in powers]
    jac = [[zero if d is None else d.re for d in diff.d]]
    left = [[[cx_int(1 if r == c else 0) for c in range(9)] for r in range(9)]] + powers[:3]
    for k in range(1, 5):
        L = left[k - 1]
        row = []
        for n in range(UNKNOWNS):
            tot = zero
            for r in range(9):
                for c in range(9):
                    d = S[c][r].d[n]
                    if d is not None and not (k == 1 and r != c):
                        tot = tot + L[r][c].re * d.re - L[r][c].im * d.im
            row.append(k * tot)
        jac.append(row)
    return values, jac, powers, gate


INDEX_FIVE_CENTRE: List[int] = [
    16781655011384517890647581236753109451892991911968,
    5189456605831789566857557224121879875782012294682,
    3503907097970835392216734864122002406944444566447,
    -27513609798745303807958450749005009110887197234391,
    -18380721387438914626564066541095149532936497590310,
]
CENTRE_SCALE = ipow(10, 49)
RADIUS_DENOMINATOR = ipow(10, 45)


def verify_index_five_certificate(shift: int = 0, contraction_exponent: int = 10) -> Dict[str, Any]:
    """Krawczyk inclusion for a closed irreducible swap gate with tr S^k = 0 for k = 1..4 and S^4 != 0."""
    centre = [iv_ratio(c, CENTRE_SCALE).mid() for c in INDEX_FIVE_CENTRE]
    centre[0] += iv_ratio(shift, 1000).mid()
    rad = (ONE_FX // RADIUS_DENOMINATOR) + 1
    values, jac, _, _ = index_five_system([Iv(c, c) for c in centre])
    approx = minv([[Fraction(e.mid(), ONE_FX) for e in row] for row in jac])
    Cm = [[iv_ratio(e.numerator, e.denominator).mid() for e in row] for row in approx]
    box = [Iv(c - rad, c + rad) for c in centre]
    _, jbox, powers, gate = index_five_system(box)

    def dotp(row: List[int], col: List[Iv]) -> Iv:
        acc = Iv(0, 0)
        for r, c in zip(row, col):
            acc = acc + Iv(r, r) * c
        return acc

    norm = travel = 0
    for i in range(UNKNOWNS):
        defect = [(1 if i == j else 0) - dotp(Cm[i], [jbox[r][j] for r in range(UNKNOWNS)]) for j in range(UNKNOWNS)]
        total = sum(e.mag() for e in defect)
        step = dotp(Cm[i], values).mag()
        norm, travel = max(norm, total), max(travel, step)
        require(step + -((-total * rad) >> PREC) < rad, "KRAWCZYK_INCLUSION_FAIL", f"component {i}")
    require(norm * ipow(10, contraction_exponent) < ONE_FX, "KRAWCZYK_CONTRACTION_FAIL", "contraction factor is too large")
    x, y = box[1], box[2]
    require(x.lo > 0 and y.lo > 0 and (1 - x - y).lo > 0, "KRAWCZYK_IRREDUCIBLE_FAIL", "a weight is not positive")
    require(box[0].lo > 0 and box[0].hi < 3 * ONE_FX, "KRAWCZYK_IRREDUCIBLE_FAIL", "angle leaves (0, 3)")
    off = [gate["b"][r][c].v for r in range(3) for c in range(3) if r != c]
    require(all(20 * max(e.re.mig(), e.im.mig()) > ONE_FX for e in off), "KRAWCZYK_IRREDUCIBLE_FAIL", "off-diagonal entry")
    top = max(max(e.re.mig(), e.im.mig()) for row in powers[3] for e in row)
    require(top > 3 * ONE_FX, "KRAWCZYK_POWER_FAIL", "no entry of S^4 exceeds 3")
    exponent = 0
    while norm * ipow(10, exponent + 1) < ONE_FX:
        exponent += 1
    return {"contraction_below_ten_to_minus": exponent, "s4_entry_lower_bound_thousandths": (top * 1000) >> PREC,
            "radius_ten_to_minus": 45, "unknowns": UNKNOWNS}


def verify_contracting_perturbation(half_angle_denominator: int = 1000, squarings: int = 5) -> Dict[str, Any]:
    """Real irreducible gate with half-angle cosine c = 1/1000 next to the half-turn witness: ||S^32||_F < 1.

    The angle between the axes solves the exact SU(2) closure equation 2 (1 - c)(1 + c)^2 (1 - d^2) = 1.
    A real rotation group with two distinct non-orthogonal axes and no half-turn acts irreducibly on C^3."""
    zero, one = Iv(0, 0), Iv(ONE_FX, ONE_FX)
    c = iv_ratio(1, half_angle_denominator)
    s = (1 - c * c).sqrt()
    d = (1 - (2 * (1 - c) * (1 + c) * (1 + c)).inv()).sqrt()
    root = (2 + iv_ratio(2, 1).sqrt()).sqrt()
    co = root * iv_ratio(1, 2)
    si = (1 - co * co).sqrt()
    axes = [[one, zero, zero], [d, (1 - d * d).sqrt(), zero]]

    def rotation(n: List[Iv]) -> Mat:
        u = [s * t for t in n]
        M = [[2 * u[i] * u[j] + (2 * c * c - 1 if i == j else zero) for j in range(3)] for i in range(3)]
        for i, j, k, e in ((2, 1, 0, 1), (1, 2, 0, -1), (0, 2, 1, 1), (2, 0, 1, -1), (1, 0, 2, 1), (0, 1, 2, -1)):
            M[i][j] = M[i][j] + e * 2 * (c * u[k])
        return M

    a, b = rotation(axes[0]), rotation(axes[1])
    g = mchain([a, b, mT(a), mT(b)])
    k = (4 * c * s).inv()
    z = [(g[2][1] - g[1][2]) * k, (g[0][2] - g[2][0]) * k, (g[1][0] - g[0][1]) * k]
    e = [(one if i == 0 else zero) - z[0] * z[i] for i in range(3)]
    norm = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt().inv()
    e = [t * norm for t in e]
    F = mcol([e, cross(z, e), z])
    R = [[-si, -co, zero], [co, -si, zero], [zero, zero, one]]
    e3 = [zero, zero, one]
    gauges = [mchain([mcol([e3, cross(v, e3), v]), R, mT(F)]) for v in axes]
    width = 0
    for M, t in zip(gauges, (a, b)):
        diff = msub(mchain([M, g, mT(M)]), t)
        for row in diff:
            for x in row:
                require(x.lo <= 0 <= x.hi, "PERTURBATION_CLOSURE_FAIL", "gate does not close")
                width = max(width, x.hi - x.lo)
    require(width * ipow(10, 80) < ONE_FX, "PERTURBATION_CLOSURE_FAIL", "enclosure is too wide")
    P, Q = gauges
    ba = mmul(b, a)
    S: Any = None
    for eps, M in ((1, mchain([ba, mT(b), P])), (-1, mmul(ba, P)), (1, mmul(ba, Q)), (-1, mmul(b, Q))):
        K = [[eps * (M[i][k] * M[j][m]) for k in range(3) for m in range(3)] for i in range(3) for j in range(3)]
        S = K if S is None else madd(S, K)
    for _ in range(squarings):
        S = mmul(S, S)
    total = zero
    for row in S:
        for x in row:
            total = total + Iv(0, -((-x.mag() * x.mag()) >> PREC))
    require(total.hi < ONE_FX, "PERTURBATION_NORM_FAIL", "Frobenius norm is not below one")
    exponent = 0
    while total.hi * ipow(10, 2 * exponent + 2) < ONE_FX:
        exponent += 1
    return {"half_angle_cosine": [1, half_angle_denominator], "power": 1 << squarings, "norm_below_ten_to_minus": exponent}


def run_suite4() -> Dict[str, Any]:
    return {
        "half_turn_depth": verify_half_turn_depth(),
        "contracting_perturbation": verify_contracting_perturbation(),
        "rank_witnesses": {
            "swap_rational": verify_rank_witness("swap_rational", rational_swap_data(), True, 4, True),
            "sixty_degree": verify_rank_witness("sixty_degree", sixty_degree_data(), True, 5, False),
            "order_three_control": verify_rank_witness("order_three_control", order_three_data(), False, 4, False),
        },
        "rank_two_square": verify_rank_two_square(),
        "swap_rank_locus": verify_swap_rank_locus(),
        "zero_coordinates": verify_zero_coordinates(),
        "gauge_elimination": verify_gauge_elimination(),
        "nonswap_exclusions": verify_nonswap_exclusions(),
        "index_five_certificate": verify_index_five_certificate(),
    }


# ---------------------------------------------------------------------------
# 6. Balanced counterfactual frames
# ---------------------------------------------------------------------------

EXPECTED_EVAL_FRAME_COUNT = 24
FRAME_MODES = ("none", "decoy", "basis_change", "transpose", "scaling_17_13")
EQUIVARIANCES = ["basis_change", "transpose", "scaling_17_13"]
SCHUR_FORMS_PER_FRAME = 4

# (sign of d, c, does a contracting gauge pair exist at this c)
SCHUR_FRAMES: List[Tuple[int, Fraction, bool]] = [
    (1, Fraction(-19, 50), True), (1, Fraction(-3, 10), True), (1, Fraction(21, 25), True),
    (-1, Fraction(-7, 20), True), (-1, Fraction(-3, 10), True), (-1, Fraction(3, 5), True),
    (1, Fraction(-39, 100), False), (1, Fraction(-2, 5), False), (1, Fraction(17, 20), False),
    (-1, Fraction(-9, 25), False), (-1, Fraction(16, 25), False), (-1, Fraction(7, 10), False),
]


def _iv_fraction(x: Fraction) -> Iv:
    return iv_ratio(x.numerator, x.denominator)


def schur_frame(branch: int, c: Fraction, mode: str = "none", live: bool = True) -> Tuple[bool, Dict[str, Any]]:
    """Sign test of the active diagonal form at D = det S = 1 and D = -1, both cosine signs.

    At D = eps the Schur triangle collapses onto a segment with the vertex (3 eps, 3). The form
    |adj(M)(vertex - base)|^2 - det(M)^2 is negative exactly when that vertex lies inside the ellipse of
    (tr S, e2 S). On these frames the test agrees with the global intervals of Theorem H2.1."""
    require(mode in FRAME_MODES, "UNKNOWN_FRAME_MODE", mode)
    s2 = 1 - c * c
    s = _iv_fraction(s2).sqrt()
    w = 2 * (1 - c) * (1 + c) * (1 + c)
    require(w > 1, "FRAME_WINDOW_FAIL", "c is outside the closure window")
    d = _iv_fraction(1 - finv(w)).sqrt() * branch
    q = ((1 - d) * iv_ratio(1, 2)).sqrt()
    C, f, m = _iv_fraction(c), 1 + c, c - 1
    fi = _iv_fraction(finv(f))
    k = m * (2 * c + 1) * f
    tc = q * s * (_iv_fraction(2 * c * (2 * c * c + c - 2)) + 2 * _iv_fraction(k) * d) * fi
    tk = q * s * (_iv_fraction(2 * c * (c + 2)) + 2 * _iv_fraction(m * f) * d) * fi
    ts = q * (1 + d) * _iv_fraction(-2 * m * f)
    ec = 8 * (q * s * (_iv_fraction(2 * c * c * c + c * c - c - 1) + _iv_fraction(k) * d) * fi)
    ek = -8 * (q * s * (_iv_fraction(c * c - c - 1) + _iv_fraction(m * f) * d) * fi)
    es = -8 * (q * (1 + d) * _iv_fraction(c * m))
    e0 = s * (_iv_fraction(2 * c * c * (2 * c + 3)) + 2 * _iv_fraction(k) * d) * fi * fi
    signs: List[int] = []
    rows: List[List[int]] = []
    for eps in (1, -1):
        y = _iv_fraction(eps * f * finv(8 * c)) * s.inv()
        x0 = (1 - y * y).sqrt()
        for x in (x0, -x0):
            # u = t - delta: cos u = x cos t + y sin t, sin u = x sin t - y cos t
            M = [[tc + tk * x + ts * y, ts * _iv_fraction(2 * c + 1) - ts * x + tk * y],
                 [ec + ek * x + es * y, es * _iv_fraction(2 * c + 1) - es * x + ek * y]]
            v = [3 * eps - 4 * C * fi, 3 - e0 * y]
            if mode == "decoy":
                v = [Iv(0, 0), Iv(0, 0)]                      # wrong target: the centre of the ellipse
            if mode == "basis_change":                          # rotate the common gauge by the angle of (3 + 4 i)/5
                r = [[iv_ratio(3, 5), iv_ratio(-4, 5)], [iv_ratio(4, 5), iv_ratio(3, 5)]]
                M = mmul(M, r)
            if mode == "transpose":                             # exchange the two invariants
                M, v = [M[1], M[0]], [v[1], v[0]]
            if mode == "scaling_17_13":
                M = [[iv_ratio(17, 13) * e for e in row] for row in M]
                v = [iv_ratio(17, 13) * e for e in v]
            det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
            p0, p1 = M[1][1] * v[0] - M[0][1] * v[1], M[0][0] * v[1] - M[1][0] * v[0]
            form = p0 * p0 + p1 * p1 - det * det
            if live:
                LIVE["schur_forms"] += 1
            require(form.lo > 0 or form.hi < 0, "FRAME_SIGN_FAIL", "form sign is not decided")
            signs.append(1 if form.lo > 0 else -1)
            rows.append([(e.mid() * 1000000) >> PREC for e in (M[0][0], M[0][1], M[1][0], v[0], v[1])])
    return min(signs) < 0, {"signs": signs, "rows": rows}


# (tag, rank target, truth value)
RANK_FRAMES: List[Tuple[str, int, bool]] = [
    ("swap_core", 4, True), ("sixty_core", 5, True), ("half_turn_s4", 9, True),
    ("order_three_core", 4, True), ("rank_two_square", 2, True), ("swap_commutant", 8, True),
    ("swap_core", 3, False), ("sixty_core", 4, False), ("half_turn_s3", 0, False),
    ("order_three_core", 5, False), ("rank_two_square", 3, False), ("swap_commutant", 7, False),
]


def build_rank_matrices() -> Dict[str, Mat]:
    """The exact matrices behind the rank frames. No matrix is a fixed point of a frame transform.

    `half_turn_s4` is the block matrix [[I, S^2], [S^2, 0]], of rank 9 + rank S^4. The plain S^4 is zero, so every
    linear transform would act on it as the identity. The columns of `order_three_core` carry the weights 1 to 9,
    which keeps the rank and breaks the symmetry of that matrix."""
    out: Dict[str, Mat] = {}
    for name, data in (("swap", rational_swap_data()), ("sixty", sixty_degree_data()), ("order_three", order_three_data())):
        _, ta, tb, aw = core_operator(data[0], data[1])
        out[name + "_core"] = msub(ta, mmul(tb, aw))
        if name == "swap":
            out["swap_commutant"] = madd(ta, tb)
    out["order_three_core"] = [[e * (c + 1) for c, e in enumerate(r)] for r in out["order_three_core"]]
    a, b, P, Q, _ = build_half_turn_gate()
    S = gate_operator(a, b, P, Q)
    S2 = mmul(S, S)
    one = half_turn_field()[0]
    zero = one * 0
    out["half_turn_s3"] = mmul(S2, S)
    out["half_turn_s4"] = [[one if r == c else zero for c in range(9)] + S2[r] for r in range(9)]
    out["half_turn_s4"] = out["half_turn_s4"] + [S2[r] + [zero] * 9 for r in range(9)]
    R = rank_two_square_gate()
    out["rank_two_square"] = mmul(R, R)
    return out


def rank_frame(matrices: Dict[str, Mat], tag: str, target: int, mode: str = "none", live: bool = True) -> Tuple[bool, Dict[str, Any]]:
    """Decide rank == target by exact elimination. The decoy adds the identity to the matrix."""
    require(mode in FRAME_MODES, "UNKNOWN_FRAME_MODE", mode)
    M = matrices[tag]
    n = len(M)
    if mode == "decoy":
        M = madd(M, meye(n))
    if mode == "basis_change":
        M = [[M[n - 1 - r][n - 1 - c] for c in range(n)] for r in range(n)]
    if mode == "transpose":
        M = mT(M)
    if mode == "scaling_17_13":
        M = mscale(Fraction(17, 13), M)
    rank = exact_rank(M) if live else target
    return rank == target, {"rank": rank, "matrix": M}


def evaluate_frames(matrices: Dict[str, Mat], mode: str, live: bool = True, identity_on: str = "") -> Tuple[int, int, int, List[Any]]:
    """Hits on both slices, the frame count and the evaluated data of every frame. The live counters must move on
    every single frame. `identity_on` names slices whose transform is replaced by the identity, for fault tests."""
    hits = [0, 0]
    count = 0
    data: List[Any] = []
    schur_mode = "none" if "schur" in identity_on else mode
    rank_mode = "none" if "rank" in identity_on else mode
    for branch, c, truth in SCHUR_FRAMES:
        before = LIVE["schur_forms"]
        answer, trace = schur_frame(branch, c, schur_mode, live)
        require(LIVE["schur_forms"] - before == SCHUR_FORMS_PER_FRAME, "FRAME_HOLLOW", f"{mode}: cached Schur answer at {c}")
        require(len(trace["signs"]) == SCHUR_FORMS_PER_FRAME, "FRAME_HOLLOW", "missing form signs")
        hits[0] += 1 if answer == truth else 0
        count += 1
        data.append(trace["rows"])
    for tag, target, truth in RANK_FRAMES:
        before = LIVE["exact_rank"]
        answer, trace = rank_frame(matrices, tag, target, rank_mode, live)
        require(LIVE["exact_rank"] - before == 1, "FRAME_HOLLOW", f"{mode}: cached rank answer on {tag}")
        hits[1] += 1 if answer == truth else 0
        count += 1
        data.append(trace["matrix"])
    return hits[0], hits[1], count, data


def equivariance_arm(matrices: Dict[str, Mat], base: List[Any], arm: str, identity_on: str = "") -> Tuple[Fraction, List[int]]:
    """Score of one perturbation arm, and the number of stalled frames on each slice.

    A frame is stalled when the transform leaves its evaluated data equal to the unperturbed data, so the arm
    acted there as the identity. One stalled frame sets the score of the whole arm to zero. The vendored grader
    sees scores only, and this is how it learns that a perturbation did nothing."""
    require(arm in EQUIVARIANCES, "UNKNOWN_FRAME_MODE", arm)
    h1, h2, count, moved = evaluate_frames(matrices, arm, True, identity_on)
    require(count == EXPECTED_EVAL_FRAME_COUNT and len(base) == count and len(moved) == count, "FRAME_BALANCE_FAIL", "frame count")
    n = len(SCHUR_FRAMES)
    stalled = [
        sum(1 for x, y in zip(base[:n], moved[:n]) if any(p == q for p, q in zip(x, y))),
        sum(1 for x, y in zip(base[n:], moved[n:]) if mequal(x, y)),
    ]
    return Fraction(0) if any(stalled) else Fraction(h1 + h2, count), stalled


def suite_checks(results: Dict[str, Any]) -> List[bool]:
    """Six headline facts read from the live suite results."""
    s1, s2, s3, s4 = [results[k] for k in ("suite1_su2", "suite2_bound", "suite3_finite_groups", "suite4_refresh_depth")]
    return [
        s1["nilpotent_locus"]["nilpotent_gates_total"] == 12 and s1["phase_cover"]["unresolved"] == 0,
        s2["universal_bound"]["strict_lower_bound"] == "1038449/1000000",
        s3["A5"]["total_gates"] == 7080 and s3["PSL27"]["total_gates"] == 27552,
        s4["half_turn_depth"]["minimum_index"] == 4,
        s4["rank_two_square"]["rank_S_squared"] == 2,
        s4["index_five_certificate"]["contraction_below_ten_to_minus"] >= 10,
    ]


# ---------------------------------------------------------------------------
# 7. Vendored counterfactual harness and shipped verdict
# ---------------------------------------------------------------------------

PINNED_VENDOR_SHA256: Dict[str, str] = {
    "LICENSE": "08170992e0525ef66b8f9135cc81427ca0b667ef0ebb0f5ed34f40c31a36baf8",
    "__init__.py": "2595cdbd941fa1d191ee408e3d1a85e3c1916f6dc08dd6f894b22b9a0621dbb1",
    "__main__.py": "02b98e10eb345412a62def3e9b692e7f9a5f7079005effec5a3db986ec359e80",
    "atif.py": "1ed7386066b97f5e9137e5a5c0bb073a75501dd6a8e3e35ef787303735bf64b0",
    "cli.py": "7facbedfaaf050adfc26129c6268b046e8e275eca8d79ec8a1de047b70eaed5d",
    "core.py": "4180e2d0267758d22a83051a373b785301ee77bf2fc3257d3facc8a05e45cb8a",
    "gates.py": "d80f751180467fa43bb89ee1080bf32c1f3198518365894905f0d67e28bf011d",
    "perturb.py": "ea345c7cc5b16719ea3a7470338837628a5e7f47f495127bb8523c63ec1d3604",
    "prereq_dag.py": "af7e21443e2cc61d67271412d86a58e415d3f4695e84e37a929a6b27444b5bcd",
    "py.typed": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "sandbox.py": "20872ac1261791eaa412466b9e80b46da4608bf46b1d1c4f946d568a43f1fbfb",
    "selftest.py": "b8ed24f13f413e733971c776adba28dffe84902250488cf65973af8bf7f5b18a",
}

HARD_ONE = "1.000000000000"
HARD_ZERO = "0.000000000000"


def sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_regular(study_dir: Path, rel: str, kind: str) -> bytes:
    path = study_dir
    for part in rel.split("/"):
        path = path.joinpath(part)
        require(not path.is_symlink(), kind, f"symlink on the way to {rel}")
    require(path.is_file(), kind, f"{rel} missing")
    return path.read_bytes()


def verify_vendored_harness_digests(study_dir: Path, override: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Exact 12/12 file set of the vendored harness, no symlink, pinned digests."""
    kind = "VENDOR_DIGEST_MISMATCH"
    root = study_dir.joinpath("vendor")
    require(root.is_dir() and not root.is_symlink(), kind, "vendor directory")
    require([p.name for p in root.iterdir()] == ["counterfactual_harness"], kind, "vendor contents")
    package = root.joinpath("counterfactual_harness")
    require(package.is_dir() and not package.is_symlink(), kind, "package directory")
    require(sorted(p.name for p in package.iterdir()) == sorted(PINNED_VENDOR_SHA256), kind, "file set")
    seen: Dict[str, str] = {}
    for name in sorted(PINNED_VENDOR_SHA256):
        digest = sha256_hex(read_regular(study_dir, "vendor/counterfactual_harness/" + name, kind))
        if override is not None and name in override:
            digest = override[name]
        require(digest == PINNED_VENDOR_SHA256[name], kind, name)
        seen[name] = digest
    return seen


def enable_vendored_harness(study_dir: Path) -> None:
    verify_vendored_harness_digests(study_dir)
    root = str(study_dir.joinpath("vendor"))
    if root not in sys.path:
        sys.path.insert(0, root)


def require_hard_zero(graded: Any) -> Dict[str, Any]:
    """Canonical score strings: exactly one when every gate passed, exactly zero otherwise."""
    kind = "GATE_HARD_ZERO_REQUIRED"
    require(type(graded) is dict, kind, "graded result must be a dict")
    flag, score = graded.get("all_gates_passed"), graded.get("final_score")
    require(type(flag) is bool and type(score) is str, kind, "missing or mistyped verdict fields")
    require(score == (HARD_ONE if flag else HARD_ZERO), kind, f"score {score!r} with all_gates_passed={flag}")
    return {"all_gates_passed": flag, "final_score": score}


GATE_ERRORS: Dict[str, str] = {
    "decoy_collapse": "GATE_DECOY_FAIL",
    "equivariance": "GATE_EQUIV_DROP_FAIL",
    "positive_control": "GATE_POS_CONTROL_FAIL",
    "frame_parity": "GATE_FRAME_PARITY_FAIL",
}


def upstream_grade(study_dir: Path, raw: bytes) -> Dict[str, Any]:
    """The vendored `grade_verdict` on verdict bytes, in memory. Returns its report unchanged."""
    enable_vendored_harness(study_dir)
    import counterfactual_harness

    try:
        graded = counterfactual_harness.grade_verdict(counterfactual_harness.parse_strict_json(raw, exact=True))
    except Exception as exc:
        text = str(exc)
        kind = "GATE_EQUIV_VACUOUS" if "vacuous" in text.lower() else "CF_HARNESS_ERROR"
        raise VerificationError(kind, text) from None
    require_hard_zero(graded)
    return graded


def grade_verdict_bytes(study_dir: Path, raw: bytes) -> Dict[str, Any]:
    """Run the vendored grader on verdict bytes and raise a typed error on any failed gate."""
    graded = upstream_grade(study_dir, raw)
    gates = graded.get("gates")
    require(type(gates) is dict and set(gates) == set(GATE_ERRORS), "CF_GATE_FAIL", "gate set")
    failed = [g for g in sorted(gates) if gates[g].get("passed") is not True]
    if failed == ["equivariance"] and "vacuous" in str(gates["equivariance"]).lower():
        raise VerificationError("GATE_EQUIV_VACUOUS", "allowed drop makes the gate vacuous")
    if len(failed) == 1:
        raise VerificationError(GATE_ERRORS[failed[0]], f"{failed[0]} failed")
    require(not failed and graded["all_gates_passed"] is True, "CF_GATE_FAIL", f"failed gates {failed}")
    graded["verdict_sha256"] = sha256_hex(raw)
    graded["harness_source"] = "Foundation-0/counterfactual-harness (vendored, 12/12 digest-pinned)"
    return graded


def grade_arm(study_dir: Path, matrices: Dict[str, Mat], base: List[Any], verdict: Dict[str, Any], arm: str,
              identity_on: str = "") -> Dict[str, Any]:
    """Evaluate one arm live, put its score into the verdict and run the vendored grader on the result.

    With a stalled frame the grader itself must return the hard zero, with this arm as the only violation."""
    score, stalled = equivariance_arm(matrices, base, arm, identity_on)
    doc = copy.deepcopy(verdict)
    doc["gates"]["equivariance"]["perturbed_scores"][arm] = str(score)
    raw = canonical_json(doc)
    graded = upstream_grade(study_dir, raw)
    if any(stalled):
        kind = "IDENTITY_NOT_ZEROED"
        require(score == 0 and graded["final_score"] == HARD_ZERO and graded["all_gates_passed"] is False, kind, f"{arm}: {graded}")
        require(graded["gates"]["equivariance"]["detail"] == "violated by: " + arm, kind, f"{arm}: violation detail")
        require([g for g in graded["gates"] if graded["gates"][g]["passed"] is not True] == ["equivariance"], kind, f"{arm}: gates")
    return {"arm": arm, "score": str(score), "stalled": stalled, "final_score": graded["final_score"], "raw": raw}


def require_moving_arm(study_dir: Path, outcome: Dict[str, Any]) -> Dict[str, Any]:
    """Refuse an arm that acted as the identity. A single stalled slice is named, then every gate must pass."""
    schur, rank = outcome["stalled"]
    require(not (schur and not rank), "EQUIV_SCHUR_INSENSITIVE", f"{outcome['arm']} leaves {schur} Schur frames unchanged")
    require(not (rank and not schur), "EQUIV_RANK_INSENSITIVE", f"{outcome['arm']} leaves {rank} rank frames unchanged")
    return grade_verdict_bytes(study_dir, outcome["raw"])


def canonical_json(doc: Any) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")


def build_verdict(matrices: Dict[str, Mat], results: Dict[str, Any]) -> Dict[str, Any]:
    """Exact counterfactual verdict over 24 distinct frames, 12 true and 12 false."""
    keys = {(b, c) for b, c, _ in SCHUR_FRAMES}, {(t, r) for t, r, _ in RANK_FRAMES}
    truths = [f[2] for f in SCHUR_FRAMES] + [f[2] for f in RANK_FRAMES]
    require(len(keys[0]) == 12 and len(keys[1]) == 12 and len(truths) == EXPECTED_EVAL_FRAME_COUNT and truths.count(True) == 12,
            "FRAME_BALANCE_FAIL", "frames are not distinct and balanced")
    h1, h2, count, data = evaluate_frames(matrices, "none")
    base = Fraction(h1 + h2, count)
    d1, d2, _, _ = evaluate_frames(matrices, "decoy")
    scores = {arm: str(equivariance_arm(matrices, data, arm)[0]) for arm in EQUIVARIANCES}
    controls = [
        schur_frame(1, Fraction(1, 2))[0] is True, schur_frame(-1, Fraction(1, 2))[0] is True,
        schur_frame(1, Fraction(-399, 1000))[0] is False, schur_frame(-1, Fraction(17, 20))[0] is False,
        rank_frame(matrices, "half_turn_s3", 1)[0] is True, rank_frame(matrices, "half_turn_s4", 10)[0] is False,
    ]
    facts = suite_checks(results)
    return {
        "schema": "counterfactual_harness.verdict.v1",
        "eps": "1/20",
        "slices": [
            {"id": "su2_contraction_existence_balanced", "raw": str(Fraction(h1, 12)), "nop_floor": "1/2", "physical_ceiling": "1"},
            {"id": "exact_rank_and_depth_witnesses_balanced", "raw": str(Fraction(h2, 12)), "nop_floor": "1/2", "physical_ceiling": "1"},
            {"id": "headline_suite_facts", "raw": str(Fraction(facts.count(True), len(facts))), "nop_floor": "0", "physical_ceiling": "1"},
        ],
        "gates": {
            "decoy_collapse": {"real_score": str(base), "decoy_score": str(Fraction(d1 + d2, count)),
                               "max_decoy_ratio": "1/10", "chance": "1/2"},
            "equivariance": {"base_score": str(base), "perturbed_scores": scores, "max_drop": "1/100",
                             "required": list(EQUIVARIANCES)},
            "positive_control": {"control_score": str(Fraction(controls.count(True), len(controls))), "min_control": "9/10"},
            "frame_parity": {"expected_count": EXPECTED_EVAL_FRAME_COUNT, "actual_count": count},
        },
    }


def verify_shipped_verdict(study_dir: Path, live: bytes, override: Optional[bytes] = None) -> Dict[str, Any]:
    kind = "SHIPPED_VERDICT_MISMATCH"
    raw = override if override is not None else read_regular(study_dir, "data/h2_counterfactual_verdict.json", kind)
    require(raw == live, kind, "shipped verdict bytes differ from the live verdict")
    require(only_exact_scalars(parse_strict_json(raw)), kind, "inexact scalar")
    return {"byte_exact": True, "sha256": sha256_hex(raw)}


def verify_shipped_grade(study_dir: Path, live: Dict[str, Any], override: Optional[bytes] = None) -> Dict[str, Any]:
    kind = "SHIPPED_GRADE_MISMATCH"
    raw = override if override is not None else read_regular(study_dir, "data/h2_counterfactual_grade.json", kind)
    doc = parse_strict_json(raw)
    require(only_exact_scalars(doc) and exact_typed_eq(doc, live), kind, "shipped grade differs from the live grade")
    return {"typed_match": True}


# ---------------------------------------------------------------------------
# 8. Provenance, documents and self-scan
# ---------------------------------------------------------------------------

DISCOVERY_PLAN_IDS: List[str] = [
    "OP1_HOMOGENIZE_INTEGRALIZE", "OP2_DERIVATION_SURROGATE", "OP4_DECOUPLE_WITNESS", "OP5_DIAGONAL_EXISTENCE",
    "CONTRACT_DECOMPOSITION",
]

# digest of the routed task text, which is kept outside the bundle
ROUTED_TASK_SHA256 = "7ebcd51de0348da8472ed7ac80bdd22f0984f85a387287b47befe967f40f8008"
PINNED_ORIGINAL_SHA256: Dict[str, str] = {
    "data/h2_ant_router_log.json": "c1a27d3f7a7bea71cf11d1cd58e62ecbb7826100cc4db4487f1f2e45c88fa4f4",
    "data/h2_tandem_provenance.json": "dbdb45f34d06da240fe5caa20e67da2cbbc1c3fa504cf98ab211a6f645ce6c1e",
}


def verify_ant_router_log(study_dir: Path, override: Optional[bytes] = None) -> Dict[str, Any]:
    """Routing receipt. Its overall route is amber and is recorded as such."""
    kind = "ANT_ROUTER_LOG_FAIL"
    rel = "data/h2_ant_router_log.json"
    raw = override if override is not None else read_regular(study_dir, rel, kind)
    doc = parse_strict_json(raw)
    require(type(doc) is dict and only_exact_scalars(doc), kind, "root")
    for key in ("advisory", "evidence", "plan", "research"):
        require(type(doc.get(key)) is dict, kind, key)
    require(doc.get("task_modified") is False, kind, "task_modified")
    require(doc.get("task_sha256") == ROUTED_TASK_SHA256, kind, "task digest")
    require(doc.get("route") == "ROUTE_AMBER_FAIL_CLOSED", kind, "route")
    require(doc["advisory"].get("destination") == "opus-5-6", kind, "destination")
    require(doc["evidence"].get("domain") == "lean" and doc["evidence"].get("domain_tier") == "ROUTE_GREEN", kind, "domain")
    nested = doc["evidence"].get("research")
    require(type(nested) is dict, kind, "evidence.research")
    for plan in (doc["research"].get("discovery_plan"), nested.get("discovery_plan")):
        require(type(plan) is list and all(type(e) is dict for e in plan), kind, "discovery plan")
        require([e.get("id") for e in plan] == DISCOVERY_PLAN_IDS, kind, "discovery plan ids")
    require(sha256_hex(raw) == PINNED_ORIGINAL_SHA256[rel], kind, "file digest")
    return {"route": doc["route"], "domain_tier": "ROUTE_GREEN", "destination": "opus-5-6", "task_sha256": doc["task_sha256"]}


def verify_tandem_provenance(study_dir: Path, override: Optional[bytes] = None) -> Dict[str, Any]:
    kind = "TANDEM_PROVENANCE_FAIL"
    rel = "data/h2_tandem_provenance.json"
    raw = override if override is not None else read_regular(study_dir, rel, kind)
    doc = parse_strict_json(raw)
    require(type(doc) is dict and only_exact_scalars(doc), kind, "root")
    require(type(doc.get("rounds")) is int and doc["rounds"] == 2 and doc.get("dry_run") is False, kind, "rounds")
    steps = doc.get("steps")
    require(type(steps) is list and len(steps) == 4, kind, "steps")
    for s in steps:
        require(type(s) is dict and type(s.get("exit_code")) is int and s["exit_code"] == 0 and s.get("fail_closed_handoff") is False,
                kind, "step status")
    require(type(doc.get("clean_room_verifier_required")) is str, kind, "clean-room verifier")
    require(sha256_hex(raw) == PINNED_ORIGINAL_SHA256[rel], kind, "file digest")
    return {"rounds": 2, "steps": 4, "sha256": sha256_hex(raw)}


PINNED_INTEGRITY_SHA256: Dict[str, str] = {
    "README.md": "7febbfca0bd5cbacba214ee119a9b321f6980bb4e875fadcc20186273bd2333f",
    "THEOREM_AND_PROOFS.md": "26f2ce78223693f30b3e75fa0ad15bf834f100a8416a0b961515dfe7538d6f5c",
    "src/verify_h2_phase_cover.cpp": "7e7db541cb534b23058ff0def1b21e7b5bf41b1d017593853725a9a32923184e",
    "data/h2_deg37_polys.json": "4f96863c6cf16cc681e4f2eb114a4bfd72a36180d6d045e4c150f9fd17c3f1c3",
    "data/h2_phase_cover_receipt.json": "b748153d3024338682b1f5359826775f4eda716d24b99aedef00ac779523243f",
    "lean/.gitignore": "b3ad09fc93f83fdbd0bee771258dd4a58d3798fd7e6048611dde5a804bb43f1e",
    "lean/CheckSignatures.lean": "548ad4ee6a3ed58462d7976b59a5ff4c850bd13857ec2f6da9f18434f1d20961",
    "lean/HigherRankBarrington.lean": "c06b31adde16f13a7f50a9d1fea6cd72552a09e450b82c11abb0c92e4bfa55fb",
    "lean/HigherRankBarrington/Complex.lean": "7b9e3e6e6f209cf851104127709040dec09ad87f521e8d04313d84a63c889712",
    "lean/HigherRankBarrington/Depth.lean": "9774cc7d342acbdf5826c439f30096b72b6478ea45ca4c89c2893d25abc579e4",
    "lean/HigherRankBarrington/Elimination.lean": "b22558a862c2d8d1be663a3bcdadeb996f9b9e5c7c399fbd295aefe27cb5dd55",
    "lean/HigherRankBarrington/Exclusion.lean": "55464a41d13467fde5cd93f5ed8133de520ae45bb67e316ab0eda92c3e32dd62",
    "lean/HigherRankBarrington/Extension.lean": "0908e1c05c81f1e98bd5009f9cfe8d3a246475db50bbd26e827d9b97c753aa30",
    "lean/HigherRankBarrington/FiniteGate.lean": "7486447d5d1bbcf3362960c1e7e543c5023bfa90008c354cb6d8826543aa8a70",
    "lean/HigherRankBarrington/IntPoly.lean": "2e9e067faa8f9aa2782eceb5c5480b9a0b67949570a7f04adc77ec508e3beea5",
    "lean/HigherRankBarrington/Mat3.lean": "231216c2dff468025df38447352bcaf2958e96d839e0be21e40dcafd77873ac9",
    "lean/HigherRankBarrington/MinorCycle.lean": "faf9f4102883411c8fc38de5d442be6cc2412bb70a79152e19e4542fa344462b",
    "lean/HigherRankBarrington/MinorSwapOne.lean": "bcb22e4e88f47d3752bf21a17daf694aa2dc649a3bf67765a30cb37d469aad59",
    "lean/HigherRankBarrington/MinorSwapThree.lean": "af67b717c8871f4e64a7aa1eaed6d4d49721f28afece9719c86247196da93887",
    "lean/HigherRankBarrington/MinorSwapTwo.lean": "2cf76db78ddab4462743d2a39dbc2c56515d1e7c5d7cee072bf9cd2995ba37d8",
    "lean/HigherRankBarrington/MinorTables.lean": "51213f6daf378ed54c41d3a99112d4995f107960f6c8a2f2fd6870924e2fdc02",
    "lean/HigherRankBarrington/N9.lean": "205e3f7c6156eec139e455135d8911171414cb7acdd56ac9c54d33835cacd4ec",
    "lean/HigherRankBarrington/NRing.lean": "83b474cb5c96da0a00a460ba7168d0eab6683aa28c4aa08c63e5dbd8a850e5c0",
    "lean/HigherRankBarrington/Nilpotent3.lean": "bb28b01f0911e023b2aa665b57a4095470dc14dc057f84a048ba27e7a0399647",
    "lean/HigherRankBarrington/Norm.lean": "dbffa5941266c48dd300fe13834c9eeea134d3de5f5168b3b046b2152342d485",
    "lean/HigherRankBarrington/Ordered.lean": "a3f8cc19a75ab563ffbb85496459588433906b22a1d22ce06dde084a50b2a3d7",
    "lean/HigherRankBarrington/PointwiseSU3.lean": "cabf9ed68ea10d6b5c3795e5424fd81ecc8bd5270df3a735e0bff1e90a8aef8d",
    "lean/HigherRankBarrington/Ring.lean": "fd77d234a33f94679a2d9917ede5b231d23c8cec6f5e49fee0b8b8982e79bef4",
    "lean/HigherRankBarrington/Scalars.lean": "3b7785c339c75429ee2cde576b2c2afaa854dd8d32fcd978313869537df4dbba",
    "lean/HigherRankBarrington/Su2Det.lean": "d01a60d59643ebae3b18aac8905d28862975c37ca5fbc25dcb40cd700a5c0997",
    "lean/HigherRankBarrington/Su2Gate.lean": "bf02cfa8e7cb85167f3d856e4f213bfc9adefe00a7b097d3c995d77d82a67085",
    "lean/HigherRankBarrington/Su2Nil.lean": "54cdad6197701c1dea57a2f0ad069410f52b057d0e94a6a3e410ce42574b9e34",
    "lean/HigherRankBarrington/Su2RawU.lean": "528510d8687535ff2d4672873d8856c10e6b815d23bf69705f3414a70416052c",
    "lean/HigherRankBarrington/Su2RawV.lean": "dcffd05f2b111727425bb7cdcbf97de6c6288cfc184c80db01c0fcb56785905d",
    "lean/HigherRankBarrington/Su2Second.lean": "02f8566efc00ae63a834b88928baaa29dadb9366936412cf4c9c99eafc4ca950",
    "lean/HigherRankBarrington/Su2Trace.lean": "724ddd5379b9cc345cddbbe98b21fa1f905f07e63a911e8b788ba3f6ec3bc233",
    "lean/HigherRankBarrington/Swap.lean": "3d15bf9dfe8b3dafa311a75f1b5f21519fe04946071ba0a524fb23c6c84156d3",
    "lean/VerifyAxioms.lean": "80dc7e8a2e9f4b70b0b26e408edc9b875575e4962f29cffa37b398f2a33761f6",
    "lean/h2_axioms_receipt.txt": "f74263e3fb37016159c6e21290484cab680d55862f714c27a47063328a460dea",
    "lean/lake-manifest.json": "c4b0c30bf6561b1d4987a61d6ce6ed553cb4caada8a19db53112b0ae7874d8e9",
    "lean/lakefile.toml": "33bcc1771131e2ab488eccbd90970cef5e8555109242d41709816f9d168c13ae",
    "lean/lean-toolchain": "582a63f8f9c5128067b688778c1051cf1464c3ca9d57b9325025c051c29b774a",
}

COMMON_DOC_TOKENS: List[str] = [
    "Moissanite-Labs/holosphere#35", "studies/spinor-barrington-stability/", "10.1016/0022-0000(89)90037-8",
    "10.2969/jmsj/00130270", "Blichfeldt", "10.1063/1.1704204", "1006.0098", "1110.6376", "1310.3746",
    "10.1088/1751-8113/44/25/255204", "1101.2308", "10.1016/j.laa.2008.05.020", "10.1016/j.jfa.2011.05.002",
    "0803.0502", "10.7153/oam-02-09", "2306.13158", "2112.02040", "quant-ph/0505030", "10.1063/1.1495899",
    "10.4153/CMB-2011-155-3", "1003.4093", "quant-ph/0201139", "10.5281/zenodo.24212029", "10.62056/a69qdkmol",
    "1038449/1000000", "189/1024", "7,080", "27,552", "[2, 5]", "open",
]
DOC_TOKENS: Dict[str, List[str]] = {
    "README.md": COMMON_DOC_TOKENS + ["Lean", "C++20", "exact Python", "ROUTE_AMBER_FAIL_CLOSED"],
    "THEOREM_AND_PROOFS.md": COMMON_DOC_TOKENS + ["f_5", "f_12", "f_13", "Krawczyk", "Fairbairn", "Ludl"],
}


def verify_documents(study_dir: Path, override: Optional[Dict[str, bytes]] = None) -> Dict[str, Any]:
    """Pinned digests of documents, Lean sources and the C++ prover, then content checks."""
    kind = "DOC_INTEGRITY_FAIL"
    lean_root = study_dir.joinpath("lean")
    require(lean_root.is_dir() and not lean_root.is_symlink(), kind, "lean directory")
    found = []
    for p in sorted(lean_root.rglob("*")):
        rel = p.relative_to(study_dir).as_posix()
        require(not p.is_symlink(), kind, f"symlink {rel}")
        if p.is_file():
            found.append(rel)
    require(sorted(found) == sorted(k for k in PINNED_INTEGRITY_SHA256 if k.startswith("lean/")), kind, f"lean inventory {found}")
    needles = host_path_needles() + ["Patrick" + "-de Medeiros", "JHEP04(2022)" + "114"]
    for rel in sorted(PINNED_INTEGRITY_SHA256):
        raw = read_regular(study_dir, rel, kind)
        if override is not None and rel in override:
            raw = override[rel]
        text = raw.decode("utf-8")
        require(all(n not in text for n in needles), kind, f"{rel}: forbidden string")
        require("\r" not in text and text.endswith("\n"), kind, f"{rel}: line endings")
        for token in DOC_TOKENS.get(rel, []):
            require(token in text, kind, f"{rel}: missing {token!r}")
        require(sha256_hex(raw) == PINNED_INTEGRITY_SHA256[rel], kind, f"{rel}: digest {sha256_hex(raw)}")
    for rel in sorted(PINNED_ORIGINAL_SHA256):
        require(sha256_hex(read_regular(study_dir, rel, kind)) == PINNED_ORIGINAL_SHA256[rel], kind, f"{rel}: digest")
    return {"pinned_files": len(PINNED_INTEGRITY_SHA256) + len(PINNED_ORIGINAL_SHA256),
            "document_tokens": {k: len(v) for k, v in DOC_TOKENS.items()}}


MANIFEST_NAME = "SHA256SUMS"
LIVE_CHECKED_FILES: List[str] = [
    "data/h2_counterfactual_grade.json", "data/h2_counterfactual_verdict.json", "data/h2_exact_receipts.json",
    "r4.sh", "src/verify_h2_higher_rank.py",
]


def host_path_needles() -> List[str]:
    slash = chr(47)
    return [slash + "Users" + slash, slash + "home" + slash, "~" + slash]


def expected_bundle_files() -> List[str]:
    """Every file of the bundle except the manifest itself."""
    vendored = ["vendor/counterfactual_harness/" + name for name in PINNED_VENDOR_SHA256]
    return sorted(LIVE_CHECKED_FILES + vendored + list(PINNED_INTEGRITY_SHA256) + list(PINNED_ORIGINAL_SHA256))


def entry_type(path: Path) -> str:
    """Directory or regular file. Links, pipes, sockets and devices are refused."""
    kind = "DOC_INTEGRITY_FAIL"
    require(not path.is_symlink(), kind, f"symlink {path.name}")
    if path.is_dir():
        return "directory"
    require(path.is_file(), kind, f"special file {path.name}")
    return "file"


def walk_bundle(study_dir: Path) -> Tuple[List[str], List[str]]:
    """All files and directories below the bundle root."""
    files: List[str] = []
    folders: List[str] = []
    todo = [study_dir]
    while todo:
        for path in todo.pop().iterdir():
            rel = path.relative_to(study_dir).as_posix()
            if entry_type(path) == "directory":
                folders.append(rel)
                todo.append(path)
            else:
                files.append(rel)
    return sorted(files), sorted(folders)


def parse_manifest(raw: bytes) -> Dict[str, str]:
    """Strict manifest: UTF-8, one `digest  path` line per file, 64 lower-case hex digits, strictly sorted paths."""
    kind = "DOC_INTEGRITY_FAIL"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise VerificationError(kind, "manifest is not UTF-8") from None
    require(text.endswith("\n") and "\r" not in text, kind, "manifest line endings")
    out: Dict[str, str] = {}
    last = ""
    for line in text[:-1].split("\n"):
        digest, gap, rel = line[:64], line[64:66], line[66:]
        require(len(digest) == 64 and all(ch in "0123456789abcdef" for ch in digest) and gap == "  ", kind, f"manifest line {line!r}")
        require(rel.isascii() and rel.isprintable() and " " not in rel and "\\" not in rel, kind, f"manifest path {rel!r}")
        require(all(part not in ("", ".", "..") for part in rel.split("/")), kind, f"manifest path {rel!r}")
        require(rel > last, kind, f"manifest is not strictly sorted at {rel}")
        out[rel] = digest
        last = rel
    return out


def verify_bundle_inventory(study_dir: Path, manifest: Optional[bytes] = None, listing: Optional[List[str]] = None,
                            manifest_name: str = MANIFEST_NAME) -> Dict[str, Any]:
    """The pinned file list, the manifest and the disk must agree, and every digest must match."""
    kind = "DOC_INTEGRITY_FAIL"
    want = expected_bundle_files()
    entries = parse_manifest(manifest if manifest is not None else read_regular(study_dir, manifest_name, kind))
    files, folders = walk_bundle(study_dir)
    if listing is not None:
        files = sorted(listing)
    require(list(entries) == want, kind, f"manifest paths {sorted(set(entries) ^ set(want))}")
    require(files == sorted(want + [MANIFEST_NAME]), kind, f"files on disk {sorted(set(files) ^ set(want + [MANIFEST_NAME]))}")
    parents = {rel.rsplit("/", i + 1)[0] for rel in want for i in range(rel.count("/"))}
    require(folders == sorted(parents), kind, f"directories on disk {sorted(set(folders) ^ parents)}")
    needles = [n.encode("utf-8") for n in host_path_needles()]
    for rel in want:
        raw = read_regular(study_dir, rel, kind)
        require(sha256_hex(raw) == entries[rel], kind, f"{rel}: digest differs from the manifest")
        require(all(n not in raw for n in needles), kind, f"{rel}: host path")
    return {"manifest_entries": len(entries), "directories": len(folders)}


ALLOWED_IMPORTS = {"argparse", "ast", "copy", "hashlib", "json", "sys", "counterfactual_harness"}
ALLOWED_FROM_IMPORTS = {
    ("__future__", "annotations"), ("fractions", "Fraction"), ("pathlib", "Path"),
    ("typing", "Any"), ("typing", "Callable"), ("typing", "Dict"), ("typing", "List"), ("typing", "Optional"),
    ("typing", "Tuple"),
}
ALLOWED_MODULE_ATTRS = {
    ("argparse", "ArgumentParser"), ("copy", "deepcopy"), ("hashlib", "sha256"), ("json", "loads"), ("json", "dumps"),
    ("sys", "path"), ("sys", "dont_write_bytecode"), ("counterfactual_harness", "grade_verdict"), ("counterfactual_harness", "parse_strict_json"),
} | {("ast", n) for n in (
    "parse", "walk", "AST", "Assert", "AsyncFunctionDef", "Attribute", "BinOp", "AugAssign", "Call", "ClassDef", "Constant",
    "Del", "Div", "ExceptHandler", "FormattedValue", "FunctionDef", "Global", "Import", "ImportFrom", "JoinedStr", "Lambda",
    "Load", "MatchAs", "MatchMapping", "MatchStar", "Mod", "Name", "Nonlocal", "Pow", "Raise", "Starred", "alias", "arg",
    "arguments", "expr", "keyword")}
ALLOWED_BUILTINS = {
    "Exception", "NotImplemented", "SystemExit", "UnicodeDecodeError", "ValueError", "__file__", "__name__", "abs", "all",
    "any", "bool", "bytes", "chr", "dict", "enumerate", "frozenset", "hash", "id", "int", "isinstance", "iter", "len", "list", "max", "min",
    "next", "print", "range", "reversed", "set", "sorted", "str", "sum", "super", "tuple", "type", "zip",
}
ALLOWED_DUNDER_DEFS = {
    "__add__", "__call__", "__eq__", "__hash__", "__init__", "__mul__", "__neg__", "__radd__", "__rmul__", "__rsub__",
    "__slots__", "__sub__",
}
SEALED_NAMES = {
    "_reject_float", "_reject_const", "_strict_no_dupes_hook", "VerificationError", "require", "parse_strict_json",
    "exact_typed_eq", "only_exact_scalars", "LIVE", "Fraction", "Path", "exact_rank",
}


def _banned_words() -> Dict[str, None]:
    """Spelled in pieces, so this list never matches itself."""
    fl, cx = "fl" + "oat", "com" + "plex"
    names = [
        fl, cx, "p" + "ow", "true" + "div", "itrue" + "div", "get" + "attr", "set" + "attr", "del" + "attr", "has" + "attr",
        "ev" + "al", "ex" + "ec", "com" + "pile", "glo" + "bals", "lo" + "cals", "va" + "rs", "c" + "sv", "memory" + "view",
        "literal_" + "eval", "from_" + fl, fl + "_info", "is_" + "integer", "as_" + "integer_ratio", "raw_" + "decode",
        "JSONDe" + "coder", "op" + "en", "wri" + "te", "write_" + "text", "write_" + "bytes", "write" + "lines", "trun" + "cate",
        "unli" + "nk", "mk" + "dir", "rm" + "dir", "ren" + "ame", "rep" + "lace", "tou" + "ch", "ch" + "mod", "symlink_" + "to",
        "hardlink_" + "to", "break" + "point", "in" + "put", "mod" + "ules", "for" + "mat", "format_" + "map", "mo" + "ve",
        "move_" + "into", "copy_" + "into", "sq" + "rt_" + fl,
    ]
    return {n: None for n in names}


def _bound_names(node: Any) -> List[str]:
    """Names (re)bound by one syntax node."""
    if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
        return [node.id]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.alias):
        return [node.asname or node.name]
    if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        return [node.name] if node.name else []
    if isinstance(node, ast.MatchMapping):
        return [node.rest] if node.rest else []
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return list(node.names)
    return []


def verify_own_syntax(study_dir: Path, override: Optional[str] = None) -> Dict[str, Any]:
    """Closed-world scan of this file: imports, module attributes, builtins, operators and decoder locks."""
    kind = "AST_HYGIENE_FAIL"
    rel = "src/verify_h2_higher_rank.py"
    source = override if override is not None else read_regular(study_dir, rel, kind).decode("utf-8")
    slash = chr(47)
    require("\r" not in source and source.endswith("\n"), kind, "line endings")
    require(slash + "Users" + slash not in source and slash + "home" + slash not in source, kind, "host path")
    tree = ast.parse(source, filename="verify_h2_higher_rank.py")
    banned = _banned_words()
    fl, cx = "fl" + "oat", "com" + "plex"
    parents: Dict[int, Any] = {}
    bound: Dict[str, int] = {}
    nodes = list(ast.walk(tree))
    for node in nodes:
        for name in _bound_names(node):
            bound[name] = bound.get(name, 0) + 1
        if isinstance(node, ast.Call):
            parents[id(node.func)] = node
        if isinstance(node, ast.Attribute):
            parents[id(node.value)] = node
    top = {s.name: s for s in tree.body if isinstance(s, (ast.FunctionDef, ast.ClassDef))}
    for name in SEALED_NAMES:
        require(bound.get(name) == 1, kind, f"{name} must be bound exactly once")
    for name in ALLOWED_BUILTINS:
        require(name not in bound, kind, f"builtin {name} is shadowed")
    for name in ("_reject_float", "_reject_const"):
        f = top.get(name)
        require(isinstance(f, ast.FunctionDef) and len(f.body) == 1 and isinstance(f.body[0], ast.Raise), kind, f"{name} must be one raise")
        exc = f.body[0].exc
        require(isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "VerificationError", kind, f"{name} exception")
    imports: Dict[str, int] = {}
    parses = loads = divisions = powers = 0
    for node in nodes:
        require(not isinstance(node, (ast.Assert, ast.Starred, ast.Global, ast.AsyncFunctionDef)), kind, "forbidden statement or star")
        if isinstance(node, ast.arguments):
            require(node.vararg is None and node.kwarg is None, kind, "variadic signature")
        if isinstance(node, ast.keyword):
            require(node.arg is not None and node.arg not in banned, kind, "keyword expansion")
        if isinstance(node, ast.Import):
            for al in node.names:
                require(al.name in ALLOWED_IMPORTS and al.asname is None, kind, f"import {al.name}")
                imports[al.name] = imports.get(al.name, 0) + 1
        if isinstance(node, ast.ImportFrom):
            for al in node.names:
                require(node.level == 0 and (node.module, al.name) in ALLOWED_FROM_IMPORTS and al.asname is None, kind, f"import {node.module}.{al.name}")
        if isinstance(node, ast.Constant):
            require(type(node.value).__name__ not in (fl, cx), kind, "inexact literal")
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            require(not node.decorator_list and node.name not in banned, kind, f"definition of {node.name}")
            require(not node.name.startswith("__") or node.name in ALLOWED_DUNDER_DEFS, kind, f"definition of {node.name}")
        if isinstance(node, ast.ClassDef):
            require(not node.keywords and all(isinstance(b, ast.Name) and b.id == "Exception" for b in node.bases), kind, "class bases")
        if isinstance(node, (ast.BinOp, ast.AugAssign)):
            divisions += 1 if isinstance(node.op, ast.Div) else 0
            powers += 1 if isinstance(node.op, ast.Pow) else 0
            left = node.left if isinstance(node, ast.BinOp) else node.target
            require(not (isinstance(node.op, ast.Mod) and isinstance(left, (ast.Constant, ast.JoinedStr))), kind, "percent formatting")
        if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            spec = "".join(str(v.value) for v in node.format_spec.values if isinstance(v, ast.Constant))
            require(spec == "015d" and len(node.format_spec.values) == 1, kind, f"format spec {spec}")
        if isinstance(node, ast.Name):
            require(node.id not in banned, kind, f"name {node.id}")
            if isinstance(node.ctx, ast.Load):
                require(node.id in bound or node.id in ALLOWED_BUILTINS, kind, f"unlisted name {node.id}")
                if node.id in ALLOWED_IMPORTS:
                    up = parents.get(id(node))
                    require(isinstance(up, ast.Attribute) and (node.id, up.attr) in ALLOWED_MODULE_ATTRS, kind, f"use of module {node.id}")
                if node.id == "type":
                    up = parents.get(id(node))
                    require(isinstance(up, ast.Call) and len(up.args) == 1 and not up.keywords, kind, "type with several arguments")
        if isinstance(node, ast.Attribute):
            require(node.attr not in banned, kind, f"attribute {node.attr}")
            if node.attr.startswith("__"):
                require(node.attr in ("__init__", "__name__"), kind, f"attribute {node.attr}")
            if node.attr in ("loads", "load", "parse", "walk", "dumps", "dump"):
                require(isinstance(node.value, ast.Name) and node.value.id in ("json", "ast"), kind, f"indirect {node.attr}")
                call = parents.get(id(node))
                require(isinstance(call, ast.Call), kind, f"{node.attr} must be called directly")
                keys = {k.arg: k.value for k in call.keywords}
                if node.attr == "parse":
                    parses += 1
                    require(len(call.args) == 1 and set(keys) == {"filename"}, kind, "ast.parse arguments")
                if node.attr == "loads":
                    loads += 1
                    want = {"object_pairs_hook": "_strict_no_dupes_hook", "parse_float": "_reject_float", "parse_constant": "_reject_const"}
                    require(len(call.args) == 1 and set(keys) == set(want), kind, "json.loads arguments")
                    require(all(isinstance(keys[k], ast.Name) and keys[k].id == want[k] for k in want), kind, "json.loads hooks")
    require(all(bound.get(m) == imports.get(m) and imports.get(m) == 1 for m in ALLOWED_IMPORTS), kind, "module rebinding")
    require(parses == 1 and loads == 1, kind, f"decoder and parser call counts {parses}, {loads}")
    require(divisions == 0 and powers == 0, kind, f"division or power operators {divisions}, {powers}")
    return {"ast_div": divisions, "ast_pow": powers, "ast_parse_calls": parses, "json_loads_calls": loads}


# ---------------------------------------------------------------------------
# 9. Native faults with repaired clean twins
# ---------------------------------------------------------------------------

FAULT_KINDS: List[str] = [
    "SU2_DET_FORM_FAIL", "NILPOTENT_N9_FAIL", "DEG37_PRODUCT_FAIL", "PHASE_RECEIPT_FAIL", "BOUND_CONSTANT_FAIL",
    "B1_RAW_DIRECTION_FAIL", "A5_COUNT_FAIL", "PSL_UNIT_FAIL", "VALENTINER_UNIT_FAIL", "DOUBLET_OBSTRUCTION_FAIL",
    "HALF_TURN_DEPTH_FAIL", "PERTURBATION_NORM_FAIL", "RANK_VALUE_FAIL", "RANK_CLOSURE_FAIL", "RANK_SWAP_FAIL",
    "RANK_TWO_VALUE_FAIL", "SWAP_LOCUS_FAIL", "ZERO_COORDINATE_FAIL", "GAUGE_FAIL", "REPEATED_W_FAIL",
    "KRAWCZYK_INCLUSION_FAIL", "KRAWCZYK_CONTRACTION_FAIL", "GATE_DECOY_FAIL", "GATE_EQUIV_VACUOUS",
    "GATE_EQUIV_DROP_FAIL", "GATE_POS_CONTROL_FAIL", "GATE_FRAME_PARITY_FAIL", "FLOAT_FORBIDDEN",
    "NONFINITE_FORBIDDEN", "JSON_DUPLICATE_KEY", "GATE_HARD_ZERO_REQUIRED", "VENDOR_DIGEST_MISMATCH",
    "SHIPPED_VERDICT_MISMATCH", "SHIPPED_GRADE_MISMATCH", "SHIPPED_RECEIPT_MISMATCH", "ANT_ROUTER_LOG_FAIL",
    "TANDEM_PROVENANCE_FAIL", "DOC_INTEGRITY_FAIL", "AST_HYGIENE_FAIL", "EQUIV_SCHUR_INSENSITIVE",
    "EQUIV_RANK_INSENSITIVE", "FRAME_HOLLOW",
]
IDENTITY_SLICES: List[Tuple[str, str]] = [
    ("schur", "EQUIV_SCHUR_INSENSITIVE"), ("rank", "EQUIV_RANK_INSENSITIVE"), ("schur+rank", "GATE_EQUIV_DROP_FAIL"),
]
INVENTORY_FAULTS: List[str] = [
    "manifest_missing", "manifest_wrong_digest", "manifest_malformed_digest", "manifest_unsorted", "runner_missing",
    "runner_missing_and_unlisted", "extra_file", "extra_file_listed", "special_file",
]


def fault_rows() -> List[Dict[str, str]]:
    """One row per planted fault. The kinds with one fault come first, in the order of FAULT_KINDS."""
    rows = [{"fault": k.lower(), "kind": k} for k in FAULT_KINDS if not k.startswith("EQUIV_")]
    rows = rows + [{"fault": f"identity_{arm}_{part}", "kind": k} for arm in EQUIVARIANCES for part, k in IDENTITY_SLICES]
    return rows + [{"fault": name, "kind": "DOC_INTEGRITY_FAIL"} for name in INVENTORY_FAULTS]


def fault_section(rows: List[Dict[str, str]], clean: int, scores: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    seen = {r["kind"] for r in rows}
    kinds = [k for k in FAULT_KINDS if k in seen]
    return {"faults_caught": len(rows), "clean_twins_passed": clean, "distinct_kinds": len(kinds), "kinds": kinds,
            "rows": rows, "identity_arm_final_scores": scores}


def swap_bytes(raw: bytes, old: bytes, new: bytes) -> bytes:
    require(raw.count(old) >= 1, "FAULT_SETUP_FAIL", "mutation target not found")
    return new.join(raw.split(old))


def verify_shipped_receipt(study_dir: Path, live: Dict[str, Any], override: Optional[bytes] = None) -> Dict[str, Any]:
    """Typed reconciliation of data/h2_exact_receipts.json. Without --fault-test the fault section is checked
    against the pinned list of kinds instead of a live run."""
    kind = "SHIPPED_RECEIPT_MISMATCH"
    raw = override if override is not None else read_regular(study_dir, "data/h2_exact_receipts.json", kind)
    doc = parse_strict_json(raw)
    require(type(doc) is dict and only_exact_scalars(doc), kind, "root")
    require(set(doc) == set(live) | {"fault_suite"}, kind, "sections")
    for key in live:
        require(exact_typed_eq(doc[key], live[key]), kind, f"section {key}")
    zeros = {arm: {part: HARD_ZERO for part, _ in IDENTITY_SLICES} for arm in EQUIVARIANCES}
    want = fault_section(fault_rows(), len(fault_rows()), zeros)
    require(want["kinds"] == FAULT_KINDS, kind, "fault kinds")
    require(exact_typed_eq(doc["fault_suite"], want), kind, "fault section")
    return {"sections": len(doc)}


def run_fault_tests(study_dir: Path, matrices: Dict[str, Mat], verdict: Dict[str, Any], raw: bytes,
                    graded: Dict[str, Any], summary: Dict[str, Any]) -> Dict[str, Any]:
    """Each entry: expected kind, broken input, repaired input, both through the same production validator."""

    def grade_with(path: List[str], value: Any) -> Callable[[], Dict[str, Any]]:
        def run() -> Dict[str, Any]:
            doc = copy.deepcopy(verdict)
            at = doc["gates"]
            for key in path[:-1]:
                at = at[key]
            at[path[-1]] = value
            return grade_verdict_bytes(study_dir, canonical_json(doc))
        return run

    def data(name: str) -> bytes:
        return read_regular(study_dir, "data/" + name, "FAULT_SETUP_FAIL")

    receipt = data("h2_phase_cover_receipt.json")
    grade_raw = data("h2_counterfactual_grade.json")
    exact_raw = data("h2_exact_receipts.json")
    router_raw = data("h2_ant_router_log.json")
    tandem_raw = data("h2_tandem_provenance.json")
    readme = read_regular(study_dir, "README.md", "FAULT_SETUP_FAIL")
    own = read_regular(study_dir, "src/verify_h2_higher_rank.py", "FAULT_SETUP_FAIL").decode("utf-8")
    vendor_name = "gates.py"
    manifest = read_regular(study_dir, MANIFEST_NAME, "FAULT_SETUP_FAIL")
    listing = walk_bundle(study_dir)[0]
    base = evaluate_frames(matrices, "none")[3]
    scores: Dict[str, Dict[str, str]] = {arm: {} for arm in EQUIVARIANCES}
    swap, sixty, order3 = rational_swap_data(), sixty_degree_data(), order_three_data()

    def frames(live: bool) -> Dict[str, Any]:
        return {"hits": list(evaluate_frames(matrices, "decoy", live)[:2])}

    def parsed(text: bytes) -> Dict[str, Any]:
        return {"document": parse_strict_json(text)}

    def arm_run(arm: str, part: str, identity: bool) -> Callable[[], Dict[str, Any]]:
        def run() -> Dict[str, Any]:
            outcome = grade_arm(study_dir, matrices, base, verdict, arm, part if identity else "")
            if identity:
                scores[arm][part] = outcome["final_score"]
            return require_moving_arm(study_dir, outcome)
        return run

    def bundle(text: Optional[bytes] = None, files: Optional[List[str]] = None, name: str = MANIFEST_NAME) -> Callable[[], Dict[str, Any]]:
        return lambda: verify_bundle_inventory(study_dir, text, files, name)

    lines = manifest.split(b"\n")
    runner = [line for line in lines if line.endswith(b"  r4.sh")]
    require(len(runner) == 1 and "r4.sh" in listing, "FAULT_SETUP_FAIL", "runner entry")
    stray = "data/unrecognized_receipt.json"
    no_runner = [f for f in listing if f != "r4.sh"]
    stray_manifest = b"\n".join(sorted(lines[:-1] + [b"0" * 64 + b"  " + stray.encode("utf-8")], key=lambda v: v[66:])) + b"\n"

    cases: List[Tuple[str, Callable[[], Any], Callable[[], Any]]] = [
        ("SU2_DET_FORM_FAIL", lambda: verify_su2_gate_formulas(1), lambda: verify_su2_gate_formulas(0)),
        ("NILPOTENT_N9_FAIL", lambda: verify_nilpotent_locus(1), lambda: verify_nilpotent_locus(0)),
        ("DEG37_PRODUCT_FAIL", lambda: verify_endpoint_polynomials(study_dir, (1, 1)), lambda: verify_endpoint_polynomials(study_dir, (1, 0))),
        ("PHASE_RECEIPT_FAIL", lambda: verify_phase_cover_receipt(study_dir, swap_bytes(receipt, b'"total_cells": 20442', b'"total_cells": 20443')),
         lambda: verify_phase_cover_receipt(study_dir, receipt)),
        ("BOUND_CONSTANT_FAIL", lambda: verify_universal_bound(1038450), lambda: verify_universal_bound(1038449)),
        ("B1_RAW_DIRECTION_FAIL", lambda: verify_transported_counterexample(False), lambda: verify_transported_counterexample(True)),
        ("A5_COUNT_FAIL", lambda: verify_a5_scan(7081), lambda: verify_a5_scan(7080)),
        ("PSL_UNIT_FAIL", lambda: verify_psl27_scan(145), lambda: verify_psl27_scan(144)),
        ("VALENTINER_UNIT_FAIL", lambda: verify_valentiner_scan(1009), lambda: verify_valentiner_scan(1008)),
        ("DOUBLET_OBSTRUCTION_FAIL", lambda: verify_doublet_obstruction(1), lambda: verify_doublet_obstruction(0)),
        ("HALF_TURN_DEPTH_FAIL", lambda: verify_half_turn_depth(False), lambda: verify_half_turn_depth(True)),
        ("PERTURBATION_NORM_FAIL", lambda: verify_contracting_perturbation(5), lambda: verify_contracting_perturbation(1000)),
        ("RANK_VALUE_FAIL", lambda: verify_rank_witness("swap", swap, True, 5, True), lambda: verify_rank_witness("swap", swap, True, 4, True)),
        ("RANK_CLOSURE_FAIL", lambda: verify_rank_witness("order_three", order3, True, 4, False),
         lambda: verify_rank_witness("order_three", order3, False, 4, False)),
        ("RANK_SWAP_FAIL", lambda: verify_rank_witness("sixty", sixty, True, 5, True), lambda: verify_rank_witness("sixty", sixty, True, 5, False)),
        ("RANK_TWO_VALUE_FAIL", lambda: verify_rank_two_square(3), lambda: verify_rank_two_square(2)),
        ("SWAP_LOCUS_FAIL", lambda: verify_swap_rank_locus(1), lambda: verify_swap_rank_locus(0)),
        ("ZERO_COORDINATE_FAIL", lambda: verify_zero_coordinates(1), lambda: verify_zero_coordinates(0)),
        ("GAUGE_FAIL", lambda: verify_gauge_elimination(1), lambda: verify_gauge_elimination(0)),
        ("REPEATED_W_FAIL", lambda: verify_nonswap_exclusions(1), lambda: verify_nonswap_exclusions(0)),
        ("KRAWCZYK_INCLUSION_FAIL", lambda: verify_index_five_certificate(1), lambda: verify_index_five_certificate(0)),
        ("KRAWCZYK_CONTRACTION_FAIL", lambda: verify_index_five_certificate(0, 40), lambda: verify_index_five_certificate(0, 10)),
        ("GATE_DECOY_FAIL", grade_with(["decoy_collapse", "decoy_score"], "9/10"), grade_with(["decoy_collapse", "decoy_score"], "1/2")),
        ("GATE_EQUIV_VACUOUS", grade_with(["equivariance", "max_drop"], "1"), grade_with(["equivariance", "max_drop"], "1/100")),
        ("GATE_EQUIV_DROP_FAIL", grade_with(["equivariance", "perturbed_scores", "transpose"], "1/2"),
         grade_with(["equivariance", "perturbed_scores", "transpose"], "1")),
        ("GATE_POS_CONTROL_FAIL", grade_with(["positive_control", "control_score"], "1/2"), grade_with(["positive_control", "control_score"], "1")),
        ("GATE_FRAME_PARITY_FAIL", grade_with(["frame_parity", "actual_count"], 23), grade_with(["frame_parity", "actual_count"], 24)),
        ("FLOAT_FORBIDDEN", lambda: parsed(b'{"x": 0.5}'), lambda: parsed(b'{"x": "1/2"}')),
        ("NONFINITE_FORBIDDEN", lambda: parsed(b'{"x": NaN}'), lambda: parsed(b'{"x": null}')),
        ("JSON_DUPLICATE_KEY", lambda: parsed(b'{"x": 1, "x": 2}'), lambda: parsed(b'{"x": 1, "y": 2}')),
        ("GATE_HARD_ZERO_REQUIRED", lambda: require_hard_zero({"all_gates_passed": False, "final_score": HARD_ONE}),
         lambda: require_hard_zero({"all_gates_passed": False, "final_score": HARD_ZERO})),
        ("VENDOR_DIGEST_MISMATCH", lambda: verify_vendored_harness_digests(study_dir, {vendor_name: "0" * 64}),
         lambda: verify_vendored_harness_digests(study_dir, {vendor_name: PINNED_VENDOR_SHA256[vendor_name]})),
        ("SHIPPED_VERDICT_MISMATCH", lambda: verify_shipped_verdict(study_dir, raw, swap_bytes(raw, b'"actual_count": 24', b'"actual_count": 25')),
         lambda: verify_shipped_verdict(study_dir, raw, data("h2_counterfactual_verdict.json"))),
        ("SHIPPED_GRADE_MISMATCH", lambda: verify_shipped_grade(study_dir, graded, swap_bytes(grade_raw, b'"all_gates_passed": true', b'"all_gates_passed": 1')),
         lambda: verify_shipped_grade(study_dir, graded, grade_raw)),
        ("SHIPPED_RECEIPT_MISMATCH", lambda: verify_shipped_receipt(study_dir, summary, swap_bytes(exact_raw, b'"quintic_coprime": true', b'"quintic_coprime": 1')),
         lambda: verify_shipped_receipt(study_dir, summary, exact_raw)),
        ("ANT_ROUTER_LOG_FAIL", lambda: verify_ant_router_log(study_dir, swap_bytes(router_raw, b'"task_modified": false', b'"task_modified": 0')),
         lambda: verify_ant_router_log(study_dir, router_raw)),
        ("TANDEM_PROVENANCE_FAIL", lambda: verify_tandem_provenance(study_dir, swap_bytes(tandem_raw, b'"exit_code": 0', b'"exit_code": false')),
         lambda: verify_tandem_provenance(study_dir, tandem_raw)),
        ("DOC_INTEGRITY_FAIL", lambda: verify_documents(study_dir, {"README.md": readme + b"\n"}), lambda: verify_documents(study_dir, {"README.md": readme})),
        ("AST_HYGIENE_FAIL", lambda: verify_own_syntax(study_dir, own + "HALF = 1 " + chr(47) + " 2\n"), lambda: verify_own_syntax(study_dir, own)),
        ("FRAME_HOLLOW", lambda: frames(False), lambda: frames(True)),
    ]
    for arm in EQUIVARIANCES:
        for part, kind in IDENTITY_SLICES:
            cases.append((kind, arm_run(arm, part, True), arm_run(arm, part, False)))
    whole = bundle(manifest, listing)
    for broken in (
        bundle(None, None, MANIFEST_NAME + ".absent"),
        bundle(swap_bytes(manifest, runner[0], b"0" * 64 + b"  r4.sh")),
        bundle(swap_bytes(manifest, runner[0], b"BAD" + runner[0][3:])),
        bundle(b"\n".join([lines[1], lines[0]] + lines[2:])),
        bundle(None, no_runner),
        bundle(b"\n".join([line for line in lines if line != runner[0]]), no_runner),
        bundle(None, listing + [stray]),
        bundle(stray_manifest, listing + [stray]),
    ):
        cases.append(("DOC_INTEGRITY_FAIL", broken, whole))
    cases.append(("DOC_INTEGRITY_FAIL", lambda: {"type": entry_type(Path("/dev/null"))}, lambda: {"type": entry_type(study_dir)}))
    rows = fault_rows()
    require([k for k, _, _ in cases] == [r["kind"] for r in rows] and len({r["fault"] for r in rows}) == len(rows),
            "FAULT_TABLE_FAIL", "fault table")
    caught = clean = 0
    for kind, broken, repaired in cases:
        twin = repaired()
        require(type(twin) is dict and len(twin) > 0, "CLEAN_TWIN_FAIL", kind)
        clean += 1
        seen = "nothing"
        try:
            broken()
        except VerificationError as exc:
            seen = exc.kind
        require(seen == kind, "FAULT_NOT_CAUGHT", f"expected {kind}, observed {seen}")
        caught += 1
    require(caught == len(rows) and len(set(FAULT_KINDS)) == len(FAULT_KINDS), "FAULT_TABLE_FAIL", "fault count")
    return fault_section(rows, clean, scores)


# ---------------------------------------------------------------------------
# 10. Command line
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Exact oracle for Track H2 (Theorems H2.1 to H2.4).")
    parser.add_argument("--fault-test", action="store_true", help="also run every native fault and its clean twin")
    args = parser.parse_args(argv)
    study_dir = Path(__file__).resolve().parent.parent
    summary: Dict[str, Any] = {
        "track": "H2_higher_rank_barrington",
        "arithmetic": "integers, fractions, exact number fields and outward-rounded dyadic intervals",
        "bundle_inventory": verify_bundle_inventory(study_dir),
        "vendored_harness_files": len(verify_vendored_harness_digests(study_dir)),
        "own_syntax": verify_own_syntax(study_dir),
        "ant_router": verify_ant_router_log(study_dir),
        "tandem_provenance": verify_tandem_provenance(study_dir),
        "suite1_su2": run_suite1(study_dir),
        "suite2_bound": run_suite2(),
        "suite3_finite_groups": run_suite3(),
        "suite4_refresh_depth": run_suite4(),
    }
    require(only_exact_scalars(summary), "SUMMARY_TYPE_FAIL", "inexact leaf")
    matrices = build_rank_matrices()
    verdict = build_verdict(matrices, summary)
    raw = canonical_json(verdict)
    graded = grade_verdict_bytes(study_dir, raw)
    summary["counterfactual"] = {
        "all_gates_passed": graded["all_gates_passed"], "final_score": graded["final_score"],
        "frames": EXPECTED_EVAL_FRAME_COUNT, "verdict_sha256": graded["verdict_sha256"],
    }
    summary["shipped_verdict"] = verify_shipped_verdict(study_dir, raw)
    summary["shipped_grade"] = verify_shipped_grade(study_dir, graded)
    summary["documents"] = verify_documents(study_dir)
    verify_shipped_receipt(study_dir, summary)
    if args.fault_test:
        summary["fault_suite"] = run_fault_tests(study_dir, matrices, verdict, raw, graded, copy.deepcopy(summary))
    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)
    print(f"H2_ORACLE_JSON_BODY_SHA256={sha256_hex(text.encode('utf-8'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
