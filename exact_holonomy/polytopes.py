"""Exact group products and sharp covering bounds for two fixed spherical codes.

Each stored site is four times a unit quaternion. All predicates, including
half-space tests and the radius certificate, use integer pairs in Z[sqrt(5)].
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from typing import NamedTuple

from .algebra import conjugate, cross, dot, hamilton, require


class Z5(NamedTuple):
    """The integer pair (a,b) denotes a + b sqrt(5). Use sign for real order."""

    a: int
    b: int = 0

    def __neg__(self):
        return Z5(-self.a, -self.b)

    def __add__(self, other):
        return Z5(self.a + other.a, self.b + other.b)

    def __radd__(self, other):
        return self if other == 0 else NotImplemented  # sum starts at zero

    def __sub__(self, other):
        return Z5(self.a - other.a, self.b - other.b)

    def __mul__(self, other):
        if type(other) is int:
            return Z5(self.a * other, self.b * other)
        return Z5(self.a * other.a + 5 * self.b * other.b,
                  self.a * other.b + self.b * other.a)

    __rmul__ = __mul__

    def sign(self):
        a, b = self
        if a * b < 0:
            # The conjugate has the sign of a. The norm is nonzero by irrationality.
            return 1 if (a > 0) == (a * a > 5 * b * b) else -1
        return (a + b > 0) - (a + b < 0)


ZERO, TWO, FOUR = Z5(0), Z5(2), Z5(4)
GOLD, RECIPROCAL = Z5(1, 1), Z5(-1, 1)  # phi/2 and 1/(2 phi), scaled by 4


def codebook(order: int) -> tuple:
    """Generate 2T or 2I in a stable order. Divide each Z5 coordinate by four."""
    if type(order) is not int or order not in (24, 120):
        raise ValueError("expected 24 or 120 sites")
    sites = [tuple(s if i == axis else ZERO for i in range(4))
             for axis in range(4) for s in (FOUR, -FOUR)]
    sites.extend(product((TWO, -TWO), repeat=4))
    if order == 120:
        signs = tuple(product((TWO, -TWO), (RECIPROCAL, -RECIPROCAL), (GOLD, -GOLD)))
        for perm in permutations(range(4)):
            if sum(i > j for i, j in combinations(perm, 2)) % 2 == 0:
                for tail in signs:
                    point = (ZERO, *tail)
                    sites.append(tuple(point[i] for i in perm))
    return tuple(sites)


def nearest(direction, order: int) -> int:
    """Maximize the exact inner product on an integer ray. First index wins ties."""
    if len(direction) != 4 or any(type(x) is not int for x in direction) or not any(direction):
        raise ValueError("expected a nonzero integer four-vector")
    ray = tuple(Z5(x) for x in direction)
    sites = codebook(order)
    best, index = dot(sites[0], ray), 0
    for i, site in enumerate(sites[1:], 1):
        score = dot(site, ray)
        if (score - best).sign() > 0:
            best, index = score, i
    return index


def _group_table(sites, spectrum):
    # Products have denominator 16. Move sites to that same scale for lookup.
    index = {tuple(FOUR * x for x in p): i for i, p in enumerate(sites)}
    size = sum(spectrum.values())
    require(len(index) == len(sites) == size, "wrong group size or duplicate site")
    require(sites[0] == (FOUR, ZERO, ZERO, ZERO), "missing identity at index zero")
    table = []
    for p in sites:
        require(dot(p, p) == Z5(16) and conjugate(p) in sites, "norm or inverse")
        row = [index.get(hamilton(p, q)) for q in sites]
        require(None not in row and len(set(row)) == size, "left action is not a permutation")
        require(Counter(dot(p, q) for q in sites) == spectrum, "inner product spectrum")
        table.append(row)
    return table


def _corners(sites, edge):
    """Enumerate the Voronoi vertices at +1 and all tied sites at each vertex.

    A winning direction has positive first coordinate since all signed axes
    are sites. In the chart (1,t), a neighbor (s,u)/4 imposes u.t <= 4-s.
    The closest neighbors have paired normals, and any nonsingular triple
    proves spanning, hence boundedness. Test every triple defining a vertex
    of this outer polyhedron, then verify every omitted inequality there.
    By convexity this proves equality of the two polyhedra.
    """
    normals = [p[1:] for p in sites if p[0] == edge]
    require(all(tuple(-x for x in u) in normals for u in normals), "unpaired normals")
    corners = {}
    offset = FOUR - edge
    for u, v, w in combinations(normals, 3):
        # Solve without division. Keep a positively scaled ray (d, d*t).
        a, b, c = cross(v, w), cross(w, u), cross(u, v)
        d = dot(u, a)
        if d == ZERO:
            continue
        tail = tuple(offset * (x + y + z) for x, y, z in zip(a, b, c))
        if d.sign() < 0:
            d, tail = -d, tuple(-x for x in tail)
        require(all(dot(n, tail) == offset * d for n in (u, v, w)), "plane intersection")
        if any((dot(n, tail) - offset * d).sign() > 0 for n in normals):
            continue
        ray = (d, *tail)
        slacks = [FOUR * d - dot(p, ray) for p in sites]
        require(all(s.sign() >= 0 for s in slacks), "outer vertex violates a site constraint")
        # Active planes include an independent triple, so this key is unique.
        support = frozenset(i for i, s in enumerate(slacks) if s == ZERO)
        corners[support] = ray
    require(bool(corners), "no spanning triple")
    return corners


def _verify_cell(sites, edge, corners, radius16):
    """Check regular primal facets and the dual cell in the chart."""
    tetra = len(sites) == 120
    size, degree, sides = (4, 3, 5) if tetra else (6, 4, 3)
    require(len(corners) == (20 if tetra else 6), "wrong vertex count")
    neighbors = {i for i, p in enumerate(sites) if p[0] == edge}
    faces = Counter()
    edge_dot = None
    for support, ray in corners.items():
        # The minimum winning dot is 1/sqrt(1 + max ||t||^2). Convexity
        # puts a maximum at a vertex. All vertices attain the same value.
        d = ray[0]
        require(Z5(16) * d * d == radius16 * dot(ray, ray), "covering radius")
        require(len(support) == size and 0 in support, "facet size")
        for i in support:
            counts = Counter(dot(sites[i], sites[j]) for j in support if i != j)
            expected = {FOUR * edge: degree} if tetra else {FOUR * edge: degree, ZERO: 1}
            require(counts == expected, "facet Gram matrix")
        faces.update(support & neighbors)
        # Two distinct vertices share an edge iff two bounding planes meet
        # there. Distinct normals through a common point cannot be parallel.
        adjacent = [other for tied, other in corners.items()
                    if tied != support and len(tied & support & neighbors) >= 2]
        require(len(adjacent) == degree, "Voronoi vertex degree")
        for other in adjacent:
            # Equal chart norms and equal adjacent dot products give regular
            # cyclic faces. The chart dot is evaluated by cross multiplication.
            value, scale = dot(ray, other), d * other[0]
            if edge_dot is None:
                edge_dot = value, scale
            require(value * edge_dot[1] == scale * edge_dot[0], "unequal edges")
    require(faces == {i: sides for i in neighbors}, "Voronoi face incidence")


def _antipodal_bound(sites):
    """Twelve lines in R^4 give twelve centered projectors in dimension nine.

    More than d+1 vectors in R^d admit an affine dependence. Splitting it
    into positive and negative parts gives two disjoint convex combinations
    with identical value, hence nonnegative mutual inner product. Some
    centered projector pair thus has dot >= 0, i.e. squared line dot >= 1/4.
    Verify that these sites attain the bound.
    """
    lines = [p for i, p in enumerate(sites) if tuple(-x for x in p) in sites[i+1:]]
    n = len(sites[0])
    dim = n * (n + 1) // 2 - 1
    require(2 * len(lines) == len(sites) and len(lines) > dim + 1, "antipodal bound")
    projectors = [tuple(x*y - (Z5(4) if i == j else ZERO)
                        for i, x in enumerate(p) for j, y in enumerate(p)) for p in lines]
    signs = {dot(p, q).sign() for p, q in combinations(projectors, 2)}
    require(max(signs) == 0, "projector bound not attained")
    return {"scope": "antipodal", "lines": len(lines), "projector_dimension": dim}


def _linear_factor(coeffs, r):
    """Multiply by 4t-r in the Chebyshev U basis via 2t U_k = U_{k+1}+U_{k-1}."""
    out = [ZERO] * (len(coeffs) + 1)
    for k, c in enumerate(coeffs):
        out[k] -= r * c
        out[k+1] += TWO * c
        if k:
            out[k-1] += TWO * c
    return out


def _packing_bound():
    """Delsarte bound for arbitrary 120-point subsets of S^3.

    For x=4t, take F(t)=(x+4)(x-s)R(x)^2 g(x). The cubic was chosen to
    cancel U11, U12, U13. Its derivative opens upward and is negative at
    s, so g attains its minimum on [-4,s] at an endpoint. Thus F <= 0 there.
    U_k(<p,q>) is a positive semidefinite kernel, the character of the kth
    symmetric power at p^-1 q. Summing F gives N^2 c0 <= N F(1) for codes
    with largest distinct dot <= s/4.

    Equality forces each distinct dot to be a root and all positive-degree
    U sums with positive coefficient to vanish. If all dots were < s/4,
    Q(t)=(x+4)R(x) would vanish off the diagonal, forcing N Q0 = Q(1).
    """
    s = GOLD
    a, b, c, d = Z5(6), Z5(-25), Z5(-89, -5), Z5(384, 24)

    def g(x):
        return ((a*x + b)*x + c)*x + d

    def at_one(poly):
        return sum(Z5(k+1) * v for k, v in enumerate(poly))

    require(a.sign() > 0 and (Z5(3)*a*s*s + TWO*b*s + c).sign() < 0, "cubic derivative")
    require(g(-FOUR).sign() > 0 and g(s).sign() > 0, "cubic endpoints")
    roots = (-s, -TWO, -RECIPROCAL, ZERO, RECIPROCAL, TWO)
    f = [a]
    for coeff in (b, c, d):
        f = _linear_factor(f, ZERO)
        f[0] += coeff
    for r in (-FOUR, s, *roots, *roots):
        f = _linear_factor(f, r)
    require(all(v.sign() >= 0 for v in f) and f[0].sign() > 0, "Delsarte positivity")
    require(Z5(120) * f[0] == at_one(f), "Delsarte ratio")
    q = [Z5(1)]
    for r in (-FOUR, *roots):
        q = _linear_factor(q, r)
    require(all(v.sign() > 0 for v in f[:len(q)]), "missing moment")
    require(Z5(120) * q[0] != at_one(q), "strict packing bound")
    return {"scope": "all", "polynomial_degree": len(f)-1, "max_sites_at_bound": 120}


def _dot_label(value):
    if not value.b:
        return str(Fraction(value.a, 16))
    if value.b < 0:
        return "-" + _dot_label(-value)
    return {Z5(4, 4): "(1+sqrt(5))/4", Z5(-4, 4): "(sqrt(5)-1)/4"}[value]


def _certify(order):
    tetra = order == 120
    # Multiplicities per site, including self and antipode, denominator 16.
    spectrum = {Z5(16): 1, Z5(8): 20 if tetra else 8}
    if tetra:
        spectrum.update({Z5(4, 4): 12, Z5(-4, 4): 12})
    spectrum.update({-key: n for key, n in spectrum.items()})
    spectrum[ZERO] = 30 if tetra else 6
    sites = codebook(order)
    table = _group_table(sites, spectrum)
    edge = GOLD if tetra else TWO
    closest = FOUR * edge
    require(closest in spectrum and all((closest - v).sign() >= 0
                                       for v in spectrum if v != Z5(16)), "closest pair")
    radius16 = Z5(7, 3) if tetra else Z5(8)
    corners = _corners(sites, edge)
    _verify_cell(sites, edge, corners, radius16)

    # A compact witness. The sum of these sites points at a deepest hole.
    witness = min(sorted(tied) for tied in corners)
    center = tuple(sum(sites[i][k] for i in witness) for k in range(4))
    ray = corners[frozenset(witness)]
    require(center[0].sign() > 0 and all(x * ray[0] == y * center[0]
                                         for x, y in zip(center, ray)), "facet center")

    # Unit left multiplication is an isometry transitive on sites. Transport
    # the full set of local supports and check each incident cell counts once.
    facets = Counter(frozenset(row[i] for i in tied) for row in table for tied in corners)
    require(len(facets) == (600 if tetra else 24), "facet count")
    require(all(len(f) == count for f, count in facets.items()), "facet multiplicity")
    return {
        "sites": len(sites),
        "ordered_products": len(sites)**2,
        "dot_multiplicities_per_site": {
            _dot_label(v): n for v, n in spectrum.items()
        },
        "largest_distinct_dot": _dot_label(closest),
        "packing_optimality": _packing_bound() if tetra else _antipodal_bound(sites),
        "covering_cosine_squared": "(7+3*sqrt(5))/16" if tetra else "1/2",
        "deep_hole_sites": witness,
        "facets": len(facets),
        "facet_shape": "tetrahedron" if tetra else "octahedron",
        "voronoi_cells": len(sites),
        "voronoi_cell_shape": "dodecahedron" if tetra else "octahedron",
        "vertices_per_voronoi_cell": len(corners),
    }


def certify_polytopes():
    """Return deterministic certificates for the 24-cell and the 600-cell."""
    return {"2T": _certify(24), "2I": _certify(120)}
