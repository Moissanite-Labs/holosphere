"""Homogeneous quaternion identities and exact rational points in scalar-first order."""

from fractions import Fraction
from itertools import product

ONE = (1, 0, 0, 0)
I = (0, 1, 0, 0)
J = (0, 0, 1, 0)
K = (0, 0, 0, 1)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def dot(p, q):
    return sum(x * y for x, y in zip(p, q, strict=True))


def hamilton(p, q):
    """Bilinear over any commutative coefficient ring."""
    w, x, y, z = p
    a, b, c, d = q
    return (
        w*a - x*b - y*c - z*d,
        w*b + x*a + y*d - z*c,
        w*c - x*d + y*a + z*b,
        w*d + x*c - y*b + z*a,
    )


def conjugate(q):
    w, x, y, z = q
    return w, -x, -y, -z


def rotation(q):
    """Euler–Rodrigues numerator. For nonunit q divide by the norm squared."""
    w, x, y, z = q
    return (
        (w*w + x*x - y*y - z*z, 2*(x*y - w*z), 2*(x*z + w*y)),
        (2*(x*y + w*z), w*w - x*x + y*y - z*z, 2*(y*z - w*x)),
        (2*(x*z - w*y), 2*(y*z + w*x), w*w - x*x - y*y + z*z),
    )


def hopf(q):
    """Homogeneous extension of the Hopf map, with distinguished axis i."""
    w, x, y, z = q
    return w*w + x*x - y*y - z*z, 2*(x*y + w*z), 2*(x*z - w*y)


def cross(p, q):
    x, y, z = p
    a, b, c = q
    return y*c - z*b, z*a - x*c, x*b - y*a


def determinant(rows):
    u, v, w = rows
    return dot(u, cross(v, w))


def matmul(a, b):
    cols = tuple(zip(*b, strict=True))
    return tuple(tuple(dot(row, col) for col in cols) for row in a)


def unit(nums, m):
    """Validate a Pythagorean tuple before reducing its common denominator."""
    require(type(nums) is tuple and len(nums) == 4, "four numerators required")
    require(all(type(v) is int for v in (*nums, m)), "integer coordinates required")
    require(m > 0, "positive denominator required")
    require(dot(nums, nums) == m*m, "non-unit quaternion")
    return tuple(Fraction(v, m) for v in nums)


def stereo(s, x, y, z):
    """Return four integer numerators and a common denominator, including the pole."""
    require(all(type(v) is int for v in (s, x, y, z)), "integer parameters required")
    r = x*x + y*y + z*z
    m = s*s + r
    require(m > 0, "zero projective point")
    return (s*s - r, 2*s*x, 2*s*y, 2*s*z), m


def circle(u, v):
    """Unit rational right phase as a quaternion."""
    require(type(u) is int and type(v) is int, "integer circle parameters required")
    return unit((u*u - v*v, 2*u*v, 0, 0), u*u + v*v)


def _simplex(degree):
    # Homogeneous forms in four variables are determined by this lattice.
    return tuple((a, b, c, degree-a-b-c)
                 for a in range(degree+1)
                 for b in range(degree-a+1)
                 for c in range(degree-a-b+1))


def _check_rotation(q):
    n = dot(q, q)
    r = rotation(q)
    require(determinant(r) == n**3, "orientation")
    require(r == rotation(tuple(-v for v in q)), "antipodes")
    for j, axis in enumerate((I, J, K)):
        image = hamilton(hamilton(q, axis), conjugate(q))
        require(image == (0, *(row[j] for row in r)), "conjugation")
    require(hopf(q) == tuple(row[0] for row in r), "Hopf axis")
    require(dot(hopf(q), hopf(q)) == n*n, "sphere")
    for i, u in enumerate(r):
        for j, v in enumerate(r):
            require(dot(u, v) == (n*n if i == j else 0), "orthogonality")


def certify_algebra():
    """Prove polynomial identities by exact interpolation, then check rational lifts."""
    require(hamilton(I, J) == K and hamilton(J, I) == conjugate(K), "orientation of ij")
    comm = hamilton(hamilton(I, J), hamilton(conjugate(I), conjugate(J)))
    require(comm == (-1, 0, 0, 0), "central commutator")
    for p, q, r in product(_simplex(1), repeat=3):
        require(hamilton(hamilton(p, q), r) == hamilton(p, hamilton(q, r)), "associativity")

    for q in _simplex(6):
        _check_rotation(q)
    for p, q in product(_simplex(2), repeat=2):
        pq = hamilton(p, q)
        require(dot(pq, pq) == dot(p, p)*dot(q, q), "norm product")
        require(rotation(pq) == matmul(rotation(p), rotation(q)), "homomorphism")
    for q in _simplex(2):
        for c in range(3):
            phase = (c, 2-c, 0, 0)
            lhs = hopf(hamilton(q, phase))
            require(lhs == tuple(dot(phase, phase)*v for v in hopf(q)), "fiber")

    # Quartic identity in the chart variables, followed by independent rational cases.
    for params in _simplex(4):
        nums, m = stereo(*params)
        require(dot(nums, nums) == m*m, "stereographic norm")
    points = {unit(*stereo(*args)) for args in product(range(-2, 3), repeat=4) if any(args)}
    phases = {circle(u, v) for u, v in product(range(-3, 4), repeat=2) if u or v}
    for q in sorted(points):
        _check_rotation(q)
        for h in phases:
            require(hopf(hamilton(q, h)) == hopf(q), "rational fiber")
    return {
        "associativity_basis_triples": 4**3, "composition_grid": len(_simplex(2))**2,
        "determinant_grid": len(_simplex(6)), "fiber_grid": len(_simplex(2))*3,
        "stereo_grid": len(_simplex(4)), "rational_points": len(points),
        "rational_phases": len(phases), "fiber_checks": len(points)*len(phases),
        "commutator": comm,
    }
