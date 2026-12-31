"""Exact horizontal lifts of oriented short great-circle triangles."""

from dataclasses import dataclass
from fractions import Fraction
from math import gcd, isqrt, lcm

from .algebra import J, K, ONE, circle, conjugate, cross, dot, hamilton, hopf, require, stereo, unit


@dataclass(frozen=True)
class Lift:
    """The unit quaternion numerator / sqrt(norm_squared), retaining its sign."""

    numerator: tuple[int, int, int, int]

    def __post_init__(self):
        p = self.numerator
        require(type(p) is tuple and len(p) == 4 and all(type(x) is int for x in p),
                "integer lift required")
        require(gcd(*p) == 1, "expected primitive numerator")

    @property
    def norm_squared(self):
        return dot(self.numerator, self.numerator)

    def rational(self):
        m = isqrt(self.norm_squared)
        require(m*m == self.norm_squared, "irrational normalization")
        return unit(self.numerator, m)

    @classmethod
    def from_ray(cls, p):
        require(len(p) == 4 and all(type(x) in (int, Fraction) for x in p), "rational lift required")
        m = lcm(*(x.denominator for x in p))
        nums = tuple(int(m*x) for x in p)
        g = gcd(*nums)
        require(g != 0, "zero lift")
        return cls(tuple(x//g for x in nums))


def triangle(initial, b, c):
    """Start at a = hopf(initial), traverse a,b,c,a. Return final lift and right phase.

    Each edge rotor has positive real part. Its imaginary axis is perpendicular
    to both endpoints and hence to the entire great circle. This selects the
    horizontal lift, without choosing a section or taking an inverse cosine.
    """
    for p, size in ((initial, 4), (b, 3), (c, 3)):
        require(type(p) is tuple and len(p) == size and all(type(x) in (int, Fraction) for x in p),
                "exact coordinates required")
        require(dot(p, p) == 1, "unit coordinates required")
    a = hopf(initial)
    lifted = initial
    for u, v in ((a, b), (b, c), (c, a)):
        cosine = dot(u, v)
        require(cosine > -1, "antipodal edge")
        axis = cross(u, v)
        require(dot(axis, u) == dot(axis, v) == 0, "horizontal axis")
        rotor = (1 + cosine, *axis)
        require(dot(rotor, rotor) == 2*(1 + cosine), "edge norm")
        lifted = hamilton(rotor, lifted)
        require(hopf(lifted) == tuple(dot(lifted, lifted)*x for x in v), "endpoint projection")
    # Independent solid-angle formula: atan2(T,D) is half the oriented area.
    d = 1 + dot(a, b) + dot(b, c) + dot(c, a)
    t = dot(a, cross(b, c))
    require(t != 0, "degenerate triangle")
    phase = hamilton(conjugate(initial), lifted)
    require(phase == (2*d, 2*t, 0, 0), "half solid angle")
    return Lift.from_ray(lifted), Lift.from_ray(phase)


def certify_transport():
    e2, e3 = J[1:], K[1:]
    octant = Lift((1, 1, 0, 0))
    final, phase = triangle(ONE, e2, e3)
    require(final == phase == octant and phase.norm_squared == 2, "octant")
    _, back = triangle(ONE, e3, e2)
    require(back.numerator == conjugate(phase.numerator), "reverse orientation")
    # Change the initial direction and phase. Left translation moves the base
    # triangle, right multiplication changes only the choice of initial lift.
    turns = (ONE, unit(*stereo(2, 1, -3, 4)), unit(*stereo(5, -4, 0, 1)))
    for turn in turns:
        def rotate(axis):
            return hamilton(hamilton(turn, axis), conjugate(turn))[1:]

        for start in (turn, hamilton(turn, circle(2, 1))):
            result, phase = triangle(start, rotate(J), rotate(K))
            require(phase == octant, "translated octant")
            require(result == Lift.from_ray(hamilton(start, octant.numerator)), "right phase")

    # A right triangle with rational half-area phase, plus a family of other
    # rational triangles including both orientations.
    final, phase = triangle(ONE, e2, (0, Fraction(7, 25), Fraction(24, 25)))
    require(final == phase and phase.rational() == circle(3, 1), "rational phase")
    cases = 0
    for u in range(1, 8):
        for v in (-3, -2, -1, 1, 2, 3):
            x, y = circle(u, v)[:2]
            _, h = triangle(ONE, e2, (0, x, y))
            require(h == Lift.from_ray((u, v, 0, 0)), "right triangle family")
            cases += 1
    return {"octant_numerator": octant.numerator, "octant_norm_squared": octant.norm_squared,
            "rational_phase": [str(x) for x in phase.rational()], "right_triangles": cases,
            "translated_octants": 2*len(turns)}
