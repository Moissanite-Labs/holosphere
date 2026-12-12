"""Independent quaternion checks, boundary cases and repository conventions."""

from fractions import Fraction as F
from math import inf, nextafter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exact_holonomy.algebra import (
    I, J, K, ONE, certify_algebra, circle, conjugate, determinant, dot, hamilton,
    hopf, matmul, rotation, stereo, unit,
)
from exact_holonomy.polytopes import codebook
from exact_holonomy.transport import Lift, certify_transport, triangle


class TestAlgebra(unittest.TestCase):
    def test_chart_and_cover(self):
        self.assertEqual(stereo(0, 0, -2, 1), ((-5, 0, 0, 0), 5))
        self.assertEqual(stereo(1, 1, 1, 1), ((-2, 2, 2, 2), 4))
        self.assertEqual(circle(0, 1), (-1, 0, 0, 0))
        p = unit(*stereo(10**60, 3, -5, 7))
        q = unit(*stereo(-8, 1, 3, -11))
        pq = hamilton(p, q)
        self.assertEqual(dot(pq, pq), 1)
        self.assertEqual(rotation(pq), matmul(rotation(p), rotation(q)))
        self.assertEqual(determinant(rotation(pq)), 1)
        self.assertEqual(hamilton(pq, conjugate(pq)), ONE)
        self.assertEqual(rotation(I), ((1, 0, 0), (0, -1, 0), (0, 0, -1)))
        self.assertNotEqual(rotation(pq), rotation(hamilton(q, p)))
        self.assertEqual(hamilton(I, J), K)
        self.assertEqual(hamilton(J, I), conjugate(K))
        self.assertEqual(rotation(hamilton(J, I)), rotation(K))
        self.assertEqual(certify_algebra()["fiber_checks"], 3584)

    def test_left_is_not_right(self):
        q, h = unit(*stereo(4, 1, -3, 2)), circle(2, 1)
        self.assertEqual(hopf(hamilton(q, h)), hopf(q))
        self.assertNotEqual(hopf(hamilton(h, q)), hopf(q))
        self.assertEqual(hopf(q), hamilton(hamilton(q, I), conjugate(q))[1:])

    def test_invalid_chart(self):
        for p, m in ((ONE, -1), (ONE, 0), (ONE, 2), (ONE, True), (I[:3], 1),
                     ((1, False, 0, 0), 1), ((1.0, 0, 0, 0), 1)):
            with self.assertRaises(ValueError):
                unit(p, m)
        for args in ((0, 0, 0, 0), (False, 0, 1, 0), (1, 1, 0, 0.0)):
            with self.assertRaises(ValueError):
                stereo(*args)
        for args in ((0, 0), (False, 1), (1, 1.0)):
            with self.assertRaises(ValueError):
                circle(*args)

    def test_signed_transport(self):
        j, k = J[1:], K[1:]
        final, phase = triangle(ONE, j, k)
        self.assertEqual(final, phase)
        self.assertEqual(phase.numerator, (1, 1, 0, 0))
        with self.assertRaisesRegex(ValueError, "irrational"):
            phase.rational()
        self.assertEqual(triangle(ONE, k, j)[1].numerator, (1, -1, 0, 0))
        # Non-octant right triangle with 2 atan(3/4) solid angle.
        self.assertEqual(triangle(ONE, j, (0, F(7, 25), F(24, 25)))[0].rational(),
                         (F(4, 5), F(3, 5), 0, 0))
        # Negative real part rules out choosing an unsigned square root.
        b, c = (-F(3, 5), F(4, 5), 0), (-F(3, 5), 0, F(4, 5))
        self.assertEqual(triangle(ONE, b, (-F(3, 5), -F(12, 25), F(16, 25)))[1].numerator,
                         (-7, 16, 0, 0))
        self.assertEqual(triangle(ONE, c, b)[1].numerator, (1, -4, 0, 0))
        self.assertEqual(certify_transport()["right_triangles"], 42)

    def test_ambiguous_lifts(self):
        j, k = J[1:], K[1:]
        for bad in ((ONE, (-1, 0, 0), k), (ONE, j, (0, -1, 0)), (ONE, j, j),
                    (ONE, (0.0, 1, 0), k), (ONE, j, (1, 1, 0)), (I[:3], j, k)):
            with self.assertRaises(ValueError):
                triangle(*bad)
        for nums in ((0, 0, 0, 0), (2, 2, 0, 0), (False, 1, 0, 0)):
            with self.assertRaises(ValueError):
                Lift(nums)

    def test_existing_coordinate_convention(self):
        from holosphere.barrington_su2 import build_2i_elements
        old = {tuple(x.as_fractions() for x in site) for site in build_2i_elements()}
        new = {tuple((F(a, 4), F(b, 4)) for a, b in site) for site in codebook(120)}
        self.assertEqual(old, new)

    def test_binary32_overflow_boundary(self):
        from holosphere.e2e_engine import _is_finite_f32
        limit = 2.0**128 - 2.0**103
        for sign in (-1, 1):
            self.assertTrue(_is_finite_f32(sign*nextafter(limit, 0)))
            self.assertFalse(_is_finite_f32(sign*limit))
            self.assertFalse(_is_finite_f32(sign*nextafter(limit, inf)))
        for value in (False, inf, float("nan"), 10**1000):
            self.assertFalse(_is_finite_f32(value))


if __name__ == "__main__":
    unittest.main()
