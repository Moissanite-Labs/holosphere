"""Exact spherical codes, dual incidences and nearest-site boundaries."""

from math import isqrt
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from exact_holonomy import polytopes
from exact_holonomy.polytopes import Z5, certify_polytopes, codebook, nearest


class TestExactPolytopes(unittest.TestCase):
    def test_groups_and_duals(self):
        report = certify_polytopes()
        t, i = report["2T"], report["2I"]
        self.assertEqual(t["ordered_products"], 576)
        self.assertEqual(i["ordered_products"], 14400)
        self.assertEqual(t["dot_multiplicities_per_site"],
                         {"1": 1, "-1": 1, "0": 6, "1/2": 8, "-1/2": 8})
        self.assertEqual(i["dot_multiplicities_per_site"], {
            "1": 1, "-1": 1, "0": 30, "1/2": 20, "-1/2": 20,
            "(1+sqrt(5))/4": 12, "-(1+sqrt(5))/4": 12,
            "(sqrt(5)-1)/4": 12, "-(sqrt(5)-1)/4": 12,
        })
        self.assertEqual(t["packing_optimality"]["scope"], "antipodal")
        self.assertEqual(i["packing_optimality"]["max_sites_at_bound"], 120)
        self.assertEqual(t["covering_cosine_squared"], "1/2")
        self.assertEqual(i["covering_cosine_squared"], "(7+3*sqrt(5))/16")
        self.assertEqual(t["deep_hole_sites"], [0, 2, 8, 9, 10, 11])
        self.assertEqual(i["deep_hole_sites"], [0, 96, 98, 104])
        self.assertEqual((t["facets"], t["voronoi_cells"]), (24, 24))
        self.assertEqual((i["facets"], i["voronoi_cells"]), (600, 120))
        self.assertEqual(i["voronoi_cell_shape"], "dodecahedron")
        self.assertEqual((t["vertices_per_voronoi_cell"], i["vertices_per_voronoi_cell"]), (6, 20))

    def test_codebook_order_and_ties(self):
        sites = codebook(120)
        self.assertEqual(sites[:24], codebook(24))
        self.assertEqual(sites[24], ((0, 0), (2, 0), (-1, 1), (1, 1)))
        for i, site in enumerate(sites[:24]):
            ray = tuple(a for a, b in site)
            self.assertEqual(nearest(ray, 24), i)
            self.assertEqual(nearest(ray, 120), i)
        self.assertEqual(nearest((1, 1, 0, 0), 24), 0)  # six-way Voronoi tie
        self.assertEqual(nearest((0, 13, 8, 21), 120), 24)

    def test_nearly_tied_rays(self):
        # On the ray (m,n,0,0) the first change of winner is at
        # n = (3-sqrt(5))*m/2. Straddle that irrational by adjacent integers.
        m = 10**40
        n = (3*m - isqrt(5*m*m) - 1) // 2
        self.assertEqual(nearest((m, n, 0, 0), 120), 0)
        self.assertEqual(nearest((m, n+1, 0, 0), 120), 104)
        self.assertEqual(Z5(0).sign(), 0)
        self.assertEqual(Z5(1, 1) * Z5(1, -1), Z5(-4))

    def test_malformed_input(self):
        for order in (True, 600, "24"):
            with self.assertRaises(ValueError):
                codebook(order)
        for ray in ((1, 2), (0, 0, 0, 0), (1, 0, False, 0)):
            with self.assertRaises(ValueError):
                nearest(ray, 24)
        sites = codebook(24)
        with patch.object(polytopes, "codebook", return_value=sites[:-1] + (sites[0],)):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                certify_polytopes()


if __name__ == "__main__":
    unittest.main()
