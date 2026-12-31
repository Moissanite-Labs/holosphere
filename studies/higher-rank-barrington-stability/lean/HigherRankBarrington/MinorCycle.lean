import HigherRankBarrington.MinorTables
/-
Theorem H2.4: five by five minors when `W^2` cycles the eigenlines of `a`.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [CRing K]

/-- First three-cycle minor, rows 01678 and columns 01234. -/
theorem three_cycle_minor_one {x y z : K} :
    det5 (cycM x y z) 0 1 6 7 8 0 1 2 3 4 =
      -(2916 * (x * y * z) * ((x - y) * (x - y)) * (x - z) * ((x * y - z * z) * (2 * (x * x) - x * z - y * z))) :=
  (det5_table [x, y, z] (cycM (X 0) (X 1) (X 2))
      minorTab4
      0 1 6 7 8 0 1 2 3 4 (by decide +kernel)).trans
    (cert [x, y, z] (det5 (tabl
      minorTab4) 0 1 6 7 8 0 1 2 3 4)
      (-(2916 * (X 0 * X 1 * X 2) * ((X 0 - X 1) * (X 0 - X 1)) * (X 0 - X 2) * ((X 0 * X 1 - X 2 * X 2) * (2 * (X 0 * X 0) - X 0 * X 2 - X 1 * X 2))))
      [] trivial)

/-- Second three-cycle minor, rows 01358 and columns 01234. -/
theorem three_cycle_minor_two {x y z : K} :
    det5 (cycM x y z) 0 1 3 5 8 0 1 2 3 4 =
      2916 * (x * y * z) * ((x - z) * (x - z)) * (y - z) * ((x * z - y * y) * (x * z - 2 * (y * y) + y * z)) :=
  (det5_table [x, y, z] (cycM (X 0) (X 1) (X 2))
      minorTab5
      0 1 3 5 8 0 1 2 3 4 (by decide +kernel)).trans
    (cert [x, y, z] (det5 (tabl
      minorTab5) 0 1 3 5 8 0 1 2 3 4)
      (2916 * (X 0 * X 1 * X 2) * ((X 0 - X 2) * (X 0 - X 2)) * (X 1 - X 2) * ((X 0 * X 2 - X 1 * X 1) * (X 0 * X 2 - 2 * (X 1 * X 1) + X 1 * X 2)))
      [] trivial)
end
end HigherRankBarrington
