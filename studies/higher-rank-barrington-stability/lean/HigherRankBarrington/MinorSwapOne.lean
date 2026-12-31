import HigherRankBarrington.MinorTables
/-
Theorem H2.4: the first five by five minor when `W^2` exchanges two eigenlines of `a`.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [CRing K]

/-- First transposition minor, rows 01456 and columns 01245. -/
theorem transposition_minor_one {h i x y z : K} (hi : i * i = -1) :
    det5 (swapM h i x y z) 0 1 4 5 6 0 1 2 4 5 =
      512 * (x * x * x * (y * y)) * ((x - y) * (x - y)) * ((x - z) * (y - z)) * (h * (x + y - 2 * z) - i * (x - y)) :=
  (det5_table [h, i, x, y, z] (swapM (X 0) (X 1) (X 2) (X 3) (X 4))
      minorTab1
      0 1 4 5 6 0 1 2 4 5 (by decide +kernel)).trans
    (cert [h, i, x, y, z] (det5 (tabl
      minorTab1) 0 1 4 5 6 0 1 2 4 5)
      (512 * (X 2 * X 2 * X 2 * (X 3 * X 3)) * ((X 2 - X 3) * (X 2 - X 3)) * ((X 2 - X 4) * (X 3 - X 4)) * (X 0 * (X 2 + X 3 - 2 * X 4) - X 1 * (X 2 - X 3)))
      [(pk 5 [0x40003721, 0x40112721, 0xc0104621, 0x40013621, 0x80022621, 0xc0005521, 0xc0014521,
        0x140123521, 0x40132521, 0x40106421, 0x140115421, 0xc0024421, 0xc0033421, 0x80016321,
        0x40025321, 0xc0134321, 0x40126221, 0x40035221, 0x40103701, 0x40012701, 0x40004601,
        0x80013601, 0xc0122601, 0x40005501, 0x180114501, 0xc0023501, 0x80032501, 0x40106401,
        0x80015401, 0xc0024401, 0x100133401, 0x40016301, 0xc0125301, 0x80034301, 0x40103730,
        0x40012730, 0x80004630, 0x80122630, 0x40105530, 0xc0114530, 0xc0023530, 0x40032530,
        0x80015430, 0x80133430, 0x40125330, 0x40034330, 0x40003710, 0x40112710, 0xc0104610,
        0x80013610, 0x40022610, 0xc0005510, 0xc0123510, 0x40106410, 0x80115410, 0xc0024410,
        0x40016310, 0x40125310], X 1 * X 1, -1)] ⟨hi, trivial⟩)
end
end HigherRankBarrington
