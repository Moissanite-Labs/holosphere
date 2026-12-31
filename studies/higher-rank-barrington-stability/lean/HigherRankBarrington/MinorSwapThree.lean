import HigherRankBarrington.MinorTables
/-
Theorem H2.4: the third five by five minor when `W^2` exchanges two eigenlines of `a`.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [CRing K]

/-- Third transposition minor, rows 01345 and columns 01235, at the eigenvalues forced by the first two. -/
theorem transposition_minor_three {h i : K} (hi : i * i = -1) :
    det5 (swapM h i ((h + i) * (h + i)) ((h - i) * (h - i)) (h * h + 1)) 0 1 3 4 5 0 1 2 3 5 =
      262144 * npow h 3 * (npow (h * h - 1) 3 * npow (h * h + 1) 4) * (h - i) :=
  (det5_table [h, i] (swapM (X 0) (X 1) ((X 0 + X 1) * (X 0 + X 1)) ((X 0 - X 1) * (X 0 - X 1)) (X 0 * X 0 + 1))
      minorTab3
      0 1 3 4 5 0 1 2 3 5 (by decide +kernel)).trans
    (cert [h, i] (det5 (tabl
      minorTab3) 0 1 3 4 5 0 1 2 3 5)
      (262144 * .pow (X 0) 3 * (.pow (X 0 * X 0 - 1) 3 * .pow (X 0 * X 0 + 1) 4) * (X 0 - X 1))
      [((pk 2 [0x514000bb, 0x1300019b, 0x1200007b, 0x1920015b, 0x1800003b, 0x1800011b,
        0x3c0000aa, 0x1400018a, 0x1700006a, 0x1800014a, 0x1800002a, 0x1800010a, 0x98001b9,
        0x22c00099, 0x17400179, 0x18000059, 0x18000139, 0x18000019, 0x1d8000a8, 0x16800188,
        0x18000068, 0x18000148, 0x18000028, 0x18000108, 0x1f6001b7, 0x18c00097, 0x18000177,
        0x18000057, 0x18000137, 0x18000017, 0x90001a6, 0x8000086, 0x8000166, 0x8000046,
        0x8000126, 0x8000006, 0x6e000b5, 0x8000195, 0x8000075, 0x8000155, 0x8000035, 0x8000115,
        0x80001a4, 0x8000084, 0x8000164, 0x8000044, 0x8000124, 0x8000004, 0x80000b3, 0x8000193,
        0x8000073, 0x8000153, 0x8000033, 0x8000113]) * (.pow (X 0) 0 * .pow (X 1) 0) + (pk 2
        [0x1540013b, 0xa20001b, 0x100004a, 0x2a00012a, 0x800010a, 0x6400059, 0xec00039,
        0x2f000119, 0x2c00168, 0x2c00048, 0x21400028, 0x38400108, 0x200177, 0x7800157, 0x3800037,
        0x12c00017, 0x800086, 0x4000066, 0xa000146, 0x4000026, 0x4800006, 0x200195, 0x200175,
        0x3c00055, 0x2c00135, 0x3a00115, 0x800184, 0x1400164, 0x6400044, 0x8c00124, 0x8400004,
        0x200093, 0x400073, 0x2800153, 0x5c00033, 0x7a00113]) * (.pow (X 0) 0 * .pow (X 1) 12) +
        (pk 2 [0x5000186, 0x7000066, 0x8000146, 0x8000026, 0x8000106, 0x4800095, 0x2000175,
        0x5800055, 0x8000135, 0x8000015, 0x134000a4, 0x1c00084, 0xcc00064, 0x9c00144, 0x8000024,
        0x8000104, 0x12a001b3, 0x15400093, 0x3000073, 0xac00053, 0x8600133, 0x8000013,
        0x330001a2, 0x16000082, 0x14000162, 0x19800042, 0x18000122, 0x18000002, 0x24a001b1,
        0x32400191, 0xc400071, 0x17200151, 0x18600031, 0x18000111, 0x28c001a0, 0x7c00080,
        0x1ec00160, 0x18400040, 0x18000120, 0x18000000]) * (.pow (X 0) 12 * .pow (X 1) 0) + (pk 2
        [0x1a800102, 0x1d600011, 0xd800020, 0x4e000000]) * (.pow (X 0) 12 * .pow (X 1) 12), X 1 *
        X 1, -1)] ⟨hi, trivial⟩)

/-- The third minor is homogeneous of degree ten in the eigenvalues. -/
theorem transposition_minor_scale (h i x y z k : K) :
    det5 (swapM h i (k * x) (k * y) (k * z)) 0 1 3 4 5 0 1 2 3 5
      = npow k 10 * det5 (swapM h i x y z) 0 1 3 4 5 0 1 2 3 5 :=
  have e : ∀ r c, swapM h i (k * x) (k * y) (k * z) r c = k * k * swapM h i x y z r c :=
    fun _ _ => blockEntry_scale _ _ _ _ _ _ _ _ _
  det5_scale e _ _ _ _ _ _ _ _ _ _
end
end HigherRankBarrington
