import HigherRankBarrington.Su2RawU
import HigherRankBarrington.Su2RawV
/-
Closed form of the second symmetric function of the SU(2) gate.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [CRing K] {c s P Q fi : K}

/-- Sum of the two principal minors of `[x, y, w]` that involve the third column. -/
def minC {K : Type u} [Ops K] (x y w : K × K × K) : K :=
  (x.1 * w.2.2 - w.1 * x.2.2) + (y.2.1 * w.2.2 - w.2.1 * y.2.2)

/-- Quarter-turned partner of `minC`. -/
def minS {K : Type u} [Ops K] (x y w : K × K × K) : K :=
  (y.1 * w.2.2 - w.1 * y.2.2) - (x.2.1 * w.2.2 - w.2.1 * x.2.2)

/-- Leading two by two minor of the columns `x, y`. -/
def min2 {K : Type u} [Ops K] (x y : K × K × K) : K := x.1 * y.2.1 - y.1 * x.2.1

/-- Gauge expansion of the second symmetric function. -/
theorem second_gauge_split (U V : M3 K) (C S K' L : K) :
    ((U.mul (rotZ C S)).add (V.mul (rotZ K' L))).second
      = (C * C + S * S) * min2 U.c1 U.c2 + (K' * K' + L * L) * min2 V.c1 V.c2
        + (C * K' + S * L) * (min2 U.c1 V.c2 + min2 V.c1 U.c2)
        + (S * K' - C * L) * (min2 U.c1 V.c1 + min2 U.c2 V.c2)
        + (C * minC U.c1 U.c2 (U.add V).c3 + S * minS U.c1 U.c2 (U.add V).c3
          + K' * minC V.c1 V.c2 (U.add V).c3 + L * minS V.c1 V.c2 (U.add V).c3) := by
  exact cert [U.a11, U.a12, U.a13, U.a21, U.a22, U.a23, U.a31, U.a32, U.a33, V.a11, V.a12, V.a13,
      V.a21, V.a22, V.a23, V.a31, V.a32, V.a33, C, S, K', L]
    ((((⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩ : M3 Ex).mul (rotZ (X 18) (X 19))).add
      ((⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩ : M3 Ex).mul (rotZ (X 20) (X 21)))).second)
    ((fun U V : M3 Ex => (X 18 * X 18 + X 19 * X 19) * min2 U.c1 U.c2
        + (X 20 * X 20 + X 21 * X 21) * min2 V.c1 V.c2
        + (X 18 * X 20 + X 19 * X 21) * (min2 U.c1 V.c2 + min2 V.c1 U.c2)
        + (X 19 * X 20 - X 18 * X 21) * (min2 U.c1 V.c1 + min2 U.c2 V.c2)
        + (X 18 * minC U.c1 U.c2 (U.add V).c3 + X 19 * minS U.c1 U.c2 (U.add V).c3
          + X 20 * minC V.c1 V.c2 (U.add V).c3 + X 21 * minS V.c1 V.c2 (U.add V).c3))
      ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩ ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩)
    [] trivial

/-- Coefficient of the second symmetric function. -/
theorem second_C (h : Su2Gate c s P Q fi) : minC (closedU c s P Q fi).c1 (closedU c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 =
    8 * Q * s * ((2 * (c * c * c) + c * c - c - 1) * fi + (c - 1) * (2 * c + 1) * (P * P - Q * Q)) :=
  cert [c, s, P, Q, fi] (minC (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).c1 (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).c2 ((closedU (X 0) (X 1) (X 2) (X 3) (X 4)).add (closedV (X 0) (X 1) (X 2) (X 3) (X 4))).c3) (8 * X 3 * X 1 * ((2 * (X 0 * X 0 * X 0) + X 0 * X 0 - X 0 - 1) * X 4 + (X 0 - 1) * (2 * X 0 + 1) * (X 2 * X 2 - X 3 * X 3)))
        [(0, X 1 * X 1 + X 0 * X 0, 1),
          (pk 5 [0x4121415, 0xc023215, 0x4121414, 0xc023214, 0x8021413, 0x18123213, 0x4021213,
            0x2021013, 0x8021412, 0x18123212, 0x4021212, 0x3021012, 0x4121411, 0xc023211,
            0x4121211, 0x2121011, 0x4121410, 0xc023210, 0x4121210, 0x3121010], X 2 * X 2 + X 3 *
            X 3, 1),
          (pk 5 [0x2023012, 0x1121012, 0x2123010, 0x2021010], 8 * (1 - X 0) * ((1 + X 0) * (1 + X
            0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (pk 5 [0x4001415, 0x4103215, 0x4011614, 0x8113414, 0x4111414, 0x4101414, 0x4015214,
            0x4013214, 0x4003214, 0x2111014, 0x4001613, 0x8103413, 0x4101413, 0x4005213,
            0x4003213, 0x8111612, 0x4101612, 0x10013412, 0x8003412, 0x4011412, 0x4001412,
            0x8115212, 0x4105212, 0x4113212, 0x4103212, 0x2011212, 0x2001212, 0x2113012,
            0x2103012, 0x4011012, 0x4101611, 0x8003411, 0x4105211, 0x1111211, 0x1101211,
            0x1013011, 0x1003011, 0x1111011, 0x4011610, 0x4001610, 0x8113410, 0x8103410,
            0x4015210, 0x4005210, 0x1111210, 0x1101210, 0x1013010, 0x1003010, 0x1111010], X 4 *
            (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- Coefficient of the second symmetric function. -/
theorem second_S (h : Su2Gate c s P Q fi) : minS (closedU c s P Q fi).c1 (closedU c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 =
    -(8 * Q * c * (c - 1) * (1 + (P * P - Q * Q)) * (2 * c + 1)) :=
  cert [c, s, P, Q, fi] (minS (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).c1 (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).c2 ((closedU (X 0) (X 1) (X 2) (X 3) (X 4)).add (closedV (X 0) (X 1) (X 2) (X 3) (X 4))).c3) (-(8 * X 3 * X 0 * (X 0 - 1) * (1 + (X 2 * X 2 - X 3 * X 3)) * (2 * X 0 + 1)))
        [(pk 5 [0x4011605, 0x8113405, 0x4111405, 0x4015205, 0x4013205, 0x8111603, 0x10013403,
            0x4011403, 0x8115203, 0x4113203, 0x4011601, 0x8113401, 0x4015201], X 1 * X 1 + X 0 *
            X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (pk 5 [0x4101606, 0x8003406, 0x4001406, 0x4105206, 0x4103206, 0x4001605, 0x8103405,
            0x4101405, 0x4005205, 0x4003205, 0x4101624, 0x8003424, 0x4105224, 0x8001604,
            0x10103404, 0x4101404, 0x8005204, 0x4003204, 0x4001623, 0x8103423, 0x4005223,
            0x8101603, 0x10003403, 0x4001403, 0x8105203, 0x4103203, 0x2101203, 0x2003003,
            0x2101003, 0x4001622, 0x8103422, 0x4005222, 0x4101602, 0x8003402, 0x4105202,
            0x1001202, 0x1103002, 0x1001002, 0x4101621, 0x8003421, 0x4105221, 0x4001601,
            0x8103401, 0x4005201, 0x1001201, 0x1103001, 0x1001001], X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- Coefficient of the second symmetric function. -/
theorem second_K (h : Su2Gate c s P Q fi) : minC (closedV c s P Q fi).c1 (closedV c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 =
    -(8 * Q * s * ((c * c - c - 1) * fi + (c - 1) * (P * P - Q * Q))) :=
  cert [c, s, P, Q, fi] (minC (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).c1 (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).c2 ((closedU (X 0) (X 1) (X 2) (X 3) (X 4)).add (closedV (X 0) (X 1) (X 2) (X 3) (X 4))).c3) (-(8 * X 3 * X 1 * ((X 0 * X 0 - X 0 - 1) * X 4 + (X 0 - 1) * (X 2 * X 2 - X 3 * X 3))))
        [(0, X 1 * X 1 + X 0 * X 0, 1),
          (pk 5 [0x4021415, 0xc123215, 0x4021414, 0xc123214, 0x8121413, 0x18023213, 0x4121213,
            0x2121013, 0x8121412, 0x18023212, 0x4121212, 0x3121012, 0x4021411, 0xc123211,
            0x4021211, 0x2021011, 0x4021410, 0xc123210, 0x4021210, 0x3021010], X 2 * X 2 + X 3 *
            X 3, 1),
          (pk 5 [0x2123012, 0x1021012, 0x2023010, 0x2121010], 8 * (1 - X 0) * ((1 + X 0) * (1 + X
            0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (pk 5 [0x4101415, 0x4003215, 0x4111614, 0x8013414, 0x4011414, 0x4001414, 0x4115214,
            0x4113214, 0x4103214, 0x2011014, 0x4101613, 0x8003413, 0x4001413, 0x4105213,
            0x4103213, 0x8011612, 0x4001612, 0x10113412, 0x8103412, 0x4111412, 0x4101412,
            0x8015212, 0x4005212, 0x4013212, 0x4003212, 0x2111212, 0x2013012, 0x4111012,
            0x4001611, 0x8103411, 0x4005211, 0x1011211, 0x1101211, 0x1113011, 0x1003011,
            0x1011011, 0x4111610, 0x4101610, 0x8013410, 0x8003410, 0x4115210, 0x4105210,
            0x1011210, 0x1001210, 0x1113010, 0x1103010, 0x1011010], X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- Coefficient of the second symmetric function. -/
theorem second_L (h : Su2Gate c s P Q fi) : minS (closedV c s P Q fi).c1 (closedV c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 =
    8 * Q * c * (c - 1) * (1 + (P * P - Q * Q)) :=
  cert [c, s, P, Q, fi] (minS (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).c1 (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).c2 ((closedU (X 0) (X 1) (X 2) (X 3) (X 4)).add (closedV (X 0) (X 1) (X 2) (X 3) (X 4))).c3) (8 * X 3 * X 0 * (X 0 - 1) * (1 + (X 2 * X 2 - X 3 * X 3)))
        [(pk 5 [0x4111605, 0x8013405, 0x4011405, 0x4115205, 0x4113205, 0x8011603, 0x10113403,
            0x4111403, 0x8015203, 0x4013203, 0x4111601, 0x8013401, 0x4115201], X 1 * X 1 + X 0 *
            X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (pk 5 [0x4001606, 0x8103406, 0x4101406, 0x4005206, 0x4003206, 0x4101605, 0x8003405,
            0x4001405, 0x4105205, 0x4103205, 0x4001624, 0x8103424, 0x4005224, 0x8101604,
            0x10003404, 0x4001404, 0x8105204, 0x4103204, 0x4101623, 0x8003423, 0x4105223,
            0x8001603, 0x10103403, 0x4101403, 0x8005203, 0x4003203, 0x4101622, 0x8003422,
            0x4105222, 0x4001602, 0x8103402, 0x4005202, 0x1001202, 0x1103002, 0x1001002,
            0x4001621, 0x8103421, 0x4005221, 0x4101601, 0x8003401, 0x4105201, 0x1101201,
            0x1003001, 0x1101001], X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- Coefficient of the second symmetric function. -/
theorem second_sine (h : Su2Gate c s P Q fi) : min2 (closedU c s P Q fi).c1 (closedV c s P Q fi).c1 + min2 (closedU c s P Q fi).c2 (closedV c s P Q fi).c2 =
    s * (2 * (c * c) * (2 * c + 3) * (fi * fi) + 2 * (c - 1) * (2 * c + 1) * (P * P - Q * Q) * fi) :=
  cert [c, s, P, Q, fi] (min2 (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).c1 (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).c1 + min2 (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).c2 (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).c2) (X 1 * (2 * (X 0 * X 0) * (2 * X 0 + 3) * (X 4 * X 4) + 2 * (X 0 - 1) * (2 * X 0 + 1) * (X 2 * X 2 - X 3 * X 3) * X 4))
        [(0, X 1 * X 1 + X 0 * X 0, 1),
          (pk 5 [0x2122216, 0x2124016, 0x2022016, 0x3122215, 0x3124015, 0x5022015, 0x3022214,
            0x3024014, 0x1022014, 0x6022213, 0x6024013, 0x5122013, 0x920013, 0x3122012, 0x520012,
            0x3122211, 0x3124011, 0x820011, 0x1122210, 0x1124010, 0x420010], X 2 * X 2 + X 3 * X
            3, 1),
          (pk 5 [0x1122013, 0x1020013, 0x922012, 0x1020012, 0x1022011, 0x920011, 0x822010,
            0x520010], 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (pk 5 [0x2102216, 0x2004016, 0x2012415, 0x4114215, 0x4012215, 0x2016015, 0x4114015,
            0x2012015, 0x1012414, 0x2002414, 0x2114214, 0x4104214, 0x4012214, 0x8002214,
            0x1016014, 0x2006014, 0x4114014, 0x8104014, 0x3012014, 0x2002014, 0x4112413,
            0x1102413, 0x8014213, 0x2004213, 0x6112213, 0x1102213, 0x4116013, 0x1106013,
            0x6014013, 0x1004013, 0x2112013, 0x1002013, 0x2112412, 0x3102412, 0x4014212,
            0x6004212, 0x5112212, 0x7102212, 0x810212, 0x2116012, 0x3106012, 0x5014012,
            0x7004012, 0x3912012, 0x3102012, 0x2012411, 0x1002411, 0x4114211, 0x2104211,
            0x2012211, 0x1002211, 0x510211, 0x2016011, 0x1006011, 0x2114011, 0x1104011, 0x412011,
            0x1012410, 0x1002410, 0x2114210, 0x2104210, 0x1012210, 0x1002210, 0x510210,
            0x1016010, 0x1006010, 0x1114010, 0x1104010, 0x412010], X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- Coefficient of the second symmetric function. -/
theorem second_same (h : Su2Gate c s P Q fi) : min2 (closedU c s P Q fi).c1 (closedU c s P Q fi).c2 + min2 (closedV c s P Q fi).c1 (closedV c s P Q fi).c2 =
    0 :=
  cert [c, s, P, Q, fi] (min2 (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).c1 (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).c2 + min2 (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).c1 (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).c2) (0)
        [(pk 5 [0x4112407, 0x8014207, 0x8112207, 0x4116007, 0x8014007, 0x4112007, 0x2112406,
            0x4014206, 0x8112206, 0x2116006, 0x8014006, 0x6112006, 0x8012405, 0x10114205,
            0x12012205, 0x8016005, 0x12114005, 0x8012005, 0x4012404, 0x8114204, 0xe012204,
            0x4016004, 0xe114004, 0xa012004, 0x4112403, 0x8014203, 0xa112203, 0x4116003,
            0xa014003, 0x5112003, 0x2112402, 0x4014202, 0x6112202, 0x2116002, 0x6014002,
            0x3112002], X 1 * X 1 + X 0 * X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (pk 5 [0x4002408, 0x8104208, 0x8002208, 0x4006008, 0x8104008, 0x4002008, 0x2102407,
            0x4004207, 0x2106007, 0x2002007, 0x4002426, 0x8104226, 0x4002226, 0x4006026,
            0x4104026, 0xa102406, 0x14004206, 0x1a102206, 0xa106006, 0x1a004006, 0xe102006,
            0x2102425, 0x4004225, 0x2106025, 0x4002405, 0x8104205, 0x4002205, 0x4006005,
            0x4104005, 0x2102005, 0x6102424, 0xc004224, 0xa102224, 0x6106024, 0xa004024,
            0x8002404, 0x10104204, 0x18002204, 0x8006004, 0x18104004, 0xf002004, 0x2002423,
            0x4104223, 0x2002223, 0x2006023, 0x2104023, 0x2102403, 0x4004203, 0x4102203,
            0x2106003, 0x4004003, 0x2102003, 0x2002422, 0x4104222, 0x4002222, 0x2006022,
            0x4104022, 0x2102402, 0x4004202, 0x6102202, 0x2106002, 0x6004002, 0x3102002], X 4 *
            (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- Coefficient of the second symmetric function. -/
theorem second_cosine (h : Su2Gate c s P Q fi) : min2 (closedU c s P Q fi).c1 (closedV c s P Q fi).c2 + min2 (closedV c s P Q fi).c1 (closedU c s P Q fi).c2 =
    0 :=
  cert [c, s, P, Q, fi] (min2 (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).c1 (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).c2 + min2 (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).c1 (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).c2) (0)
        [(pk 5 [0x4012407, 0x8114207, 0x8012207, 0x4016007, 0x8114007, 0x4012007, 0x2012406,
            0x4114206, 0x8012206, 0x2016006, 0x8114006, 0x6012006, 0x8112405, 0x10014205,
            0x10112205, 0x8116005, 0x10014005, 0x8112005, 0x4112404, 0x8014204, 0xc112204,
            0x4116004, 0xc014004, 0xa112004, 0x4012403, 0x8114203, 0x8012203, 0x4016003,
            0x8114003, 0x5012003, 0x2012402, 0x4114202, 0x4012202, 0x2016002, 0x4114002,
            0x3012002], X 1 * X 1 + X 0 * X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (pk 5 [0x4102408, 0x8004208, 0x8102208, 0x4106008, 0x8004008, 0x4102008, 0x2002407,
            0x4104207, 0x2006007, 0x2102007, 0x4102426, 0x8004226, 0x4102226, 0x4106026,
            0x4004026, 0xa002406, 0x14104206, 0x18002206, 0xa006006, 0x18104006, 0xe002006,
            0x2002425, 0x4104225, 0x2006025, 0x4102405, 0x8004205, 0x4102205, 0x4106005,
            0x4004005, 0x2002005, 0x6002424, 0xc104224, 0x8002224, 0x6006024, 0x8104024,
            0x8102404, 0x10004204, 0x14102204, 0x8106004, 0x14004004, 0xf102004, 0x2102423,
            0x4004223, 0x2102223, 0x2106023, 0x2004023, 0x2002403, 0x4104203, 0x4002203,
            0x2006003, 0x4104003, 0x2002003, 0x2102422, 0x4004222, 0x2102222, 0x2106022,
            0x2004022, 0x2002402, 0x4104202, 0x4002202, 0x2006002, 0x4104002, 0x3002002], X 4 *
            (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- **Second symmetric function** of a closed SU(2) gate. -/
theorem su2_second_law (h : Su2Gate c s P Q fi) {C S K' L : K} (h1 : C * C + S * S = 1)
    (h2 : K' * K' + L * L = 1) :
    (gateS c s P Q C S K' L).second
      = (S * K' - C * L) * (s * (2 * (c * c) * (2 * c + 3) * (fi * fi) + 2 * (c - 1) * (2 * c + 1) * (P * P - Q * Q) * fi))
        + (C * (8 * Q * s * ((2 * (c * c * c) + c * c - c - 1) * fi + (c - 1) * (2 * c + 1) * (P * P - Q * Q)))
          + S * (-(8 * Q * c * (c - 1) * (1 + (P * P - Q * Q)) * (2 * c + 1)))
          + K' * (-(8 * Q * s * ((c * c - c - 1) * fi + (c - 1) * (P * P - Q * Q))))
          + L * (8 * Q * c * (c - 1) * (1 + (P * P - Q * Q)))) := by
  show (((gateU c s P Q).mul (rotZ C S)).add ((gateV c s P Q).mul (rotZ K' L))).second = _
  rw [gateU_closed h, gateV_closed h, second_gauge_split, h1, h2, second_cosine h, second_sine h,
    second_C h, second_S h, second_K h, second_L h]
  have h3 := second_same h
  generalize min2 (closedU c s P Q fi).c1 (closedU c s P Q fi).c2 = a at *
  generalize min2 (closedV c s P Q fi).c1 (closedV c s P Q fi).c2 = b at *
  refine congrArg (· + _) ?_
  exact lc1 [a, b, C, S, K', L, c, s, P, Q, fi] 1 h3
end

end HigherRankBarrington
