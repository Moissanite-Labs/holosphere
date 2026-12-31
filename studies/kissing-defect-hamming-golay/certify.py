#!/usr/bin/env python3
"""Exact generator for the finite-shell/Hamming/Golay certificate.

The core arithmetic uses only integers and fractions.Fraction.  This file is
the generator side of the study; verify.py is a separate implementation and
shares no module with this file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import sys

Q = Fraction
MASK64 = (1 << 64) - 1
HERE = Path(__file__).resolve().parent
CERT_PATH = HERE / "certificate.json"


class CertificateError(Exception):
    pass


def require(condition: bool, code: str) -> None:
    if type(condition) is not bool or not condition:
        raise CertificateError(code)


def factorial(n: int) -> int:
    require(type(n) is int and n >= 0, "factorial-domain")
    out = 1
    for k in range(2, n + 1):
        out *= k
    return out


def comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return factorial(n) // (factorial(k) * factorial(n - k))


def gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)


def lcm(a: int, b: int) -> int:
    return a // gcd(a, b) * b


def rational(x: Fraction) -> str:
    require(type(x) is Fraction, "rational-type")
    return str(x)


def canonical_json(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Extended Hamming [16,11,4], its bit-zero transversal, and the Delsarte cap.
# ---------------------------------------------------------------------------


def extended_hamming_words() -> list[int]:
    words = []
    for x in range(1 << 16):
        syndrome = 0
        for i in range(16):
            if (x >> i) & 1:
                syndrome ^= 16 + i
        if syndrome == 0:
            words.append(x)
    require(len(words) == 2048, "hamming-size")
    weights = Counter(x.bit_count() for x in words)
    require(weights == {0: 1, 4: 140, 6: 448, 8: 870, 10: 448, 12: 140, 16: 1}, "hamming-enumerator")
    return words


def gf2_completion(words: list[int], size: int) -> bool:
    span = [0]
    for x in sorted(words):
        if x not in span:
            if len(span) * 2 > size:
                return False
            span = span + [y ^ x for y in span]
    return len(span) == size and set(span) == set(words)


def krawtchouk(n: int, j: int, x: int) -> int:
    total = 0
    for i in range(j + 1):
        total += ((-1) ** i) * comb(x, i) * comb(n - x, j - i)
    return total


def bareiss_determinant(rows: list[list[int]]) -> int:
    n = len(rows)
    matrix = [list(row) for row in rows]
    sign = 1
    previous = 1
    for k in range(n - 1):
        if matrix[k][k] == 0:
            pivot = -1
            for i in range(k + 1, n):
                if matrix[i][k] != 0:
                    pivot = i
                    break
            require(pivot >= 0, "bareiss-singular")
            matrix[k], matrix[pivot] = matrix[pivot], matrix[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                matrix[i][j] = (matrix[i][j] * matrix[k][k] - matrix[i][k] * matrix[k][j]) // previous
        previous = matrix[k][k]
    return sign * matrix[n - 1][n - 1]


def hamming_certificate() -> dict:
    code = extended_hamming_words()
    transversal = [x for x in code if (x & 1) == 0]
    require(len(transversal) == 1024, "transversal-size")
    require(len({x ^ 65535 for x in transversal}.intersection(transversal)) == 0, "complement-free")
    require(gf2_completion(transversal, 1024), "transversal-subgroup")
    rank_words = [0, 60, 90, 102, 150, 170, 204, 240, 780, 1290, 1542, 2310, 4382, 8466, 16660, 33048]
    require(all(x in transversal for x in rank_words), "rank-word-membership")
    sign_rows = [[1 if (x >> j) & 1 else -1 for j in range(16)] for x in rank_words]
    rank_determinant = bareiss_determinant(sign_rows)
    require(abs(rank_determinant) == 2097152, "ambient-rank-determinant")

    counts = Counter()
    fp_acc = Q(0)
    strict_collisions = 0
    boundary_pairs = 0
    max_inner = Q(-2)
    min_inner = Q(2)
    for i, a in enumerate(transversal):
        for b in transversal[i + 1:]:
            d = (a ^ b).bit_count()
            counts[d] += 1
            inner = Q(8 - d, 8)
            max_inner = max(max_inner, inner)
            min_inner = min(min_inner, inner)
            fp_acc += inner * inner
            if inner > Q(1, 2):
                strict_collisions += 1
            if inner == Q(1, 2):
                boundary_pairs += 1
    require(set(counts) == {4, 6, 8, 10, 12}, "distance-spectrum")
    require(sum(counts.values()) == 1024 * 1023 // 2, "pair-count")
    frame_potential = fp_acc / Q(1024 * 1023 // 2)
    welch = Q(1024 - 16, 16 * 1023)
    require(frame_potential == welch, "hamming-tight-frame")

    witness = [0, 65535, 60, 1478]
    distances = []
    for i, a in enumerate(witness):
        for b in witness[i + 1:]:
            distances.append((a ^ b).bit_count())
    require(distances == [16, 4, 6, 12, 10, 8], "rainbow-witness-distances")
    require(len(set(distances)) == 6, "rainbow-witness-rainbow")
    require(witness[2] in transversal and witness[3] in transversal, "rainbow-witness-membership")
    require(witness[1] not in transversal and witness[1] == (witness[0] ^ 65535), "word-1025-complement")

    coefficients = [6, 6, 3, 3, 1, 1]
    values = []
    for x in range(16):
        values.append(sum(a * krawtchouk(15, j, x) for j, a in enumerate(coefficients)))
    require(values[0] == 6144, "delsarte-f0")
    require(all(values[x] == 0 for x in (4, 6, 8, 10, 12)), "delsarte-roots")
    require(values[0] // coefficients[0] == 1024, "delsarte-bound")

    return {
        "length": 16,
        "ambient_sphere": "S^15 after centring the length-16 cube at (1/2)^16",
        "integer_radius_squared": 4,
        "words": len(transversal),
        "construction": "zero-syndrome extended Hamming code; canonical bit-zero complement transversal",
        "pair_distance_counts": {str(k): counts[k] for k in sorted(counts)},
        "spectrum": [4, 6, 8, 10, 12],
        "one_word_per_complement_pair": True,
        "transversal_is_subgroup": True,
        "ambient_linear_rank": 16,
        "rank_certificate_words": rank_words,
        "rank_determinant_magnitude": abs(rank_determinant),
        "rainbow_k4_free": True,
        "rainbow_reason": "only five edge labels occur, while a rainbow K4 needs six distinct labels",
        "word_1025_counterexample": {
            "added_word": 65535,
            "four_words": witness,
            "lexicographic_pair_distances": distances,
        },
        "delsarte_length15_cap": {
            "coefficients": coefficients,
            "f0": values[0],
            "spectrum_values": {str(x): values[x] for x in (4, 6, 8, 10, 12)},
            "bound": 1024,
        },
        "unit_sphere_metrics": {
            "max_inner_product": rational(max_inner),
            "min_inner_product": rational(min_inner),
            "angular_margin": rational(Q(1) - max_inner),
            "strict_collision_pairs": strict_collisions,
            "boundary_pairs": boundary_pairs,
            "frame_potential": rational(frame_potential),
            "welch_bound": rational(welch),
            "welch_excess": rational(frame_potential - welch),
        },
    }


# ---------------------------------------------------------------------------
# Exact rational unit-sphere baselines.
# ---------------------------------------------------------------------------


def mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def small_vector(seed: int, index: int) -> list[int]:
    state = (seed * 0x9E3779B97F4A7C15 + index) & MASK64
    out = []
    for j in range(15):
        while True:
            state = mix64(state ^ (j * 0x100000001B3))
            digit = state & 7
            if digit < 7:
                out.append(digit - 3)
                break
    return out


def stereographic_seed_points(seed: int, count: int = 1024) -> list[tuple[tuple[int, ...], int, int]]:
    points = []
    seen = set()
    index = 0
    while len(points) < count:
        a = tuple(small_vector(seed, index))
        index += 1
        aa = sum(v * v for v in a)
        if aa and a not in seen:
            seen.add(a)
            points.append((a, aa, aa + 64))
    require(len(points) == count and len(seen) == count, "random-point-uniqueness")
    require(all((aa - 64) * (aa - 64) + 256 * aa == (aa + 64) * (aa + 64) for _, aa, _ in points), "random-unit-norm")
    return points


def stereographic_pair(a_row, b_row) -> tuple[int, int]:
    a, aa, sa = a_row
    b, bb, sb = b_row
    zz = sum(x * y for x, y in zip(a, b))
    numerator = (aa - 64) * (bb - 64) + 256 * zz
    denominator = sa * sb
    return numerator, denominator


def exact_pair_statistics(rows, pair_numeric) -> dict:
    count = len(rows)
    pair_total = count * (count - 1) // 2
    denominators = sorted({row[2] for row in rows})
    base = 1
    for den in denominators:
        base = lcm(base, den)
    common = base * base
    common_sq = common * common
    max_num = -(10**30)
    max_den = 1
    min_num = 10**30
    min_den = 1
    fp_num = 0
    collisions = 0
    boundary = 0
    for i in range(count):
        for j in range(i + 1, count):
            num, den = pair_numeric(rows[i], rows[j])
            if num * max_den > max_num * den:
                max_num, max_den = num, den
            if num * min_den < min_num * den:
                min_num, min_den = num, den
            if 2 * num > den:
                collisions += 1
            elif 2 * num == den:
                boundary += 1
            scale = common // den
            fp_num += num * num * scale * scale
    frame = Q(fp_num, common_sq * pair_total)
    welch = Q(count - 16, 16 * (count - 1))
    max_inner = Q(max_num, max_den)
    min_inner = Q(min_num, min_den)
    return {
        "max_inner_product": rational(max_inner),
        "min_inner_product": rational(min_inner),
        "angular_margin": rational(Q(1) - max_inner),
        "half_threshold_margin": rational(Q(1, 2) - max_inner),
        "strict_collision_pairs": collisions,
        "boundary_pairs": boundary,
        "frame_potential": rational(frame),
        "welch_bound": rational(welch),
        "welch_excess": rational(frame - welch),
    }


def hypercube_pair(a_row, b_row) -> tuple[int, int]:
    hd = (a_row[0] ^ b_row[0]).bit_count()
    return 10 - 2 * hd, 10


def hypercube_rows() -> list[tuple[int, int, int]]:
    return [(x, 10, 10) for x in range(1024)]


def baseline_certificate(hamming_metrics: dict) -> dict:
    seeds = [101, 202, 303]
    random_rows = []
    for seed in seeds:
        rows = stereographic_seed_points(seed)
        random_rows.append({"seed": seed, "unit_norm_exact": True, **exact_pair_statistics(rows, stereographic_pair)})
    cube = exact_pair_statistics(hypercube_rows(), hypercube_pair)

    ham_max = Q(hamming_metrics["max_inner_product"])
    ham_collisions = hamming_metrics["strict_collision_pairs"]
    ham_excess = Q(hamming_metrics["welch_excess"])
    baseline_maxima = [Q(row["max_inner_product"]) for row in random_rows] + [Q(cube["max_inner_product"])]
    baseline_collisions = [row["strict_collision_pairs"] for row in random_rows] + [cube["strict_collision_pairs"]]
    baseline_excess = [Q(row["welch_excess"]) for row in random_rows] + [Q(cube["welch_excess"])]
    comparisons = {
        "angular_margin_strictly_exceeds_every_baseline": all(ham_max < x for x in baseline_maxima),
        "collision_count_strictly_below_every_baseline": all(ham_collisions < x for x in baseline_collisions),
        "welch_excess_no_worse_than_every_baseline": all(ham_excess <= x for x in baseline_excess),
    }
    require(all(comparisons.values()), "baseline-comparison")
    return {
        "random_stereographic": {
            "parameter_denominator": 8,
            "coordinate_alphabet": [-3, -2, -1, 0, 1, 2, 3],
            "parameter_dimension": 15,
            "seeds": random_rows,
        },
        "naive_hypercube": {
            "description": "all 1024 ten-bit cube vertices embedded in the first ten coordinates",
            "unit_norm_exact": True,
            **cube,
        },
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# Golay, E8, Leech, and spherical-shell invariants.
# ---------------------------------------------------------------------------


def golay_rows() -> list[int]:
    generator = sum(1 << j for j in (0, 1, 5, 6, 7, 9, 11))
    rows = []
    for shift in range(12):
        raw = generator << shift
        rows.append(raw | ((raw.bit_count() & 1) << 23))
    return rows


def golay_words() -> list[int]:
    rows = golay_rows()
    words = [0]
    for row in rows:
        words = words + [x ^ row for x in words]
    require(len(words) == 4096 and len(set(words)) == 4096, "golay-dimension")
    weights = Counter(x.bit_count() for x in words)
    require(weights == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}, "golay-enumerator")
    for i, a in enumerate(rows):
        for b in rows[i:]:
            require((a & b).bit_count() % 2 == 0, "golay-self-dual-rows")
    return words


def signed_pair_shell(dimension: int, magnitude: int) -> list[tuple[int, ...]]:
    points = []
    for i, j in combinations(range(dimension), 2):
        for x, y in product((-magnitude, magnitude), repeat=2):
            row = [0] * dimension
            row[i] = x
            row[j] = y
            points.append(tuple(row))
    return points


def e8_shell() -> list[tuple[int, ...]]:
    points = signed_pair_shell(8, 2)
    for signs in product((-1, 1), repeat=8):
        if sum(1 for x in signs if x < 0) % 2 == 0:
            points.append(tuple(signs))
    require(len(points) == 240 and len(set(points)) == 240, "e8-count")
    return points


def e8_lattice_member(x: tuple[int, ...]) -> bool:
    even_half = []
    odd_half = []
    even_ok = all(v % 2 == 0 for v in x)
    odd_ok = all((v - 1) % 2 == 0 for v in x)
    if even_ok:
        even_half = [v // 2 for v in x]
    if odd_ok:
        odd_half = [(v - 1) // 2 for v in x]
    return (even_ok and sum(even_half) % 2 == 0) or (odd_ok and sum(odd_half) % 2 == 0)


def leech_shell() -> tuple[list[tuple[int, ...]], dict]:
    words = golay_words()
    points = []
    pair_part = signed_pair_shell(24, 4)
    points.extend(pair_part)

    octad_part = []
    octads = [x for x in words if x.bit_count() == 8]
    require(len(octads) == 759, "octad-count")
    for word in octads:
        support = [j for j in range(24) if (word >> j) & 1]
        for signs in range(128):
            row = [0] * 24
            negatives = 0
            for pos, bit in enumerate(support[:-1]):
                if (signs >> pos) & 1:
                    row[bit] = -2
                    negatives += 1
                else:
                    row[bit] = 2
            if negatives & 1:
                row[support[-1]] = -2
            else:
                row[support[-1]] = 2
            octad_part.append(tuple(row))
    points.extend(octad_part)

    shifted_part = []
    for word in words:
        base = [-1 if (word >> j) & 1 else 1 for j in range(24)]
        for j in range(24):
            row = list(base)
            row[j] *= -3
            shifted_part.append(tuple(row))
    points.extend(shifted_part)
    require(len(points) == 196560, "leech-count")
    require(len(set(points)) == 196560, "leech-uniqueness")
    return points, {
        "signed_pair_family": len(pair_part),
        "octad_family": len(octad_part),
        "shifted_golay_family": len(shifted_part),
    }


def leech_lattice_member(x: tuple[int, ...], golay: set[int]) -> bool:
    b = x[0] & 1
    if any((v & 1) != b for v in x):
        return False
    if sum(x) % 8 != (4 * b) % 8:
        return False
    word = 0
    for j, v in enumerate(x):
        if ((v - b) // 2) & 1:
            word |= 1 << j
    return word in golay


def norm_sq(x: tuple[int, ...]) -> int:
    return sum(v * v for v in x)


def dot(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    return sum(x * y for x, y in zip(a, b))


def prod_int(values) -> int:
    out = 1
    for x in values:
        out *= x
    return out


def moment_matches(hist: Counter, dimension: int, radius_sq: int, degree: int) -> bool:
    total = sum(hist.values())
    raw = sum((value ** degree) * multiplicity for value, multiplicity in hist.items())
    if degree == 0:
        expected = total
    elif degree & 1:
        expected = 0
    else:
        expected = total * (radius_sq ** degree) * Q(
            prod_int(range(1, degree, 2)), prod_int(range(dimension, dimension + degree - 1, 2))
        )
    return Q(raw) == expected


def shell_invariants(name: str, points: list[tuple[int, ...]], dimension: int, radius_sq: int,
                     expected_contacts: int, design_degree: int) -> dict:
    require(all(norm_sq(x) == radius_sq for x in points), name + "-norms")
    pointset = set(points)
    require(all(tuple(-v for v in x) in pointset for x in points), name + "-antipodal")
    first = points[0]
    hist = Counter(dot(first, x) for x in points)
    require(sum(hist.values()) == len(points), name + "-histogram-total")
    contacts = len(points) + len(points) * hist[radius_sq // 2] // 2
    require(contacts == expected_contacts, name + "-contacts")
    moments = {str(k): moment_matches(hist, dimension, radius_sq, k) for k in range(design_degree + 1)}
    require(all(moments.values()), name + "-design-moments")
    return {
        "count": len(points),
        "squared_length": radius_sq,
        "representative": list(first),
        "inner_product_histogram": {str(k): hist[k] for k in sorted(hist)},
        "contacts_including_origin": contacts,
        "spherical_moments_certified_through_degree": design_degree,
        "moment_matches": moments,
        "antipodal_symmetry_verified": True,
    }


def lattice_certificate() -> dict:
    d3 = signed_pair_shell(3, 1)
    d4 = signed_pair_shell(4, 1)
    e8 = e8_shell()
    require(all(sum(x) % 2 == 0 for x in d3 + d4), "d3-d4-even-sum")
    require(all(e8_lattice_member(x) for x in e8), "e8-lattice-membership")
    leech, families = leech_shell()
    golay = set(golay_words())
    require(all(leech_lattice_member(x, golay) for x in leech), "leech-lattice-membership")

    weights = Counter(x.bit_count() for x in golay)
    return {
        "golay": {
            "parameters": [24, 12, 8],
            "word_count": len(golay),
            "weight_enumerator": {str(k): weights[k] for k in sorted(weights)},
            "enumerator_palindromic": weights[8] == weights[16] and weights[0] == weights[24],
            "self_dual_row_certificate": True,
            "octads": weights[8],
        },
        "shells": {
            "D3": shell_invariants("D3", d3, 3, 2, 36, 3),
            "D4": shell_invariants("D4", d4, 4, 2, 120, 5),
            "E8": shell_invariants("E8", e8, 8, 8, 6960, 7),
            "Leech": {
                **shell_invariants("Leech", leech, 24, 32, 452284560, 11),
                "construction_family_counts": families,
            },
        },
    }


# ---------------------------------------------------------------------------
# Exact rational comparisons behind the finite-shell defect envelopes.
# ---------------------------------------------------------------------------


def cos_taylor(x: Fraction, terms: int) -> Fraction:
    total = Q(0)
    for k in range(terms + 1):
        total += ((-1) ** k) * (x ** (2 * k)) / factorial(2 * k)
    return total


def sin_taylor(x: Fraction, terms: int) -> Fraction:
    total = Q(0)
    for k in range(terms + 1):
        total += ((-1) ** k) * (x ** (2 * k + 1)) / factorial(2 * k + 1)
    return total


def cap_lower(x: Fraction) -> Fraction:
    return (x - sin_taylor(2 * x, 12) / 2) / Q(355, 113)


def cap_upper(x: Fraction) -> Fraction:
    return (x - sin_taylor(2 * x, 13) / 2) / Q(314159, 100000)


def dimension_three_checks() -> dict:
    checks = 0

    def yes(condition: bool, label: str) -> None:
        nonlocal checks
        require(condition, "d3-" + label)
        checks += 1

    pi_lo, pi_hi = Q(314159, 100000), Q(355, 113)
    q, h = Q(147, 250), Q(817, 1000)
    yes(1 / q > Q(158731, 100000) and 2 * q * q < 1, "radius")
    yes(0 < q < h < 1 and 9 * h * h > 6, "triple")
    yes(3 * q * q < 4 * h * h - 1, "triangle-cover")
    yes(cos_taylor(Q(31, 50), 10) < h, "arc-length")
    yes(cos_taylor(Q(3, 4), 11) > q / h, "face-clearance")
    yes(cos_taylor(Q(2, 5), 11) > Q(9, 10), "cap-area")
    yes(2 * pi_lo * (1 - cos_taylor(Q(23, 20), 10)) > Q(5, 2), "face-area")
    yes(Q(1733, 1000) ** 2 > 3 and 6 * pi_lo * (1 - Q(1733, 2000)) > Q(5, 2), "sectors")
    yes(Q(5, 2) * (4 * pi_lo - Q(5, 2)) > (8 * Q(31, 50)) ** 2, "perimeter")

    g, j = Q(209868, 100000), Q(61285, 100000)
    yes(cos_taylor(g, 11) > (Q(1, 2) - h * h) / (1 - h * h), "lens-corner")
    cj = cos_taylor(j, 11)
    yes(cj > 0 and cj * cj * 3 * (1 - h * h) > h * h, "lens-centre")
    lens = Q(661, 100000)
    yes(pi_hi - g - 2 * h * j < 2 * pi_lo * lens, "lens-area")
    lower, upper, sine_lower = Q(94681, 100000), Q(94682, 100000), Q(32175, 100000)
    yes(q * h < lower and (lower - q * h) ** 2 < (1 - q * q) * (1 - h * h), "cosine-lower")
    yes((1 - q * q) * (1 - h * h) < (upper - q * h) ** 2, "cosine-upper")
    yes(0 < sine_lower and sine_lower * sine_lower < 1 - upper * upper, "sine")
    exposure = Q(119, 2000)
    rows = []
    for k in range(5, 12):
        union = k * (1 - h) / 2 - (3 * k - (6 if k == 5 else 8)) * lens
        limit = (12 - k) * (Q(63, 1000) if k == 5 else exposure)
        yes(0 < union < 1 and 1 - 2 * union > -lower, "expansion-" + str(k))
        endpoint = upper if 2 * union <= 1 else lower
        residual = 1 + (1 - 2 * union) * endpoint - 2 * limit
        yes(0 < residual and residual * residual < 4 * union * (1 - union) * sine_lower * sine_lower,
            "exposure-" + str(k))
        rows.append({"degree": k, "union_lower": rational(union), "exposure_limit": rational(limit)})
    yes(Q(7547, 10000) ** 2 * Q(603, 500) ** 3 < 1, "volume-area")
    yes(Q(603, 500) * q * q > 7 * exposure, "surface-coefficient")
    yes(Q(7, 3) ** 3 < 13, "degree-five-deletion")
    yes(Q(5, 2) ** 3 > 13 and (q + (1 - q) * Q(2, 5)) ** 2 > 7 * Q(63, 1000), "small-packing")
    for n in range(1, 6):
        yes((6 * n - n * (n - 1) // 2) ** 3 > Q(7, 2) ** 3 * n * n, "base-" + str(n))
    return {
        "coefficient": "7/2",
        "tau": 12,
        "rational_comparisons": checks,
        "radius": rational(1 / q),
        "lens_limit": rational(lens),
        "rows": rows,
    }


def dimension_four_checks() -> dict:
    pi_lo, pi_hi = Q(314159, 100000), Q(355, 113)
    t = Q(297, 500)
    root = Q(1732051, 1000000)
    require(root * root > 3 and pi_hi / 6 < t < pi_lo / 3, "d4-angular-range")
    require(1 - 2 * sin_taylor(t, 12) ** 2 > Q(1, 4), "d4-projected-code")
    small = Q(1, 6) - root / (4 * pi_lo)
    cut = (cap_upper(t) - small - (sin_taylor(t, 13) ** 2 - Q(1, 4)) / (root * pi_hi)) / 2
    require(0 < small and 0 < cut, "d4-cell-area-signs")
    ratio = Q(29, 50)
    radii = (1463, 1510, 1565, 1621, 1678, 1734, 1792, 1852, 1914, 1978)
    rows = []
    for k, numerator in enumerate(radii, 12):
        x = Q(numerator, 1000)
        area = k * (cap_lower(t) - min(12, k - 1) * cut)
        require(cap_upper(x) < area < 1, "d4-union-" + str(k))
        require(24 * (1 - cap_lower(x + pi_lo / 3 - t)) < (24 - k) * ratio, "d4-exposure-" + str(k))
        rows.append({"degree": k, "radius_milliradians": numerator})
    for k in (22, 23):
        require(23 - k < ratio * (24 - k), "d4-completion-" + str(k))
    coefficient = Q(16, 5)
    require((coefficient * ratio) ** 4 < 12, "d4-blichfeldt")
    require((3 * coefficient / 4) ** 4 < 34, "d4-deletion")
    require(Q(3, 2) * (1 + Q(2, 5)) ** 3 > coefficient and Q(5, 2) ** 4 > 34, "d4-small")
    return {
        "coefficient": rational(coefficient),
        "tau": 24,
        "exposure_ratio": rational(ratio),
        "cap_rows": rows,
        "powered_comparison": "12*(50/29)^4 > (16/5)^4",
    }


def expand_gegenbauer(dimension: int, roots: list[Fraction]) -> list[Fraction]:
    row = [Q(1)]
    for a in roots:
        out = [Q(0)] * (len(row) + 1)
        for k, value in enumerate(row):
            out[k] -= a * value
            out[k + 1] += value * Q(k + dimension - 2, 2 * k + dimension - 2)
            if k:
                out[k - 1] += value * Q(k, 2 * k + dimension - 2)
        row = out
    require(row[0] > 0, "gegenbauer-positive-mean")
    return [x / row[0] for x in row]


def harmonic_dimension_checks(dimension: int) -> dict:
    if dimension == 8:
        tau, j, s, cap = 240, Q(7, 100), Q(59, 100), Q(1153, 1000)
        roots_a = [Q(-1, 2), Q(0)]
        roots_b = [Q(-700, 1000), Q(-304, 1000), Q(151, 1000)]
        constants = (71667, 86016)
    else:
        require(dimension == 24, "harmonic-dimension")
        tau, j, s, cap = 196560, Q(3, 1000), Q(11, 20), Q(259, 200)
        roots_a = [Q(-1, 2), Q(-1, 4), Q(0), Q(1, 4)]
        roots_b = [Q(-592, 1000), Q(-371, 1000), Q(-144, 1000), Q(88, 1000), Q(319, 1000)]
        constants = (200841, 323570)
    require(0 < j < Q(1, 2) < s and 2 * s * s <= 1 and cap >= 1, "harmonic-signs")
    f = expand_gegenbauer(dimension, [-1, Q(1, 2), 1 - 1 / j] + roots_a * 2)
    qpoly = expand_gegenbauer(dimension, [s] + roots_b * 2)
    require(sum(f) == tau and min(f) > 0 and len(f) == len(qpoly), "harmonic-kissing")
    variances = []
    for k in range(1, len(f)):
        hdim = comb(k + dimension - 1, k) - (comb(k + dimension - 3, k - 2) if k >= 2 else 0)
        require(qpoly[k] * qpoly[k] <= cap * hdim * f[k], "harmonic-variance-" + str(k))
        variances.append({"degree": k, "harmonic_dimension": hdim})
    pi_hi = Q(355, 113)
    delta = pi_hi ** (dimension // 2) / (384 if dimension == 8 else factorial(12))
    volumes = [Q(2, (dimension + 2) * 2 ** (dimension // 2)), 1 / ((2 ** dimension) * delta)]
    factor = tau * (2 * s) ** (dimension - 1) / (2 * cap)
    coefficient_checks = []
    for numerator, volume in zip(constants, volumes):
        candidate = Q(numerator, 10000)
        require(candidate ** dimension < (factor ** dimension) * (volume ** (dimension - 1)),
                "defect-power-" + str(dimension) + "-" + str(numerator))
        coefficient_checks.append(rational(candidate))
    return {
        "coefficient": coefficient_checks[0],
        "limit_inferior_lower_coefficient": coefficient_checks[1],
        "tau": tau,
        "s": rational(s),
        "C": rational(cap),
        "f_coefficients": [rational(x) for x in f],
        "q_coefficients": [rational(x) for x in qpoly],
        "variance_rows": variances,
    }


def powered_envelope_holds(dimension: int, n: int, contacts: int) -> bool:
    table = {
        3: (12, Q(7, 2)),
        4: (24, Q(16, 5)),
        8: (240, Q(71667, 10000)),
        24: (196560, Q(200841, 10000)),
    }
    require(dimension in table and type(n) is int and n > 0 and type(contacts) is int and contacts >= 0,
            "envelope-input-domain")
    tau, coefficient = table[dimension]
    defect = tau * n // 2 - contacts
    require(tau * n % 2 == 0, "envelope-integral-defect")
    return defect ** dimension >= (coefficient ** dimension) * (n ** (dimension - 1))


def powered_envelope_samples() -> list[dict]:
    rows = [
        {"dimension": 3, "n": 1, "contacts": 0},
        {"dimension": 3, "n": 13, "contacts": 36},
        {"dimension": 4, "n": 25, "contacts": 120},
        {"dimension": 8, "n": 241, "contacts": 6960},
        {"dimension": 24, "n": 196561, "contacts": 452284560},
    ]
    for row in rows:
        row["powered_exact_comparison"] = powered_envelope_holds(row["dimension"], row["n"], row["contacts"])
        require(row["powered_exact_comparison"], "powered-envelope-sample")
    return rows


def defect_certificate() -> dict:
    return {
        "operator": "D=tau_d*n/2-m, with D >= c_d*n^(1-1/d) for the stated unconditional finite-shell envelopes",
        "dimensions": {
            "3": dimension_three_checks(),
            "4": dimension_four_checks(),
            "8": harmonic_dimension_checks(8),
            "24": harmonic_dimension_checks(24),
        },
        "powered_envelope_samples": powered_envelope_samples(),
        "scope": "general finite separated sets; no antipodal symmetry is assumed in the defect operator",
    }


# ---------------------------------------------------------------------------
# Payload assembly and output.
# ---------------------------------------------------------------------------


def build_payload() -> dict:
    hamming = hamming_certificate()
    baselines = baseline_certificate(hamming["unit_sphere_metrics"])
    payload = {
        "schema_version": "kissing-defect-hamming-golay-v1",
        "arithmetic": {
            "core": "int and fractions.Fraction only",
            "core_float_literals": 0,
            "bare_assert_statements": 0,
            "gpu_runs": 0,
            "weights": 0,
        },
        "hamming": hamming,
        "exact_q_baselines": baselines,
        "defect_envelopes": defect_certificate(),
        "lattices": lattice_certificate(),
        "scope_guard": {
            "lattice_shells": "D3, D4, E8 and Leech shell antipodality is explicitly enumerated",
            "arbitrary_spherical_codes": "no antipodal symmetry inference is made",
            "antipodal_guard": "ENFORCED",
        },
        "negative_controls": {
            "required_minimum": 15,
            "expected_passed": 22,
            "includes": ["word-1025", "antipodal-assumption", "Golay mutation", "Leech mutation", "defect-coefficient mutation"],
        },
    }
    return payload


def write_certificate(path: Path) -> dict:
    payload = build_payload()
    digest = hashlib.sha256(canonical_json(payload)).hexdigest()
    envelope = {
        "schema_version": "kissing-defect-hamming-golay-envelope-v1",
        "payload_sha256": digest,
        "payload": payload,
    }
    path.write_bytes(canonical_json(envelope))
    return envelope


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--standalone", action="store_true")
    args = parser.parse_args()
    if args.write:
        envelope = write_certificate(CERT_PATH)
    else:
        payload = build_payload()
        envelope = {
            "schema_version": "kissing-defect-hamming-golay-envelope-v1",
            "payload_sha256": hashlib.sha256(canonical_json(payload)).hexdigest(),
            "payload": payload,
        }
    if args.standalone or not args.write:
        sys.stdout.buffer.write(canonical_json(envelope))
    else:
        print(json.dumps({"status": "WRITTEN", "payload_sha256": envelope["payload_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
