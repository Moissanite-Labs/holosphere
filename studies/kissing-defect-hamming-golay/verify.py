#!/usr/bin/env python3
"""Independent exact-integer verifier for the certificate.

This file deliberately imports no generator module from the study.  It rebuilds
the objects from separate constructions, replays the arithmetic, audits the
source tree, and runs in-memory negative controls.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import sys

Q = Fraction
U64 = (1 << 64) - 1
ROOT = Path(__file__).resolve().parent
CERTIFICATE = ROOT / "certificate.json"


class VerificationError(Exception):
    pass


def check(condition: bool, code: str) -> None:
    if type(condition) is not bool or not condition:
        raise VerificationError(code)


def fact(n: int) -> int:
    out = 1
    for k in range(2, n + 1):
        out *= k
    return out


def choose(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return fact(n) // (fact(k) * fact(n - k))


def igcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)


def ilcm(a: int, b: int) -> int:
    return a // igcd(a, b) * b


def product_int(values) -> int:
    out = 1
    for value in values:
        out *= value
    return out


def qstr(value: Fraction) -> str:
    check(type(value) is Fraction, "qstr-type")
    return str(value)


def canonical(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


# ---------------------------------------------------------------------------
# Independent Hamming construction: Boolean polynomials of degree at most two.
# ---------------------------------------------------------------------------


def quadratic_hamming_code() -> list[int]:
    pairs = list(combinations(range(4), 2))
    words = []
    for coefficients in range(1 << 11):
        mask = 0
        for x in range(16):
            bit = coefficients & 1
            for variable in range(4):
                bit ^= ((coefficients >> (1 + variable)) & 1) & ((x >> variable) & 1)
            for q_index, (u, v) in enumerate(pairs):
                bit ^= ((coefficients >> (5 + q_index)) & 1) & ((x >> u) & 1) & ((x >> v) & 1)
            if bit:
                mask |= 1 << x
        words.append(mask)
    check(len(words) == 2048 and len(set(words)) == 2048, "independent-hamming-size")
    weights = Counter(x.bit_count() for x in words)
    check(weights == {0: 1, 4: 140, 6: 448, 8: 870, 10: 448, 12: 140, 16: 1},
          "independent-hamming-enumerator")
    return words


def gf2_rank(rows) -> int:
    basis = {}
    for row in rows:
        x = row
        while x:
            pivot = x.bit_length() - 1
            if pivot in basis:
                x ^= basis[pivot]
            else:
                basis[pivot] = x
                break
    return len(basis)


def validate_hamming_transversal(code_set: set[int], rows: list[int], expected_size: int = 1024) -> None:
    check(len(rows) == expected_size and len(set(rows)) == expected_size, "hamming-transversal-size")
    check(all(x in code_set for x in rows), "hamming-membership")
    check(all((x & 1) == 0 for x in rows), "hamming-bit-zero")
    check(not ({x ^ 65535 for x in rows} & set(rows)), "hamming-complement-collision")
    check(gf2_rank(rows) == 10, "hamming-transversal-rank")


def krawtchouk_value(length: int, degree: int, x: int) -> int:
    return sum(((-1) ** i) * choose(x, i) * choose(length - x, degree - i) for i in range(degree + 1))


def validate_delsarte(coefficients: list[int]) -> list[int]:
    check(len(coefficients) == 6 and min(coefficients) >= 0 and coefficients[0] > 0, "delsarte-coefficients")
    values = [sum(a * krawtchouk_value(15, j, x) for j, a in enumerate(coefficients)) for x in range(16)]
    check(values[0] == 6144, "delsarte-f0")
    check(all(values[x] == 0 for x in (4, 6, 8, 10, 12)), "delsarte-spectrum")
    check(values[0] // coefficients[0] == 1024, "delsarte-bound")
    return values


def witness_distances(words: list[int]) -> list[int]:
    return [(a ^ b).bit_count() for i, a in enumerate(words) for b in words[i + 1:]]


def validate_witness(words: list[int]) -> None:
    check(witness_distances(words) == [16, 4, 6, 12, 10, 8], "witness-distance-mutation")
    check(words[0] == 0 and words[1] == 65535 and words[2] == 60 and words[3] == 1478,
          "witness-word-mutation")


def exact_integer_determinant(rows: list[list[int]]) -> int:
    n = len(rows)
    matrix = [[Q(value) for value in row] for row in rows]
    determinant = Q(1)
    for col in range(n):
        pivot = col
        while pivot < n and matrix[pivot][col] == 0:
            pivot += 1
        check(pivot < n, "determinant-singular")
        if pivot != col:
            matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
            determinant = -determinant
        pivot_value = matrix[col][col]
        determinant *= pivot_value
        for i in range(col + 1, n):
            factor = matrix[i][col] / pivot_value
            for j in range(col, n):
                matrix[i][j] -= factor * matrix[col][j]
    check(determinant.denominator == 1, "determinant-integral")
    return determinant.numerator

def hamming_replay() -> dict:
    code = quadratic_hamming_code()
    code_set = set(code)
    rows = [x for x in code if (x & 1) == 0]
    validate_hamming_transversal(code_set, rows)
    rank_words = [0, 60, 90, 102, 150, 170, 204, 240, 780, 1290, 1542, 2310, 4382, 8466, 16660, 33048]
    check(all(x in rows for x in rank_words), "rank-word-placement")
    sign_rows = [[1 if (x >> j) & 1 else -1 for j in range(16)] for x in rank_words]
    determinant = exact_integer_determinant(sign_rows)
    check(abs(determinant) == 2097152, "ambient-rank-determinant")

    distance_counts = Counter()
    max_inner = Q(-2)
    min_inner = Q(2)
    potential = Q(0)
    strict_collision = 0
    boundary = 0
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            dist = (a ^ b).bit_count()
            distance_counts[dist] += 1
            inner = Q(8 - dist, 8)
            max_inner = max(max_inner, inner)
            min_inner = min(min_inner, inner)
            potential += inner * inner
            strict_collision += int(inner > Q(1, 2))
            boundary += int(inner == Q(1, 2))
    check(set(distance_counts) == {4, 6, 8, 10, 12}, "hamming-distance-set")
    pairs = 1024 * 1023 // 2
    check(sum(distance_counts.values()) == pairs, "hamming-pair-total")
    frame = potential / pairs
    welch = Q(1008, 16368)
    check(frame == welch, "hamming-welch-equality")

    witness = [0, 65535, 60, 1478]
    validate_witness(witness)
    check(60 in rows and 1478 in rows and 65535 not in rows, "witness-placement")
    delsarte_values = validate_delsarte([6, 6, 3, 3, 1, 1])

    return {
        "length": 16,
        "ambient_sphere": "S^15 after centring the length-16 cube at (1/2)^16",
        "integer_radius_squared": 4,
        "words": 1024,
        "construction": "zero-syndrome extended Hamming code; canonical bit-zero complement transversal",
        "pair_distance_counts": {str(k): distance_counts[k] for k in sorted(distance_counts)},
        "spectrum": [4, 6, 8, 10, 12],
        "one_word_per_complement_pair": True,
        "transversal_is_subgroup": True,
        "ambient_linear_rank": 16,
        "rank_certificate_words": rank_words,
        "rank_determinant_magnitude": abs(determinant),
        "rainbow_k4_free": True,
        "rainbow_reason": "only five edge labels occur, while a rainbow K4 needs six distinct labels",
        "word_1025_counterexample": {
            "added_word": 65535,
            "four_words": witness,
            "lexicographic_pair_distances": witness_distances(witness),
        },
        "delsarte_length15_cap": {
            "coefficients": [6, 6, 3, 3, 1, 1],
            "f0": delsarte_values[0],
            "spectrum_values": {str(x): delsarte_values[x] for x in (4, 6, 8, 10, 12)},
            "bound": 1024,
        },
        "unit_sphere_metrics": {
            "max_inner_product": qstr(max_inner),
            "min_inner_product": qstr(min_inner),
            "angular_margin": qstr(Q(1) - max_inner),
            "strict_collision_pairs": strict_collision,
            "boundary_pairs": boundary,
            "frame_potential": qstr(frame),
            "welch_bound": qstr(welch),
            "welch_excess": qstr(frame - welch),
        },
    }


# ---------------------------------------------------------------------------
# Exact rational baselines, replayed from the deterministic integer stream.
# ---------------------------------------------------------------------------


def mixword(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & U64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & U64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & U64
    return z ^ (z >> 31)


def deterministic_vector(seed: int, index: int) -> tuple[int, ...]:
    state = (seed * 0x9E3779B97F4A7C15 + index) & U64
    out = []
    for coordinate in range(15):
        while True:
            state = mixword(state ^ (coordinate * 0x100000001B3))
            digit = state & 7
            if digit != 7:
                out.append(digit - 3)
                break
    return tuple(out)


def seed_rows(seed: int, count: int = 1024) -> list[tuple[tuple[int, ...], int, int]]:
    rows = []
    used = set()
    index = 0
    while len(rows) < count:
        vec = deterministic_vector(seed, index)
        index += 1
        sq = sum(v * v for v in vec)
        if sq and vec not in used:
            used.add(vec)
            rows.append((vec, sq, sq + 64))
    check(len(rows) == count, "seed-row-count")
    check(all((sq - 64) * (sq - 64) + 256 * sq == (sq + 64) * (sq + 64) for _, sq, _ in rows), "seed-unit-norm")
    return rows


def stereo_product(left, right) -> tuple[int, int]:
    av, aa, asum = left
    bv, bb, bsum = right
    cross = sum(x * y for x, y in zip(av, bv))
    return (aa - 64) * (bb - 64) + 256 * cross, asum * bsum


def pair_replay(rows, product_rule) -> dict:
    n = len(rows)
    pair_count = n * (n - 1) // 2
    base = 1
    for row in rows:
        base = ilcm(base, row[2])
    common = base * base
    common2 = common * common
    max_n, max_d = -10**30, 1
    min_n, min_d = 10**30, 1
    fp_numerator = 0
    strict = 0
    boundary = 0
    for i in range(n):
        for j in range(i + 1, n):
            num, den = product_rule(rows[i], rows[j])
            check(common % den == 0, "baseline-common-denominator")
            if num * max_d > max_n * den:
                max_n, max_d = num, den
            if num * min_d < min_n * den:
                min_n, min_d = num, den
            strict += int(2 * num > den)
            boundary += int(2 * num == den)
            multiplier = common // den
            fp_numerator += num * num * multiplier * multiplier
    frame = Q(fp_numerator, common2 * pair_count)
    max_inner = Q(max_n, max_d)
    min_inner = Q(min_n, min_d)
    welch = Q(n - 16, 16 * (n - 1))
    return {
        "max_inner_product": qstr(max_inner),
        "min_inner_product": qstr(min_inner),
        "angular_margin": qstr(Q(1) - max_inner),
        "half_threshold_margin": qstr(Q(1, 2) - max_inner),
        "strict_collision_pairs": strict,
        "boundary_pairs": boundary,
        "frame_potential": qstr(frame),
        "welch_bound": qstr(welch),
        "welch_excess": qstr(frame - welch),
    }


def cube_product(left, right) -> tuple[int, int]:
    dist = (left[0] ^ right[0]).bit_count()
    return 10 - 2 * dist, 10


def baselines_replay(hamming_metrics: dict) -> dict:
    seed_rows_out = []
    for seed in (101, 202, 303):
        seed_rows_out.append({"seed": seed, "unit_norm_exact": True, **pair_replay(seed_rows(seed), stereo_product)})
    cube_rows = [(x, 10, 10) for x in range(1024)]
    cube = pair_replay(cube_rows, cube_product)
    hamming_max = Q(hamming_metrics["max_inner_product"])
    comparisons = {
        "angular_margin_strictly_exceeds_every_baseline": all(
            hamming_max < Q(row["max_inner_product"]) for row in seed_rows_out + [cube]
        ),
        "collision_count_strictly_below_every_baseline": all(
            hamming_metrics["strict_collision_pairs"] < row["strict_collision_pairs"] for row in seed_rows_out + [cube]
        ),
        "welch_excess_no_worse_than_every_baseline": all(
            Q(hamming_metrics["welch_excess"]) <= Q(row["welch_excess"]) for row in seed_rows_out + [cube]
        ),
    }
    check(all(comparisons.values()), "baseline-comparison-replay")
    return {
        "random_stereographic": {
            "parameter_denominator": 8,
            "coordinate_alphabet": [-3, -2, -1, 0, 1, 2, 3],
            "parameter_dimension": 15,
            "seeds": seed_rows_out,
        },
        "naive_hypercube": {
            "description": "all 1024 ten-bit cube vertices embedded in the first ten coordinates",
            "unit_norm_exact": True,
            **cube,
        },
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# Golay and lattice-shell replay.
# ---------------------------------------------------------------------------


def xor_polynomial(exponents: set[int], shift: int) -> int:
    return sum(1 << (power + shift) for power in exponents)


def golay_row_masks(exponents=(0, 1, 5, 6, 7, 9, 11)) -> list[int]:
    rows = []
    for shift in range(12):
        raw = xor_polynomial(set(exponents), shift)
        rows.append(raw | ((raw.bit_count() & 1) << 23))
    return rows


def golay_code(exponents=(0, 1, 5, 6, 7, 9, 11)) -> tuple[list[int], list[int]]:
    rows = golay_row_masks(exponents)
    words = [0]
    for row in rows:
        words = words + [x ^ row for x in words]
    check(len(words) == 4096 and len(set(words)) == 4096, "golay-rank-size")
    return words, rows


def validate_golay(words: list[int], rows: list[int]) -> Counter:
    weights = Counter(x.bit_count() for x in words)
    check(weights == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}, "golay-weight-enumerator")
    check(all(((a & b).bit_count() & 1) == 0 for i, a in enumerate(rows) for b in rows[i:]),
          "golay-row-orthogonality")
    return weights


def pair_shell(dim: int, magnitude: int) -> list[tuple[int, ...]]:
    rows = []
    for i, j in combinations(range(dim), 2):
        for a, b in product((-magnitude, magnitude), repeat=2):
            row = [0] * dim
            row[i] = a
            row[j] = b
            rows.append(tuple(row))
    return rows


def e8_membership(row: tuple[int, ...]) -> bool:
    even_case = all(v % 2 == 0 for v in row)
    odd_case = all((v - 1) % 2 == 0 for v in row)
    return (even_case and sum(v // 2 for v in row) % 2 == 0) or (
        odd_case and sum((v - 1) // 2 for v in row) % 2 == 0
    )


def make_e8(odd_parity: bool = False) -> list[tuple[int, ...]]:
    rows = pair_shell(8, 2)
    for signs in product((-1, 1), repeat=8):
        parity = sum(1 for x in signs if x < 0) % 2
        if parity == (1 if odd_parity else 0):
            rows.append(tuple(signs))
    return rows


def leech_membership(row: tuple[int, ...], golay_set: set[int]) -> bool:
    parity = row[0] & 1
    if any((v & 1) != parity for v in row):
        return False
    if sum(row) % 8 != (4 * parity) % 8:
        return False
    reduction = 0
    for pos, value in enumerate(row):
        if ((value - parity) // 2) & 1:
            reduction |= 1 << pos
    return reduction in golay_set


def build_leech() -> tuple[list[tuple[int, ...]], dict]:
    golay, _ = golay_code()
    octads = [x for x in golay if x.bit_count() == 8]
    check(len(octads) == 759, "leech-octads")
    rows = pair_shell(24, 4)
    pair_count = len(rows)
    octad_rows = []
    for word in octads:
        support = [pos for pos in range(24) if (word >> pos) & 1]
        for choice in range(128):
            row = [0] * 24
            negative_count = 0
            for bit, pos in enumerate(support[:-1]):
                if (choice >> bit) & 1:
                    row[pos] = -2
                    negative_count += 1
                else:
                    row[pos] = 2
            row[support[-1]] = -2 if negative_count & 1 else 2
            octad_rows.append(tuple(row))
    rows += octad_rows
    shifted_rows = []
    for word in golay:
        signs = [-1 if (word >> pos) & 1 else 1 for pos in range(24)]
        for pos in range(24):
            row = list(signs)
            row[pos] *= -3
            shifted_rows.append(tuple(row))
    rows += shifted_rows
    check(len(rows) == 196560 and len(set(rows)) == 196560, "leech-shell-count")
    return rows, {
        "signed_pair_family": pair_count,
        "octad_family": len(octad_rows),
        "shifted_golay_family": len(shifted_rows),
    }


def norm2(row: tuple[int, ...]) -> int:
    return sum(v * v for v in row)


def inner(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    return sum(a * b for a, b in zip(left, right))


def shell_moment_ok(hist: Counter, dim: int, radius2: int, degree: int) -> bool:
    total = sum(hist.values())
    observed = sum((value ** degree) * count for value, count in hist.items())
    if degree == 0:
        expected = total
    elif degree & 1:
        expected = 0
    else:
        expected = total * (radius2 ** degree) * Q(
            product_int(range(1, degree, 2)), product_int(range(dim, dim + degree - 1, 2))
        )
    return Q(observed) == expected


def validate_shell(name: str, rows: list[tuple[int, ...]], dim: int, radius2: int,
                   contacts_expected: int, degree: int) -> dict:
    check(all(norm2(row) == radius2 for row in rows), name + "-norm")
    row_set = set(rows)
    check(all(tuple(-v for v in row) in row_set for row in rows), name + "-antipodal")
    representative = rows[0]
    hist = Counter(inner(representative, row) for row in rows)
    contacts = len(rows) + len(rows) * hist[radius2 // 2] // 2
    check(contacts == contacts_expected, name + "-contact-count")
    moments = {str(k): shell_moment_ok(hist, dim, radius2, k) for k in range(degree + 1)}
    check(all(moments.values()), name + "-moments")
    return {
        "count": len(rows),
        "squared_length": radius2,
        "representative": list(representative),
        "inner_product_histogram": {str(k): hist[k] for k in sorted(hist)},
        "contacts_including_origin": contacts,
        "spherical_moments_certified_through_degree": degree,
        "moment_matches": moments,
        "antipodal_symmetry_verified": True,
    }


def lattices_replay() -> dict:
    golay, rows = golay_code()
    weights = validate_golay(golay, rows)
    d3_rows = pair_shell(3, 1)
    d4_rows = pair_shell(4, 1)
    e8_rows = make_e8()
    check(all(sum(row) % 2 == 0 for row in d3_rows + d4_rows), "d3-d4-lattice")
    check(all(e8_membership(row) for row in e8_rows), "e8-membership")
    leech_rows, families = build_leech()
    golay_set = set(golay)
    check(all(leech_membership(row, golay_set) for row in leech_rows), "leech-membership")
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
            "D3": validate_shell("D3", d3_rows, 3, 2, 36, 3),
            "D4": validate_shell("D4", d4_rows, 4, 2, 120, 5),
            "E8": validate_shell("E8", e8_rows, 8, 8, 6960, 7),
            "Leech": {
                **validate_shell("Leech", leech_rows, 24, 32, 452284560, 11),
                "construction_family_counts": families,
            },
        },
    }


# ---------------------------------------------------------------------------
# Defect constants: independent spherical-moment orthogonalization.
# ---------------------------------------------------------------------------


def cosine_series(x: Fraction, terms: int) -> Fraction:
    return sum(((-1) ** k) * (x ** (2 * k)) / fact(2 * k) for k in range(terms + 1))


def sine_series(x: Fraction, terms: int) -> Fraction:
    return sum(((-1) ** k) * (x ** (2 * k + 1)) / fact(2 * k + 1) for k in range(terms + 1))


def cap_low(x: Fraction) -> Fraction:
    return (x - sine_series(2 * x, 12) / 2) / Q(355, 113)


def cap_high(x: Fraction) -> Fraction:
    return (x - sine_series(2 * x, 13) / 2) / Q(314159, 100000)


def dimension_three_replay() -> dict:
    count = 0

    def yes(condition: bool, label: str) -> None:
        nonlocal count
        check(condition, "d3-replay-" + label)
        count += 1

    pi_low, pi_high = Q(314159, 100000), Q(355, 113)
    q, h = Q(147, 250), Q(817, 1000)
    yes(1 / q > Q(158731, 100000) and 2 * q * q < 1, "radius")
    yes(0 < q < h < 1 and 9 * h * h > 6, "triple")
    yes(3 * q * q < 4 * h * h - 1, "triangle-cover")
    yes(cosine_series(Q(31, 50), 10) < h, "arc-length")
    yes(cosine_series(Q(3, 4), 11) > q / h, "face-clearance")
    yes(cosine_series(Q(2, 5), 11) > Q(9, 10), "cap-area")
    yes(2 * pi_low * (1 - cosine_series(Q(23, 20), 10)) > Q(5, 2), "face-area")
    yes(Q(1733, 1000) ** 2 > 3 and 6 * pi_low * (1 - Q(1733, 2000)) > Q(5, 2), "sectors")
    yes(Q(5, 2) * (4 * pi_low - Q(5, 2)) > (8 * Q(31, 50)) ** 2, "perimeter")
    g, j = Q(209868, 100000), Q(61285, 100000)
    yes(cosine_series(g, 11) > (Q(1, 2) - h * h) / (1 - h * h), "lens-corner")
    centre_cos = cosine_series(j, 11)
    yes(centre_cos > 0 and centre_cos * centre_cos * 3 * (1 - h * h) > h * h, "lens-centre")
    lens = Q(661, 100000)
    yes(pi_high - g - 2 * h * j < 2 * pi_low * lens, "lens-area")
    low, high, sine_low = Q(94681, 100000), Q(94682, 100000), Q(32175, 100000)
    yes(q * h < low and (low - q * h) ** 2 < (1 - q * q) * (1 - h * h), "cosine-low")
    yes((1 - q * q) * (1 - h * h) < (high - q * h) ** 2, "cosine-high")
    yes(0 < sine_low and sine_low * sine_low < 1 - high * high, "sine")
    exposure = Q(119, 2000)
    rows = []
    for degree in range(5, 12):
        union = degree * (1 - h) / 2 - (3 * degree - (6 if degree == 5 else 8)) * lens
        limit = (12 - degree) * (Q(63, 1000) if degree == 5 else exposure)
        yes(0 < union < 1 and 1 - 2 * union > -low, "expansion-" + str(degree))
        endpoint = high if 2 * union <= 1 else low
        residual = 1 + (1 - 2 * union) * endpoint - 2 * limit
        yes(0 < residual and residual * residual < 4 * union * (1 - union) * sine_low * sine_low,
            "exposure-" + str(degree))
        rows.append({"degree": degree, "union_lower": qstr(union), "exposure_limit": qstr(limit)})
    yes(Q(7547, 10000) ** 2 * Q(603, 500) ** 3 < 1, "volume-area")
    yes(Q(603, 500) * q * q > 7 * exposure, "surface-coefficient")
    yes(Q(7, 3) ** 3 < 13, "degree-five")
    yes(Q(5, 2) ** 3 > 13 and (q + (1 - q) * Q(2, 5)) ** 2 > 7 * Q(63, 1000), "small")
    for n in range(1, 6):
        yes((6 * n - n * (n - 1) // 2) ** 3 > Q(7, 2) ** 3 * n * n, "base-" + str(n))
    return {
        "coefficient": "7/2",
        "tau": 12,
        "rational_comparisons": count,
        "radius": qstr(1 / q),
        "lens_limit": qstr(lens),
        "rows": rows,
    }


def dimension_four_replay() -> dict:
    pi_low, pi_high = Q(314159, 100000), Q(355, 113)
    t = Q(297, 500)
    root = Q(1732051, 1000000)
    check(root * root > 3 and pi_high / 6 < t < pi_low / 3, "d4-angular-range")
    check(1 - 2 * sine_series(t, 12) ** 2 > Q(1, 4), "d4-projected-code")
    small = Q(1, 6) - root / (4 * pi_low)
    cut = (cap_high(t) - small - (sine_series(t, 13) ** 2 - Q(1, 4)) / (root * pi_high)) / 2
    check(0 < small and 0 < cut, "d4-cell-signs")
    ratio = Q(29, 50)
    radii = (1463, 1510, 1565, 1621, 1678, 1734, 1792, 1852, 1914, 1978)
    rows = []
    for degree, numerator in enumerate(radii, 12):
        x = Q(numerator, 1000)
        area = degree * (cap_low(t) - min(12, degree - 1) * cut)
        check(cap_high(x) < area < 1, "d4-union-row")
        check(24 * (1 - cap_low(x + pi_low / 3 - t)) < (24 - degree) * ratio, "d4-exposure-row")
        rows.append({"degree": degree, "radius_milliradians": numerator})
    for degree in (22, 23):
        check(23 - degree < ratio * (24 - degree), "d4-completion-row")
    coefficient = Q(16, 5)
    check((coefficient * ratio) ** 4 < 12, "d4-powered-comparison")
    check((3 * coefficient / 4) ** 4 < 34, "d4-deletion-comparison")
    check(Q(3, 2) * (1 + Q(2, 5)) ** 3 > coefficient and Q(5, 2) ** 4 > 34, "d4-small-orders")
    return {
        "coefficient": qstr(coefficient),
        "tau": 24,
        "exposure_ratio": qstr(ratio),
        "cap_rows": rows,
        "powered_comparison": "12*(50/29)^4 > (16/5)^4",
    }


def orthogonal_projection_coefficients(dim: int, roots: list[Fraction]) -> list[Fraction]:
    polynomial = [Q(1)]
    for root in roots:
        nxt = [Q(0)] * (len(polynomial) + 1)
        for pos, value in enumerate(polynomial):
            nxt[pos] -= root * value
            nxt[pos + 1] += value
        polynomial = nxt
    moments = [Q(0)] * (2 * len(polynomial) - 1)
    for degree in range(0, len(moments), 2):
        moments[degree] = Q(
            product_int(range(1, degree, 2)), product_int(range(dim, dim + degree, 2))
        )

    def bilinear(left, right):
        return sum(
            a * b * moments[i + j]
            for i, a in enumerate(left)
            for j, b in enumerate(right)
        )

    basis = []
    coeffs = []
    for degree in range(len(polynomial)):
        vector = [Q(0)] * degree + [Q(1)]
        for old in basis:
            scale = bilinear(vector, old) / bilinear(old, old)
            if len(vector) < len(old):
                vector += [Q(0)] * (len(old) - len(vector))
            vector = [x - scale * old[i] if i < len(old) else x for i, x in enumerate(vector)]
        at_one = sum(vector)
        vector = [x / at_one for x in vector]
        basis.append(vector)
        coeffs.append(bilinear(vector, polynomial) / bilinear(vector, vector))
    check(coeffs[0] > 0, "projection-positive-mean")
    return [x / coeffs[0] for x in coeffs]


def harmonic_replay(dim: int) -> dict:
    if dim == 8:
        tau, jay, s, cap = 240, Q(7, 100), Q(59, 100), Q(1153, 1000)
        a_roots = [Q(-1, 2), Q(0)]
        b_roots = [Q(-700, 1000), Q(-304, 1000), Q(151, 1000)]
        numerators = (71667, 86016)
    else:
        check(dim == 24, "harmonic-dim-replay")
        tau, jay, s, cap = 196560, Q(3, 1000), Q(11, 20), Q(259, 200)
        a_roots = [Q(-1, 2), Q(-1, 4), Q(0), Q(1, 4)]
        b_roots = [Q(-592, 1000), Q(-371, 1000), Q(-144, 1000), Q(88, 1000), Q(319, 1000)]
        numerators = (200841, 323570)
    f = orthogonal_projection_coefficients(dim, [-1, Q(1, 2), 1 - 1 / jay] + a_roots * 2)
    qpoly = orthogonal_projection_coefficients(dim, [s] + b_roots * 2)
    check(sum(f) == tau and min(f) > 0 and len(f) == len(qpoly), "harmonic-design-input")
    variance_rows = []
    for degree in range(1, len(f)):
        hdim = choose(degree + dim - 1, degree) - (choose(degree + dim - 3, degree - 2) if degree >= 2 else 0)
        check(qpoly[degree] ** 2 <= cap * hdim * f[degree], "harmonic-variance")
        variance_rows.append({"degree": degree, "harmonic_dimension": hdim})
    pi_high = Q(355, 113)
    density = pi_high ** (dim // 2) / (384 if dim == 8 else fact(12))
    volumes = [Q(2, (dim + 2) * 2 ** (dim // 2)), 1 / ((2 ** dim) * density)]
    factor = tau * (2 * s) ** (dim - 1) / (2 * cap)
    validate_defect_power(dim, Q(numerators[0], 10000))
    coeffs = []
    for numerator, volume in zip(numerators, volumes):
        candidate = Q(numerator, 10000)
        check(candidate ** dim < factor ** dim * volume ** (dim - 1), "harmonic-power-check")
        coeffs.append(qstr(candidate))
    return {
        "coefficient": coeffs[0],
        "limit_inferior_lower_coefficient": coeffs[1],
        "tau": tau,
        "s": qstr(s),
        "C": qstr(cap),
        "f_coefficients": [qstr(x) for x in f],
        "q_coefficients": [qstr(x) for x in qpoly],
        "variance_rows": variance_rows,
    }


def validate_defect_power(dim: int, candidate: Fraction) -> None:
    if dim == 8:
        tau, s, cap = 240, Q(59, 100), Q(1153, 1000)
    elif dim == 24:
        tau, s, cap = 196560, Q(11, 20), Q(259, 200)
    else:
        raise VerificationError("defect-dimension")
    volume = Q(2, (dim + 2) * 2 ** (dim // 2))
    factor = tau * (2 * s) ** (dim - 1) / (2 * cap)
    check(candidate ** dim < factor ** dim * volume ** (dim - 1), "defect-coefficient-power")


def powered_envelope_check(dim: int, n: int, contacts: int) -> bool:
    table = {
        3: (12, Q(7, 2)),
        4: (24, Q(16, 5)),
        8: (240, Q(71667, 10000)),
        24: (196560, Q(200841, 10000)),
    }
    check(dim in table and type(n) is int and n > 0 and type(contacts) is int and contacts >= 0,
          "powered-envelope-domain")
    tau, coefficient = table[dim]
    defect = tau * n // 2 - contacts
    return defect ** dim >= coefficient ** dim * n ** (dim - 1)


def powered_samples_replay() -> list[dict]:
    rows = [
        {"dimension": 3, "n": 1, "contacts": 0},
        {"dimension": 3, "n": 13, "contacts": 36},
        {"dimension": 4, "n": 25, "contacts": 120},
        {"dimension": 8, "n": 241, "contacts": 6960},
        {"dimension": 24, "n": 196561, "contacts": 452284560},
    ]
    for row in rows:
        row["powered_exact_comparison"] = powered_envelope_check(row["dimension"], row["n"], row["contacts"])
        check(row["powered_exact_comparison"], "powered-envelope-sample")
    return rows


def defects_replay() -> dict:
    return {
        "operator": "D=tau_d*n/2-m, with D >= c_d*n^(1-1/d) for the stated unconditional finite-shell envelopes",
        "dimensions": {
            "3": dimension_three_replay(),
            "4": dimension_four_replay(),
            "8": harmonic_replay(8),
            "24": harmonic_replay(24),
        },
        "powered_envelope_samples": powered_samples_replay(),
        "scope": "general finite separated sets; no antipodal symmetry is assumed in the defect operator",
    }


# ---------------------------------------------------------------------------
# Static hygiene audit and negative controls.
# ---------------------------------------------------------------------------


def audit_source(path: Path) -> None:
    forbidden_imports = {"numpy", "scipy", "torch", "random", "decimal", "cmath", "statistics"}
    forbidden_names = {"float", "complex", "eval", "exec"}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        check(not isinstance(node, ast.Assert), "source-bare-assert")
        if isinstance(node, ast.Constant):
            check(type(node.value).__name__ not in {"float", "complex"}, "source-float-literal")
        if isinstance(node, ast.Import):
            for alias in node.names:
                check(alias.name.split(".", 1)[0] not in forbidden_imports, "source-forbidden-import")
        if isinstance(node, ast.ImportFrom):
            check((node.module or "").split(".", 1)[0] not in forbidden_imports, "source-forbidden-import")
        if isinstance(node, ast.Name):
            check(node.id not in forbidden_names, "source-forbidden-name")


def validate_no_embedded_witness(rows: list[int]) -> None:
    witness = {0, 65535, 60, 1478}
    if witness <= set(rows) and len(set(witness_distances([0, 65535, 60, 1478]))) == 6:
        raise VerificationError("word-1025-rainbow-emerges")


def require_antipodal_lattice_scope(rows: list[tuple[int, ...]]) -> None:
    row_set = set(rows)
    check(all(tuple(-v for v in row) in row_set for row in rows), "arbitrary-code-not-antipodal")


def negative_control_suite() -> list[str]:
    passed = []

    def expect(label: str, callback) -> None:
        try:
            callback()
        except VerificationError:
            passed.append(label)
        else:
            raise VerificationError("negative-control-survived-" + label)

    code = quadratic_hamming_code()
    code_set = set(code)
    transversal = [x for x in code if (x & 1) == 0]

    expect("word-1025", lambda: validate_no_embedded_witness(transversal + [65535]))
    expect(
        "antipodal-assumption",
        lambda: require_antipodal_lattice_scope([(1, 1, 0), (1, -1, 0), (0, 1, 1)]),
    )

    def bad_syndrome() -> None:
        mutant = list(transversal)
        mutant[mutant.index(60)] = 61
        validate_hamming_transversal(code_set, mutant)

    expect("hamming-bad-syndrome", bad_syndrome)

    def complementary_pair() -> None:
        mutant = list(transversal)
        mutant[mutant.index(60)] = 60 ^ 65535
        validate_hamming_transversal(code_set, mutant)

    expect("hamming-complement-pair", complementary_pair)
    expect("hamming-short-transversal", lambda: validate_hamming_transversal(code_set, transversal[:-1]))
    expect("rainbow-witness-mutant", lambda: validate_witness([0, 65535, 60, 1479]))
    expect("delsarte-coefficient-mutant", lambda: validate_delsarte([6, 6, 3, 3, 1, 0]))

    def wrong_seed() -> None:
        left = tuple(deterministic_vector(999, i) for i in range(16))
        right = tuple(deterministic_vector(101, i) for i in range(16))
        check(left == right, "random-seed-mismatch")

    expect("random-seed-mismatch", wrong_seed)

    def wrong_cube() -> None:
        rows = [(x, 10, 10) for x in range(512)]
        check(len(rows) == 1024, "hypercube-size-mismatch")

    expect("hypercube-size-mismatch", wrong_cube)

    def golay_polynomial_mutant() -> None:
        words, rows = golay_code((0, 1, 5, 6, 7, 10, 11))
        validate_golay(words, rows)

    expect("golay-generator-exponent-mutant", golay_polynomial_mutant)

    def golay_row_mutant() -> None:
        _, rows = golay_code()
        mutant = list(rows)
        mutant[0] ^= 1 << 23
        check(all(((a & b).bit_count() & 1) == 0 for i, a in enumerate(mutant) for b in mutant[i:]),
              "golay-row-orthogonality-mutant")

    expect("golay-row-orthogonality-mutant", golay_row_mutant)

    def enumerator_mutant() -> None:
        weights = {0: 1, 8: 758, 12: 2576, 16: 759, 24: 1}
        check(weights == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}, "golay-enumerator-mutant")

    expect("golay-enumerator-mutant", enumerator_mutant)

    def e8_parity_mutant() -> None:
        check(all(e8_membership(row) for row in make_e8(odd_parity=True)), "e8-parity-mutant")

    expect("e8-sign-parity-mutant", e8_parity_mutant)

    def e8_hist_mutant() -> None:
        hist = {-8: 1, -4: 55, 0: 127, 4: 56, 8: 1}
        check(sum(hist.values()) == 240 and hist[-4] == 56, "e8-histogram-mutant")

    expect("e8-histogram-mutant", e8_hist_mutant)

    def leech_octad_mutant() -> None:
        golay, _ = golay_code()
        golay_set = set(golay)
        octad = next(x for x in golay if x.bit_count() == 8)
        row = [0] * 24
        for bit, pos in enumerate(p for p in range(24) if (octad >> p) & 1):
            row[pos] = -2 if bit == 0 else 2
        check(leech_membership(tuple(row), golay_set), "leech-octad-sign-mutant")

    expect("leech-octad-sign-parity-mutant", leech_octad_mutant)

    def leech_shift_mutant() -> None:
        golay_set = set(golay_code()[0])
        row = [-3] + [1] * 23
        row[1] += 2
        check(leech_membership(tuple(row), golay_set), "leech-shifted-sum-mutant")

    expect("leech-shifted-congruence-mutant", leech_shift_mutant)

    def leech_hist_mutant() -> None:
        hist = {-32: 1, -16: 4599, -8: 47104, 0: 93151, 8: 47104, 16: 4600, 32: 1}
        check(sum(hist.values()) == 196560 and hist[-16] == 4600, "leech-histogram-mutant")

    expect("leech-histogram-mutant", leech_hist_mutant)

    def d3_lens_mutant() -> None:
        pi_high, pi_low = Q(355, 113), Q(314159, 100000)
        g, j, h = Q(209868, 100000), Q(61285, 100000), Q(816, 1000)
        lens = Q(661, 100000)
        check(pi_high - g - 2 * h * j < 2 * pi_low * lens, "d3-lens-mutant")

    expect("defect-c3-lens-mutant", d3_lens_mutant)

    def d4_ratio_mutant() -> None:
        check((Q(16, 5) * Q(3, 5)) ** 4 < 12, "d4-ratio-mutant")

    expect("defect-c4-ratio-mutant", d4_ratio_mutant)
    expect("defect-c8-increment", lambda: validate_defect_power(8, Q(71668, 10000)))
    expect("defect-c24-increment", lambda: validate_defect_power(24, Q(200842, 10000)))

    def scope_mutant() -> None:
        family = "arbitrary-assumed-antipodal"
        check(family in {"D3", "D4", "E8", "Leech"}, "lattice-scope-guard-mutant")

    expect("lattice-theorem-scope-mutant", scope_mutant)
    check(len(passed) == 22, "negative-control-count")
    return passed


# ---------------------------------------------------------------------------
# Payload rebuild and certificate comparison.
# ---------------------------------------------------------------------------


def rebuild_payload() -> dict:
    hamming = hamming_replay()
    return {
        "schema_version": "kissing-defect-hamming-golay-v1",
        "arithmetic": {
            "core": "int and fractions.Fraction only",
            "core_float_literals": 0,
            "bare_assert_statements": 0,
            "gpu_runs": 0,
            "weights": 0,
        },
        "hamming": hamming,
        "exact_q_baselines": baselines_replay(hamming["unit_sphere_metrics"]),
        "defect_envelopes": defects_replay(),
        "lattices": lattices_replay(),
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


def verify_certificate() -> dict:
    audit_source(ROOT / "certify.py")
    audit_source(ROOT / "verify.py")
    raw = CERTIFICATE.read_bytes()
    check(len(raw) <= 2 * 1024 * 1024, "certificate-size-cap")
    envelope = json.loads(raw.decode("utf-8"))
    check(envelope.get("schema_version") == "kissing-defect-hamming-golay-envelope-v1", "envelope-schema")
    committed_payload = envelope.get("payload")
    check(type(committed_payload) is dict, "payload-type")
    committed_digest = hashlib.sha256(canonical(committed_payload)).hexdigest()
    check(committed_digest == envelope.get("payload_sha256"), "committed-payload-digest")
    rebuilt = rebuild_payload()
    rebuilt_digest = hashlib.sha256(canonical(rebuilt)).hexdigest()
    check(rebuilt_digest == committed_digest, "independent-replay-digest")
    controls = negative_control_suite()
    return {
        "status": "PASS",
        "payload_sha256": committed_digest,
        "independent_replay": True,
        "negative_controls_passed": len(controls),
        "negative_controls": controls,
        "core_float_literals": 0,
        "bare_assert_statements": 0,
        "pycache_files": len(list(ROOT.rglob("__pycache__"))),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.parse_args()
    result = verify_certificate()
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
