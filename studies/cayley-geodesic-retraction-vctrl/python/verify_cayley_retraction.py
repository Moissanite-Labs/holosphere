"""Exact certificate producer and strict replay. Run from the study directory."""
from fractions import Fraction
import hashlib
import json
import sys


GRIDS = (16, 64, 256)
SCALES = (4, 6, 5, 7, 4, 5, 6, 5)
STEPS = 64
# Upper triangles in row order. The final probe is the binary64 control.
PROBES = (
    (3, 1, [0, 0, 0]),
    (3, 7, [2, -3, 5]),
    (3, 2, [-11, 13, -19]),
    (4, 1, [0] * 6),
    (4, 1, [2, -3, 5, 7, 11, -13]),
    (4, 9, [-2, 4, 3, -5, 6, 8]),
    (4, 1, [1 << 27, 1 << 27, 1 << 27, 1 << 27, 0, -(1 << 27)]),
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def matrix(n, entry):
    return [[entry(i, j) for j in range(n)] for i in range(n)]


def skew(n, upper):
    w = matrix(n, lambda i, j: 0)
    it = iter(upper)
    for i in range(n):
        for j in range(i + 1, n):
            w[i][j] = next(it)
            w[j][i] = -w[i][j]
    return w


def eye(n, scale=1):
    return matrix(n, lambda i, j: scale if i == j else 0)


def tr(m):
    return [list(col) for col in zip(*m)]


def mul(a, b):
    cols = tr(b)
    return [[sum(x*y for x, y in zip(row, col)) for col in cols] for row in a]


def combine(a, u, b, v):
    return matrix(len(u), lambda i, j: a*u[i][j] + b*v[i][j])


def minor(m, i, j):
    return [row[:j] + row[j+1:] for k, row in enumerate(m) if i != k]


def det(m):
    if len(m) == 1:
        return m[0][0]
    return sum((-1)**j * x * det(minor(m, 0, j)) for j, x in enumerate(m[0]))


def flat(m):
    return [x for row in m for x in row]


def frob(m):
    return sum(x*x for x in flat(m))


def errors(m, d):
    g = mul(tr(m), m)
    return [d, g[0][0] - d*d, frob(combine(1, g, -1, eye(len(m), d*d)))]


def retract(n, s, upper):
    w = skew(n, upper)
    ident = eye(n)
    plus, minus = combine(s, ident, 1, w), combine(s, ident, -1, w)
    u = sum(x*x for x in upper)
    square = mul(w, w)
    if n == 3:
        d = s*s + u
        c = combine(1, eye(n, d), 2, combine(1, square, -s, w))
        axis = [[-upper[2]], [upper[1]], [-upper[0]]]
        require(mul(c, axis) == [[d*x] for x, in axis], "fixed axis")
    else:
        a, b, h, j, k, f = upper
        p = a*f - b*k + h*j
        dual = skew(4, [f, -k, j, h, -b, a])
        d = s**4 + s*s*u + p*p
        c = combine(1, eye(4, d - 2*p*p), 2*s*s, square)
        c = combine(1, c, -2*s, combine(s*s, w, p, dual))
    require(d > 0 and det(plus) == (s*d if n == 3 else d), "denominator")
    require(det(c) == d**n, "orientation")
    for left, right in ((c, tr(c)), (tr(c), c)):
        require(mul(left, right) == eye(n, d*d), "Gram")
    require(mul(plus, c) == mul(c, plus) == mul(eye(n, d), minus), "inverse")
    e = combine(s, ident, -2, w)
    drift = combine(1, mul(tr(e), e), -s*s, ident)
    gram = mul(tr(w), w)
    require(drift == mul(eye(n, 4), gram), "drift")
    require(frob(drift) == 16*frob(gram) and bool(frob(drift)) == bool(u), "strict drift")
    require(mul(combine(s, c, -d, e), plus) == mul(eye(n, 2*d), square), "tangent")
    return c, d, e, frob(drift)


def schedule(n, t):
    plane = (t // 8) % 3
    v = [0] * (n*(n-1)//2)
    v[plane] = 1 if t < 32 else -1
    if n == 4:
        v[5-plane] = (-1)**plane * v[plane]
    return [n, t, SCALES[t % 8], v]


def initial(n):
    return [(eye(n), 1) for _ in range(2 + len(GRIDS))]


def replay(n, t, inputs, state):
    require(encode(inputs) == encode(schedule(n, t)), "trajectory input")
    _, _, s, upper = inputs
    c, d, e, drift = retract(n, s, upper)
    record = inputs + [d, flat(c), drift]
    updates = [(c, d), (e, s)]
    for b in GRIDS:
        q = [[round(Fraction(b*x, d)) for x in row] for row in c]
        require(all(2*abs(d*y - b*x) <= d for x, y in zip(flat(c), flat(q))), "rounding")
        local = errors(q, b)[2]
        eps = n**4 * (4*b + 1)**2
        require(16*local <= eps, "quantization")
        record.append([b, flat(q), local, eps, 16*b**4])
        updates.append((q, b))
    out = []
    for index, ((step, scale), (m, r)) in enumerate(zip(updates, state)):
        product = mul(step, m)
        den = scale*r
        stats = errors(product, den)
        _, norm, defect = stats
        if index == 0:
            require(norm == defect == 0, "exact path")
        elif index == 1:
            _, last, prev = errors(m, r)
            require(500*(den**2 + norm) > 501*(r**2 + last)*scale**2, "norm growth")
            require(20*defect > 21*prev*scale**4, "defect growth")
        else:
            require(2*abs(norm) < den**2 and defect < den**4, "quantized path")
        record.append(stats)
        out.append((product, den))
    return record, out


def binary64(z):
    """Round a rational to 53 significant bits. All nonzero values here are normal."""
    z = Fraction(z)
    if not z:
        return z
    shift = z.numerator.bit_length() - z.denominator.bit_length()
    power = Fraction(2)**shift
    if abs(z) < power:
        power /= 2
    require(Fraction(2)**-1022 <= power < Fraction(2)**1024, "control range")
    return round(z * (1 << 52) / power) * power / (1 << 52)


def negative_control():
    def dot(row, col):
        acc = 0
        for x, y in zip(row, col):
            acc = binary64(acc + binary64(x*y))
        return acc

    def laplace(m):
        if len(m) == 1:
            return m[0][0]
        return dot(m[0], [(-1)**j * laplace(minor(m, 0, j)) for j in range(len(m))])

    def product(a, b):
        return [[dot(row, col) for col in tr(b)] for row in a]

    a = combine(1, eye(4), 1, skew(4, PROBES[-1][2]))
    d = laplace(a)
    inv = matrix(4, lambda i, j: binary64((-1)**(i+j)*laplace(minor(a, j, i))/d))
    y = product(tr(a), inv)
    gram = product(tr(y), y)
    err = flat(matrix(4, lambda i, j: binary64(gram[i][j] - (i == j))))
    defect = dot(err, err)
    require(defect > Fraction(1, 2), "binary64 control")
    print("binary64 defect2_ppm", defect * 10**6 // 1)


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def mutants(row, n, t, state):
    # Ten fields on each of twelve distinct steps. Replay from the verified prefix.
    count = 0
    for path in ((2,), (3, 0), (4,), (5, 1), (6,), (7, 1, 1), (8, 2), (9, 3),
                 (10, 2), (11, 1)):
        forged = json.loads(encode(row))
        node = forged
        for key in path[:-1]:
            node = node[key]
        old = node[path[-1]]
        delta = -1 if abs(old) % 10 == 9 else 1
        node[path[-1]] = old + (delta if old >= 0 else -delta)
        try:
            validate_row(forged, n, t, state)
        except ValueError:
            count += 1
        else:
            raise ValueError("accepted forged row")
    return count


def validate_row(row, n, t, state):
    expected, out = replay(n, t, row[:4], state)
    require(encode(row) == encode(expected), "certificate row")
    return out


def render(probes, rows):
    return ('{"probes":[\n' + ',\n'.join(map(encode, probes)) +
            '\n],"steps":[\n' + ',\n'.join(map(encode, rows)) + '\n]}\n').encode()


def run(write):
    require([round(Fraction(x, 2)) for x in (1, 3, -5)] == [0, 2, -2], "ties to even")
    raw = None
    if not write:
        with open("certificate.json", "rb") as handle:
            raw = handle.read()
        def noninteger(_):
            raise ValueError("non-integer token")
        data = json.loads(raw, parse_float=noninteger, parse_constant=noninteger)
        require(raw == render(data["probes"], data["steps"]), "noncanonical bytes")
        require(len(data["probes"]) == len(PROBES) and len(data["steps"]) == 2*STEPS, "length")
    probes, rows = [], []
    for i, (n, s, upper) in enumerate(PROBES):
        inputs = [n, s, upper] if write else data["probes"][i][:3]
        require(encode(inputs) == encode([n, s, upper]), "probe input")
        c, d, _, drift = retract(*inputs)
        probes.append(inputs + [d, flat(c), drift])
    negative_control()
    rejected = 0
    for n in (3, 4):
        state = initial(n)
        for t in range(STEPS):
            prev = state
            if write:
                row, state = replay(n, t, schedule(n, t), prev)
            else:
                row = data["steps"][len(rows)]
                state = validate_row(row, n, t, prev)
            rows.append(row)
            if t in range(7, 55, 8):
                rejected += mutants(row, n, t, prev)
        for label, (m, den) in zip(("exact", "euclid", *GRIDS), state):
            _, norm, defect = errors(m, den)
            print(n, label, "norm2_ppm", (den**2 + norm)*10**6 // den**2,
                  "defect2_ppm", defect*10**6 // den**4)
    result = render(probes, rows)
    digest = (hashlib.sha256(result).hexdigest() + "  certificate.json\n").encode()
    if write:
        for path, payload in (("certificate.json", result), ("certificate.sha256", digest)):
            with open(path, "wb") as handle:
                handle.write(payload)
    else:
        require(result == raw, "probe mismatch")
        with open("certificate.sha256", "rb") as handle:
            require(handle.read() == digest, "SHA-256")
    print("probes", len(probes), "steps", len(rows), "mutants_rejected", rejected)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--write"]), "usage: verify_cayley_retraction.py [--write]")
    run(bool(sys.argv[1:]))
