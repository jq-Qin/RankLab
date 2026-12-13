"""Targeted checks on exact comparison and the rank-one witness lemma."""

import random
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import combinations, product

from line_audit import brute, interpolated, nearest, support


def sign(x):
    return int(x > 0) - int(x < 0)


def diff(c, u, v):
    # sign(c+sqrt(u)-sqrt(v)), all input rationals, u,v >= 0
    if c < 0:
        return -diff(-c, v, u)
    b = c * c + u - v
    if b >= 0:
        return int(b > 0 or c * u > 0)
    return sign(4 * c * c * u - b * b)


def combine(a, b, p, q):
    # square of ((q-p) sqrt(a) + p sqrt(b)) / q
    A = Q((q - p) ** 2, q**2) * a
    B = Q(p**2, q**2) * b
    return A + B, 4 * A * B


def cmpcheck():
    rng = random.Random(30107)
    ties = exact = fuzzy = 0
    for alpha in [Q(1), Q(1, 2), Q(1, 5), Q(19, 20), Q(1, 97)]:
        p, q = alpha.numerator, alpha.denominator
        for x, y, z, w in product(range(7), repeat=4):
            a, b = combine(x * x, y * y, p, q)
            c, d = combine(z * z, w * w, p, q)
            ok = diff(a - c, b, d)
            assert ok == sign((q - p) * (x - z) + p * (y - w))
            ties += int(ok == 0)
            exact += 1
    assert diff(1, Q(1, 4), Q(9, 4)) == 0
    with localcontext() as ctx:
        ctx.prec = 95
        for _ in range(2000):
            p = rng.randint(1, 100)
            q = p + rng.randint(1, 100)
            x, y, z, w = [
                Q(rng.randint(0, 2000), rng.randint(1, 100)) for _ in range(4)
            ]
            a, b = combine(x, y, p, q)
            c, d = combine(z, w, p, q)

            def sq(t):
                return (Decimal(t.numerator) / Decimal(t.denominator)).sqrt()

            approx = (q - p) * (sq(x) - sq(z)) + p * (sq(y) - sq(w))
            assert abs(approx) > Decimal("1e-70") and diff(a - c, b, d) == sign(approx)
            fuzzy += 1
    return {"exact_rational": exact, "ties": ties, "decimal_sanity": fuzzy}


def collapse():
    # Unrestricted choices on both sides. 3 x 3 at five possible coordinates.
    # Partition by all distances except (0,0).
    seen = {}
    for u in product(range(-2, 3), repeat=6):
        x, y = u[:3], u[3:]
        d = tuple(abs(a - b) for a in x for b in y)
        mask = int(x[1] == x[2]) + 2 * int(y[1] == y[2])
        seen.setdefault(d[1:], []).append((d[0], mask))
    full = opposite = 0
    for group in seen.values():
        for (d, c), (e, h) in combinations(group, 2):
            if (c, h) in ((1, 2), (2, 1)):
                opposite += 1
                assert d == e
            if d != e:
                full += 1
                assert c & h
    assert full and opposite
    return {
        "worlds": 5**6,
        "ambiguity_pairs": full,
        "opposite_without_common": opposite,
    }


def large():
    rng = random.Random(4421)
    total = active = 0
    for j in range(36):
        A = [(-1, 1), (0,), (0,)]
        B = [(2,), (-6, 6), (-5, 5), (-4, 4), (-3, 3), (-2, 2), (-1, 1)]
        if j % 3 == 0:
            A = A[:1]
        if j % 3 == 1:
            B = B[:-1]
        if j % 2:
            A, B = B, A
        assert len(support(A, B)) > 6
        alpha = Q(rng.choice([2, 3, 4, 5, 6, 7, 8]), 9)
        ref = brute(A, B, alpha)[1]
        assert interpolated(A, B, alpha) == ref
        total += 2
        active += sum(ref)
    assert active > 0
    # A witness may require an interior cut, away from the smaller tested reading.
    a = [(-1, 1)]
    b = [(1,), (0,)]
    F, G = nearest(a, b)
    assert 3 in F and (1, 2) in G
    return {"metrics": total, "positive": active}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    print({"comparison": cmpcheck(), "collapse": collapse(), "linear": large()})
