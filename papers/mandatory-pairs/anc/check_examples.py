"""Independent finite checks for the 40-by-40 examples and gap amplification.

Standard library only. Coordinates in the examples are scaled by 15.
Run with assertions enabled. This is not an enumeration of 2**28 inputs.
"""
from fractions import Fraction as Q
from itertools import product
from math import ceil, gcd
import json

SCALE = 15


def sites(satisfiable):
    # Blocks start at 0, 2000, ... . Clause 2 uses slot +90 of the
    # positive polarity or slot -90 of the negative polarity.
    row = [x + y for x in (0, 2000) for y in (-270, -90, 90, 270)]
    row += [4000, 4180, 6000, 6180, 8000]
    fixed = [-250, 250, 1750, 2250, 4160, 6160, 60400, 62400]
    second = 91 if satisfiable else 1911
    fixed += sorted({-89, 91, 1911, 2091} - {-89, second})
    bits = [(1, 2001), (4002, -89), (6002, second), (8080, 8180)]
    for x in range(12000, 60000, 2000):
        row.append(x + 120)
        bits.append((x + 12, x - 12))
    row.extend([60000, 62000])
    a = [SCALE * x for x in row] + [SCALE * 10000 + 1]
    b = [SCALE * x for x in fixed] + [SCALE * 10003 + i for i in (1, 2)]
    c = [(SCALE * x, SCALE * y) for x, y in bits]
    all_sites = a + b + [z for pair in c for z in pair]
    assert (len(a), len(b), len(c)) == (40, 12, 28)
    assert len(all_sites) == len(set(all_sites))
    assert all(abs(x - z) != abs(y - z) for x, y in c for z in a)
    return a, b, c


def quantile(values):
    v = sorted(values)
    t = Q(19 * (len(v) - 1), 20)
    k = int(t)
    nearest = v[ceil(Q(19 * len(v), 20)) - 1]
    linear = v[k] + (t - k) * (v[ceil(t)] - v[k])
    return Q(nearest, SCALE), linear / SCALE


def read(model, w):
    a, b, c = model
    columns = b + [options[bit] for options, bit in zip(c, w, strict=True)]
    d = [[abs(x - y) for y in columns] for x in a]
    rows = list(map(min, d))
    cols = list(map(min, zip(*d)))
    pooled = quantile(rows + cols)
    directional = tuple(map(max, zip(quantile(rows), quantile(cols))))
    assert pooled == directional
    assert pooled[1] == Q(19, 20) * pooled[0] + 20
    return pooled


def check_examples():
    counts = []
    for sat in (False, True):
        instance = sites(sat)
        base = read(instance, [0] * 28)
        assert base[0] == (108 if sat else 160)
        changed = []
        for i in range(28):
            w = [int(i == j) for j in range(28)]
            alternative = read(instance, w)
            if alternative != base:
                assert alternative[0] == (180 if i == 3 else 160 if i < 3 else 132)
                changed.append(i)
        assert changed == (list(range(28)) if sat else [3])
        # Enumerate all logic/control choices. Check all-short, each
        # separate long marker, and all-long, not every marker subset.
        patterns = [[0] * 24, [1] * 24]
        patterns += [[int(i == j) for j in range(24)] for i in range(24)]
        for prefix in product((0, 1), repeat=4):
            for tail in patterns:
                expected = 180 if prefix[3] else 160
                if sat and not any(prefix):
                    expected = 132 if any(tail) else 108
                assert read(instance, list(prefix) + tail)[0] == expected
        counts.append({"satisfiable": sat, "one_flip_changes": len(changed),
                       "base": [str(t) for t in base],
                       "logic_control_marker_cases": 16 * len(patterns)})
    return counts


def check_sizes():
    # Includes alpha=1 and choices on either side of divisibility boundaries.
    epsilons = [Q(1, 100), Q(1, 10), Q(1, 3), Q(1, 2), Q(2, 3), Q(99, 100)]
    quantiles = [Q(p, q) for q in range(1, 26)
                 for p in range(1, q + 1) if gcd(p, q) == 1]
    cases = 0
    for b, alpha, eps in product(range(1, 81), quantiles, epsilons):
        p, q = alpha.numerator, alpha.denominator
        k = p * ceil(b / (p * eps))
        h, n = k - b, q * k // p
        assert b < k <= n and k == alpha * n
        assert k - p < b / eps <= k
        assert 1 + (1 - eps) * alpha * n <= h + 1 <= n
        if eps == Q(1, 2):
            assert k == p * ceil(Q(2 * b, p))
        for scale in (1, 2):
            t = alpha * (scale * n - 1)
            assert int(t) == scale * k - 1
            assert t - int(t) == 1 - alpha
            assert ceil(t) < scale * n
        cases += 1
    return {"rational_quantiles": len(quantiles), "epsilon_values": len(epsilons),
            "size_cases": cases}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    print(json.dumps({"examples": check_examples(), "padding": check_sizes()}, indent=2))
