"""1D exact test using only common-side collapse, checked against all realizations.
Also exercises the constant-cut argument for Type 7 interpolation.
"""

import itertools as it
import random
from fractions import Fraction as Q

from line_reference import mandatory


def support(a, b):
    return sorted({abs(x - y) for t in a for x in t for u in b for y in u})


def enumerate_shared(A, B, transpose=False):
    # A[0], B[0] are marked. If A has a single element, this branch uses the
    # dedicated one-row recurrence below. All non-marker equalities are exact.
    pset = set.intersection(*map(set, A[1:])) if len(A) > 1 else {None}
    for x, xp, y, yp in it.product(A[0], A[0], B[0], B[0]):
        d, dp = abs(x - y), abs(xp - yp)
        if d >= dp:
            continue
        for p, q in it.product(pset, repeat=2):
            if p is not None and abs(p - y) != abs(q - yp):
                continue
            l = None if p is None else abs(p - y)
            options = []
            for sites in B[1:]:
                matches = set()
                for i, j in it.product(sites, repeat=2):
                    if abs(x - i) != abs(xp - j):
                        continue
                    if p is not None and abs(p - i) != abs(q - j):
                        continue
                    matches.add((None if p is None else abs(p - i), abs(x - i)))
                if not matches:
                    break
                options.append(matches)
            else:
                yield d, dp, l, options, len(A), transpose


def guesses(a, b):
    if len(a) == 1:
        yield from enumerate_shared(a, b)
    elif len(b) == 1:
        yield from enumerate_shared(b, a, True)
    else:
        yield from enumerate_shared(a, b)
        yield from enumerate_shared(b, a, True)


def transitions(g, ts):
    # One joint DP. All cuts must use the same site pair for each column.
    d, dp, l, options, n, transposed = g
    if l is None:
        layer = {(0,) * len(ts)}
        for choices in options:
            increments = {tuple(int(v <= t) for t in ts) for _, v in choices}
            layer = {
                tuple(x + y for x, y in zip(state, inc))
                for state in layer
                for inc in increments
            }
        layers = [tuple((False, u > 0, u) for u in s) for s in layer]
    else:
        layer = {tuple((l <= t, False, 0) for t in ts)}
        for choices in options:
            increments = {tuple((u <= t, v <= t) for t in ts) for u, v in choices}
            layer = {
                tuple(
                    (a or u, b or v, c + int(u or v))
                    for (a, b, c), (u, v) in zip(state, inc)
                )
                for state in layer
                for inc in increments
            }
        layers = layer
    for state in layers:
        result = []
        for (a, b, c), t in zip(state, ts):

            def counts(md, t=t, a=a, b=b, c=c):
                w = md <= t
                R = (n - 1) * a + int(b or w)
                C = c + int((l is not None and l <= t) or w)
                return (C, R) if transposed else (R, C)

            result.append(counts(d) + counts(dp))
        yield result


def nearest(a, b):
    F, G = set(), set()
    cuts = support(a, b)
    for g in guesses(a, b):
        d, dp = g[:2]
        for t in cuts:
            if d <= t < dp:
                for ((u, v, w, z),) in transitions(g, [t]):
                    F.update(range(w + z + 1, u + v + 1))
                    G.update(
                        (i, j)
                        for i in range(1, u + 1)
                        for j in range(1, v + 1)
                        if i > w or j > z
                    )
    return F, G


def interpolated(a, b, alpha):
    pool, dirs = False, False
    distances = support(a, b)
    n, m = len(a), len(b)
    for g in guesses(a, b):
        for ix in it.combinations(range(len(distances)), min(6, len(distances))):
            ts = [distances[j] for j in ix]
            for state in transitions(g, ts):

                def bound(column, size, upper, ix=ix, state=state):
                    c = [
                        (
                            t[column]
                            if column >= 0
                            else sum(t[-column - 1 : -column + 1])
                        )
                        for t in state
                    ]

                    def value(k):
                        if upper:
                            j = next(
                                (j for j, x in zip(ix, c) if x >= k), len(distances) - 1
                            )
                        else:
                            j = max([j + 1 for j, x in zip(ix, c) if x < k] + [0])
                        return distances[j]

                    z = alpha * (size - 1)
                    k = int(z) + 1
                    return (1 - (z - int(z))) * value(k) + (z - int(z)) * value(
                        min(size, k + 1)
                    )

                # -1 denotes the first two counts and -3 the last two.
                pool |= bound(-1, n + m, True) < bound(-3, n + m, False)
                dirs |= max(bound(0, n, True), bound(1, m, True)) < max(
                    bound(2, n, False), bound(3, m, False)
                )
                if pool and dirs:
                    return True, True
    return pool, dirs


def brute(a, b, alpha=None):
    # Group by all unmarked readings. Only sorted integer/rational costs enter.
    F, G = set(), set()
    lin = [False, False]
    seen = {}
    for x, y in it.product(it.product(*a), it.product(*b)):
        r = tuple(sorted(min(abs(i - j) for j in y) for i in x))
        c = tuple(sorted(min(abs(i - j) for i in x) for j in y))
        f = sorted(r + c)
        g = tuple(max(i, j) for i, j in it.product(r, c))

        def obs(t):
            q = alpha * (len(t) - 1)
            k = int(q)
            return t[k] + (q - k) * (t[min(k + 1, len(t) - 1)] - t[k])

        z = (obs(f), max(obs(r), obs(c))) if alpha else ()
        key = tuple(abs(i - j) for i, j in it.product(x, y))[1:]
        old = seen.setdefault(key, (f, g, z))
        F.update(i for i, (a0, a1) in enumerate(zip(old[0], f), 1) if a0 != a1)
        for k, (a0, a1) in enumerate(zip(old[1], g)):
            if a0 != a1:
                G.add((k // len(c) + 1, k % len(c) + 1))
        for k, v in enumerate(z):
            lin[k] |= v != old[2][k]
    return (F, G), tuple(lin)


def main(smoke):
    totals = {
        "grids": 0,
        "single_row": 0,
        "single_column": 0,
        "one_by_one": 0,
        "interior": 0,
        "rank_tests": 0,
        "reference_tests": 0,
        "positive_F": 0,
        "positive_G": 0,
        "linear_metrics": 0,
        "large_support_linear": 0,
    }
    rng = random.Random(20261213)

    def test(a, b, alpha=None):
        n, m = len(a), len(b)
        case = (
            "one_by_one"
            if n == m == 1
            else "single_row"
            if n == 1
            else "single_column"
            if m == 1
            else "interior"
        )
        totals[case] += 1
        totals["grids"] += 1
        (f, g), z = brute(a, b, alpha)
        assert (f, g) == nearest(a, b), (a, b, f, g, nearest(a, b))
        totals["rank_tests"] += n + m + n * m
        totals["positive_F"] += len(f)
        totals["positive_G"] += len(g)
        # Compare one sampled rank triple with a second decision procedure.
        R, r, s = rng.randint(1, n + m), rng.randint(1, n), rng.randint(1, m)
        assert mandatory(a, b, (R, r, s)) == (R in f, (r, s) in g)
        totals["reference_tests"] += 1
        if alpha:
            assert z == interpolated(a, b, alpha), (a, b, alpha, z)
            totals["linear_metrics"] += 2
            if len(support(a, b)) > 6:
                totals["large_support_linear"] += 2

    sites = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
    for n, m in [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2)]:
        for seq in it.product(sites[:3] if smoke else sites, repeat=n + m):
            test(seq[:n], seq[n:], Q(2, 3) if totals["grids"] % 13 == 0 else None)
    for _ in range(20 if smoke else 700):
        n, m = rng.randint(1, 4), rng.randint(1, 4)
        seq = [
            tuple(sorted({rng.randint(-3, 3) for _ in range(rng.randint(1, 3))}))
            for _ in range(n + m)
        ]
        test(seq[:n], seq[n:], Q(rng.randint(1, 7), 7) if _ % 4 == 0 else None)
    for j in range(2 if smoke else 70):
        a = [(Q(-5, 2), Q(4, 3)), (0,), (0,)]
        b = [(1,), (-5, -3), (2, 7), (0, 2)]
        # singleton-side and multirow instances with >6 distinct cut values.
        if j % 2:
            a = a[:1]
        if j % 3 == 0:
            a, b = b, a
        test(a, b, Q(j % 9 + 1, 9))
    return totals


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    print(main(False))
