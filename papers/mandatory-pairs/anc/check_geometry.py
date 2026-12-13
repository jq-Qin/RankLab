"""Exact geometric counterexample searches, including adaptive decision trees."""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations

import numpy as np
from geometry import build, sat, score, split, squared

ALPHAS = list(
    map(
        Q,
        [
            "1/20",
            "1/10",
            "1/4",
            "1/3",
            "2/5",
            "1/2",
            "3/5",
            "2/3",
            "3/4",
            "4/5",
            "9/10",
            "19/20",
            "99/100",
            "1",
        ],
    )
)
A = ((1,),)
B = ((1,), (-1,))
C = ((1, 2), (-1, 2), (1, -2), (-1, -2))
D = ((1, 2, 3), (-1,), (-2,), (-3,))
E = ((1, 2, 3), (-1,), (2,), (-3,))


def bounded(form):
    lits = [x for c in form for x in c]
    return all(lits.count(x) <= 2 for x in set(lits))


def smallforms():
    cs = [(1,), (-1,), (2,), (-2,), *((a, b) for a in [1, -1] for b in [2, -2])]
    return [f for k in range(1, 5) for f in combinations(cs, k) if bounded(f)] + [
        D,
        E,
        ((1,), (1,), (-1,), (-1,)),
    ]


def check_components(model):
    # Geometry-only tests. Every cap and every candidate included. No reliance
    # on the truth assignment in checking separation and upper bounds.
    m = model
    S = m.scale
    n, dim = m.a.shape
    sites = [tuple(x) for x in m.a] + [x for y in m.c for x in y]
    assert len(sites) == len(set(sites))
    allpoints = [u for pair in m.c for u in pair]
    table = squared(m.a, allpoints)
    pairs = []
    t = 0
    for options in m.c:
        pairs.append(table[:, t : t + len(options)])
        t += len(options)
    for j in m.variables:
        changes = np.flatnonzero(pairs[j][:, 0] != pairs[j][:, 1])
        if dim == 1:
            assert len(changes) == n
        if j == m.b and dim > 1:
            assert changes.tolist() == [m.b]
    control = m.labels.index("control")
    # Each logical object, the baseline control, balancing cluster, each marker
    # and each far pair are separate components at distance 400.
    R = np.ones(n, dtype=int)
    R[: 2 * (4 * max(abs(x) for c in m.form for x in c) + len(m.form))] = 0
    i = int((R == 0).sum())
    R[i] = 2
    R[m.b :] = np.arange(3, 3 + n - m.b)
    J = np.zeros(n, dtype=int)
    J[control] = 2
    J[control + 1 : m.b] = 1
    J[m.b :] = R[m.b :]
    for j, z in enumerate(pairs):
        assert np.all(z[R != J[j], :] > (400 * S) ** 2)
    assert pairs[control][i].tolist() == [(80 * S) ** 2, (180 * S) ** 2]
    for j in range(m.b, n):
        assert pairs[j][j].tolist() == (
            [(108 * S) ** 2, (132 * S) ** 2] if j < m.k else [(400 * S) ** 2]
        )
    for j in np.flatnonzero(J == 1):
        assert np.all(pairs[j][R == 1] < (5 * S) ** 2)
    assert np.sum(J == 1) > 0 and np.sum(R == 1) > 0
    P = [pairs[j][:i] for j in range(control)]
    assert max(int(x.min(0).max()) for x in P) <= (91 * S) ** 2
    assert max(np.stack([x.max(1) for x in P]).min(0)) <= (160 * S) ** 2
    return P


def logical(P, S):
    # Exhaust all switches of the formula submatrix. No enumeration of unrelated
    # markers. Their exact OR follows from the geometric separation tests.
    fixed = np.minimum.reduce([x[:, 0] for x in P if x.shape[1] == 1])
    z = [x for x in P if x.shape[1] == 2]
    count = 1 << len(z)
    good = 0
    for start in range(0, count, 2048):
        idx = np.arange(start, min(count, start + 2048))
        vals = np.repeat(fixed[:, None], len(idx), axis=1)
        for j, x in enumerate(z):
            np.minimum(vals, x[:, (idx >> j) & 1], out=vals)
        highs = vals.max(0)
        assert np.all((highs <= (91 * S) ** 2) | (highs == (160 * S) ** 2))
        good += int((highs <= (91 * S) ** 2).sum())
    return count, good


def bitlogical(P, S):
    # Independent threshold truth tables constructed only from the actual
    # coordinate matrix. One bit per assignment, in little-endian order.
    count = 1 << sum(x.shape[1] == 2 for x in P)
    full = (1 << count) - 1
    covered = [0] * len(P[0])
    k = 0
    for pair in P:
        assert np.all((pair <= (91 * S) ** 2) | (pair >= (160 * S) ** 2))
        if pair.shape[1] == 1:
            bits = [full]
        else:
            if k < 3:
                bs = bytes([(170, 204, 240)[k]]) * ((count + 7) // 8)
            else:
                length = 1 << (k - 3)
                bs = (bytes(length) + b"\xff" * length) * (count >> (k + 1))
            on = int.from_bytes(bs, "little") & full
            bits = [full ^ on, on]
            k += 1
        for j, mask in enumerate(bits):
            for i in np.flatnonzero(pair[:, j] <= (91 * S) ** 2):
                covered[i] |= mask
    possible = full
    for mask in covered:
        possible &= mask
    return count, possible.bit_count()


def factor(model, *, large=False):
    m = model
    P = check_components(m)
    count, good = bitlogical(P, m.scale)
    if count <= 65536:
        assert logical(P, m.scale) == (count, good)
    feasible = sat(m.form)
    assert bool(good) == feasible
    assert m.h >= m.k / 2 and len(m.a) * m.alpha == m.k
    # Directly evaluate the realized matrix at sampled switch settings,
    # including nonuniform markers. No geometric shortcuts here.
    nbits = len(m.variables)
    rng = np.random.default_rng(33670 + nbits)
    cases = [[0] * nbits, [1] * nbits]
    if not large:
        cases += [rng.integers(0, 2, nbits).tolist() for _ in range(2)]
    S = m.scale
    p, q = m.alpha.numerator, m.alpha.denominator
    for word in cases:
        matrix = m.matrix(word)
        r0 = 2 * (4 * max(abs(x) for c in m.form for x in c) + len(m.form))
        c0 = m.labels.index("control")
        L = int(matrix[:r0, :c0].min(1).max())
        uncovered = L > (91 * S) ** 2
        val = max(
            160 if uncovered else 0,
            180 if word[-m.h - 1] else 80,
            132 if any(word[-m.h :]) else 108,
        )
        t = (p * val + (q - p) * 400) * S
        assert score(matrix, m.alpha) == (val * S, val * S, t, t)
    return count, good, len(cases)


def complexity(bits, truth):
    # Binary decision tree minimum worst-case depth. Each informative
    # observation is a query of exactly one bit on this restricted family.
    essential = set()
    for k in range(bits):
        if any(a != truth[i ^ (1 << k)] for i, a in enumerate(truth)):
            essential.add(k)

    @lru_cache(None)
    def dp(words, remaining):
        if all(truth[w] == truth[words[0]] for w in words):
            return 0
        return 1 + min(
            max(
                dp(tuple(w for w in words if ((w >> k) & 1) == u), remaining - (1 << k))
                for u in [0, 1]
            )
            for k in range(bits)
            if (remaining >> k) & 1
        )

    val = dp(tuple(range(1 << bits)), (1 << bits) - 1)
    return len(essential), val


def brute(model):
    # Full worlds. Compare the observation partitions after deleting one entry.
    m = model
    target = m.b
    t = len(m.variables)
    truth = []
    seen = {}
    mandatory = [False] * 4
    p, q = m.alpha.numerator, m.alpha.denominator
    for mask in range(1 << t):
        bits = [(mask >> k) & 1 for k in range(t)]
        x = m.matrix(bits)
        ans = score(x, m.alpha)
        assert (
            ans[0] == ans[1]
            and ans[2] == ans[3] == p * ans[0] + (q - p) * 400 * m.scale
        )
        truth.append(ans[0])
        key = (
            x[:target, :].tobytes(),
            x[target + 1 :, :].tobytes(),
            x[target, :target].tobytes(),
            x[target, target + 1 :].tobytes(),
        )
        other = seen.setdefault(key, ans)
        mandatory = [a or b != c for a, b, c in zip(mandatory, other, ans)]
    yes = sat(m.form)
    assert mandatory == [bool(yes and m.a.shape[1] > 1)] * 4
    non, ad = complexity(t, truth)
    if yes:
        assert non >= ad >= m.h + 1
    else:
        assert non == ad == 1
    return {
        "words": 1 << t,
        "batch": non,
        "adaptive": ad,
        "pair": mandatory[0],
        "sat": yes,
    }


def main(smoke):
    fs = smallforms()
    if smoke:
        fs = fs[:2] + [B, C]
    checks = {
        "syntax": 0,
        "models": 0,
        "yes": 0,
        "logical_worlds": 0,
        "full_matrix_probes": 0,
        "max_side": 0,
        "dense_logic_worlds": 0,
    }
    for form in fs:
        shifted = split(form)
        assert bounded(shifted) and sat(shifted) == sat(form)
        checks["syntax"] += 1
    more = [
        ((1, 1, -1), (1,), (1,)),
        ((1,), (1,), (1,), (-1,)),
        ((1, 2, 3), (-1,), (-2,), (-3,)),
    ]
    for form in more:
        assert sat(split(form)) == sat(form)

    def run(f, alpha, d):
        m = build(f, alpha, d)
        count, good, probes = factor(m, large=len(m.a) > 450)
        checks["models"] += 1
        checks["yes"] += int(good > 0)
        checks["logical_worlds"] += count
        if count <= 65536:
            checks["dense_logic_worlds"] += count
        checks["full_matrix_probes"] += probes
        checks["max_side"] = max(checks["max_side"], len(m.a))

    for form in fs:
        for dim in [1, 2]:
            run(form, Q(1), dim)
    for f in more[1:]:
        run(split(f), Q(2, 3), 2)
    sweep = [Q(1), Q(1, 2)] if smoke else ALPHAS
    for a in sweep:
        for f in (A, B):
            for d in [1, 2, 3]:
                run(f, a, d)
    checks["sweep"] = [str(a) for a in sweep]
    # h is reduced only for fully enumerated auxiliary instances.
    details = []
    for f in (A, B, ((1, 2), (-1,))):
        for alpha in [Q(1)] if smoke else [Q(1), Q(1, 2), Q(2, 3), Q(3, 4)]:
            for d in [1, 2]:
                for h in (1, 2, 3):
                    if (build(f, Q(1), 1).b + h) % alpha.numerator:
                        continue
                    m = build(f, alpha, d, tiny_h=h)
                    check_components(m)
                    r = brute(m)
                    details.append(
                        dict(alpha=str(alpha), dim=d, markers=h, form=f, **r)
                    )
    checks.update(
        auxiliary_models=len(details),
        auxiliary_all_worlds=sum(x["words"] for x in details),
    )
    return {"counts": checks, "auxiliary": details}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    print(main(False)["counts"])
