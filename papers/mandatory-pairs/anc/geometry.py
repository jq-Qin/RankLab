"""Explicitly listed distinct integer sites. Distances use a common scale S."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product

import numpy as np


@dataclass
class Model:
    a: np.ndarray
    c: list
    labels: list
    b: int
    k: int
    h: int
    scale: int
    alpha: Fraction
    form: tuple

    @property
    def variables(self):
        return [i for i, y in enumerate(self.c) if len(y) == 2]

    def matrix(self, word):
        assert len(word) == len(self.variables)
        it = iter(word)
        z = np.asarray(
            [y[next(it)] if len(y) == 2 else y[0] for y in self.c], dtype=np.int64
        )
        return squared(self.a, z)


def split(form):
    # Copy literal occurrences and close each variable's implication cycle.
    assert form and all(0 < len(c) <= 3 and all(x != 0 for x in c) for c in form)
    seen = {}
    idx = 0
    clauses = []
    for c in form:
        out = []
        for lit in c:
            idx += 1
            seen.setdefault(abs(lit), []).append(idx)
            out.append(idx if lit > 0 else -idx)
        clauses.append(tuple(out))
    for ids in seen.values():
        if len(ids) > 1:
            clauses.extend((-i, j) for i, j in zip(ids, ids[1:] + ids[:1]))
    return tuple(clauses)


def sat(form):
    var = sorted({abs(x) for c in form for x in c})
    for signs in product((-1, 1), repeat=len(var)):
        active = {i * s for i, s in zip(var, signs)}
        if all(active.intersection(c) for c in form):
            return True
    return False


def build(form, alpha, dim, *, tiny_h=None):
    # tiny_h is only used in explicitly labeled auxiliary decision-tree tests.
    a = Fraction(alpha)
    assert 0 < a <= 1 and dim in (1, 2, 3)
    p, q = a.numerator, a.denominator
    v = max(abs(x) for c in form for x in c)
    clauses = len(form)
    assert all(1 <= len(c) <= 3 for c in form)
    occurrences = {s * i: [] for i in range(1, v + 1) for s in (1, -1)}
    for j, c in enumerate(form):
        for idx, x in enumerate(c):
            occurrences[x].append((j, idx))
    assert max(map(len, occurrences.values())) <= 2
    r0, c0 = 8 * v + 2 * clauses + 1, 9 * v + clauses + 1
    b = max(r0, c0) + 1
    if tiny_h is None:
        k = p * ((2 * b + p - 1) // p)
        h = k - b
    else:
        h = tiny_h
        k = b + h
        assert h >= 1 and k % p == 0
    n = k * q // p
    S = b + 1
    rows = []
    columns = []
    labels = []

    def site(x, z=0):
        if dim == 1:
            assert z == 0
            return (x * S,)
        return (x * S,) + (0,) * (dim - 2) + (z * S,)

    def col(label, *pts):
        labels.append(label)
        columns.append(tuple(pts))

    def cap(x, sign):
        rows.extend([site(x), site(x + 180 * sign)])
        col("cap", site(x + 160 * sign))

    def X(t):
        return 2000 * t

    for i in range(1, v + 1):
        col("choice", site(X(2 * i - 2) + 1), site(X(2 * i - 1) + 1))
        for sign, idx in ((1, 2 * i - 2), (-1, 2 * i - 1)):
            entries = occurrences[sign * i]
            for r, direction in enumerate((-1, 1)):
                x = X(idx) + direction * 90
                cap(x, direction)
                if r < len(entries):
                    j, t = entries[r]
                    col("literal", site(x + 1), site(X(2 * v + j) + 2 * (t + 1)))
                else:
                    col("unused", site(x + 1))
    for j in range(clauses):
        cap(X(2 * v + j), 1)
    base = 2 * v + clauses
    rows.append(site(X(base)))
    col("control", site(X(base) + 80), site(X(base) + 180))
    assert len(rows) == r0 and len(columns) == c0
    x = X(base + 1)
    for i in range(b - r0):
        rows.append((x * S + i + 1,) + (0,) * (dim - 1))
    for i in range(b - c0):
        col("balance", ((x + 3) * S + i + 1,) + (0,) * (dim - 1))
    assert len(rows) == len(columns) == b
    for i in range(h):
        x = X(base + 2 + i)
        if i == 0 and dim > 1:
            rows.append(site(x, 120))
            col("marker", site(x, 12), site(x, -12))
        else:
            rows.append(site(x + 120))
            col("marker", site(x + 12), site(x - 12))
    for i in range(n - k):
        x = X(base + 2 + h + i)
        rows.append(site(x))
        col("tail", site(x + 400))
    assert len(rows) == len(columns) == n
    return Model(
        np.array(rows, dtype="i8"), columns, labels, b, k, h, S, a, tuple(form)
    )


def squared(a, b):
    x = np.asarray(a, dtype="i8")
    y = np.asarray(b, dtype="i8")
    assert max(np.abs(x).max(), np.abs(y).max()) < 500000000
    return ((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=2)


def maxcore(U):
    return max(U.min(0).max(), U.min(1).max())


def score(D, alpha):
    # Generic integer-squared matrices. In the primary construction selected
    # distances are perfect squares before taking their square roots.
    from math import isqrt

    def exact(x):
        t = isqrt(int(x))
        assert t * t == x
        return t

    def select(u):
        values = np.sort(u)
        n = len(values)
        p, q = alpha.numerator, alpha.denominator
        rank = (n * p + q - 1) // q
        idx, frac = divmod((n - 1) * p, q)
        first = exact(values[idx])
        second = exact(values[idx + 1]) if frac else first
        return exact(values[rank - 1]), (q - frac) * first + frac * second

    row, col = D.min(1), D.min(0)
    f = select(np.concatenate((row, col)))
    g = tuple(max(s, t) for s, t in zip(select(row), select(col)))
    return f[0], g[0], f[1], g[1]
