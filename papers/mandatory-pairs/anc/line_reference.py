"""Decide mandatory pair observation on the line via two-world feasibility.
Sites are finite lists of exact 1-D coordinates. Permute the tested pair to (0,0).
"""

from itertools import product


def distances(a, b):
    return {abs(x - y) for x in a for y in b}


def outputs(n, m, ranks, nr, nc):
    R, r, s = ranks
    return (nr + nc >= R, nr >= r and nc >= s)


def same(a, b, x, xp, y, yp, t, ranks):
    # Every non-marker row is at p in world 1 and q in world 2.
    # Each non-marker column must agree at both row types.
    centers = set.intersection(*map(set, a[1:])) if len(a) > 1 else {None}
    u, v = abs(x - y) <= t, abs(xp - yp) <= t
    for p, q in product(centers, repeat=2):
        if p is not None and abs(p - y) != abs(q - yp):
            continue
        left = p is not None and abs(p - y) <= t
        states = {(left, False, 0)}
        for z in b[1:]:
            choices = set()
            for i, j in product(z, repeat=2):
                if abs(x - i) != abs(xp - j):
                    continue
                if p is not None and abs(p - i) != abs(q - j):
                    continue
                choices.add((p is not None and abs(p - i) <= t, abs(x - i) <= t))
            states = {
                (a0 or a1, b0 or b1, count + int(a1 or b1))
                for a0, b0, count in states
                for a1, b1 in choices
            }
            if not states:
                break
        for regular, marker, count in states:

            def decide(near):
                return outputs(
                    len(a),
                    len(b),
                    ranks,
                    (len(a) - 1) * regular + int(marker or near),
                    count + int(left or near),
                )

            yield decide(u), decide(v)


def opposite(a, b, x, xp, y, yp, t, ranks):
    # Non-marker rows collapse in world 1, non-marker columns in world 2.
    # The three shared blocks must each be constant.
    if len(a) == 1 or len(b) == 1:
        return
    for p in set.intersection(*map(set, a[1:])):
        for q in set.intersection(*map(set, b[1:])):
            for d in distances(a[1], b[1]):
                l, h = abs(p - y), abs(xp - q)
                if not all(
                    any(abs(i - q) == d and abs(i - yp) == l for i in loc)
                    for loc in a[1:]
                ):
                    continue
                if not all(
                    any(abs(j - p) == d and abs(j - x) == h for j in loc)
                    for loc in b[1:]
                ):
                    continue

                def decide(near):
                    return outputs(
                        len(a),
                        len(b),
                        ranks,
                        (len(a) - 1) * (min(l, d) <= t) + int(h <= t or near),
                        (len(b) - 1) * (min(h, d) <= t) + int(l <= t or near),
                    )

                yield decide(abs(x - y) <= t), decide(abs(xp - yp) <= t)


def mandatory(a, b, ranks=None):
    n, m = len(a), len(b)
    if min(n, m) < 1 or not all(len(z) > 0 for points in (a, b) for z in points):
        raise ValueError("nonempty site lists required")
    R, r, s = ranks or tuple((19 * k + 19) // 20 for k in (n + m, n, m))
    if not (1 <= R <= n + m and 1 <= r <= n and 1 <= s <= m):
        raise ValueError("rank")
    found = [False, False]
    # If d < d', equality of all other distances implies outputs differ
    # at some threshold in [d,d'). It need not be d.
    events = sorted({d for u in a for v in b for d in distances(u, v)})
    for x, xp, y, yp in product(a[0], a[0], b[0], b[0]):
        lo, hi = abs(x - y), abs(xp - yp)
        if lo >= hi:
            continue
        for t in events:
            if t < lo or t >= hi:
                continue
            for f in (same, opposite):
                for args in [
                    (a, b, x, xp, y, yp, t, (R, r, s)),
                    (b, a, y, yp, x, xp, t, (R, s, r)),
                ]:
                    for le, gt in f(*args):
                        for k in range(2):
                            found[k] |= le[k] != gt[k]
                        if all(found):
                            return tuple(found)
    return tuple(found)
