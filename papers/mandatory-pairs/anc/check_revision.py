"""Finite checks for zero quantiles, sorted cuts, adaptivity and general position. Python >= 3.10.

All coordinates are integers after common scaling. We compare squared
distances for minima, order and equality. In the median examples both
central values coincide. No interpolation is performed on squared values.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
import json
from math import comb
from check_examples import sites, SCALE


def sq(a, b):
    return sum((x - y)**2 for x, y in zip(a, b, strict=True))


def costs(worlds, labels, nquery):
    """Compute sufficient sets by answer partitions, and optimal trees by minimax."""
    full = (1 << len(labels)) - 1
    colors = defaultdict(int)
    for w, f in enumerate(labels):
        colors[f] |= 1 << w
    # Collapse queries with exactly identical partitions, recording multiplicity.
    answers = defaultdict(list)
    for j in range(nquery):
        preimage = defaultdict(int)
        for w, z in enumerate(worlds):
            preimage[z[j]] |= 1 << w
        if len(preimage) > 1:
            answers[tuple(sorted(preimage.values()))].append(j)
    parts = list(answers)

    def leaf(mask):
        if not mask:
            return True
        w = (mask & -mask).bit_length() - 1
        return (mask & colors[labels[w]]) == mask

    @lru_cache(maxsize=None)
    def depth(mask):
        if leaf(mask):
            return 0
        best = len(parts) + 1
        for cells in parts:
            pieces = [z & mask for z in cells if z & mask]
            if len(pieces) > 1:
                best = min(best, 1 + max(depth(a) for a in pieces))
        assert best <= len(parts)
        return best

    def sufficient(indices):
        # Group rows of the truth table by their selected answer vectors.
        chosen = [answers[parts[i]][0] for i in indices]
        seen = {}
        for ans, val in zip(worlds, labels):
            key = tuple(ans[j] for j in chosen)
            if seen.setdefault(key, val) != val:
                return False
        return True

    need = {i for i in range(len(parts))
            if not sufficient(j for j in range(len(parts)) if j != i)}
    mandatory = {answers[parts[i]][0] for i in need if len(answers[parts[i]]) == 1}
    rest = set(range(len(parts))) - need
    for k in range(len(rest) + 1):
        if any(sufficient(need.union(extra)) for extra in combinations(rest, k)):
            opt = len(need) + k
            break
    else:
        raise AssertionError("All queries failed")
    d = depth(full)
    depth.cache_clear()
    return opt, d, mandatory


def check_minimum():
    cases = ties = uninformative = irrational = 0
    for d in [1, 2, 3]:
        pool = [(0,)*d, (2,) + (0,)*(d-1), (1,)*d, (3,)+(1,)*(d-1)]
        opts = [(x,) for x in pool] + list(combinations(pool, 2))
        for n in [1, 2]:
            for a in combinations_with_replacement(pool, n):
                for m in [1, 2, 3]:
                    for b in combinations_with_replacement(opts, m):
                        worlds = [tuple(sq(x, y) for y in ys for x in a)
                                  for ys in product(*b)]
                        # Each output is the global minimum, including all ties.
                        labels = [min(ans) for ans in worlds]
                        opt, depth, mand = costs(worlds, labels, n * m)
                        extrema = [sorted(min(sq(x, y) for x in a) for y in col)
                                   for col in b]
                        predicted, batch = set(), []
                        for j, col in enumerate(b):
                            u, w = extrema[j][0], extrema[j][-1]
                            bound = min((t[-1] for i, t in enumerate(extrema) if i != j),
                                        default=float('inf'))
                            ties += int(u == bound and u < w)
                            if len(col) == 2:
                                uninformative += int(all(sq(x, col[0]) == sq(x, col[1])
                                                         for x in a))
                            if u < w and u < bound:
                                reads = [j*n+i for i, x in enumerate(a)
                                         if sq(x, col[0]) != sq(x, col[1])]
                                batch.append(reads[0])
                                if len(reads) == 1:
                                    predicted.add(reads[0])
                        seen = {}
                        for ans, val in zip(worlds, labels):
                            assert seen.setdefault(tuple(ans[q] for q in batch), val) == val
                        assert (len(batch), len(batch), predicted) == (opt, depth, mand)
                        irrational += int(any(x in (2, 3, 5, 6, 10, 11) for x in labels))
                        cases += 1
    assert min(ties, uninformative, irrational) > 0
    return dict(instances=cases, threshold_equalities=ties,
                invisible_columns=uninformative, irrational_minimum_cases=irrational)


def check_monotonicity():
    # Allow every possible one-column threshold pattern, including all zeros.
    # This is a superset of patterns allowed by any particular paired lists.
    total = attempts = 0
    for k in range(1, 7):
        pats = [tuple(int(i >= first) for i in range(k)) for first in range(k+1)]
        for init in pats:
            states = {(init, (0,) * k, (0,) * k)}
            for j in range(1, 5):
                new = set()
                for a, b, c in states:
                    for u, v in product(pats, repeat=2):
                        aa = tuple(x | y for x, y in zip(a, u))
                        bb = tuple(x | y for x, y in zip(b, v))
                        cc = tuple(x + (y | z) for x, y, z in zip(c, u, v))
                        new.add((aa, bb, cc))
                        attempts += 1
                states = new
                total += len(states)
                assert len(states) <= (k+1)**2 * comb(j+k, k)
                for a, b, c in states:
                    assert a in pats and b in pats
                    assert c == tuple(sorted(c)) and 0 <= c[0] <= c[-1] <= j
        # One-row and one-column boundaries use only counts.
        counts = {(0,) * k}
        for j in range(1, 5):
            counts = {tuple(a+b for a, b in zip(c, v)) for c in counts for v in pats}
            assert len(counts) == comb(j+k, k)
    return dict(cuts=6, prefix_limit=4, transitions=attempts, summed_layer_sizes=total)


def median_family(s, binary):
    r = 2**s
    L, unit = 4*r, 8*r
    # Each block origin is 10L beyond the preceding one.
    rows, cols = [], []
    for i in range(r):
        x = unit * 10 * L * i
        rows.append(x)
        cols.append((x+unit*L+2*i, x+unit*L+2*i+1))
    sizes = [2**j for j in range(s)] if binary else [r-1]
    for k, t in enumerate(sizes):
        x = unit * 10 * L * (r+k)
        rows.extend(x+unit*z for z in range(1, 2*t))
        domain = (0, t) if binary else range(t+1)
        cols.append(tuple(x+unit*(2*z-L)-unit//2 for z in domain))
    every_site = rows + [x for col in cols for x in col]
    assert len(set(every_site)) == len(every_site)
    assert len(rows)+len(cols) == 4*r-2
    # Evaluate the actual matrix; no block decomposition in the oracle.
    worlds, labels = [], []
    for w in product(*(range(len(c)) for c in cols)):
        ys = [c[i] for c, i in zip(cols, w)]
        matrix = [[abs(x-y) for x in rows] for y in ys]
        obs = tuple(z for col in matrix for z in col)
        vals = sorted(list(map(min, matrix)) + list(map(min, zip(*matrix))))
        j = sum(v*t for v, t in zip(w[r:], sizes)) if binary else w[r]
        i = r-1-j
        assert vals[2*r-2] == vals[2*r-1] == unit*L+2*i+w[i]
        worlds.append(obs)
        labels.append(vals[2*r-2])
    assert len(set(labels)) == 2*r
    opt, depth, mandatory = costs(worlds, labels, len(rows)*len(cols))
    assert not mandatory
    assert (opt, depth) == ((r+s, s+1) if binary else (r+1, 2))
    return dict(r=r, binary=binary, worlds=len(worlds), OPT=opt, D_star=depth)


def bad_extension(points, p):
    """Test every newly formed affine dependence, using integer minors."""
    if not points:
        return False
    if p in points:
        return True
    dx = [tuple(x-y for x, y in zip(a, p)) for a in points]
    if len(p) == 2:
        return any(a*d == b*c for (a, b), (c, d) in combinations(dx, 2))
    assert len(p) == 3
    for (x, y, z), (u, v, w) in combinations(dx, 2):
        if (y*w-z*v, z*u-x*w, x*v-y*u) == (0, 0, 0):
            return True
    return any(x*(v*k-w*j)+y*(w*i-u*k)+z*(u*j-v*i) == 0
               for (x, y, z), (u, v, w), (i, j, k) in combinations(dx, 3))


def check_general_position(d, sat):
    # The example's base coordinates are in units of 1/SCALE.
    a, fixed, options = sites(sat)
    b = fixed + [p for col in options for p in col]
    guards = {x: y for x in a if x < 8000*SCALE
              for y in fixed if abs(x-y) == 160*SCALE}
    assert len(guards) == 6 and len(set(guards.values())) == 6
    groups = [(x, guards.get(x)) for x in a]
    groups.extend((None, y) for y in b if y not in guards.values())
    P = len(a)+len(b)
    T = 1 + 2*d*sum(comb(P, j) for j in range(1, d+1))
    size = 32*d*T**d
    assigned, sides, tries = {}, [[], []], 0
    for pair in groups:
        for t in range(1, T+1):
            tries = max(tries, t)
            off = [t**h*T**(d-h) for h in range(1, d+1)]
            pair_sites = {x: (size*x+off[0], *off[1:]) for x in pair if x is not None}
            if any(bad_extension(sides[i], pair_sites[x])
                   for i, x in enumerate(pair) if x is not None):
                continue
            assigned.update(pair_sites)
            for i, x in enumerate(pair):
                if x is not None:
                    sides[i].append(pair_sites[x])
            break
        else:
            raise AssertionError("Moment-curve grid exhausted")
    assert len(assigned) == len(set(assigned.values())) == P
    unit = size * SCALE
    distances = {y: [sq(assigned[y], assigned[x]) for x in a] for y in b}
    assert all(all(u != v for u, v in zip(distances[x], distances[y])) for x, y in options)
    assert all(sq(assigned[x], assigned[y]) == (160*unit)**2 for x, y in guards.items())
    # Inspect all 16 choices of the logic and control entries, with 26 marker settings.
    patterns = [[0]*24, [1]*24] + [[int(j == i) for j in range(24)] for i in range(24)]
    low_failure = set()
    tail = None
    for pref, tailbits in product(product(range(2), repeat=4), patterns):
        cols = fixed + [col[i] for col, i in zip(options, list(pref)+tailbits)]
        mat = [distances[y] for y in cols]
        rows = sorted(map(min, zip(*mat)))
        cols_min = sorted(map(min, mat))
        both = sorted(rows + cols_min)
        assert both[75] == max(rows[37], cols_min[37])
        assert rows[38] == cols_min[38] == both[76]
        if tail is None:
            tail = both[76]
        assert both[76] == tail
        val = both[75]
        if pref[3]:
            assert val == distances[8180*SCALE][a.index(8000*SCALE)]
        elif not sat or any(pref[:3]):
            assert val == (160*unit)**2
            low_failure.add(val)
        else:
            goal = 132 if any(tailbits) else 108
            assert ((goal-1)*unit)**2 < val < ((goal+1)*unit)**2
    assert len(low_failure) == 1
    return dict(dimension=d, satisfiable=sat, assignments=16*len(patterns),
                max_grid_index=tries)


def run():
    return dict(
        zero=check_minimum(),
        sorted_cuts=check_monotonicity(),
        median=[median_family(s, b) for b in (False, True) for s in range(1, 4)],
        affine=[check_general_position(d, sat) for d in (2, 3) for sat in (False, True)],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    print(json.dumps(run(), indent=2))
