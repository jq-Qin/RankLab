"""Verify the bounded-displacement construction in two and three dimensions."""
from fractions import Fraction as Q
from itertools import product

from geometry import build, sat


def lift(base, delta, dim):
    assert base.a.shape[1] == 1 and dim >= 2
    S = base.scale
    block = [int(x[0]) for x in base.a[: base.b]] + [
        x[0] for c in base.c[: base.b] for x in c
    ]
    D = 2 * (max(abs(x) for x in block) // S + 2) * delta.denominator
    W = S * D * D * delta.denominator

    def pt(x, z):
        assert int(x) == x and int(z) == z
        return (int(x),) + (0,) * (dim - 2) + (int(z),)

    height = 132 * W - 50 * (W // (D * D))
    assert (
        (91 * W // D) ** 2 + height**2
        < (132 * W) ** 2
        < (160 * W // D) ** 2 + height**2
    )
    a = [pt(int(x[0]) * W // (S * D), 0) for x in base.a[: base.b]]
    c = [
        tuple(
            pt(y[0] * W // (S * D), height) for y in (z[:1] if name == "control" else z)
        )
        for name, z in zip(base.labels[: base.b], base.c[: base.b])
    ]
    assert all(abs(p[0]) < W for p in a + [p for z in c for p in z])
    T = base.b
    for i in range(T, len(base.a)):
        x = 2000 * (i - T + 1) * W
        if i == T:
            a.append(pt(x, (132 - delta) * W))
            c.append((pt(x, delta * W), pt(x, -delta * W)))
        else:
            a.append(pt(x, 0))
            c.append((pt(x + (80 if i < base.k else 400) * W, 0),))
    return a, c, W, D


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def lifted(form, alpha, delta, dim):
    base = build(form, alpha, 1)
    a, c, W, D = lift(base, delta, dim)
    b = base.b
    n = len(a)
    sites = a + [p for z in c for p in z]
    assert len(set(sites)) == len(sites)
    M = [[[dist(x, y) for x in a] for y in z] for z in c]
    assert all(dist(z[0], z[-1]) <= (2 * delta * W) ** 2 for z in c)
    diff = [i for i in range(n) if M[b][0][i] != M[b][1][i]]
    assert diff == [b]
    assert M[b][0][b] == ((132 - 2 * delta) * W) ** 2 and M[b][1][b] == (132 * W) ** 2
    # Independent full-matrix checks for all alternatives. Keep only the
    # nonconstant b-by-b block in the repeated evaluation.
    for j, z in enumerate(M):
        for v in z:
            if j < b:
                assert max(v[:b]) < (400 * W) ** 2 and min(v[b:]) > (400 * W) ** 2
            else:
                assert min(v[:j] + v[j + 1 :]) > (400 * W) ** 2
                if j > b:
                    assert v[j] == ((80 if j < base.k else 400) * W) ** 2
    reach = False
    num = 0
    for choice in product(*(range(len(x)) for x in c[:b])):
        mat = [M[j][k][:b] for j, k in enumerate(choice)]
        root = max(max(map(min, mat)), max(map(min, zip(*mat))))
        ok = root < (132 * W) ** 2
        reach |= ok
        if not ok:
            assert root == (132 * W - 50 * (W // D**2)) ** 2 + (160 * W // D) ** 2
        outputs = []
        for u in (0, 1):
            col = (
                [min(v) for v in mat]
                + [M[b][u][b]]
                + [(80 * W) ** 2] * (base.h - 1)
                + [(400 * W) ** 2] * (n - base.k)
            )
            row = list(map(min, zip(*mat))) + col[b:]
            r = (alpha.numerator * n + alpha.denominator - 1) // alpha.denominator
            f = sorted(row + col)[2 * r - 1]
            g = max(sorted(row)[r - 1], sorted(col)[r - 1])
            assert f == g == max(root, M[b][u][b])
            if n > base.k:
                assert (
                    sorted(row + col)[2 * r]
                    == sorted(row)[r]
                    == sorted(col)[r]
                    == (400 * W) ** 2
                )
            outputs.append(f)
        assert (outputs[0] != outputs[1]) == ok
        num += 1
    assert reach == sat(form)
    return num


def main(smoke):
    forms = [((1,),), ((1,), (-1,)), ((1, 2), (-1,))]
    if not smoke:
        forms.extend(
            [((1, 2), (-1, 2), (1, -2), (-1, -2)), ((1, 2, 3), (-1,), (-2,), (3,))]
        )
    count = worlds = 0
    for f in forms:
        for q in [Q(1)] if smoke else [Q(1), Q(1, 2), Q(2, 3), Q(19, 20)]:
            for dim in (2, 3):
                for delta in (Q(12), Q(1, 100)):
                    worlds += 2 * lifted(f, q, delta, dim)
                    count += 1
    return {
        "models": count,
        "worlds": worlds,
        "dimensions": [2, 3],
        "delta": ["12", "1/100"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    print(main(False))
