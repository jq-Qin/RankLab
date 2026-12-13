"""Independent direct FP64 oracle, exhaustive small changes, adversarial inputs."""

from itertools import product

import numpy as np
import pytest

import ranklab as R
from ranklab import api


def oracle(x, w, metric):
    # Reproduce reference summation order without using any native screening code.
    n, d = x.shape
    m = len(w)
    y = x.astype("f8")
    z = w.astype("f8")
    acc = np.zeros((n, m, 8), "f8")

    def block(start, end):
        u = y[:, None, start:end]
        v = z[None, :, start:end]
        return (u - v) ** 2 if metric == "l2" else u * v

    stop = d // 8 * 8
    for j in range(0, stop, 8):
        acc += block(j, j + 8)
    a = acc[:, :, :4] + acc[:, :, 4:]
    total = (a[:, :, 0] + a[:, :, 1]) + (a[:, :, 2] + a[:, :, 3])
    for j in range(stop, d):
        total += block(j, j + 1)[:, :, 0]
    return total if metric == "l2" else -total


def history(x, w, steps):
    for i in range(steps):
        labels = np.argmin(oracle(x, w, "l2"), axis=1)
        new = w.copy()
        for j in np.unique(labels):
            new[j] = (
                np.add.accumulate(x[labels == j].astype("f8"), axis=0)[-1] / (labels == j).sum()
            )
        yield labels, new
        w = new


@pytest.mark.parametrize("metric", ["l2", "ip"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_every_tiny_transition(metric, k):
    v = np.array(list(product((-1, 0, 1), repeat=3)), "f4")[:, :, None]
    banks = np.array([a for i in v for j in v for a in (i, j)])
    x = np.arange(-2, 3, dtype="f4")[:, None]
    scores = (
        (x[None, :, None, 0] - banks[:, None, :, 0]) ** 2
        if metric == "l2"
        else -x[None, :, None, 0] * banks[:, None, :, 0]
    )
    gold = np.argsort(scores, axis=-1, kind="stable")[:, :, :k]
    for method in ("auto", "guard", "buffer", "cache", "delta", "reserve"):
        assert np.array_equal(gold, R.stream(x, banks, k, metric, method)[0])


def assert_compact(x, bank, k, width, metric):
    state = None
    for t, w in enumerate(bank):
        z = oracle(x, w, metric)
        dirty = None if not t else (w != bank[t - 1]).any(axis=1)
        ids, state = api._guard(
            x,
            api._norms(x),
            w,
            api._norms(w),
            k,
            width,
            metric == "l2",
            api._stats(),
            dirty,
            state,
            None,
        )
        expected = np.argsort(z, axis=1, kind="stable")[:, :k]
        assert np.array_equal(ids, expected)
        stored, v, bound = state
        assert np.isfinite(v[:, :k]).all()
        assert not (np.diff(v[:, :k], axis=1) < 0).any()
        i, j = np.where(stored >= 0)
        selected = stored[i, j]
        assert np.array_equal(z[i, selected], v[i, j])
        z[i, selected] = np.inf
        assert (z.min(1) >= bound).all()
        assert (bound >= v[:, k - 1]).all()
        assert len(i) == len(np.unique(i.astype("i8") * len(w) + selected))
        assert np.array_equal(np.isinf(v), stored < 0)


@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize("seed", range(20))
def test_updates(seed, metric):
    rng = np.random.default_rng(1000 + seed)
    n, d, m = (
        int(rng.choice([17, 37, 73])),
        int(rng.choice([1, 7, 8, 13, 23, 49])),
        int(rng.choice([8, 17, 39, 65])),
    )
    k = int(rng.integers(1, min(m, 16) + 1))
    a = rng.normal(size=(n + m, d)).astype("f4")
    if seed % 5 == 0:
        a = np.rint(a * 2)
    if seed % 5 == 1:
        a = 1 + a * 1e-6
    if seed % 5 == 2:
        a *= 1e-22
    if seed % 5 == 3:
        a[:, ::3] *= 1e9
    x, w = a[:n].copy(), a[n:].copy()
    bank = [w.copy()]
    for p in (0.02, 0, 0.07, 0.09, 0.21, 0.55, 0.8, 0.85, 1, 0.15, 0.25):
        z = bank[-1].copy()
        idx = rng.choice(m, max(1, int(p * m)) if p else 0, False)
        z[idx] = x[rng.choice(n, len(idx))]
        bank.append(z)
    bank = np.stack(bank)
    for c in {k, min(m, 16, k + 3), min(m, 16, k + 6)}:
        assert_compact(x, bank, k, c, metric)
    truth = np.stack([np.argsort(oracle(x, z, metric), 1, kind="stable")[:, :k] for z in bank])
    for method in ("auto", "buffer", "guard", "cache", "delta", "reserve", "mixed", "double"):
        assert np.array_equal(truth, R.stream(x, bank, k, metric, method)[0])
    for limit in (0, 20 * n, (12 * k + 8) * n, 4 * n * m):
        y, stats = R.stream(x, bank, k, metric, state_bytes=limit)
        assert np.array_equal(y, truth) and stats["state_bytes"] <= limit


@pytest.mark.parametrize("seed", range(12))
def test_lloyd(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(-5, 5, size=(185, 27)).astype("f4")
    w = x[:56].copy()
    w[0] = w[1]
    w[2] = 10000
    original = w.copy()
    predicted = list(history(x, w, 8))
    for method in (
        "auto",
        "guard",
        "cache",
        "delta",
        "reserve",
        "buffer",
        "mixed",
        "double",
        "weak",
    ):
        (_, _, trace), _ = R.lloyd(x, w, 8, method, trace=True, until=False)
        assert np.array_equal(w, original)
        assert len(trace) == 8
        for (i, s), (j, t) in zip(predicted, trace):
            assert np.array_equal(i, j) and np.array_equal(s, t)


@pytest.mark.parametrize("metric", ["l2", "ip"])
@pytest.mark.parametrize("d", [1, 7, 8, 19, 64, 561, 1024, 1280, 16384])
def test_rank_and_intervals(d, metric):
    rng = np.random.default_rng(d)
    n = 139 if d <= 64 else 5
    x, w = [rng.normal(size=(i, d)).astype("f4") for i in (n, 19)]
    w[0] = w[2]
    x[0] = x[-1]
    gold = oracle(x, w, metric)
    for method in ("mixed", "double", "eager", "direct"):
        y, _ = R.topk(x, w, 5, metric, method)
        assert np.array_equal(y, np.argsort(gold, axis=1, kind="stable")[:, :5])
        if method != "direct":
            b = api._Panel(
                x, w, api._norms(x), api._norms(w), 5, metric == "l2", method, api._stats()
            )
            estimates = b.z.astype("f8") + (b.nx[:, None] if metric == "l2" else 0)
            assert (abs(estimates - gold) <= b.r[:, 1, None]).all()
    q = np.sort(gold, axis=1)[:, 4]
    for p in (1, 50, 95, 100):
        t = n - (n * p + 99) // 100 + 1
        idx = np.argsort(-q, kind="stable")[:t]
        for method in ("auto", "recycle", "static", "prefix", "witness", "mixed", "direct"):
            (v, got), _ = R.quantile(x, w, p, 5, metric, method, True)
            assert v == q[idx[-1]] and np.array_equal(got, np.sort(idx))


def test_near_cut_and_expiring_backup():
    x = np.array([[10000.0, 10000.0]], "f4")
    w = np.array([[10001.0, 10000.0], [10000.0, 10000.0]], "f4")
    assert R.topk(x, w, 1, "l2")[0].item() == 1
    banks = np.array([[1, 2, 3, 4, 5], [1, 2, 3, 10, 5], [11, 12, 13, 10, 5]], "f4")[:, :, None]
    for method in ("auto", "buffer", "guard", "reserve"):
        got, _ = R.stream(np.zeros((1, 1), "f4"), banks, 1, "l2", method)
        assert got.ravel().tolist() == [0, 0, 4]


def test_invalid():
    x = np.ones((4, 3), "f4")
    for bad in (
        lambda: R.topk(x, x, 0),
        lambda: R.topk(x, x, 5),
        lambda: R.topk(x, x[:, ::-1]),
        lambda: R.topk(x[:, :1], x),
        lambda: R.topk(x.astype("f8"), x),
        lambda: R.topk(np.full_like(x, np.nan), x),
        lambda: R.topk(x, np.full_like(x, 1e14)),
        lambda: R.quantile(x, x, 0),
        lambda: R.quantile(x, x, 101),
        lambda: R.stream(x, x),
        lambda: R.lloyd(x, x, steps=0),
        lambda: R.lloyd(x, x, state_bytes=-1),
        lambda: R.lloyd(x, x, method="cache", state_bytes=0),
    ):
        with pytest.raises(ValueError):
            bad()


def test_actual_auto_switches():
    rng = np.random.default_rng(102)
    x, w = [rng.normal(size=(z, 96)).astype("f4") for z in (700, 1024)]
    for metric in ("ip", "l2"):
        (v, i), _ = R.quantile(x, w, 99, 1, metric, "auto", True)
        (b, ref), _ = R.quantile(x, w, 99, 1, metric, "direct", True)
        assert v == b and np.array_equal(i, ref)
    bank = np.stack([w, w, rng.normal(size=w.shape).astype("f4"), w])
    got, s = R.stream(x, bank, k=3)
    assert s["adaptive_resets"] >= 1
    assert np.array_equal(got, R.stream(x, bank, 3, method="direct")[0])
