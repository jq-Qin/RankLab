"""Checked NumPy front end for rank selection and incremental assignment."""

import ctypes as c
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .planner import Gate, choose, outer

try:
    from numpy._core._multiarray_umath import __cpu_features__ as _cpu
except ImportError:
    from numpy.core._multiarray_umath import __cpu_features__ as _cpu
if not _cpu.get("AVX2", False):
    raise ImportError("RankLab requires AVX2")
_spec = find_spec("ranklab._kernels")
if _spec is None:
    raise ImportError("Build the native extension first, see README.md")
dll = c.CDLL(str(Path(_spec.origin)))
INT, PTR, DBL = c.c_int, c.c_void_p, c.c_double


def native(name, args):
    f = getattr(dll, name)
    f.argtypes = args
    f.restype = None
    return f


_norm = native("row_norms", [INT, INT, PTR, PTR])
_update = native("update", [INT, INT, INT, PTR, PTR, PTR, PTR, PTR, PTR, PTR])
_scan = {b: native("scan" + str(b), [INT] * 5 + [PTR, PTR, PTR, DBL, PTR, PTR]) for b in (32, 64)}
_fix = {b: native("fix" + str(b), [INT] * 5 + [PTR] * 6 + [INT, DBL, DBL, PTR]) for b in (32, 64)}


def ptr(x):
    return x.ctypes.data


def _check(x, w, k, metric="l2"):
    for a in (x, w):
        if (
            type(a) is not np.ndarray
            or a.dtype != np.float32
            or a.ndim != 2
            or not a.flags.c_contiguous
            or not a.flags.aligned
            or not 0 < len(a) <= 1_000_000
            or not 1 <= a.shape[1] <= 16384
        ):
            raise ValueError("expected a contiguous, aligned nonempty float32 matrix")
        if not (-1e12 <= a.min() and a.max() <= 1e12):
            raise ValueError("non-finite or large value")
    if (
        metric not in ("l2", "ip")
        or x.shape[1] != w.shape[1]
        or type(k) is not int
        or not 1 <= k <= min(16, len(w))
    ):
        raise ValueError("metric, shape or rank")
    if len(x) * len(w) > 64_000_000:
        raise ValueError("limit exceeded for this dense CPU prototype")


def _norms(x):
    out = np.empty(len(x), "f8")
    _norm(*x.shape, ptr(x), ptr(out))
    return out


def _stats():
    return {
        "pairs": 0,
        "direct": 0,
        "corrected": 0,
        "blocks": 0,
        "skipped_rows": 0,
        "rest": [],
        "gated": 0,
    }


class _Panel:
    def __init__(self, x, w, nx, nw, k, dist, method, s, x64=None, cached=None):
        self.x = x
        self.w = w
        self.nx = nx
        self.s = s
        n, d = x.shape
        m = len(w)
        b = 64 if method == "double" else 32
        self.b = b
        self.ids = np.zeros((n, k), "i4")
        self.r = np.zeros((n, 5), "f8")
        self.args = (int(dist), n, m, d, k)
        if method == "direct":
            self.z = np.empty(1, "f4")
            self.fix(3)
            return
        if b == 32:
            z = x @ w.T if cached is None else cached.copy()
            wc = nw.astype("f4")
        else:
            z = (x.astype("f8") if x64 is None else x64) @ w.astype("f8").T
            wc = nw
        self.z = z
        _scan[b](*self.args, ptr(z), ptr(nx), ptr(wc), float(nw.max()), ptr(self.ids), ptr(self.r))
        s["pairs"] += n * m if cached is None else 0
        s["blocks"] += 1

    def fix(self, mode, lo=0.0, hi=0.0, cost=None):
        _fix[self.b](
            *self.args,
            ptr(self.z),
            ptr(self.nx),
            ptr(self.x),
            ptr(self.w),
            ptr(self.ids),
            ptr(self.r),
            mode,
            lo,
            hi,
            ptr(cost) if cost is not None else None,
        )
        self.s["direct"] += int(self.r[:, 4].sum())
        self.s["corrected"] += int(np.count_nonzero(self.r[:, 4]))
        if np.any(self.ids < 0):
            raise ArithmeticError("failed to retain enough candidates")


BASE = ("mixed", "double", "eager", "direct")


def topk(x, w, k=1, metric="ip", method="mixed"):
    """Return sorted IDs only, ascending squared distances or descending inner products."""
    _check(x, w, k, metric)
    if method not in BASE:
        raise ValueError("method")
    s = _stats()
    a = _Panel(x, w, _norms(x), _norms(w), k, metric == "l2", method, s)
    if method in ("mixed", "double", "eager"):
        a.fix(2 if method == "eager" else 0)
    return a.ids, s


def _largest(a, t):
    return float(np.partition(a, len(a) - t)[len(a) - t])


def quantile(x, w, percent=95, k=1, metric="l2", method="auto", tail=False):
    """Return the order statistic at ceil(percent*n/100) of kth costs, plus work counts.
    tail=True also returns the upper tail as sorted row IDs (exact size, tie by ID).
    Costs are SQUARED Euclidean distances or NEGATIVE dot products. No interpolation.
    """
    _check(x, w, k, metric)
    if (
        type(percent) is not int
        or not 1 <= percent <= 100
        or method not in BASE + ("auto", "witness", "prefix", "static", "recycle")
    ):
        raise ValueError("percent or method")
    n = len(x)
    t = n - (n * percent + 99) // 100 + 1
    s = _stats()
    nx, nw = _norms(x), _norms(w)
    dist = metric == "l2"
    automatic = method == "auto"
    if automatic:
        method = outer(n, len(w), x.shape[1], k, t)
    s["route"] = method
    panels = []
    if method in ("witness", "prefix", "static", "recycle") and n >= 64 and len(w) > k:
        # Approximate pilot IDs are used ONLY to choose a legal subset.
        h = min(n, 24)
        if method == "static":
            pool = np.linspace(0, len(w) - 1, min(h * k, len(w)), dtype="i4")
        else:
            pilot = np.linspace(0, n - 1, h, dtype="i4")
            pilot_panel = _Panel(x[pilot], w, nx[pilot], nw, k, dist, "mixed", s)
            pool = np.unique(pilot_panel.ids)
        small = _Panel(x, w[pool], nx, nw[pool], k, dist, "mixed", s)
        # For a minimum or kth-smallest, a subset gives an upper bound.
        bound = small.r[:, 0] + small.r[:, 1]
        if automatic:
            # The sample can be arbitrarily unrepresentative. Its only effect is to
            # switch to a full scan, never to remove a row from consideration.
            reference = _largest(
                pilot_panel.r[:, 0] - pilot_panel.r[:, 1], max(1, (t * h + n - 1) // n)
            )
            s["pilot_remaining"] = float(np.mean(bound >= reference))
            if s["pilot_remaining"] > 0.72:
                s["route"] = "pilot_then_full"
                method = "mixed"
        order = np.argsort(-bound, kind="stable")
        seen = np.zeros(len(w), bool)
        seen[pool] = True
        used = 0
        lows = np.empty(n, "f8")
        while used < n and method != "mixed":
            if used:
                tau = _largest(lows[:used], t)
                if bound[order[used]] < tau:
                    break
            step = max(64, (3 * t + 1) // 2)
            left = n - used
            count = min(left, step)
            if used:
                if method == "prefix":
                    count = left
                count = min(count, int(np.count_nonzero(bound[order[used : used + count]] >= tau)))
            take = order[used : used + count]
            b = _Panel(x[take], w, nx[take], nw, k, dist, "mixed", s)
            panels.append(b)
            lows[used : used + count] = b.r[:, 0] - b.r[:, 1]
            used += count
            if method == "recycle" and used < n:
                # Any fresh IDs give legal witnesses, even from uncorrected pilot rows.
                cols, freq = np.unique(b.ids, return_counts=True)
                fresh = cols[np.argsort(-freq, kind="stable")]
                fresh = fresh[~seen[fresh]][:64]
                if len(fresh) >= k:
                    tau = _largest(lows[:used], t)
                    tail_rows = order[used:]
                    idx = tail_rows[bound[tail_rows] >= tau]
                    if len(idx) > step:
                        probe = _Panel(x[idx], w[fresh], nx[idx], nw[fresh], k, dist, "mixed", s)
                        seen[fresh] = True
                        bound[idx] = np.minimum(bound[idx], probe.r[:, 0] + probe.r[:, 1])
                        order[used:] = tail_rows[np.argsort(-bound[tail_rows], kind="stable")]
        s["skipped_rows"] = n - used
        s["witnesses"] = int(seen.sum())
        rowids = order[:used]
    if not panels:
        s["skipped_rows"] = 0
        rowids = np.arange(n)
        panels = [_Panel(x, w, nx, nw, k, dist, method, s)]
    if method not in ("direct", "eager"):
        r = np.concatenate([b.r[:, :2] for b in panels], axis=0)
        lo = _largest(r[:, 0] - r[:, 1], t)
        hi = _largest(r[:, 0] + r[:, 1], t)
        for b in panels:
            b.fix(1, lo, hi)
    if method == "eager":
        panels[0].fix(2)
    values = np.concatenate([b.r[:, 0] for b in panels])
    v = _largest(values, t)
    if tail:
        above = rowids[values > v]
        ties = np.sort(rowids[values == v])
        members = np.sort(np.concatenate((above, ties[: t - len(above)]))).astype("i4")
        return (v, members), s
    return v, s


_dirty = native("merge_dirty", [INT] * 3 + [PTR] * 9 + [INT, INT])
_dirty.restype = INT
_rest = native("merge_rest", [INT] * 4 + [PTR] * 12)
DYN = ("delta", "delta64", "weak", "cache", "reserve", "plain")


def _reset(a):
    a.cost = np.empty(a.ids.shape, "f8")
    a.fix(2, cost=a.cost)
    return a.ids, a.cost, np.maximum(a.cost[:, -1], a.r[:, 3] - a.r[:, 1])


def _refresh(x, nx, w, nw, k, dist, method, s, changed, state, x64=None):
    """Shared update for Lloyd and arbitrary replacements in a fixed-size candidate bank."""
    n, m = len(x), len(w)
    base = "double" if method == "delta64" else "mixed"
    if method == "cache":
        # Strong comparator: retain all float32 inner products, refresh changed columns only.
        if state is None:
            state = x @ w.T
            s["pairs"] += n * m
        elif changed.any():
            h = np.flatnonzero(changed)
            if len(h) > 0.75 * m:
                state = x @ w.T
                s["pairs"] += n * m
            else:
                state[:, h] = x @ w[h].T
                s["pairs"] += n * len(h)
        a = _Panel(x, w, nx, nw, k, dist, "mixed", s, cached=state)
        a.fix(0)
        return a.ids, state
    ask = k
    if method == "reserve":
        k = min(m, 16, ask + 3)
    if state is None or np.count_nonzero(changed) > 0.80 * m:
        a = _Panel(x, w, nx, nw, k, dist, base, s, x64)
        state = _reset(a)
        s["rest"].append(n)
        return state[0][:, :ask], state
    ids, values, lower = state
    if not changed.any():
        s["rest"].append(0)
        return ids[:, :ask], state
    h = np.flatnonzero(changed).astype("i4")
    b = _Panel(x, w[h], nx, nw[h], min(k, len(h)), dist, base, s, x64)
    b.cost = np.empty(b.ids.shape, "f8")
    if method in ("plain", "weak"):
        b.fix(2, cost=b.cost)
    else:
        b.cost[:, 0] = np.where(changed[ids].any(axis=1), np.inf, values[:, -1])
        b.fix(5, cost=b.cost)
        s["gated"] += int(np.count_nonzero(b.r[:, 4] == 0))
    todo = np.empty(n, "i4")
    flag = np.ascontiguousarray(changed, dtype="i4")
    r = _dirty(
        n,
        k,
        b.ids.shape[1],
        ptr(flag),
        ptr(h),
        ptr(b.ids),
        ptr(b.cost),
        ptr(b.r),
        ptr(ids),
        ptr(values),
        ptr(lower),
        ptr(todo),
        int(method == "weak"),
        ask,
    )
    s["rest"].append(r)
    if r:
        idx = todo[:r]
        col = np.flatnonzero(~changed).astype("i4")
        a = _Panel(
            x[idx],
            w[col],
            nx[idx],
            nw[col],
            min(k, len(col)),
            dist,
            base,
            s,
            None if x64 is None else x64[idx],
        )
        _reset(a)
        _rest(
            r,
            k,
            b.ids.shape[1],
            a.ids.shape[1],
            ptr(idx),
            ptr(h),
            ptr(b.ids),
            ptr(b.cost),
            ptr(b.r),
            ptr(col),
            ptr(a.ids),
            ptr(a.cost),
            ptr(a.r),
            ptr(ids),
            ptr(values),
            ptr(lower),
        )
    return ids[:, :ask], state


_advance = native("advance_rows", [INT] * 6 + [PTR] * 3 + [DBL] + [PTR] * 9)
_advance.restype = INT


def _guard(x, nx, w, nw, k, width, dist, s, changed, state, gate):
    """Gate new candidates against the old outside bound. Repair only uncertain rows."""
    n, d = x.shape
    m = len(w)
    h = 0 if state is None else int(np.count_nonzero(changed))
    if state is not None and h == 0:
        s["rest"].append(0)
        return state[0][:, :k], state
    if state is None or (gate.prefer_reset(n, m, d, h) if gate else h > 0.80 * m):
        if gate is not None and state is not None:
            gate.resets += 1
            gate.observe(0, n)
        a = _Panel(x, w, nx, nw, width, dist, "mixed", s)
        state = _reset(a)
        s["rest"].append(n)
        return state[0][:, :k], state
    ids, values, bound = state
    cols = np.flatnonzero(changed).astype("i4")
    flags = np.ascontiguousarray(changed, dtype="i4")
    hot = w[cols]
    subnorm = nw[cols]
    wc = subnorm.astype("f4")
    z = x @ hot.T
    s["pairs"] += n * h
    s["blocks"] += 1
    todo = np.empty(n, "i4")
    stats = np.empty(3, "i8")
    misses = _advance(
        int(dist),
        n,
        d,
        width,
        k,
        h,
        ptr(z),
        ptr(nx),
        ptr(wc),
        float(subnorm.max()),
        ptr(x),
        ptr(hot),
        ptr(cols),
        ptr(flags),
        ptr(ids),
        ptr(values),
        ptr(bound),
        ptr(todo),
        ptr(stats),
    )
    s["direct"] += int(stats[0])
    s["corrected"] += int(stats[1])
    s["gated"] += n - int(stats[1])
    s["rest"].append(misses)
    if gate is not None:
        gate.observe(misses, n)
    if misses:
        take = todo[:misses]
        del z
        rows = _Panel(x[take], w, nx[take], nw, width, dist, "mixed", s)
        ids[take], values[take], bound[take] = _reset(rows)
    return ids[:, :k], state


def _plan(method, n, m, d, k, steps, rate, clustering, budget, s):
    if method not in BASE + DYN + ("auto", "guard", "buffer"):
        raise ValueError("method")
    if type(budget) is not int or budget < 0:
        raise ValueError("state_bytes")
    width = k
    if method == "auto":
        route, width = choose(n, m, d, k, steps, rate, clustering, budget)
    else:
        route = "guard" if method == "buffer" else method
        if method in ("reserve", "buffer"):
            width = min(m, 16, k + 3)
    size = 0 if route in BASE else (4 * n * m if route == "cache" else (12 * width + 8) * n)
    if size > budget:
        raise ValueError("ranking state exceeds state_bytes")
    s.update(route=route, width=width if route not in BASE + ("cache",) else 0, state_bytes=size)
    gate = Gate() if method == "auto" and route == "guard" else None
    return route, width, gate


def _assign(x, nx, w, k, metric, route, width, s, dirty, state, gate, x64):
    nw = _norms(w)
    dist = metric == "l2"
    if route == "guard":
        return _guard(x, nx, w, nw, k, width, dist, s, dirty, state, gate)
    if route in DYN:
        return _refresh(x, nx, w, nw, k, dist, route, s, dirty, state, x64)
    a = _Panel(x, w, nx, nw, k, dist, route, s, x64)
    if route != "direct":
        a.fix(2 if route == "eager" else 0)
    return a.ids, None


def stream(x, banks, k=5, metric="ip", method="auto", *, state_bytes=64 * 1024 * 1024):
    """Sorted top-k slot IDs for fixed queries and a batch of T by M by D snapshots.

    Automatic planning uses only shape, k, the first transition's replacement rate and
    past repair counts. state_bytes limits persistent ranking arrays, not total memory.
    """
    if (
        type(banks) is not np.ndarray
        or banks.ndim != 3
        or len(banks) == 0
        or not banks.flags.c_contiguous
    ):
        raise ValueError("banks")
    _check(x, banks[0], k, metric)
    if not (-1.0e12 <= banks.min() and banks.max() <= 1.0e12):
        raise ValueError("bank value")
    n, d = x.shape
    steps, m = banks.shape[:2]
    s = _stats()
    first = None
    if method == "auto" and steps > 1:
        first = (banks[1] != banks[0]).any(axis=1)
    rate = float(first.mean()) if first is not None else 0.0
    route, width, gate = _plan(method, n, m, d, k, steps, rate, False, state_bytes, s)
    nx = _norms(x)
    x64 = x.astype("f8") if route in ("double", "delta64") else None
    results = np.empty((steps, n, k), "i4")
    state = None
    for t, w in enumerate(banks):
        dirty = None
        if t and route not in BASE:
            dirty = first if t == 1 and first is not None else (w != banks[t - 1]).any(axis=1)
        ids, state = _assign(x, nx, w, k, metric, route, width, s, dirty, state, gate, x64)
        results[t] = ids
    s["adaptive_resets"] = gate.resets if gate else 0
    return results, s


def lloyd(x, w, steps=40, method="auto", *, trace=False, until=True, state_bytes=64 * 1024 * 1024):
    """Lloyd iterations from explicit centers. Returns (labels,centers,history), counters.

    The last labels precede the last update. Empty clusters retain their center.
    Accumulate in binary64 in input order and store centers as binary32.
    """
    _check(x, w, 1)
    if type(steps) is not int or not 1 <= steps <= 1000:
        raise ValueError("steps")
    m, d = w.shape
    n = len(x)
    s = _stats()
    route, width, gate = _plan(method, n, m, d, 1, steps, 0.0, True, state_bytes, s)
    nx = _norms(x)
    x64 = x.astype("f8") if route in ("double", "delta64") else None
    new = np.empty_like(w)
    sums = np.empty((m, d), "f8")
    count = np.empty(m, "i4")
    drift = np.empty(m, "f8")
    history = []
    state = None
    dirty = None
    for step in range(steps):
        ids, state = _assign(x, nx, w, 1, "l2", route, width, s, dirty, state, gate, x64)
        labels = ids.ravel()
        _update(n, m, d, ptr(x), ptr(labels), ptr(w), ptr(new), ptr(sums), ptr(count), ptr(drift))
        if trace:
            history.append((labels.copy(), new.copy()))
        dirty = drift != 0
        w, new = new, w if step else np.empty_like(new)
        if until and not dirty.any():
            break
    s["iterations"] = step + 1
    s["adaptive_resets"] = gate.resets if gate else 0
    return (labels, w, history), s
