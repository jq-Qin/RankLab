"""Deterministic, unlabeled runtime workloads. Never unpack arbitrary archive paths."""

import argparse
import hashlib
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SOURCES = {
    "digits": (
        80,
        "optical+recognition+of+handwritten+digits",
        "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
    ),
    "mfeat": (
        72,
        "multiple+features",
        "898a50a7637f1ed5a8cee2493aaa0e7f4d52795c412f59b0969ec7c3046ee7bd",
    ),
    "gas": (
        224,
        "gas+sensor+array+drift+dataset",
        "91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4",
    ),
}
SHAPES = {
    "digits": (3823, 64, 3072, 1536),
    "mfeat": (2000, 649, 1536, 768),
    "gas": (13910, 128, 6144, 2048),
}


def source(name, folder, download=False):
    uid, slug, expected = SOURCES[name]
    f = folder / f"{uid}.zip"
    if download and not f.exists():
        with urllib.request.urlopen(
            f"https://archive.ics.uci.edu/static/public/{uid}/{slug}.zip", timeout=90
        ) as h:
            b = h.read(24 * 1024 * 1024)
        if hashlib.sha256(b).hexdigest() != expected:
            raise ValueError("UCI download hash mismatch")
        with f.open("xb") as h:
            h.write(b)
    if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
        raise ValueError("archive hash")
    return f


def load(name, folder):
    uid = SOURCES[name][0]
    n, d, ntrain, slots = SHAPES[name]
    with ZipFile(source(name, folder)) as z:
        if name == "digits":
            with z.open("optdigits.tra") as h:
                a = np.loadtxt(h, delimiter=",", usecols=range(d))
        if name == "mfeat":
            blocks = []
            for code in ["fac", "fou", "kar", "mor", "pix", "zer"]:
                with z.open("mfeat-" + code) as h:
                    blocks.append(np.loadtxt(h))
            a = np.column_stack(blocks)
        if name == "gas":
            a = np.empty((n, d))
            row = 0
            for batch in range(1, 11):
                with z.open("Dataset/batch%d.dat" % batch) as h:
                    for line in h:
                        if not line.strip():
                            continue
                        pairs = [item.split(b":") for item in line.split()[1:]]
                        if [int(i) for i, _ in pairs] != list(range(1, d + 1)):
                            raise ValueError("column order")
                        a[row] = [float(v) for _, v in pairs]
                        row += 1
            if row != n:
                raise ValueError("row count")
    if a.shape != (n, d) or not np.isfinite(a).all():
        raise ValueError(name)
    a = a[np.random.default_rng(25000 + uid).permutation(n)]
    train = a[:ntrain]
    sd = train.std(0)
    x = np.ascontiguousarray((a - train.mean(0)) / np.where(sd == 0, 1.0, sd), dtype="f4")
    return x[:ntrain], x[ntrain:], slots


def make_bank(x, slots, rates, seed):
    # Replacements always come from outside the active set. Old slots return to the pool.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    state = order[:slots].copy()
    pool = order[slots:].copy()
    seq = [x[state]]
    for frac in rates:
        amount = round(frac * slots)
        pos = rng.choice(slots, amount, False)
        pick = rng.choice(len(pool), amount, False)
        state[pos], pool[pick] = pool[pick], state[pos]
        seq.append(x[state])
    return np.stack(seq)


def unit(a):
    return np.ascontiguousarray(
        a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-8), "f4"
    )


def workloads(folder):
    for name in SOURCES:
        x, q, m = load(name, folder)
        qp = q[: min(640, len(q))]
        rng = np.random.default_rng(40281)
        for groups in (m // 12, m // 4):
            w = x[rng.choice(len(x), groups, False)]
            yield name + f"-km{groups}", "lloyd", (x, w, 30)
        rates = [
            ("knn1", 1, "l2", [1 / 32] * 7),
            ("knn5", 5, "l2", [1 / 32] * 7),
            ("mips5", 5, "ip", [1 / 32] * 7),
            ("mips10", 10, "ip", [1 / 64] * 7),
            ("churn25", 5, "l2", [1 / 4] * 7),
            ("churn60", 5, "ip", [0.60] * 7),
            ("burst", 5, "l2", [1 / 32, 1 / 64, 1.0, 0.12, 0.76, 0.02, 0.1]),
        ]
        for tag, k, metric, seq in rates:
            a, b = (x, qp[:384]) if metric == "l2" else (unit(x), unit(qp[:384]))
            yield name + "-" + tag, "stream", (b, make_bank(a, m, seq, 41192), k, metric)
        for tag, p, k, metric in [
            ("q95", 95, 1, "l2"),
            ("q95-5", 95, 5, "l2"),
            ("ip95", 95, 1, "ip"),
            ("q50", 50, 1, "l2"),
        ]:
            a, b = (x[:m], qp) if metric == "l2" else (unit(x[:m]), unit(qp))
            yield name + "-" + tag, "quantile", (b, a, p, k, metric)
    # Controls with abrupt overlap and little rank separation.
    rng = np.random.default_rng(34991)
    x, w = [rng.normal(size=(t, 192)).astype("f4") for t in (767, 1023)]
    yield "stress-ip", "quantile", (x, w, 95, 1, "ip")
    a = rng.normal(size=(96, 24)).astype("f4")
    bank = rng.normal(size=(9, 192, 24)).astype("f4")
    bank[:] = bank[0]
    for i in range(1, len(bank)):
        bank[i] = bank[i - 1]
        bank[i, (i - 1) * 3 : i * 3] = rng.normal(size=(3, 24))
    yield "stress-small", "stream", (a, bank, 5, "ip")
    tied = (1 + rng.normal(size=(150, 48)) * 1e-6).astype("f4")
    yield (
        "stress-close",
        "stream",
        (tied[:48].copy(), make_bank(tied[48:], 48, [0.125] * 4, 3842), 3, "l2"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        print(source(name, args.folder, True))
