"""Minimal example, no data downloads."""

import numpy as np

from ranklab import lloyd, quantile, stream, topk


def demo():
    x = np.array([[0, 0], [0, 1], [9, 9], [9, 8]], np.float32)
    w = np.array([[0, 0], [9, 9]], np.float32)
    (labels, centers, _), stats = lloyd(x, w)
    assert labels.tolist() == [0, 0, 1, 1]
    assert centers.tolist() == [[0, 0.5], [9, 8.5]]
    print("centers", centers.tolist(), stats["iterations"])
    ids, _ = topk(x, w, k=1, metric="ip")
    assert ids[:, 0].tolist() == [0, 1, 1, 1]
    (cut, idx), _ = quantile(x, w, percent=95, metric="l2", tail=True)
    assert cut == 1.0 and idx.tolist() == [1]
    rng = np.random.default_rng(77)
    x = rng.normal(size=(256, 64)).astype("f4")
    bank = rng.normal(size=(768, 64)).astype("f4")
    snapshots = [bank.copy()]
    for step in range(7):
        ids = rng.choice(len(bank), 24, replace=False)
        bank[ids] = rng.normal(size=(24, 64))
        snapshots.append(bank.copy())
    snapshots = np.stack(snapshots)
    got, stats = stream(x, snapshots, k=5, metric="l2", state_bytes=65536)
    gold, _ = stream(x, snapshots, k=5, metric="l2", method="direct")
    assert np.array_equal(got, gold)
    assert stats["state_bytes"] <= 65536
    print("output shape", got.shape, "plan", stats["route"], "slots per row", stats["width"])


if __name__ == "__main__":
    demo()
