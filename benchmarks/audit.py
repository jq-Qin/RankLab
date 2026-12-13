"""Recreate saved answers, including iterations. No timing data are modified."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
import threadpoolctl
from rolling import data, lock, sequences
from run import METHODS, ROOT, call, save, signature, source_hashes
from workloads import workloads

oracle = runpy.run_path(str(ROOT / "tests/test_ranks.py"))["oracle"]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def independent(task, args, reference):
    x, w = args[:2]
    take = [0, len(x) // 2, len(x) - 1]
    if task == "lloyd":
        for labels, centers in reference[2]:
            gold = oracle(x[take], w, "l2").argmin(1)
            assert np.array_equal(gold, labels[take])
            sums = np.zeros_like(w, "f8")
            np.add.at(sums, labels, x.astype("f8"))
            counts = np.bincount(labels, minlength=len(w))
            sums[counts == 0] = w[counts == 0]
            sums[counts > 0] /= counts[counts > 0, None]
            assert np.array_equal(centers, sums.astype("f4"))
            w = centers
        return len(reference[2]) * len(take)
    if task == "stream":
        for j in [0, len(w) // 2, len(w) - 1]:
            gold = np.argsort(oracle(x[take], w[j], args[-1]), axis=1, kind="stable")[:, : args[2]]
            assert np.array_equal(gold, reference[j, take])
        return 3 * len(take)
    cut, indices = reference
    unique = np.unique(take + [int(indices[0]), int(indices[-1])])
    q = np.sort(oracle(x[unique], w, args[-1]), axis=1)[:, args[-2] - 1]
    for row, v in zip(unique, q):
        assert v >= cut if row in indices else v <= cut
    return len(unique)


def run(folder, main, fifo):
    if not __debug__:
        raise RuntimeError("assertions required")
    assert (
        read(ROOT / "benchmarks/freeze.json")
        == source_hashes()
        == read(main / "environment.json")["source"]
    )
    assert read(ROOT / "benchmarks/rolling-v2.json") == lock()
    count = pairs = rows = times = evals = 0
    for name, task, args in workloads(folder):
        record = read(main / (name + ".json"))
        assert name == record["name"] and task == record["task"]
        assert [
            dict(shape=list(a.shape), hash=signature(a)) if isinstance(a, np.ndarray) else a
            for a in args
        ] == record["inputs"]
        ref, s = call(task, args, "direct", True)
        assert signature(ref) == record["reference"] and s["direct"] == record["direct_pairs"]
        rows += independent(task, args, ref)
        for method in METHODS[task]:
            actual, _ = call(task, args, method, True)
            assert signature(actual) == signature(ref), (name, method)
            times += len(record["per_method"][method]["times_ms"])
            evals += 1
        count += 1
        pairs += s["direct"]
    assert count == 42
    for name, args in sequences(data(folder, False)):
        record = read(fifo / (name + ".json"))
        assert signature(args[:2]) == record["inputs"] and record["name"] == name
        ref, s = call("stream", args, "direct")
        assert signature(ref) == record["reference"] and s["direct"] == record["direct_pairs"]
        rows += independent("stream", args, ref)
        for method in ("auto", "buffer", "cache", "reserve", "mixed"):
            x, _ = call("stream", args, method)
            assert np.array_equal(x, ref)
            times += len(record["methods"][method]["ms"])
            evals += 1
        count += 1
        pairs += s["direct"]
    assert count == 51
    return {
        "cases": count,
        "direct_pairs": pairs,
        "sampled_rows": rows,
        "comparisons": evals,
        "recorded_timings": times,
        "all_outputs_match": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    cfg = p.parse_args()
    with threadpoolctl.threadpool_limits(1):
        result = run(cfg.data, ROOT / "reports/timings", ROOT / "reports/rolling")
    print(result)
    save(cfg.output, result)
