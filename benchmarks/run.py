"""Locked comparative benchmark, all timings include validation and dispatch."""

import argparse
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import threadpoolctl
from workloads import workloads

import ranklab

ROOT = Path(__file__).resolve().parent.parent
METHODS = {
    "stream": ("auto", "mixed", "cache", "guard", "buffer", "reserve", "delta"),
    "lloyd": ("auto", "mixed", "cache", "guard", "buffer", "delta", "weak"),
    "quantile": ("auto", "mixed", "witness", "recycle", "prefix", "static"),
}


def signature(x):
    if isinstance(x, (tuple, list)):
        return [signature(a) for a in x]
    if isinstance(x, np.ndarray):
        return hashlib.sha256(x.tobytes(order="C")).hexdigest()
    return x


def source_hashes():
    names = [
        "src/ranklab/api.py",
        "src/ranklab/planner.py",
        "src/ranklab/kernels.cpp",
        "src/ranklab/__init__.py",
        "setup.py",
        "pyproject.toml",
        "tests/test_ranks.py",
        "benchmarks/workloads.py",
        "benchmarks/run.py",
        "benchmarks/summarize.py",
        "docs/protocol.md",
    ]
    return {
        name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in names
    }


def save(path, record):
    with path.open("x", encoding="utf8") as h:
        json.dump(record, h, indent=2, ensure_ascii=False, allow_nan=False)
        h.write("\n")


def call(task, args, method, trace=False):
    if task == "lloyd":
        return ranklab.lloyd(*args, method=method, trace=trace)
    if task == "quantile":
        return ranklab.quantile(*args, method=method, tail=True)
    return ranklab.stream(*args, method=method)


def run(folder, output, rounds):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    signature_file = ROOT / "benchmarks" / "freeze.json"
    if source_hashes() != json.loads(signature_file.read_text()):
        raise RuntimeError("source mismatch")
    pools = threadpoolctl.threadpool_info()
    if not pools or not all(t["num_threads"] == 1 for t in pools):
        raise RuntimeError("single thread required")
    output.mkdir(exist_ok=False, parents=True)
    metadata = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "threads": [
            {k: t.get(k) for k in ["internal_api", "version", "num_threads", "architecture"]}
            for t in pools
        ],
        "rounds": rounds,
        "seed": 237471,
        "source": source_hashes(),
        "binary": hashlib.sha256(Path(ranklab.api.dll._name).read_bytes()).hexdigest(),
    }
    save(output / "environment.json", metadata)
    rng = random.Random(metadata["seed"])
    for name, task, args in workloads(folder):
        # The canonical calculation does not expand norms or prune.
        ref, ref_cost = call(task, args, "direct", True)
        oracle = signature(ref)
        answer = signature(ref[:2]) if task == "lloyd" else oracle
        inputs = [
            {"shape": x.shape, "hash": signature(x)} if isinstance(x, np.ndarray) else x
            for x in args
        ]
        sample = {
            "name": name,
            "task": task,
            "inputs": inputs,
            "direct_pairs": ref_cost["direct"],
            "reference": oracle,
            "per_method": {},
            "order": [],
        }
        for method in METHODS[task]:
            val, stats = call(task, args, method, True)
            if signature(val) != oracle:
                raise ArithmeticError((name, method, "trajectory"))
            sample["per_method"][method] = {"stats": stats, "times_ms": []}
        for trial in range(rounds):
            order = list(METHODS[task])
            rng.shuffle(order)
            sample["order"].append(order)
            for method in order:
                start = time.perf_counter_ns()
                out, stats = call(task, args, method)
                ms = (time.perf_counter_ns() - start) * 1e-6
                actual = signature(out[:2]) if task == "lloyd" else signature(out)
                entry = sample["per_method"][method]
                if actual != answer or stats != entry["stats"]:
                    raise ArithmeticError((name, method, trial, "timed result or work counts"))
                entry["times_ms"].append(ms)
                del out
        save(output / (name + ".json"), sample)
        print(
            name,
            " ".join(
                "%s %.3f" % (m, np.median(v["times_ms"])) for m, v in sample["per_method"].items()
            ),
            flush=True,
        )
    if source_hashes() != metadata["source"]:
        raise RuntimeError("source modified during run")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rounds", type=int, default=5, choices=range(3, 32))
    cfg = p.parse_args()
    with threadpoolctl.threadpool_limits(limits=1):
        run(cfg.data, cfg.output, cfg.rounds)
