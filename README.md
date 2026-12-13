# RankLab

[![Native kernel tests](https://github.com/jq-Qin/RankLab/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/jq-Qin/RankLab/actions/workflows/test.yml) · [Releases](https://github.com/jq-Qin/RankLab/releases) · [中文报告](reports/results.zh.md)

**A CPU research preview for repeated top-k search, Lloyd assignment and nested distance ranks.** Fixed queries and a changing candidate bank share a C++17 update kernel with NumPy bindings. The kernel uses a per-query bound to decide which newly scored candidates need direct float64 evaluation. A planner can choose between full scans, cached dot products and compact state.

[Results](reports/results.md) · [Method and limits](docs/method.md) · [Prior work](docs/prior.md) · [Reproduction protocol](docs/protocol.md)

**Theory preprint** · [Mandatory Pairs and Minimum Query Sets for Quantiles of Nearest-Neighbor Distances](papers/mandatory-pairs/) · [PDF](papers/mandatory-pairs/main.pdf) · [Verification scripts](papers/mandatory-pairs/anc/)

On the recorded Windows CPU run, the new eight-slot kernel for top-5 was faster than the previous eight-slot implementation on **9 of 9** time-ordered workloads, with a **1.29×** geometric mean speedup. Caching all scores was faster on the three largest replacement batches. The policy and kernel have separate comparisons. The best fixed method in each family slightly beat automatic selection on average.

## Installation

Use a 64-bit x86 CPU with AVX2, Python 3.10 or newer and a C++17 compiler. On Windows install Visual Studio C++ Build Tools. Local validation used Windows x64 and Python 3.13.5. The [CI workflow](.github/workflows/test.yml) targets Windows and Linux with Python 3.11 and 3.13. From a source checkout run

```sh
python -m pip install ".[test]"
python examples/quickstart.py
python -m pytest -q
```

The quickstart and tests need no datasets. The native extension is loaded only after checking NumPy's AVX2 feature flag. Inputs must be aligned C-contiguous float32 matrices. Rank k is between 1 and 16, bounded by the number of candidates. Smaller slot IDs win ties.

```python
import numpy as np
from ranklab import stream

rng = np.random.default_rng(77)
query = rng.normal(size=(256, 64)).astype("f4")
bank = rng.normal(size=(768, 64)).astype("f4")
snapshots = [bank.copy()]
for _ in range(7):
    ids = rng.choice(len(bank), 24, replace=False)
    bank[ids] = rng.normal(size=(24, 64))
    snapshots.append(bank.copy())

top, stats = stream(query, np.stack(snapshots), k=5, metric="l2", method="auto", state_bytes=65536)
print(top.shape, stats["route"], stats["width"])
```

## Interface

| Function | Output |
|---|---|
| stream(x, banks, k=5, metric="ip") | Sorted slot IDs at every snapshot, with shape T × N × k, and counters. The batch planner reads the first transition. |
| lloyd(x, w, steps=40) | A tuple of labels, updated centers and optional history, plus counters. Initialization is supplied by the caller. |
| quantile(x, w, percent=95, k=1, metric="l2", tail=True) | The order statistic and tail membership for each row's kth cost, plus counters. |
| topk(x, w, k=1, metric="ip") | Ordered IDs and counters for a static bank. |

Costs are squared Euclidean distances or negative dot products. For streams and Lloyd, use method="mixed" for full recomputation with refinement, "cache" for a full dot-product cache, "guard" for k slots, "buffer" for up to k+3 slots and "auto" for the planner. The corresponding earlier implementations are "delta" and "reserve". The default persistent ranking budget is 64 MiB. It excludes the arrays of snapshots, temporary matrices and outputs. For all tasks, method="direct" evaluates every pair in a fixed binary64 order. Agreement is tested against that order. Numerical pruning assumes ordinary CPU BLAS arithmetic and conservative error intervals.

## Reproduce the experiments

The repository contains timings and hashes, with raw datasets retrieved separately. Use a new output folder for each run. See [data sources](docs/data.md). The benchmark scripts check a local source manifest before running. If modifying the code, document a fresh protocol and manifest in a separate copy to distinguish the new experiment.

```sh
python benchmarks/workloads.py data
python benchmarks/run.py data runs/main --rounds 5
python benchmarks/summarize.py runs/main runs/summary
python benchmarks/rolling.py data runs/rolling --download
python benchmarks/matched.py runs/main runs/rolling
python benchmarks/audit.py data runs/audit.json
```

For a quick offline summary of the included timings run `python benchmarks/matched.py reports/timings reports/rolling`. The last command in the block checks answers against the reference digests in the included reports and recomputes sample rows independently. All commands assume the package built from this checkout is installed in the active environment.

## Status

This is a research snapshot. The benchmark does not establish performance on other hardware, wall-clock guarantees, neural-network inference gains or novelty over previous work. No public distribution license has been selected for this snapshot. The linked datasets retain their own terms.
