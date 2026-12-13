# Which part actually helped?

**The compact challenger scan has better support than the automatic policy.** On a separate chronological workload with the same eight stored items per query, it beat the previous merge kernel in all nine runs by 1.15–1.49×. Full caching still won the three high-turnover cases. Speedups below are geometric means of per-workload ratios of median elapsed times unless stated otherwise.

[Main plan](../docs/protocol.md) · [Full table](analysis/cases.csv) · [Aggregate JSON](analysis/overview.json) · [Single-machine environment](timings/environment.json) · [Answer audit](audit.json)

## Locked policy experiment

The target was to approach the fastest listed fixed method chosen in hindsight on each workload. Lower ratios are better. A value of 1.10 means 10% more time than that reference. Variable widths can sometimes outperform every listed fixed method. This reference is not a global optimum. The first two speed columns invert the ratio and are higher-is-better.

| Family | Cases | Full time / auto | Previous time / auto | Auto / fastest fixed | P90 of that ratio | Slower than full |
|---|---:|---:|---:|---:|---:|---:|
| Lloyd | 6 | 2.196× | 1.221× | 1.032 | 1.112 | 0 |
| Updated top-k | 23 | 2.313× | 1.347× | 1.038 | 1.162 | 4 |
| Nested order statistic | 13 | 1.070× | 1.018× | 1.156 | 1.383 | 8 |
| All | 42 | 1.808× | 1.218× | 1.072 | 1.273 | 12 |

The thresholds set before the run were 1.15 for the overall geometric mean and 1.35 for the overall 90th percentile. Both passed. Auto took at most 1.15 times the fastest fixed method's time on 31/42 workloads. The worst ratio was 1.456 on a [small bank](timings/stress-small.json). All three stress controls ran slower than full recomputation. Among the 39 public-data workloads the geometric mean speedup over full recomputation was 1.912×.

The best single fixed policy within each family also deserves a comparison. Guard, buffer and static took 0.980, 0.969 and 0.981 times the automatic policy's time on average in Lloyd, updated top-k and quantiles respectively. Thus a few percent remained in favor of these fixed choices. We cannot attribute the headline speedup to the scheduler alone. The scheduler did not meet the overall diagnostic thresholds within the quantile family by itself.

## The matched-capacity comparison

We examined this contrast after seeing the main measurements. Both algorithms spend 12(k+3)+8 bytes per query for all the streams in the table. Reserve explicitly ranks changed columns then merges local winners. Buffer uses the incoming threshold while scanning them, and can leave unused backup slots. Their repair paths also differ. The following comparisons exclude the synthetic controls and use the 21 public-data streams with simulated replacements.

| Source | Streams | Buffer vs reserve | Buffer vs full cache | Buffer vs full recomputation |
|---|---:|---:|---:|---:|
| Optical Digits | 7 | 1.521× | 2.236× | 2.421× |
| Multiple Features | 7 | 1.325× | 1.282× | 2.534× |
| Gas Sensor Drift | 7 | 1.318× | 2.436× | 2.752× |
| Combined | 21 | 1.385× | 1.911× | 2.566× |

Buffer's median was lower in all 21 comparisons with reserve. There were 177,235 direct evaluations in buffer versus 383,308 in reserve. The new kernel actually used **more** GEMM pairs, 29,231,616 versus 27,924,145, because repair revisits every candidate in a failing row. Reduced sorting and direct evaluation are plausible contributors. The experiment does not isolate each factor. The smallest win over full cache was under 1%, too small to interpret as a stable difference on one machine.

### The same kernel across tasks

We also compared the k-slot versions retrospectively, using [this script](../benchmarks/matched.py). When replacing delta with guard, the same update code won 5/6 Lloyd cases (1.246×) and 19/21 public streams (1.226×). Lloyd direct evaluations **increased** from 175,822 to 200,980. On [Multiple Features with 64 clusters](timings/mfeat-km64.json) the ratio fell to 0.945×. Fewer direct evaluations cannot explain the full effect. The storage, repair frequency and update pattern all matter. The 21 streams are the same cases as above, without additional independent evidence. See [all ratios and counts](analysis/matched.json).

## Chronological follow-up

The [follow-up plan](../docs/followup.md) was recorded separately. The main library stayed frozen. Three starting times and three update strides give nine workloads on one household time series. All use fixed query windows and a 768-slot FIFO bank, 24 snapshots, k=5, 256 queries, 216 features, seven timed rounds. The window count and overlaps do not imply nine independent datasets. Each link contains the complete timing series. Units are milliseconds per sequence.

| Origin / updates | Full | Cache | Reserve | Buffer | Auto | Reserve / buffer |
|---|---:|---:|---:|---:|---:|---:|
| [4800 / 6](rolling/fifo-4800-6.json) | 36.690 | 18.244 | 20.227 | 17.546 | 15.075 | 1.15× |
| [4800 / 36](rolling/fifo-4800-36.json) | 37.112 | 19.413 | 19.061 | 14.192 | 14.805 | 1.34× |
| [4800 / 144](rolling/fifo-4800-144.json) | 36.243 | 24.724 | 34.813 | 27.763 | 30.770 | 1.25× |
| [9600 / 6](rolling/fifo-9600-6.json) | 35.809 | 19.051 | 11.397 | 8.309 | 8.000 | 1.37× |
| [9600 / 36](rolling/fifo-9600-36.json) | 37.560 | 21.269 | 15.817 | 10.646 | 10.126 | 1.49× |
| [9600 / 144](rolling/fifo-9600-144.json) | 36.140 | 23.586 | 32.769 | 25.993 | 24.563 | 1.26× |
| [14400 / 6](rolling/fifo-14400-6.json) | 31.330 | 15.098 | 9.841 | 7.637 | 7.769 | 1.29× |
| [14400 / 36](rolling/fifo-14400-36.json) | 31.468 | 15.937 | 12.821 | 10.157 | 9.496 | 1.26× |
| [14400 / 144](rolling/fifo-14400-144.json) | 35.921 | 24.629 | 32.543 | 26.340 | 26.865 | 1.24× |

The geometric mean buffer speedup was **1.292×** over reserve and **2.397×** over full recomputation. Against a full cache the ratio was 1.354× with six wins. Cache was faster in each 144-update case. Buffer and reserve each retained 26,624 bytes of ranking arrays, whereas the full dot-product cache retained 786,432 bytes. Temporary arrays and input snapshots are excluded. Auto chose its own state sizes and is not a matched-capacity comparator.

## Verification and limits

- AMD Ryzen 9 7940H, Windows x64, CPython 3.13.5, NumPy 2.4.5, single-threaded OpenBLAS, MSVC 19.44.35222. No pinned clock or core. There are 1,405 main and 315 follow-up timed calls. Exclude data preparation, hashing, direct verification and warm-up. Include input checks, strategy selection and numerical repairs.
- The [audit](../benchmarks/audit.py) recomputed 248,745,473 pair costs across 51 workloads in the specified direct order. All 326 case-method outputs agreed. Full direct comparison and repair share the same native cost primitive. A separate NumPy implementation checked 634 sampled rows plus the mean updates. [Tests](../tests/test_ranks.py) cover additional adversarial cases, ties, state bounds and invalid inputs.
- Repeated input windows, batch size, actual update dynamics, numerical ties and BLAS implementations can change the outcome. No claim about power, process peak memory, GPU performance, model quality or real-time deployment is implied. The two study phases remain separate.
