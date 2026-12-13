# Data and provenance

Each link leads to an original dataset record in the UCI Machine Learning Repository. UCI identifies all four as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source bundle contains timings, aggregate counters, hashes and code. It excludes the source archives and derived examples from those observations. Dataset terms are independent of any license for this implementation.

| Authors | Dataset and DOI | Use here |
|---|---|---|
| E. Alpaydin and C. Kaynak (1998) | [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits) · [10.24432/C50P49](https://doi.org/10.24432/C50P49) | 3,823 training rows × 64 features. The original test partition is unused. |
| R. Duin (1998) | [Multiple Features](https://archive.ics.uci.edu/dataset/72/multiple%2Bfeatures) · [10.24432/C5HC70](https://doi.org/10.24432/C5HC70) | Six feature tables form a 2,000 × 649 matrix. |
| A. Vergara (2012) | [Gas Sensor Array Drift Dataset](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset) · [10.24432/C5RP6W](https://doi.org/10.24432/C5RP6W) | Ten batches, 13,910 × 128 features. |
| L. Candanedo (2017) | [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction) · [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G) | 19,735 observations, 18 temperature and humidity channels. Ordered windows of 12 observations. |

The [primary loader](../benchmarks/workloads.py) shuffles rows, standardizes features, optionally normalizes row lengths and simulates bank changes. The [chronological loader](../benchmarks/rolling.py) preserves order and forms a FIFO bank. Both check SHA-256 before parsing. Each loader reads only named members of the archives. The input digests in the reports apply to the actual benchmark arrays. These are unlabeled numerical workloads. The records provide no measurements of prediction quality.

## Experiment history

The [main manifest](../benchmarks/freeze.json) covers the primary plan, core source, tests and main measurement harness. The first follow-up preflight stopped on quoted CSV values, before a timed workload. The loader was corrected to support quoted fields and the [follow-up manifest](../benchmarks/rolling-v2.json) was regenerated before measurement. No change to the algorithm, task definitions, endpoints or thresholds was made for that fix. Only the successful follow-up version is included here. Both freezes are local records. The additional audit and matched-capacity analysis are retrospective checks. See the [main plan](protocol.md) and [follow-up plan](followup.md).
