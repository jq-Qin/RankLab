# Prior work and remaining questions

There are close precedents for each ingredient of this project. The supported claim is that one implementation can use an outside lower bound to suppress some direct evaluations in two tasks. Results depend on the workload and arithmetic contract. There is no claim of first discovery or a state-of-the-art record.

| Source | Relationship |
|---|---|
| [General Activity Detection for Fast Clustering on Large Data](https://hanj.cs.illinois.edu/pdf/sdm09_xjin.pdf) | Activity detection, retained nearest centers and boundaries are particularly close to the incremental assignment and repair rules. |
| [Accelerated k-means clustering with adaptive distance bounds](https://cs.baylor.edu/~hamerly/papers/opt2012_paper_13.pdf) | Uses an adjustable number of bounds per point. |
| [On the Efficiency of K-Means Clustering](https://arxiv.org/abs/2010.06654) | Evaluates multiple Lloyd accelerators and learns algorithm selection from dataset features. |
| [Efficient Maintenance of Materialized Top-k Views](https://cse.hkust.edu.hk/~yike/topk/topk.pdf) | Retaining extra rows, adapting the buffer size and refilling when required were studied in databases. |
| [Continuous Monitoring of Top-k Queries over Sliding Windows](https://cse.hkust.edu.hk/~dimitris/PAPERS/SIGMOD06-Topk.pdf) | Time-ordered replacement and compressed retention have a long history. |
| [Mixed-Precision Lloyd's Algorithm](https://arxiv.org/abs/2407.12208) and [FEXIPRO](https://doi.org/10.1145/3035918.3064009) | Precision-aware reevaluation and exact inner-product search have substantial existing literature. |
| [Algorithms for Speeding up Distance-Based Outlier Detection](https://userpages.cs.umbc.edu/kanishk1/papers/KDD_11_outlier.pdf) | Global cutoffs can avoid full nearest-neighbor calculations for uncompetitive rows. |

The closest internal control is reserve. It finds local winners among changed columns, then merges them. Buffer uses the same capacity and screens changes against the outside bound while scanning, with lazy backup vacancies and entire-row repair. The measured difference therefore covers the whole change in schedule and repair policy. It does not isolate one instruction or prove superiority over any external implementation.

A paper would need comparisons with tuned external methods such as E-GAD and materialized top-k maintenance under equivalent update and memory assumptions, more independent traces, a rigorous numerical treatment across backends, and an ablation separating admission from repair costs. The automatic selector by itself has not beaten the strongest fixed policy in any of the three main families on geometric mean time. It is important to keep this negative finding alongside the more encouraging matched-state results.
