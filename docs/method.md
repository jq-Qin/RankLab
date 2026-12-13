# What the kernel has to prove

## API and arithmetic

The Python entry points accept aligned, C-contiguous, finite float32 arrays. Native code is private to the Python package. Each query compares rows of the candidate bank, with smaller costs ranked first. For l2 the cost is squared Euclidean distance. For ip it is the negative inner product. Ties go to the smaller original column ID, including immediately after a replacement. Use 1 ≤ k ≤ min(16, number of candidates). The checked interface accepts up to 16,384 dimensions, absolute input values up to 10¹², at most a million rows in either matrix, and up to 64 million pairs in a panel. Those limits do not guarantee that an allocation fits in RAM.

The direct reference promotes the input entries to binary64 and compares every pair. It squares differences or accumulates products in eight lanes, adds lanes 0–3 to lanes 4–7, sums the resulting pairs, combines them, and finally processes any scalar tail. [Independent NumPy code](../tests/test_ranks.py) mirrors this order. The objective is equality to this finite-precision reference, including the tie rule. Different reduction orders or real arithmetic can disagree at a boundary.

The standard screen uses SGEMM and approximate costs. For a query with squared norm A and the largest candidate squared norm B in a panel, the implementation uses a common error radius for that row. With g = (dimension + 16) × machine epsilon, the radius is η + g(A+B) for squared distance and η + g√(AB) for inner products. η is 10⁻²⁵ for binary32 and 10⁻²⁵⁰ for binary64. Norms are accumulated in binary64, with candidate norms rounded to the panel type when screening. The common query norm is applied after ranking for the L2 expansion.

This choice is motivated by the usual dot product bound γ_d Σ|x_j w_j|, with γ_d = du/(1−du) and u half the spacing at one. Cauchy–Schwarz bounds the sum by √(AB), and twice that quantity is at most A+B. The extra margin accounts for expansion and rounding. These are engineering envelopes under ordinary IEEE CPU arithmetic. There is no instruction-level proof for every BLAS implementation or floating-point environment. The arguments below assume the envelopes contain the reference costs. No reduced-precision tensor cores or fast-math flags were used.

Within a panel the jth sorted estimate differs from the jth reference cost by at most the radius, by monotonicity of the order statistic. A gap greater than twice the radius separates two adjacent ranks. All gaps through k must be separated to return ordered IDs without refinement. For a required value, rescore candidates up to the estimated kth cost plus 2.001 radii, including both sides of possible ties.

## Compact state and incoming challengers

For each fixed query retain c exact (cost, slot ID) entries, possibly with vacant trailing slots, and a lower bound B on every omitted cost. The first k entries must be the actual top k. Backups need only be valid, sorted, distinct entries. The cold start calculates the exact first c and takes the larger of their last cost and a lower bound on rank c+1 as B. This section uses B for the outside bound, independent of the norm notation above.

On each transition let H be the changed slots. Remove their obsolete entries from the list. The earlier reserve algorithm computes an exact local list on H and merges that list with the retained entries. The new [challenge loop](../src/ranklab/kernels.cpp) folds admission into the scan of H.

1. Start with a running cutoff equal to B. The SGEMM work for the changed columns is still performed.
2. If the lower endpoint of a changed cost is strictly above the cutoff, skip its direct evaluation. Otherwise compute the reference cost and try to insert it into the sorted list. If an entry is rejected or displaced from a full list, lower the cutoff using its exact cost. At most c entries are retained.
3. Accept the row if the old top k survived the deletion step, or if there are at least k entries and the kth cost is strictly less than the original B. Otherwise refill only that row by a complete panel search. Equality with an unknown boundary requires repair when a previous winner expired.
4. For accepted rows use the larger of the final cutoff and the new kth cost as the next outside lower bound. Unfilled backup positions stay vacant.

### Conditional correctness

The cutoff only decreases. Every omitted unchanged slot was outside the old list, so costs at least the original B. A skipped challenger exceeded the cutoff used to test it. A rejected or displaced item has its exact cost included in the cutoff update. These cover every omitted item. Thus the final cutoff is valid even if an eight-lane block tested against a slightly older, higher cutoff. The implementation widens the numeric test by 1% of the error radius. Retained scores are always exact.

If the old first k are intact, no previously omitted unchanged slot can outrank them under the cost and ID ordering. Incoming candidates may only push such a slot downward. A skipped challenger is above the old bound or a cutoff already supported by a full list of better entries. If an old winner expired, the strict comparison with the old bound instead excludes all unknown unchanged candidates. A discarded exact challenger also has c entries ahead of it at the time it was discarded. In both accepted cases, the kth retained cost is a second valid lower bound on omitted costs. A failed check discards tentative state and recomputes the row. This proves the invariant by induction, conditional on valid numerical lower bounds.

For a concrete counterexample to trusting backups without a check, take a scalar zero query, k=1 and c=4. Replace [1,2,3,4,5] by [1,2,3,10,5], then [11,12,13,10,5]. A retained list can lose the true fourth nearest item. Promoting 10 without checking would miss 5. This sequence is covered by the tests.

### Costs

Let n be the number of queries, m the bank size, d the dimension, h the number of changed columns, b the number of repaired rows, and a the number of direct inspections of challengers. The compact route uses nh + bm GEMM pairs on an incremental step, plus a direct challenger comparisons and panel refinement for repairs. The per-comparison cost is O(d+c) for a challenger. The kernel may inspect every changed score and repair every row. The full panel remains the fallback. The m-column repair is intentional because the incoming list was never fully ranked. It can cost more matrix products than the previous strategy.

Persistent rank state uses n(12c+8) bytes, with int32 IDs and float64 values and lower bound. The cache path retains 4nm bytes of dot products. Neither expression counts snapshots, outputs, Python objects, transient GEMM results, or workspaces. The prototype accepts all snapshots at once. It can still allocate O(nm) temporary space. No peak memory savings are claimed.

## Policy

[planner.py](../src/ranklab/planner.py) uses hand-adjusted costs from synthetic calibration. It does not race the methods or see the measured times. For a batch of candidate snapshots, the controller reads its shape and the first change fraction. This is a one-transition look-ahead in an offline batch API. It chooses a full scan, full cache, or compact width ranging from k to min(k+6,16,m), subject to a persistent rank budget. A binomial survivor model estimates the chance of fewer than k retained slots surviving. It deliberately treats the change fraction as a rough predictor. Correlated replacements, newly qualifying candidates and clustered queries invalidate its independence model. The policy limits the influence of previous repair fractions and resets on costly transitions. It does not continuously resize buffers.

For Lloyd, assignments share this update kernel with k=1. The planner selects a full scan for small problems and compact state otherwise. Center sums use float64 in original row order, then round to float32. Empty centers stay put. The labels returned at the iteration cap precede the last mean update. Request a separate assignment if post-update labels are needed. All benchmarked Lloyd runs stopped before the cap.

For nested ranks, let s_i be the kth cost in row i. A pilot proposes a candidate subset with at least k distinct columns. The kth cost in a subset is an upper bound on s_i regardless of how the columns were chosen. The planner can bypass the pilot for small problems or non-tail ranks. It can also abandon the pilot if more than 72% of rows might exceed the sample threshold. The pilot never excludes a row by this estimate alone. After enough rows are scanned, the t-th largest lower endpoint of resolved rows lower-bounds the true t-th largest s_i. An unscanned row below that bound can be pruned. Recycling adds new column subsets discovered by previous batches. Finally, only row intervals overlapping the boundary need exact values.

The requested percentile uses rank ceil(percent × n / 100), without interpolation. With tail=True the result includes the threshold and exactly n−rank+1 row IDs, breaking ties by lower ID, then returning members in ID order. This definition does not reproduce area-weighted or interpolated HD95. The static topk call is a separate reduction without automatic strategy selection.
