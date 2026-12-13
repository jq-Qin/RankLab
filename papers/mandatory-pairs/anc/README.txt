Mandatory Pairs and Minimum Query Sets for Quantiles of Nearest-Neighbor Distances
Verification scripts for Appendix A

Run the following command in the directory containing this file.

    python -B run_checks.py

Keep Python assertions enabled. The scripts need Python 3.10 or newer and
NumPy. They were tested with Python 3.13.5 and NumPy 2.4.5 on a 64-bit
system. No external data, network connection or GPU is needed. The runner
checks all seven groups against expected.json. It stops at the first
failed assertion or mismatch. All random seeds are set in the scripts.

Contents

  line_audit.py and line_reference.py
    Group realizations by their other readings and check the line algorithm.
    Includes 5,126 inputs, 39,593 rank tests and 1,162 interpolation tests.
    The second implementation also checks a sampled rank triple per input.

  targeted.py
    Test radical comparisons, the collapse argument, and cuts on the line.
    The 12,005 rational cases use exact comparisons. The additional decimal
    calculations are numerical diagnostics.

  geometry.py and check_geometry.py
    Construct the geometric instances and check truth tables. The 368
    constructions include a sweep over 14 quantiles. The 48 reduced-marker
    cases have 6,336 realizations in total. Only the reduced cases are
    used for the exhaustive computation of optimal decision trees here.

  check_displacement.py
    Check all 50,560 realizations of 80 bounded-displacement instances in
    dimensions two and three, using integer-scaled squared distances.

  check_examples.py
    Test the two 40-by-40 examples on selected assignments and single
    flips. The full 28-bit cube is not enumerated. Also check the padding
    arithmetic on 96,000 parameter choices.

  check_zero.py
    Cross-check zero-quantile tests on 4,356 small input grids.

  check_revision.py
    Test the minimum criterion on 11,970 instances, the monotone transitions
    for up to six cuts, both pooled-median families for r = 2, 4, 8, and
    paired translations in dimensions two and three. The affine checks
    sample marker settings.

These finite checks search for counterexamples. They do not certify the
general statements of the paper.
