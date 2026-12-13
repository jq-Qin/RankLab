# Mandatory Pairs and Minimum Query Sets for Quantiles of Nearest-Neighbor Distances

**Jiaqian Qin** · Sun Yat-sen University

[Read the preprint](main.pdf) · [Source bundle](source.zip) · [LaTeX](main.tex) · [Verification scripts](anc/) · [SHA-256 checksums](SHA256SUMS.txt)

Each point in two families has a finite list of possible positions. A query reveals one distance between the families. How many such measurements determine a quantile of the nearest-neighbor distances?

The paper studies the difference between identifying a mandatory pair and finding a minimum sufficient batch. Two examples on the line each have 40 points per side and no mandatory pair. At the 95th percentile, one example needs a single query and the other needs 28, even with deterministic adaptive queries. Sections 3–6 give the polynomial-time tests, hardness results and an adaptivity separation.

## Reproduce Appendix A

From the repository root, with Python 3.10 or newer and NumPy installed, run

```sh
python -B papers/mandatory-pairs/anc/run_checks.py
```

Keep assertions enabled. The seven groups of finite checks compare their outputs with [the reference records](anc/expected.json). They require no datasets or network access. See [the test guide](anc/README.txt) for coverage and the tested environment. The scripts run independently of RankLab's native extension.

## Build the paper

The [source bundle](source.zip) contains the TeX source, the bibliography, the generated bibliography file and the ancillary files. All three figures use TikZ. With a TeX distribution that includes pdfLaTeX, BibTeX and `plainurl.bst`, run

```sh
cd papers/mandatory-pairs
pdflatex -no-shell-escape -halt-on-error main.tex
bibtex main
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
```

To build with the supplied `main.bbl`, omit the first pdfLaTeX run and the BibTeX step. The PDF in this directory is the author's preprint.
