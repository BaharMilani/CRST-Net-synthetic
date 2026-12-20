# Packaging verification — 2026-12-20

Executed locally on Linux, Python 3.12.16, GCC 14.2.0 with pinned requirements. Compiled all kernels from source; no prebuilt binaries used. Original output tables were compared byte for byte, not merely rounded metrics.

| Phase | Exact CSV/JSON comparisons | Differences |
|---|---:|---:|
| 17 | 7 | 0 |
| 18 | 8 | 0 |
| 19 | 2 | 0 |
| 20 | 3 | 0 |
| 21 | 4 | 0 |
| 23 | 9 | 0 |
| 24 | 7 | 0 |

**Total: 40 byte-identical archived CSV/JSON artifacts; 0 differing/missing.**

Locked weight files that are unchanged input fixtures are included in that count. Protocol SHA-256 checks passed via runner. Historical static PNGs are not regenerated or included in the exact-comparison metric. The Phase 24 newly exported numeric inputs were validated for shape, ID alignment and allowed range.

Quick validation output:
```
Phase 17: validate17.py
PASS 8400 fixed-grid/pooling and H1 certificate checks; 8400 arbitrary masked-value invariance checks; 140 positive reference H1

Phase 18: bounds18.py
PASS 200 exhaustive endpoint checks (post-hoc mathematical extension)

Phase 19: validate19.py
PASS 400 exact minimum-cost comparisons on 200 random tiny grids; 200 infeasible

Phase 19: validate19_interior.py
PASS 400 exact minimum-cost comparisons on 200 random tiny grids; 129 infeasible

Phase 20: validate20.py
PASS 480 weighted exhaustive comparisons, 182 infeasible, 117 positive-cost optima

Phase 20: support_bounds20.py
PASS 480 nested-support monotonicity checks; 115 strict cost or feasibility differences

Phase 21: validate21.py
PASS 160 exhaustive lifted fine-block optimum comparisons; 42 infeasible, 100 positive optima
```

Phase 24: 21,600 descriptor rows, 1,080 fixed-support certificate checks. All archived Phase 24 CSV results exactly matched. All other full synthetic runner sequences finished; private audits excluded. GitHub-hosted CI still unexecuted; external clean-machine and platform portability not independently verified.

Phase 18 analytic_examples18.csv was reproduced by the extracted purely synthetic example, separate from the omitted private audit.

These checks establish repeatability for this synthetic environment only; they do not validate real-drawing performance, causal inference or clinical screening.
