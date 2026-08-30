# Reproducibility supplement

Code accompanying *A multiscale within-host model of hepatitis C virus infection
with dual transmission and adaptive immunity* (manuscript 1948030).

Every number, table entry and figure in the manuscript is produced by these
scripts. No value is hard-coded in the text.

## Requirements

Python 3.12 with NumPy 2.4, SciPy 1.17, Matplotlib 3.10. No other dependencies.

```
pip install "numpy>=2.0" "scipy>=1.13" "matplotlib>=3.8"
```

## Contents

| File | Produces | Manuscript location |
|---|---|---|
| `hcv_core.py` | Model right-hand side, thresholds, closed-form equilibria, Jacobian. Imported by all other scripts. | Eqs. (1)–(2) |
| `s1_baseline.py` | Baseline thresholds, endemic equilibrium, eigenvalues and eigenvectors. | Sec. 3, Thm. 3.12, Rem. 3.14 |
| `s2_hopf.py` | Eigenvalue continuation at the immune-control equilibrium over 2000 values of ξ. | Prop. 3.18, Fig. 13 |
| `s3_gsa.py` | LHS–PRCC analysis, π_cc uncertainty study, sample-size and prior robustness checks, monotonicity verification. | Sec. 5.2–5.4, Figs. 6–8, Table 5 |
| `s4a_struct.py` | Sensitivity-matrix rank and collinearity indices. | Sec. 4.1 |
| `s5_profile.py` | Profile-likelihood practical identifiability study (in silico). | Sec. 4.2, Table 4, Fig. 16 |
| `s6_figures.py` | All sixteen figures. | Figs. 1–16 |
| `s7_numbers.py` | Regenerates every number quoted in the text into `numbers.json`. | Whole manuscript |

Cached outputs are included as `results_*.json` and `numbers.json` so that the
figures can be regenerated without rerunning the longer analyses.

## Reproducing everything from scratch

```
python s1_baseline.py     # seconds
python s2_hopf.py         # ~2 minutes
python s3_gsa.py          # ~5 minutes
python s4a_struct.py      # ~1 minute
python s5_profile.py      # ~15 minutes (profile likelihood, 2 designs)
python s6_figures.py      # ~3 minutes
python s7_numbers.py      # ~1 minute; writes numbers.json
```

Random seeds are fixed in every script, so results are bit-reproducible on a
given platform. The seed for the synthetic identifiability data is 20260829.

## Notes on two methodological choices

**Equilibrium solver.** Endemic equilibria are located by bracketed bisection on
the scalar function Φ of Theorem 3.7, not by Newton–Raphson. Theorem 3.7
guarantees Φ has exactly one zero on (0, b/ξ) whenever R_c > 1, so bisection
cannot fail to converge. This matters: a Newton solver fails on roughly 20% of
Latin hypercube draws, and those failures must not be mistaken for nonexistence
of the equilibrium.

**Synthetic data.** `s5_profile.py` generates its own observations from the model
and then re-estimates. No patient-level data are used anywhere in this
supplement. The purpose is to characterize the information content of a sampling
design, not to calibrate the model.
