# Multiscale Within-Host HCV Model

Reproducibility code and figures for the manuscript **"A multiscale
within-host model of hepatitis C virus infection with dual transmission
and adaptive immunity."**

## Repository contents

-   `code/` --- Python scripts for the model, equilibrium and stability
    analyses, Hopf investigation, uncertainty and sensitivity analysis,
    identifiability analysis, profile likelihood, figure generation, and
    reported numerical results.
-   `figures/` --- Figures from the revised manuscript.

The practical-identifiability analysis uses **synthetic viral-load
observations generated from the model**. No patient-level data are used.

## Requirements

Python 3.12 or later with:

``` bash
pip install "numpy>=2.0" "scipy>=1.13" "matplotlib>=3.8"
```

## Reproducing the analyses

From the `code/` directory, run the scripts in numerical order:

``` bash
python s1_baseline.py
python s2_hopf.py
python s3_gsa.py
python s4a_struct.py
python s5_profile.py
python s6_figures.py
python s7_numbers.py
```

Random seeds are fixed for reproducibility.

## Author

**Abdallah Alsammani**\
Delaware State University

## License

This repository is released under the MIT License.
