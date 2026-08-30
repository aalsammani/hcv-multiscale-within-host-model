"""
Identifiability analysis.

(A) Local structural identifiability at the baseline point, by the rank of the
    normalised sensitivity matrix of the observable(s) with respect to
    log-parameters (Jacquez & Greif; Miao et al., SIAM Rev. 53:3-39, 2011).
    A rank deficiency identifies parameter combinations that leave the
    observable unchanged to first order; the corresponding right singular
    vectors give those combinations explicitly.

(B) Practical identifiability, by profile likelihood on a synthetic
    viral-load experiment with a realistic sampling schedule and assay noise.
    This is an in silico study: no patient-level data are used, and no claim
    of calibration to observed data is made.
"""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2
from hcv_core import *

RNG = np.random.default_rng(11)

# observation schedule: dense early, then weekly (days)
TOBS = np.array([0.5, 1, 2, 3, 5, 7, 10, 14, 18, 21, 25, 28, 35, 42, 49,
                 56, 70, 84, 98, 120], float)
SIGMA = 0.20            # SD of log10 assay error, IU/mL scale
LOD = np.log10(15.0)    # clinical limit of detection


def obs_logV(pvec, names, base=None, tobs=TOBS):
    p = dict(base or BASE)
    for nm, v in zip(names, pvec):
        p[nm] = v
    sol = solve_traj(p, tobs)
    return np.log10(np.maximum(sol[3], 1e-12))


def solve_traj(p, tobs, x0=None):
    from scipy.integrate import solve_ivp
    if x0 is None:
        x0 = IC0.copy()
    s = solve_ivp(rhs, (0.0, float(tobs[-1])), x0, args=(p,), method="LSODA",
                  t_eval=tobs, rtol=1e-10, atol=1e-12)
    return s.y


def obs_multi(p, which, tobs=TOBS):
    Y = solve_traj(p, tobs)
    idx = {"V": 3, "I": 1, "R": 2, "T": 0, "E": 4, "A": 5}
    return np.concatenate([np.log10(np.maximum(Y[idx[w]], 1e-12)) for w in which])


# ------------------------------------------------- (A) sensitivity rank test
def sens_matrix(names, which, rel=1e-5):
    base = obs_multi(BASE, which)
    S = np.zeros((base.size, len(names)))
    for j, nm in enumerate(names):
        h = rel * abs(BASE[nm])
        pp = dict(BASE); pp[nm] = BASE[nm] + h
        pm = dict(BASE); pm[nm] = BASE[nm] - h
        # derivative w.r.t. log-parameter => dimensionless
        S[:, j] = (obs_multi(pp, which) - obs_multi(pm, which)) / (2 * h) * BASE[nm]
    return S


res = {}
ALL = PARAM_NAMES
R0SET = ["Lam", "sig", "bet", "k", "del_", "alp", "mu", "rho", "c"]
CASES = [("A_V_all16", ALL, ["V"]),
         ("B_V_R0set", R0SET, ["V"]),
         ("C_VI_R0set", R0SET, ["V", "I"]),
         ("D_VR_R0set", R0SET, ["V", "R"]),
         ("E_V_bka", ["bet", "k", "alp"], ["V"])]

for tag, names, which in CASES:
    S = sens_matrix(names, which)
    u, s, vt = np.linalg.svd(S, full_matrices=False)
    tol = max(S.shape) * np.finfo(float).eps * s[0]
    rank = int((s > max(tol, 1e-8 * s[0])).sum())
    res[tag] = {"params": names, "observables": which,
                "singular_values": s.tolist(),
                "cond": float(s[0] / s[-1]),
                "rank_at_1e-8_rel": rank, "n_params": len(names)}
    print(f"\n{tag}: obs={which}  #par={len(names)}  rank={rank}  cond={s[0]/s[-1]:.3e}")
    print("  singular values:", np.array2string(s, precision=3, max_line_width=200))
    if rank < len(names):
        for kk in range(rank, len(names)):
            v = vt[kk]
            big = np.argsort(-np.abs(v))[:5]
            res[tag].setdefault("null_directions", []).append(
                {names[i]: float(v[i]) for i in big})
            print("  near-null direction:",
                  {names[i]: round(float(v[i]), 3) for i in big})

# collinearity index for each parameter within case B (Brun et al.)
S = sens_matrix(R0SET, ["V"])
Sn = S / np.linalg.norm(S, axis=0, keepdims=True)
res["collinearity_index_B"] = float(1.0 / np.sqrt(np.linalg.eigvalsh(Sn.T @ Sn).min()))
print("\ncollinearity index gamma (case B, all 9 parameters):",
      res["collinearity_index_B"])
for sub in [["bet", "k", "alp"], ["bet", "k"], ["k", "alp"], ["bet", "alp"],
            ["bet", "k", "alp", "c"], ["bet", "k", "alp", "del_"]]:
    Ss = sens_matrix(sub, ["V"])
    Ss = Ss / np.linalg.norm(Ss, axis=0, keepdims=True)
    g = 1.0 / np.sqrt(np.linalg.eigvalsh(Ss.T @ Ss).min())
    res.setdefault("collinearity_subsets", {})["+".join(sub)] = float(g)
    print(f"  gamma({'+'.join(sub)}) = {g:.2f}")


import json
json.dump(res, open("results_s4a.json","w"), indent=1)
print("saved")
