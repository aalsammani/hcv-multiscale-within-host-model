"""
Practical identifiability of (beta, k, alpha) from viral-load observations.

This is an IN SILICO study. No patient-level data are used anywhere. Synthetic
observations are generated from the model itself at a realistic acute-phase
sampling design, corrupted with lognormal assay noise, and then re-estimated.
The purpose is to determine what a viral-load time course of this quality can
and cannot identify -- not to calibrate the model to any patient.

Design
------
observable      y(t) = log10 V(t)
sampling times  20 points, days 0.5 - 120 (dense early, sparse late)
noise           iid N(0, sigma^2) on log10 scale, sigma = 0.20
estimated       beta, k, alpha   (log-parameterised, bounded to  x/ / 100)
fixed           all remaining parameters at Table 2 baseline
objective       negative log-likelihood  0.5 * sum ((y_obs - y_model)/sigma)^2
optimiser       scipy least_squares, 'trf', analytic-free (2-point Jacobian),
                xtol = ftol = gtol = 1e-12, multistart from 16 initial guesses
CI              profile likelihood, threshold  nll_min + 0.5 * chi2_{1,0.95}
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import chi2
from hcv_core import BASE, PARAM_NAMES, IC0, rhs, pi_cc_of, R0_of, R0_parts

RNG = np.random.default_rng(20260829)

TOBS = np.array([0.5, 1, 2, 3, 5, 7, 10, 14, 18, 21, 25, 28, 35, 42, 49,
                 56, 70, 84, 98, 120], float)
SIGMA = 0.20                      # log10 units
EST = ["bet", "k", "alp"]
TRUE = np.array([BASE[n] for n in EST])
LO = np.log(TRUE / 100.0)         # bounds in log-parameter space
HI = np.log(TRUE * 100.0)
TEND = TOBS[-1]


def solve_logV(theta, obs=("V",)):
    """log10 of requested observables at TOBS; nan if the solver fails."""
    p = dict(BASE)
    for n, v in zip(EST, theta):
        p[n] = float(v)
    s = solve_ivp(rhs, (0.0, TEND), IC0, args=(p,), method="LSODA",
                  t_eval=TOBS, rtol=1e-9, atol=1e-11)
    if (not s.success) or s.y.shape[1] != TOBS.size:
        return np.full(len(obs) * TOBS.size, np.nan)
    idx = {"T": 0, "I": 1, "R": 2, "V": 3, "E": 4, "A": 5}
    return np.concatenate([np.log10(np.maximum(s.y[idx[o]], 1e-12)) for o in obs])


# ---------------------------------------------------------------- synthetic data
Y_TRUE = solve_logV(TRUE)
Y_OBS = Y_TRUE + RNG.normal(0.0, SIGMA, Y_TRUE.size)


def residual(z, fix=None, fval=None, obs=("V",), yobs=None):
    zz = np.asarray(z, float)
    theta = np.exp(np.clip(zz, -700, 700))
    if fix is not None:
        theta = np.insert(theta, fix, fval)
    ym = solve_logV(theta, obs)
    if not np.all(np.isfinite(ym)):
        return np.full(yobs.size, 1e3)
    return (yobs - ym) / SIGMA


def fit(z0, fix=None, fval=None, obs=("V",), yobs=None):
    lo, hi = LO.copy(), HI.copy()
    if fix is not None:
        lo, hi = np.delete(lo, fix), np.delete(hi, fix)
    z0 = np.clip(np.asarray(z0, float), lo + 1e-9, hi - 1e-9)
    r = least_squares(residual, z0, bounds=(lo, hi), method="trf",
                      args=(fix, fval, obs, yobs),
                      xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=300)
    return 0.5 * float(np.sum(r.fun ** 2)), r.x


def multistart(obs=("V",), yobs=None, nstart=16):
    starts = [np.log(TRUE)]
    for _ in range(nstart - 1):
        starts.append(np.log(TRUE) + RNG.normal(0.0, np.log(5.0), 3))
    best, bz, vals = np.inf, None, []
    for z0 in starts:
        try:
            f, z = fit(z0, obs=obs, yobs=yobs)
        except Exception:
            continue
        vals.append(f)
        if f < best:
            best, bz = f, z
    nconv = int(np.sum(np.array(vals) < best + 1e-3))
    return best, bz, nconv, len(starts)


def profile(th_hat, nll_min, obs=("V",), yobs=None, npts=31, span=20.0):
    thr = nll_min + 0.5 * chi2.ppf(0.95, 1)
    out = {}
    for i, nm in enumerate(EST):
        grid = np.exp(np.linspace(np.log(th_hat[i] / span),
                                  np.log(th_hat[i] * span), npts))
        vals = np.empty(npts)
        for j, gv in enumerate(grid):
            z0 = np.log(np.delete(th_hat, i))
            best = np.inf
            for jit in (0.0, 0.7, -0.7):
                try:
                    f, _ = fit(z0 + jit, fix=i, fval=gv, obs=obs, yobs=yobs)
                    best = min(best, f)
                except Exception:
                    pass
            vals[j] = best
        inside = grid[vals <= thr]
        if inside.size:
            ci = [float(inside.min()), float(inside.max())]
            finite = bool(inside.min() > grid[0] * 1.001
                          and inside.max() < grid[-1] * 0.999)
        else:
            ci, finite = [float("nan")] * 2, False
        out[nm] = dict(grid=grid.tolist(), nll=vals.tolist(), ci95=ci,
                       finite_ci=finite,
                       fold=[ci[0] / th_hat[i], ci[1] / th_hat[i]])
        print(f"  {nm:4s} MLE {th_hat[i]:.5g}  CI [{ci[0]:.4g}, {ci[1]:.4g}]"
              f"  fold [{ci[0]/th_hat[i]:.3f}, {ci[1]/th_hat[i]:.3f}]"
              f"  bounded={finite}", flush=True)
    return out, float(thr)


res = {"design": {"t_obs": TOBS.tolist(), "n_obs": int(TOBS.size),
                  "sigma_log10": SIGMA, "observable": "log10 V(t)",
                  "estimated": EST, "true_values": TRUE.tolist(),
                  "bounds_fold": 100,
                  "fixed": {n: BASE[n] for n in PARAM_NAMES if n not in EST},
                  "initial_condition": IC0.tolist(),
                  "seed": 20260829},
       "y_true": Y_TRUE.tolist(), "y_obs": Y_OBS.tolist()}

# ------------------------------------------------------- design A: V only
print("[A] viral load only", flush=True)
nllA, zA, nconvA, nstA = multistart(obs=("V",), yobs=Y_OBS)
thA = np.exp(zA)
yfitA = solve_logV(thA)
rA = Y_OBS - yfitA
res["A_V_only"] = {
    "estimates": dict(zip(EST, thA.tolist())),
    "rel_error": dict(zip(EST, ((thA - TRUE) / TRUE).tolist())),
    "nll": nllA, "n_starts": nstA, "n_starts_at_optimum": nconvA,
    "RMSE_log10": float(np.sqrt(np.mean(rA ** 2))),
    "R2": float(1 - np.sum(rA ** 2) / np.sum((Y_OBS - Y_OBS.mean()) ** 2)),
    "y_fit": yfitA.tolist()}
print("   estimates", res["A_V_only"]["estimates"])
print("   RMSE %.4f  R2 %.4f  multistart %d/%d"
      % (res["A_V_only"]["RMSE_log10"], res["A_V_only"]["R2"], nconvA, nstA),
      flush=True)
profA, thrA = profile(thA, nllA, obs=("V",), yobs=Y_OBS)
res["A_V_only"]["profiles"] = profA
res["A_V_only"]["nll_threshold"] = thrA

# pathway split along the k profile, with (beta, alpha) re-optimised
print("[A] pi_cc along the k profile", flush=True)
gk = np.exp(np.linspace(np.log(thA[1] / 20), np.log(thA[1] * 20), 31))
rows = []
for gv in gk:
    best, bth = np.inf, None
    for jit in (0.0, 0.7, -0.7):
        try:
            f, z = fit(np.log(np.delete(thA, 1)) + jit, fix=1, fval=gv,
                       obs=("V",), yobs=Y_OBS)
            if f < best:
                best, bth = f, np.insert(np.exp(z), 1, gv)
        except Exception:
            pass
    if bth is None:
        continue
    pp = dict(BASE)
    pp["bet"], pp["k"], pp["alp"] = bth
    rows.append([gv, best, pi_cc_of(pp), R0_of(pp)])
rows = np.array(rows)
ins = rows[rows[:, 1] <= thrA]
res["A_V_only"]["pi_cc_profile"] = rows.tolist()
res["A_V_only"]["pi_cc_ci95"] = [float(ins[:, 2].min()), float(ins[:, 2].max())]
res["A_V_only"]["R0_ci95"] = [float(ins[:, 3].min()), float(ins[:, 3].max())]
print("   pi_cc 95% profile range", res["A_V_only"]["pi_cc_ci95"])
print("   R0    95% profile range", res["A_V_only"]["R0_ci95"], flush=True)

# ------------------------------------------- design B: viral load + intracellular RNA
print("[B] viral load + intracellular RNA", flush=True)
YB_TRUE = solve_logV(TRUE, obs=("V", "R"))
YB_OBS = YB_TRUE + RNG.normal(0.0, SIGMA, YB_TRUE.size)
nllB, zB, nconvB, nstB = multistart(obs=("V", "R"), yobs=YB_OBS)
thB = np.exp(zB)
res["B_V_and_R"] = {
    "estimates": dict(zip(EST, thB.tolist())),
    "rel_error": dict(zip(EST, ((thB - TRUE) / TRUE).tolist())),
    "nll": nllB, "n_starts": nstB, "n_starts_at_optimum": nconvB,
    "note": "hypothetical design; adds log10 R(t) at the same 20 times"}
profB, thrB = profile(thB, nllB, obs=("V", "R"), yobs=YB_OBS)
res["B_V_and_R"]["profiles"] = profB
res["B_V_and_R"]["nll_threshold"] = thrB

np.savez("profile.npz", tobs=TOBS, y_obs=Y_OBS, y_true=Y_TRUE, y_fit=yfitA,
         pk_rows=rows, thrA=thrA, thrB=thrB,
         **{f"A_g_{n}": np.array(profA[n]["grid"]) for n in EST},
         **{f"A_v_{n}": np.array(profA[n]["nll"]) for n in EST},
         **{f"B_g_{n}": np.array(profB[n]["grid"]) for n in EST},
         **{f"B_v_{n}": np.array(profB[n]["nll"]) for n in EST})
json.dump(res, open("results_s5.json", "w"), indent=1)
print("done")
