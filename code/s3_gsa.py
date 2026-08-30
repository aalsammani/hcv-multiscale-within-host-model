"""
Global uncertainty and sensitivity analysis.

  (a) Uncertainty of the pathway shares pi_cc, pi_vc.
  (b) PRCC on R0 and on the endemic infected-cell density I*, under several
      uncertainty ranges, two marginal families (uniform, lognormal), and
      several sample sizes, with bootstrap confidence intervals.
  (c) Monotonicity diagnostics underlying the PRCC assumption.
"""
import json
import numpy as np
from scipy.stats import qmc, rankdata, spearmanr
from hcv_core import *

RNG = np.random.default_rng(20260829)
P0 = as_vec(BASE)
NP = len(PARAM_NAMES)


def lhs_uniform(n, frac, rng):
    s = qmc.LatinHypercube(d=NP, seed=int(rng.integers(1 << 31))).random(n)
    lo, hi = P0 * (1 - frac), P0 * (1 + frac)
    return lo + s * (hi - lo)


def lhs_lognormal(n, frac, rng):
    """Lognormal with median = baseline and 90% mass inside [1-frac, 1+frac]*P0."""
    s = qmc.LatinHypercube(d=NP, seed=int(rng.integers(1 << 31))).random(n)
    sd = np.log((1 + frac) / (1 - frac)) / (2 * 1.6448536269514722)
    from scipy.stats import norm
    return P0 * np.exp(norm.ppf(np.clip(s, 1e-12, 1 - 1e-12)) * sd)


def prcc(X, y):
    """Partial rank correlation coefficients via the inverse rank-correlation matrix."""
    Z = np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])]
                        + [rankdata(y)])
    C = np.corrcoef(Z, rowvar=False)
    P = np.linalg.pinv(C)
    out = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        out[j] = -P[j, -1] / np.sqrt(P[j, j] * P[-1, -1])
    return out


# ---------------------------------------------------------- (a) pathway share
def pi_cc_vec(X):
    d = {n: X[:, i] for i, n in enumerate(PARAM_NAMES)}
    eta = d["mu"] + d["rho"]
    w = d["bet"] * d["alp"] * d["rho"] / (eta * d["c"])
    return d["k"] / (d["k"] + w)


res = {"pi_cc_baseline": float(pi_cc_of(BASE))}
for frac, tag in [(0.10, "10"), (0.20, "20"), (0.30, "30"), (0.50, "50")]:
    X = lhs_uniform(20000, frac, RNG)
    pc = pi_cc_vec(X)
    res[f"pi_cc_unif{tag}"] = dict(
        median=float(np.median(pc)),
        q05=float(np.quantile(pc, 0.05)), q95=float(np.quantile(pc, 0.95)),
        q025=float(np.quantile(pc, 0.025)), q975=float(np.quantile(pc, 0.975)),
        min=float(pc.min()), max=float(pc.max()))
X = lhs_lognormal(20000, 0.30, RNG)
pc = pi_cc_vec(X)
res["pi_cc_logn30"] = dict(median=float(np.median(pc)),
                           q05=float(np.quantile(pc, 0.05)),
                           q95=float(np.quantile(pc, 0.95)))
for tag in ["10", "20", "30", "50"]:
    d = res[f"pi_cc_unif{tag}"]
    print(f"pi_cc  +-{tag}% uniform : median {d['median']:.4f}  "
          f"90% CI [{d['q05']:.4f}, {d['q95']:.4f}]")
print("pi_cc  lognormal(30%)   :", res["pi_cc_logn30"])

# one-way: k over one order of magnitude (k is the least constrained parameter)
kk = np.logspace(np.log10(BASE["k"] / 10), np.log10(BASE["k"] * 10), 400)
pk = np.array([pi_cc_of({**BASE, "k": v}) for v in kk])
R0k = np.array([R0_of({**BASE, "k": v}) for v in kk])
res["pi_cc_k_div10"] = float(pi_cc_of({**BASE, "k": BASE["k"] / 10}))
res["pi_cc_k_times10"] = float(pi_cc_of({**BASE, "k": BASE["k"] * 10}))
res["pi_cc_k_div3"] = float(pi_cc_of({**BASE, "k": BASE["k"] / 3}))
res["pi_cc_k_times3"] = float(pi_cc_of({**BASE, "k": BASE["k"] * 3}))
res["k_at_pi_half"] = float(BASE["bet"] * BASE["alp"] * BASE["rho"]
                            / ((BASE["mu"] + BASE["rho"]) * BASE["c"]))
res["k_for_R0cc_eq_1"] = float(BASE["del_"] / T0_of(BASE))
print("pi_cc at k/10, k/3, 3k, 10k:", res["pi_cc_k_div10"], res["pi_cc_k_div3"],
      res["pi_cc_k_times3"], res["pi_cc_k_times10"])
print("k giving pi_cc = 1/2:", res["k_at_pi_half"], " k giving R0cc = 1:", res["k_for_R0cc_eq_1"])

# analytic elasticities of pi_cc
pv = 1 - res["pi_cc_baseline"]
mu_over_eta = BASE["mu"] / (BASE["mu"] + BASE["rho"])
res["pi_elasticity"] = {"k": pv, "bet": -pv, "alp": -pv, "c": pv,
                        "rho": -pv * mu_over_eta, "mu": pv * mu_over_eta}
for nm in ["k", "bet", "alp", "c", "rho", "mu"]:
    h = 1e-6 * BASE[nm]
    num = ((pi_cc_of({**BASE, nm: BASE[nm] + h}) - pi_cc_of({**BASE, nm: BASE[nm] - h}))
           / (2 * h) * BASE[nm] / res["pi_cc_baseline"])
    assert abs(num - res["pi_elasticity"][nm]) < 1e-6, nm
print("pi_cc elasticities verified:", {k: round(v, 4) for k, v in res["pi_elasticity"].items()})

# ------------------------------------------------------------------ (b) PRCC
def run_prcc(n, frac, family):
    X = (lhs_uniform(n, frac, RNG) if family == "uniform"
         else lhs_lognormal(n, frac, RNG))
    R0 = np.array([R0_of(as_dict(x)) for x in X])
    Is, keep = [], []
    for i, x in enumerate(X):
        pp = as_dict(x)
        e = endemic_equilibrium(pp)
        if e is not None:
            Is.append(e[1]); keep.append(i)
    keep = np.array(keep, int)
    return X, R0, np.array(Is), keep


SETTINGS = [(2000, 0.30, "uniform"), (2000, 0.10, "uniform"),
            (2000, 0.50, "uniform"), (2000, 0.30, "lognormal"),
            (500, 0.30, "uniform"), (1000, 0.30, "uniform"),
            (5000, 0.30, "uniform"), (10000, 0.30, "uniform")]
res["prcc"] = {}
store = {}
for n, frac, fam in SETTINGS:
    X, R0, Is, keep = run_prcc(n, frac, fam)
    a = prcc(X, R0)
    b = prcc(X[keep], Is)
    key = f"n{n}_f{int(frac*100)}_{fam}"
    res["prcc"][key] = {"R0": dict(zip(PARAM_NAMES, a.round(4).tolist())),
                        "Istar": dict(zip(PARAM_NAMES, b.round(4).tolist())),
                        "n_valid_endemic": int(len(keep)),
                        "frac_valid": float(len(keep) / n)}
    store[key] = (X, R0, Is, keep, a, b)
    print(f"{key}: valid endemic {len(keep)}/{n}")

base_key = "n2000_f30_uniform"
Xb, R0b, Isb, keepb, ab, bb = store[base_key]
print("\nPRCC on R0 (n=2000, +-30%, uniform):")
for nm, v in sorted(zip(PARAM_NAMES, ab), key=lambda z: -abs(z[1])):
    print(f"   {nm:5s} {v:+.3f}")
print("PRCC on I* :")
for nm, v in sorted(zip(PARAM_NAMES, bb), key=lambda z: -abs(z[1])):
    print(f"   {nm:5s} {v:+.3f}")

# rank stability across settings (Spearman between PRCC vectors)
ref = np.abs(ab)
res["rank_stability_R0"] = {}
res["rank_stability_Istar"] = {}
for key, (X, R0, Is, keep, a, b) in store.items():
    res["rank_stability_R0"][key] = float(spearmanr(np.abs(ab), np.abs(a)).statistic)
    res["rank_stability_Istar"][key] = float(spearmanr(np.abs(bb), np.abs(b)).statistic)
def topk(v, k=7):
    return [PARAM_NAMES[i] for i in np.argsort(-np.abs(v))[:k]]
res["top7_R0"] = {key: topk(a) for key, (X, R0, Is, keep, a, b) in store.items()}
res["top7_Istar"] = {key: topk(b) for key, (X, R0, Is, keep, a, b) in store.items()}
res["top7_R0_identical_set"] = bool(len({frozenset(v) for v in res["top7_R0"].values()}) == 1)
res["top7_R0_identical_order"] = bool(len({tuple(v) for v in res["top7_R0"].values()}) == 1)
res["top6_Istar_identical_set"] = bool(
    len({frozenset(v[:6]) for v in res["top7_Istar"].values()}) == 1)
print("\nTop-7 |PRCC| parameters for R0 in each setting:")
for key, v in res["top7_R0"].items():
    print("  ", key, v)
print("identical set:", res["top7_R0_identical_set"],
      " identical order:", res["top7_R0_identical_order"])
print("\nTop-7 |PRCC| parameters for I* in each setting:")
for key, v in res["top7_Istar"].items():
    print("  ", key, v)
print("top-6 identical set:", res["top6_Istar_identical_set"])

print("\nSpearman agreement of |PRCC| rankings with the reference setting:")
print(" R0   :", {k: round(v, 3) for k, v in res["rank_stability_R0"].items()})
print(" Istar:", {k: round(v, 3) for k, v in res["rank_stability_Istar"].items()})

# bootstrap CI of PRCC at the reference setting
B = 500
bootR = np.zeros((B, NP)); bootI = np.zeros((B, NP))
for t_ in range(B):
    j = RNG.integers(0, len(R0b), len(R0b))
    bootR[t_] = prcc(Xb[j], R0b[j])
    j2 = RNG.integers(0, len(keepb), len(keepb))
    bootI[t_] = prcc(Xb[keepb][j2], Isb[j2])
res["prcc_boot_R0"] = {nm: [float(np.quantile(bootR[:, i], .025)),
                            float(np.quantile(bootR[:, i], .975))]
                       for i, nm in enumerate(PARAM_NAMES)}
res["prcc_boot_Istar"] = {nm: [float(np.quantile(bootI[:, i], .025)),
                               float(np.quantile(bootI[:, i], .975))]
                          for i, nm in enumerate(PARAM_NAMES)}

# ---------------------------------------------------- (c) monotonicity checks
# One-at-a-time monotonicity of each output over the +-30% sampling interval,
# all other parameters held at baseline. PRCC requires a monotone (not
# necessarily linear) parameter-output relationship.
grid = np.linspace(0.7, 1.3, 121)
monoR0, monoIs = {}, {}
for nm in PARAM_NAMES:
    r0v = np.array([R0_of({**BASE, nm: BASE[nm] * s}) for s in grid])
    e = [endemic_equilibrium({**BASE, nm: BASE[nm] * s}) for s in grid]
    isv = np.array([np.nan if z is None else z[1] for z in e])
    def mono_flag(v):
        d = np.diff(v)
        d = d[np.abs(d) > 1e-12 * max(1.0, np.nanmax(np.abs(v)))]
        if d.size == 0:
            return "constant"
        return "increasing" if np.all(d > 0) else ("decreasing" if np.all(d < 0)
                                                   else "NON-MONOTONE")
    monoR0[nm] = mono_flag(r0v)
    monoIs[nm] = mono_flag(isv)
res["monotonicity_R0"] = monoR0
res["monotonicity_Istar"] = monoIs
print("\nOne-at-a-time monotonicity over +-30% (all other parameters at baseline):")
for nm in PARAM_NAMES:
    print(f"   {nm:5s}  R0: {monoR0[nm]:12s}  I*: {monoIs[nm]}")
res["any_nonmonotone_R0"] = any(v == "NON-MONOTONE" for v in monoR0.values())
res["any_nonmonotone_Istar"] = any(v == "NON-MONOTONE" for v in monoIs.values())

np.savez("gsa.npz", X=Xb, R0=R0b, Istar=Isb, keep=keepb, prcc_R0=ab, prcc_Is=bb,
         bootR=bootR, bootI=bootI, kk=kk, pk=pk, R0k=R0k)
json.dump(res, open("results_s3.json", "w"), indent=1)
