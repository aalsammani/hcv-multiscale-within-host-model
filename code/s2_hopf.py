"""
Reproducible investigation of a possible Hopf bifurcation of the
immune-control equilibrium E2 with respect to the CTL proliferation rate xi.

Procedure (documented in the manuscript):
  * sE = 0, all other parameters at Table 2 baseline.
  * E2 exists iff b/xi < I1*, i.e. xi > xi_c = b/I1* (closed form).
  * E2 is evaluated in closed form (Theorem: equilibrium reduction), not by
    a Newton solve, so no solver tolerance enters the equilibrium itself.
    Residual of the full vector field is reported as a check.
  * The full 6x6 analytic Jacobian is formed and its spectrum computed with
    numpy.linalg.eigvals (LAPACK zgeev, double precision).
  * Eigenvalues are tracked by continuation: at each xi the spectrum is matched
    to the previous one by a minimum-distance (Hungarian) assignment, so
    individual branches can be followed rather than just the sorted spectrum.
  * Transversality d(Re lambda)/d(log xi) is obtained by central differences
    along each tracked branch.
"""
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from hcv_core import *

p0 = dict(BASE); p0["sE"] = 0.0
x1 = ctl_free_equilibrium(BASE)
xi_c = p0["b"] / x1[1]

XI_LO, XI_HI, NXI = 7.35e-6, 1.0e-2, 2000
xis = np.logspace(np.log10(XI_LO), np.log10(XI_HI), NXI)

spec = np.zeros((NXI, 6), complex)
resid = np.zeros(NXI)
prev = None
for i, xi in enumerate(xis):
    p = dict(p0); p["xi"] = xi
    x2 = immune_control_equilibrium(p)
    assert x2 is not None, xi
    resid[i] = np.max(np.abs(rhs(0.0, x2, p)) / (1.0 + np.abs(x2)))
    w = np.linalg.eigvals(jacobian(x2, p))
    if prev is None:
        w = w[np.argsort(-w.real)]
    else:                                   # branch tracking
        C = np.abs(prev[:, None] - w[None, :])
        r, c = linear_sum_assignment(C)
        w = w[c]
    spec[i] = w
    prev = w

maxre = spec.real.max(axis=1)
res = {
    "xi_c_closed_form": float(xi_c),
    "xi_range": [XI_LO, XI_HI], "n_xi": NXI,
    "max_equilibrium_residual": float(resid.max()),
    "max_over_xi_of_maxRe": float(maxre.max()),
    "argmax_xi": float(xis[int(np.argmax(maxre))]),
    "min_over_xi_of_maxRe": float(maxre.min()),
    "n_xi_with_maxRe_ge_0": int((maxre >= 0).sum()),
    "maxRe_at_xi_hi": float(maxre[-1]),
}
print("xi_c =", xi_c)
print("max residual of E2 over scan =", resid.max())
print("max over xi of max Re(lambda) =", maxre.max(), "at xi =", xis[np.argmax(maxre)])
print("number of xi with max Re >= 0:", (maxre >= 0).sum())

# --- complex branch closest to the imaginary axis; transversality -----------
cplx = np.abs(spec.imag) > 1e-10
# dominant complex branch = the complex eigenvalue with largest real part
dom_re = np.where(cplx, spec.real, -np.inf).max(axis=1)
dom_j = np.where(cplx, spec.real, -np.inf).argmax(axis=1)
dom_im = np.abs(spec.imag[np.arange(NXI), dom_j])
lx = np.log(xis)
dRe = np.gradient(dom_re, lx)
res["dominant_complex_maxRe"] = float(dom_re.max())
res["transversality_min"] = float(np.min(dRe))
res["transversality_max"] = float(np.max(dRe))
res["dom_period_at_1e-4"] = float(2 * np.pi / dom_im[np.argmin(np.abs(xis - 1e-4))])
res["dom_re_at_1e-4"] = float(dom_re[np.argmin(np.abs(xis - 1e-4))])
print("dominant complex branch: max Re =", dom_re.max(),
      " d(Re)/d(log xi) in [", dRe.min(), ",", dRe.max(), "]")
print("at xi=1e-4: Re =", res["dom_re_at_1e-4"], " period =", res["dom_period_at_1e-4"])

# --- asymptotic behaviour as xi -> infinity ---------------------------------
big = np.logspace(-2, 3, 60)
mre_big = []
for xi in big:
    p = dict(p0); p["xi"] = xi
    x2 = immune_control_equilibrium(p)
    mre_big.append(np.linalg.eigvals(jacobian(x2, p)).real.max())
res["maxRe_xi_1e3"] = float(mre_big[-1])
print("max Re at xi=1e3:", mre_big[-1])

# --- direct simulation at xi = 1e-4, displaced initial condition ------------
res["maxRe_profile_min"] = float(maxre.min())
res["argmin_xi"] = float(xis[int(np.argmin(maxre))])
for xq in [1e-5, 3e-5, 1e-4, 1e-3, 1e-2]:
    j = int(np.argmin(np.abs(xis - xq)))
    res[f"maxRe_at_xi_{xq:g}"] = float(maxre[j])
print("maxRe profile: min =", maxre.min(), "at xi =", xis[np.argmin(maxre)])
print("maxRe at xi=1e-5,3e-5,1e-4,1e-3,1e-2:",
      [res[f"maxRe_at_xi_{x:g}"] for x in [1e-5, 3e-5, 1e-4, 1e-3, 1e-2]])

p = dict(p0); p["xi"] = 1e-4
x2 = immune_control_equilibrium(p)
x0 = np.array([T0_of(p), 100.0, 0.0, 500.0, 10.0, 0.0])
t, Y = simulate(p, x0=x0, tmax=20000.0, n=400001, rtol=1e-8, atol=1e-10, max_step=1.0)
I = Y[1]
pk, _ = find_peaks(I, prominence=I.max() * 1e-6)
per = np.diff(t[pk])
res["E2_rel_err_t20000"] = float(np.max(np.abs(Y[:, -1] - x2) / np.abs(x2)))
res["E2_linear_period"] = res["dom_period_at_1e-4"]
res["E2_decay_time_days"] = float(-1.0 / res["dom_re_at_1e-4"])
print("relative distance to E2 at t=20000:", res["E2_rel_err_t20000"])
print("linear decay time 1/|Re| =", res["E2_decay_time_days"], "days")
res["E2_sim_peak_times"] = t[pk][:12].tolist()
res["E2_sim_periods"] = per[:12].tolist()
res["E2_sim_period_late"] = float(per[-3:].mean()) if len(per) >= 3 else None
res["E2_sim_amp_decay"] = float(I[pk][-1] / I[pk][0]) if len(pk) > 1 else None
res["E2_target"] = x2.tolist()
res["E2_sim_final"] = Y[:, -1].tolist()
print("peak times:", t[pk][:10])
print("inter-peak intervals:", per[:10])
print("late period:", res["E2_sim_period_late"])
print("E2 =", x2, "\nfinal state =", Y[:, -1])

np.savez("hopf_scan.npz", xis=xis, spec=spec, maxre=maxre, dom_re=dom_re,
         dom_im=dom_im, dRe=dRe, big=big, mre_big=np.array(mre_big),
         t=t[::20], I=I[::20], E=Y[4][::20])
json.dump(res, open("results_s2.json", "w"), indent=1)
