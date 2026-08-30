"""
Collects every numerical value quoted in the revised manuscript, so that text
and computation cannot drift apart. Writes numbers.json and prints a report.
"""
import json
import numpy as np
from scipy.signal import find_peaks
from hcv_core import *

out = {}
P = dict(BASE)

# ------------------------------------------------------------ 1. thresholds
cc, vc = R0_parts(P)
out["T0"] = T0_of(P)
out["eta"] = P["mu"] + P["rho"]
out["R0cc"], out["R0vc"], out["R0"] = cc, vc, cc + vc
out["pi_cc"] = cc / (cc + vc)
out["pi_vc"] = vc / (cc + vc)
out["E0_ctl"] = P["sE"] / P["b"]
out["Rc"] = Rc_of(P)
out["gamma_sE_over_delta_b"] = P["gam"] * P["sE"] / (P["del_"] * P["b"])

# ------------------------------------------------------- 2. endemic equilibrium
xs = endemic_equilibrium(P)
out["Estar"] = xs.tolist()
out["Estar_residual"] = float(np.max(np.abs(rhs(0.0, xs, P))))
w, Vv = np.linalg.eig(jacobian(xs, P))
idx = np.argsort(-w.real)
w, Vv = w[idx], Vv[:, idx]
out["Estar_eigs"] = [[float(z.real), float(z.imag)] for z in w]
out["Estar_max_re"] = float(w.real.max())
lab = ["T", "I", "R", "V", "E", "A"]
vecs = []
for i in range(6):
    a = np.abs(Vv[:, i]); a = a / a.max()
    vecs.append(dict(zip(lab, a.round(4).tolist())))
out["Estar_eigvecs"] = vecs
cpx = w[np.abs(w.imag) > 1e-12]
out["osc_re"] = float(cpx[0].real)
out["osc_im"] = float(abs(cpx[0].imag))
out["osc_period_Estar"] = float(2 * np.pi / abs(cpx[0].imag))
out["xi_Istar_minus_b"] = float(P["xi"] * xs[1] - P["b"])
# which eigenvalue is the CTL mode
ctl = int(np.argmax([v["E"] for v in vecs]))
out["ctl_mode_index"] = ctl
out["ctl_mode_eig"] = float(w[ctl].real)
ab = int(np.argmax([v["A"] for v in vecs]))
out["antibody_mode_eig"] = float(w[ab].real)
out["minus_delta_A"] = -P["delA"]

# CTL-free equilibrium E1 (5-dim subsystem, sE = 0)
x1 = ctl_free_equilibrium(P)
out["E1"] = x1.tolist()
J5 = jacobian(x1, perturb(P, sE=0.0))
keep = [0, 1, 2, 3, 5]
w5 = np.linalg.eigvals(J5[np.ix_(keep, keep)])
w5 = w5[np.argsort(-w5.real)]
out["E1_eigs"] = [[float(z.real), float(z.imag)] for z in w5]
c5 = w5[np.abs(w5.imag) > 1e-12]
out["E1_osc_period"] = float(2 * np.pi / abs(c5[0].imag))

# ------------------------------------------------------------- 3. E2 and Hopf
out["xi_baseline"] = P["xi"]
lo, hi = 1e-7, 1e-1
for _ in range(200):
    mid = np.sqrt(lo * hi)
    if immune_control_equilibrium(perturb(P, sE=0.0, xi=mid)) is None:
        lo = mid
    else:
        hi = mid
out["xi_c"] = float(np.sqrt(lo * hi))
out["E2_exists_at_baseline_xi"] = bool(
    immune_control_equilibrium(perturb(P, sE=0.0, xi=P["xi"])) is not None)

HS = np.load("hopf_scan.npz", allow_pickle=True)
out["hopf_xi_min"] = float(HS["xis"].min())
out["hopf_xi_max"] = float(HS["xis"].max())
out["hopf_n_xi"] = int(HS["xis"].size)
out["hopf_max_over_xi_maxRe"] = float(HS["maxre"].max())
out["hopf_argmax_xi"] = float(HS["xis"][np.argmax(HS["maxre"])])
out["hopf_min_over_xi_maxRe"] = float(HS["maxre"].min())
out["hopf_n_sign_changes"] = int(np.sum(HS["maxre"] >= 0))

q2 = perturb(P, sE=0.0, xi=1e-4)
x2 = immune_control_equilibrium(q2)
out["E2_at_1e-4"] = x2.tolist()
out["E2_residual"] = float(np.max(np.abs(rhs(0.0, x2, q2))))
w2 = np.linalg.eigvals(jacobian(x2, q2))
w2 = w2[np.argsort(-w2.real)]
out["E2_eigs_at_1e-4"] = [[float(z.real), float(z.imag)] for z in w2]
c2 = w2[np.abs(w2.imag) > 1e-12]
out["E2_linear_period"] = float(2 * np.pi / abs(c2[0].imag))
out["E2_linear_re"] = float(c2[0].real)
out["E2_decay_time"] = float(1.0 / abs(c2[0].real))

x0 = np.array([0.5 * T0_of(q2), 5.0 * x2[1], x2[2], x2[3], 0.2 * x2[4], x2[5]])
t, y = simulate(q2, x0=x0, tmax=1500.0, n=60001, rtol=1e-8, atol=1e-10,
                max_step=0.5)
pk, _ = find_peaks(y[1], prominence=0.05 * y[1].max())
tp = t[pk]
per = np.diff(tp)
out["E2_sim_n_peaks"] = int(tp.size)
out["E2_sim_first_periods"] = per[:6].round(2).tolist()
out["E2_sim_last_period"] = float(per[-1])
out["E2_sim_peak_first"] = float(y[1][pk[0]])
out["E2_sim_peak_last"] = float(y[1][pk[-1]])
out["E2_sim_amp_ratio"] = float((y[1][pk[-1]] - x2[1]) / (y[1][pk[0]] - x2[1]))

# ------------------------------------------------------------- 4. treatment
out["delta_star"] = float(T0_of(P) * (P["k"] + P["bet"] * P["alp"] * P["rho"]
                                      / (out["eta"] * P["c"])))
out["Rtx_vc"] = float(R0_tx(P, 0.95, 0.0))
out["Rtx_cc"] = float(R0_tx(P, 0.0, 0.95))
out["Rtx_combo"] = float(R0_tx(P, 0.95, 0.95))
out["Rtx_vc_limit"] = float(R0_tx(P, 1.0, 0.0))
out["eps_cc_min"] = float(1.0 - 1.0 / cc)

# ------------------------------------------------------------ 5. elasticities
el = {}
h = 1e-6
for n in PARAM_NAMES:
    p1 = perturb(P, **{n: P[n] * (1 + h)})
    p2 = perturb(P, **{n: P[n] * (1 - h)})
    el[n] = float((R0_of(p1) - R0_of(p2)) / (2 * h * R0_of(P)))
out["elasticity_numeric"] = el
out["elasticity_closed_form"] = {
    "Lam": 1.0, "sig": -1.0, "del_": -1.0, "k": cc / (cc + vc),
    "bet": vc / (cc + vc), "alp": vc / (cc + vc), "c": -vc / (cc + vc),
    "rho": vc / (cc + vc) * P["mu"] / out["eta"],
    "mu": -vc / (cc + vc) * P["mu"] / out["eta"]}
out["elasticity_max_discrepancy"] = float(max(
    abs(el[n] - out["elasticity_closed_form"].get(n, 0.0)) for n in PARAM_NAMES))

# ---------------------------------------------------- 6. instantaneous fluxes
t, y = simulate(P, tmax=500.0, n=20001)
fcc = P["k"] * y[0] * y[1]
fvc = P["bet"] * y[0] * y[3]
out["flux_share_final"] = float(fcc[-1] / (fcc[-1] + fvc[-1]))
fe_cc = P["k"] * xs[0] * xs[1]
fe_vc = P["bet"] * xs[0] * xs[3]
out["flux_share_equilibrium"] = float(fe_cc / (fe_cc + fe_vc))

# ------------------------------------------------------- 7. bifurcation coeff
kappa0 = (1 + (P["del_"] - P["k"] * T0_of(P)) / out["eta"]
          + 0.0)  # recomputed properly below at beta*
bstar = P["c"] * out["eta"] * (P["del_"] - P["k"] * T0_of(P)) / (
    P["alp"] * P["rho"] * T0_of(P))
out["beta_star_at_R0_1"] = float(bstar)
out["beta_star_positive"] = bool(bstar > 0)
kappa0 = float(1 + (P["del_"] - P["k"] * T0_of(P)) / out["eta"]
               + bstar * P["alp"] * P["rho"] * T0_of(P) / (out["eta"] * P["c"] ** 2))
out["kappa0"] = kappa0
a_coef = (-2 * P["del_"] ** 2 / (P["sig"] * T0_of(P) * kappa0 ** 2)
          - 2 * P["q"] * bstar * T0_of(P) * P["g"] * P["alp"] ** 2 * P["rho"] ** 2
          / (P["delA"] * out["eta"] ** 2 * P["c"] ** 3 * kappa0 ** 2))
out["bifurcation_a"] = float(a_coef)
out["bifurcation_b"] = float(P["alp"] * P["rho"] * T0_of(P)
                             / (out["eta"] * P["c"] * kappa0))

# randomised check that a < 0 over a wide parameter region
rng = np.random.default_rng(3)
worst = -np.inf
nbad = 0
for _ in range(20000):
    pp = {n: BASE[n] * float(np.exp(rng.uniform(-np.log(10), np.log(10))))
          for n in PARAM_NAMES}
    t0 = pp["Lam"] / pp["sig"]
    et = pp["mu"] + pp["rho"]
    if pp["k"] * t0 / pp["del_"] >= 1:
        continue
    bs = pp["c"] * et * (pp["del_"] - pp["k"] * t0) / (pp["alp"] * pp["rho"] * t0)
    kp = 1 + (pp["del_"] - pp["k"] * t0) / et + bs * pp["alp"] * pp["rho"] * t0 / (et * pp["c"] ** 2)
    aa = (-2 * pp["del_"] ** 2 / (pp["sig"] * t0 * kp ** 2)
          - 2 * pp["q"] * bs * t0 * pp["g"] * pp["alp"] ** 2 * pp["rho"] ** 2
          / (pp["delA"] * et ** 2 * pp["c"] ** 3 * kp ** 2))
    worst = max(worst, aa)
    nbad += int(aa >= 0)
out["bif_random_worst_a"] = float(worst)
out["bif_random_n_nonneg"] = int(nbad)
out["bif_random_n_draws"] = 20000

json.dump(out, open("numbers.json", "w"), indent=1)

print(f"T0                 = {out['T0']:.4g}")
print(f"R0cc, R0vc, R0     = {cc:.4f}, {vc:.4f}, {cc+vc:.4f}")
print(f"pi_cc, pi_vc       = {out['pi_cc']:.4f}, {out['pi_vc']:.4f}")
print(f"Rc                 = {out['Rc']:.6f}")
print(f"E*                 = {np.array(out['Estar'])}")
print(f"E* residual        = {out['Estar_residual']:.3e}")
print(f"E* max Re lambda   = {out['Estar_max_re']:.6f}")
print(f"osc pair at E*     = {out['osc_re']:.6f} +/- {out['osc_im']:.6f}i "
      f"-> period {out['osc_period_Estar']:.2f} d")
print(f"CTL mode eig       = {out['ctl_mode_eig']:.6f}   (xi I*-b = "
      f"{out['xi_Istar_minus_b']:.6f})")
print(f"antibody mode eig  = {out['antibody_mode_eig']:.6f}  (-delta_A = "
      f"{out['minus_delta_A']:.4f})")
print(f"xi_c               = {out['xi_c']:.4e}  ; E2 exists at baseline xi: "
      f"{out['E2_exists_at_baseline_xi']}")
print(f"Hopf scan          : {out['hopf_n_xi']} pts on "
      f"[{out['hopf_xi_min']:.3e},{out['hopf_xi_max']:.3e}], "
      f"max_xi max Re = {out['hopf_max_over_xi_maxRe']:.3e}, "
      f"sign changes = {out['hopf_n_sign_changes']}")
print(f"E2 (xi=1e-4) linear period {out['E2_linear_period']:.2f} d, "
      f"Re = {out['E2_linear_re']:.3e}, decay time {out['E2_decay_time']:.0f} d")
print(f"E2 sim: {out['E2_sim_n_peaks']} peaks, first periods "
      f"{out['E2_sim_first_periods']}, last {out['E2_sim_last_period']:.2f}")
print(f"delta*             = {out['delta_star']:.4f}")
print(f"Rtx vc/cc/combo    = {out['Rtx_vc']:.3f}, {out['Rtx_cc']:.3f}, "
      f"{out['Rtx_combo']:.3f}   (eps_cc_min = {out['eps_cc_min']*100:.1f}%)")
print(f"elasticity check   : max |numeric - closed form| = "
      f"{out['elasticity_max_discrepancy']:.2e}")
print(f"flux share (eq)    = {out['flux_share_equilibrium']:.4f}")
print(f"bifurcation a, b   = {out['bifurcation_a']:.4e}, {out['bifurcation_b']:.4e}")
print(f"random a<0 check   : worst a = {out['bif_random_worst_a']:.3e}, "
      f"{out['bif_random_n_nonneg']} nonnegative of {out['bif_random_n_draws']}")
