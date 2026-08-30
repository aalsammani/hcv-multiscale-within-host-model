import json
import numpy as np
from hcv_core import *

np.set_printoptions(precision=6, suppress=False)
p = dict(BASE)
out = {}

cc, vc = R0_parts(p)
out["T0"] = T0_of(p); out["R0cc"] = cc; out["R0vc"] = vc; out["R0"] = cc + vc
out["pi_cc"] = cc / (cc + vc); out["pi_vc"] = vc / (cc + vc)
out["Rc_base"] = Rc_of(p)
out["eta"] = p["mu"] + p["rho"]

xs = endemic_equilibrium(p)
out["Estar"] = xs.tolist()
J = jacobian(xs, p)
w, Vt = np.linalg.eig(J)
order = np.argsort(-w.real)
w = w[order]; Vt = Vt[:, order]
out["eig_Estar"] = [[float(z.real), float(z.imag)] for z in w]
out["residual_Estar"] = float(np.max(np.abs(rhs(0.0, xs, p))))

print("E* =", xs)
print("max |f(E*)| =", out["residual_Estar"])
lbl = ["T", "I", "R", "V", "E", "A"]
for j in range(6):
    v = np.abs(Vt[:, j]); v = v / v.max()
    print(f"lam={w[j]: .6g}  |v|=" + "  ".join(f"{lbl[i]}:{v[i]:.3f}" for i in range(6)))
    out.setdefault("eigvec_Estar", []).append(v.tolist())

# which eigenvalue is the CTL relaxation mode?
ctl_idx = int(np.argmax([np.abs(Vt[4, j]) / np.abs(Vt[:, j]).max() for j in range(6)]))
out["ctl_mode_eig"] = float(w[ctl_idx].real)
out["xi_Istar_minus_b"] = float(p["xi"] * xs[1] - p["b"])
print("CTL mode eigenvalue =", w[ctl_idx], " xi I* - b =", out["xi_Istar_minus_b"])

# oscillatory pair
osc = [j for j in range(6) if abs(w[j].imag) > 1e-12]
j0 = osc[0]
out["osc_eig"] = [float(w[j0].real), float(abs(w[j0].imag))]
out["osc_period"] = float(2 * np.pi / abs(w[j0].imag))
v = np.abs(Vt[:, j0]); v = v / v.max()
out["osc_eigvec"] = v.tolist()
print("oscillatory period =", out["osc_period"])

# E1 (sE = 0)
q = dict(p); q["sE"] = 0.0
x1 = ctl_free_equilibrium(p)
out["E1"] = x1.tolist()
idx = [0, 1, 2, 3, 5]
J5 = jacobian(x1, q)[np.ix_(idx, idx)]
w5 = np.linalg.eigvals(J5); w5 = w5[np.argsort(-w5.real)]
out["eig_E1"] = [[float(z.real), float(z.imag)] for z in w5]
print("E1 =", x1); print("eig E1 =", w5)

# E2 (sE = 0, I = b/xi): exists iff b/xi < I1*, i.e. xi > xi_c := b/I1*
out["xi_c"] = float(p["b"] / x1[1])
out["E2_exists_at_baseline_xi"] = bool(p["xi"] > out["xi_c"])
print("xi_c = b/I1* =", out["xi_c"], "  baseline xi =", p["xi"],
      "  E2 exists:", out["E2_exists_at_baseline_xi"])
# numerical confirmation of the analytic threshold
lo, hi = 1e-6, 1e-3
for _ in range(200):
    mid = np.sqrt(lo * hi)
    pm = dict(p); pm["xi"] = mid
    if immune_control_equilibrium(pm) is None:
        lo = mid
    else:
        hi = mid
out["xi_c_numeric"] = float(np.sqrt(lo * hi))
print("xi_c (bisection) =", out["xi_c_numeric"])

x2 = immune_control_equilibrium({**p, "xi": 1e-4})
out["E2_at_xi_1e-4"] = x2.tolist()
w2 = np.linalg.eigvals(jacobian(x2, {**q, "xi": 1e-4})); w2 = w2[np.argsort(-w2.real)]
out["eig_E2_at_xi_1e-4"] = [[float(z.real), float(z.imag)] for z in w2]
print("E2 (xi=1e-4) =", x2); print("eig E2 =", w2)

# transcritical bifurcation point in delta
T0 = T0_of(p); eta = p["mu"] + p["rho"]
out["delta_star"] = float(T0 * (p["k"] + p["bet"] * p["alp"] * p["rho"] / (eta * p["c"])))
print("delta* =", out["delta_star"])

# treatment thresholds
out["Rtx_vc_only"] = float(R0_tx(p, 0.95, 0.0))
out["Rtx_cc_only"] = float(R0_tx(p, 0.0, 0.95))
out["Rtx_combo"] = float(R0_tx(p, 0.95, 0.95))
out["eps_cc_min"] = float(1 - p["del_"] / (p["k"] * T0))
print("Rtx(0.95,0)=", out["Rtx_vc_only"], " Rtx(0,0.95)=", out["Rtx_cc_only"],
      " Rtx(0.95,0.95)=", out["Rtx_combo"], " eps_cc_min=", out["eps_cc_min"])

# minimum eps_vc such that Rtx < 1 with eps_cc = 0  (does not exist here)
out["Rtx_vc_limit"] = float(R0_tx(p, 1.0 - 1e-12, 0.0))
print("Rtx(eps_vc->1,0) =", out["Rtx_vc_limit"])

# elasticities of R0
E_ = {}
E_["Lam"] = 1.0; E_["sig"] = -1.0; E_["del_"] = -1.0
R0 = cc + vc
E_["k"] = cc / R0; E_["bet"] = vc / R0; E_["alp"] = vc / R0; E_["c"] = -vc / R0
E_["rho"] = vc * p["mu"] / (eta * R0); E_["mu"] = -vc * p["mu"] / (eta * R0)
for nm in ["gam", "q", "xi", "b", "sE", "g", "delA"]:
    E_[nm] = 0.0
# numerical check
for nm in PARAM_NAMES:
    h = 1e-6 * p[nm] if p[nm] != 0 else 1e-9
    pp = dict(p); pp[nm] = p[nm] + h
    pm = dict(p); pm[nm] = p[nm] - h
    num = (R0_of(pp) - R0_of(pm)) / (2 * h) * p[nm] / R0
    assert abs(num - E_[nm]) < 1e-6, (nm, num, E_[nm])
out["elasticity"] = E_
print("elasticities verified against central differences")
print({kk: round(vv, 4) for kk, vv in E_.items()})

# steady-state instantaneous flux share
t, Y = simulate(p, tmax=500.0, n=20001)
Tt, It, _, Vt_, _, _ = Y
fcc = p["k"] * Tt * It
fvc = p["bet"] * Tt * Vt_
out["flux_share_end"] = float(fcc[-1] / (fcc[-1] + fvc[-1]))
# equilibrium value of the flux share
fcc_e = p["k"] * xs[0] * xs[1]; fvc_e = p["bet"] * xs[0] * xs[3]
out["flux_share_eq"] = float(fcc_e / (fcc_e + fvc_e))
print("flux share at t=500:", out["flux_share_end"], " at E*:", out["flux_share_eq"])

json.dump(out, open("results_s1.json", "w"), indent=1)
