"""
Core routines for the multiscale within-host HCV model.

State vector x = (T, I, R, V, E, A).

    dT/dt = Lam - sig*T - bet*T*V - k*T*I
    dI/dt = bet*T*V + k*T*I - del_*I - gam*E*I
    dR/dt = alp*I - (mu + rho)*R
    dV/dt = rho*R - c*V - q*A*V
    dE/dt = sE + xi*I*E - b*E
    dA/dt = g*V - delA*A
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve

PARAM_NAMES = ["Lam", "sig", "bet", "k", "del_", "gam", "alp", "mu",
               "rho", "c", "q", "xi", "b", "sE", "g", "delA"]

# LaTeX symbols, used for figure labels
PARAM_TEX = {"Lam": r"$\Lambda$", "sig": r"$\sigma$", "bet": r"$\beta$", "k": r"$k$",
             "del_": r"$\delta$", "gam": r"$\gamma$", "alp": r"$\alpha$", "mu": r"$\mu$",
             "rho": r"$\rho$", "c": r"$c$", "q": r"$q$", "xi": r"$\xi$", "b": r"$b$",
             "sE": r"$s_E$", "g": r"$g$", "delA": r"$\delta_A$"}

BASE = dict(Lam=1.3e4, sig=2.6e-3, bet=5.0e-9, k=8.4e-8, del_=0.14, gam=1.0e-7,
            alp=40.0, mu=1.0, rho=8.18, c=6.2, q=5.0e-6, xi=5.0e-6, b=0.5,
            sE=10.0, g=0.01, delA=0.05)

IC0 = np.array([BASE["Lam"] / BASE["sig"], 100.0, 0.0, 500.0,
                BASE["sE"] / BASE["b"], 0.0])


def as_vec(p):
    return np.array([p[n] for n in PARAM_NAMES], float)


def as_dict(v):
    return {n: float(v[i]) for i, n in enumerate(PARAM_NAMES)}


def rhs(t, x, p):
    T, I, R, V, E, A = x
    eta = p["mu"] + p["rho"]
    return np.array([
        p["Lam"] - p["sig"] * T - p["bet"] * T * V - p["k"] * T * I,
        p["bet"] * T * V + p["k"] * T * I - p["del_"] * I - p["gam"] * E * I,
        p["alp"] * I - eta * R,
        p["rho"] * R - p["c"] * V - p["q"] * A * V,
        p["sE"] + p["xi"] * I * E - p["b"] * E,
        p["g"] * V - p["delA"] * A,
    ])


# ----------------------------------------------------------------- thresholds
def T0_of(p):
    return p["Lam"] / p["sig"]


def R0_parts(p):
    T0 = T0_of(p)
    eta = p["mu"] + p["rho"]
    cc = p["k"] * T0 / p["del_"]
    vc = p["bet"] * p["alp"] * p["rho"] * T0 / (p["del_"] * eta * p["c"])
    return cc, vc


def R0_of(p):
    cc, vc = R0_parts(p)
    return cc + vc


def pi_cc_of(p):
    cc, vc = R0_parts(p)
    return cc / (cc + vc)


def Rc_of(p):
    """Effective threshold with a constitutive CTL level E0 = sE/b."""
    E0 = p["sE"] / p["b"]
    return p["del_"] * R0_of(p) / (p["del_"] + p["gam"] * E0)


def R0_tx(p, eps_vc, eps_cc):
    """Treatment reproduction number, Eq. (13)."""
    T0 = T0_of(p)
    eta_vc = p["mu"] + (1.0 - eps_vc) * p["rho"]
    cc = (1.0 - eps_cc) * p["k"] * T0 / p["del_"]
    vc = ((1.0 - eps_vc) ** 2 * p["bet"] * p["alp"] * p["rho"] * T0
          / (p["del_"] * eta_vc * p["c"]))
    return cc + vc


# ------------------------------------------------------------- equilibria
def V_of_I(I, p):
    """Unique nonnegative root of (qg/delA) V^2 + c V = (rho*alp/eta) I."""
    a = p["q"] * p["g"] / p["delA"]
    eta = p["mu"] + p["rho"]
    rhs_ = p["rho"] * p["alp"] / eta * I
    if a == 0:
        return rhs_ / p["c"]
    return (-p["c"] + np.sqrt(p["c"] ** 2 + 4 * a * rhs_)) / (2 * a)


def H0(I, p):
    V = V_of_I(I, p)
    f = p["bet"] * V + p["k"] * I
    return p["Lam"] * f / (p["sig"] + f)


def Phi(I, p):
    """Scalar equilibrium equation for sE > 0; zero on (0, b/xi)."""
    return H0(I, p) - I * (p["del_"] + p["gam"] * p["sE"] / (p["b"] - p["xi"] * I))


def endemic_equilibrium(p, tol=1e-12):
    """Positive endemic equilibrium E* for sE > 0, by bracketed bisection on Phi."""
    Imax = p["b"] / p["xi"]
    if Rc_of(p) <= 1.0:
        return None
    lo, hi = 1e-10 * Imax, Imax * (1 - 1e-12)
    if Phi(lo, p) <= 0:
        return None
    # Phi -> -inf at hi
    for _ in range(200):
        if Phi(hi, p) < 0:
            break
        hi = Imax - (Imax - hi) / 2
    try:
        Is = brentq(Phi, lo, hi, args=(p,), xtol=tol, rtol=1e-15, maxiter=500)
    except ValueError:
        return None
    return _fill(Is, p)


def ctl_free_equilibrium(p):
    """E1: sE = 0, E = 0, R0 > 1."""
    q = dict(p)
    q["sE"] = 0.0
    if R0_of(q) <= 1:
        return None
    f = lambda I: H0(I, q) - q["del_"] * I
    hi = q["Lam"] / q["del_"]
    Is = brentq(f, 1e-8, hi, xtol=1e-12, rtol=1e-15, maxiter=500)
    x = _fill(Is, q)
    x[4] = 0.0
    return x


def immune_control_equilibrium(p):
    """E2: sE = 0, I* = b/xi."""
    q = dict(p)
    q["sE"] = 0.0
    Is = q["b"] / q["xi"]
    x = _fill(Is, q)
    T2 = x[0]
    V2 = x[3]
    E2 = ((q["bet"] * V2 + q["k"] * Is) * T2 - q["del_"] * Is) / (q["gam"] * Is)
    if E2 <= 0:
        return None
    x[4] = E2
    return x


def _fill(Is, p):
    eta = p["mu"] + p["rho"]
    Vs = V_of_I(Is, p)
    Rs = p["alp"] / eta * Is
    As = p["g"] / p["delA"] * Vs
    Ts = p["Lam"] / (p["sig"] + p["bet"] * Vs + p["k"] * Is)
    Es = p["sE"] / (p["b"] - p["xi"] * Is) if p["sE"] > 0 else 0.0
    return np.array([Ts, Is, Rs, Vs, Es, As])


# ------------------------------------------------------------- linearisation
def jacobian(x, p):
    T, I, R, V, E, A = x
    eta = p["mu"] + p["rho"]
    J = np.zeros((6, 6))
    J[0] = [-p["sig"] - p["bet"] * V - p["k"] * I, -p["k"] * T, 0, -p["bet"] * T, 0, 0]
    J[1] = [p["bet"] * V + p["k"] * I, p["k"] * T - p["del_"] - p["gam"] * E, 0,
            p["bet"] * T, -p["gam"] * I, 0]
    J[2] = [0, p["alp"], -eta, 0, 0, 0]
    J[3] = [0, 0, p["rho"], -p["c"] - p["q"] * A, 0, -p["q"] * V]
    J[4] = [0, p["xi"] * E, 0, 0, p["xi"] * I - p["b"], 0]
    J[5] = [0, 0, 0, p["g"], 0, -p["delA"]]
    return J


def eigs(x, p):
    return np.linalg.eigvals(jacobian(x, p))


def simulate(p, x0=None, tmax=500.0, n=4001, rtol=1e-10, atol=1e-12, max_step=0.25):
    if x0 is None:
        x0 = IC0.copy()
    t = np.linspace(0.0, tmax, n)
    sol = solve_ivp(rhs, (0.0, tmax), x0, args=(p,), method="RK45", t_eval=t,
                    rtol=rtol, atol=atol, max_step=max_step, dense_output=False)
    return sol.t, sol.y


if __name__ == "__main__":
    p = dict(BASE)
    cc, vc = R0_parts(p)
    print("T0      =", T0_of(p))
    print("R0cc    =", cc, " R0vc =", vc, " R0 =", cc + vc)
    print("pi_cc   =", cc / (cc + vc))
    print("Rc      =", Rc_of(p))
    xs = endemic_equilibrium(p)
    print("E*      =", xs)
    lam = np.sort_complex(eigs(xs, p))
    print("eig(E*) =", lam)
    print("xi I*-b =", p["xi"] * xs[1] - p["b"])
    x1 = ctl_free_equilibrium(p)
    print("E1      =", x1)
    q = dict(p); q["sE"] = 0.0
    J5 = jacobian(x1, q)
    idx = [0, 1, 2, 3, 5]
    print("eig(E1,5d)=", np.sort_complex(np.linalg.eigvals(J5[np.ix_(idx, idx)])))


def perturb(p, **kw):
    """Return a copy of the parameter dictionary with the named entries replaced."""
    q = dict(p)
    q.update(kw)
    return q
