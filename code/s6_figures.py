"""
Generates every figure in the revised manuscript.

All panels carry gridlines and explicit (a), (b), (c) ... labels, as requested
by Reviewer 2. Output: figs/FigNN_*.png at 300 dpi.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from hcv_core import *

os.makedirs("figs", exist_ok=True)
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.axisbelow": True, "mathtext.fontset": "cm",
})
C = dict(cc="#d95f02", vc="#1b6ca8", eq="#c0392b", g="#2e7d32",
         p="#7b3294", k="#222222")


def panel(ax, s, dx=-0.16, dy=1.06):
    ax.text(dx, dy, f"({s})", transform=ax.transAxes,
            fontweight="bold", fontsize=10, va="top", ha="left")


P = dict(BASE)
S1 = json.load(open("results_s1.json"))
S2 = json.load(open("results_s2.json"))
S3 = json.load(open("results_s3.json"))
GS = np.load("gsa.npz", allow_pickle=True)
HS = np.load("hopf_scan.npz", allow_pickle=True)
Estar = np.array(S1["Estar"])

TEX = {"Lam": r"$\Lambda$", "sig": r"$\sigma$", "bet": r"$\beta$", "k": r"$k$",
       "del_": r"$\delta$", "gam": r"$\gamma$", "alp": r"$\alpha$",
       "mu": r"$\mu$", "rho": r"$\rho$", "c": r"$c$", "q": r"$q$",
       "xi": r"$\xi$", "b": r"$b$", "sE": r"$s_E$", "g": r"$g$",
       "delA": r"$\delta_A$"}


# =====================================================================
# Figure 1 - model schematic
# =====================================================================
def fig1():
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.set_xlim(-0.3, 12.6); ax.set_ylim(-0.9, 7.3); ax.axis("off"); ax.grid(False)
    box = dict(T=(1.5, 5.2, "#cfe3f7"), I=(4.3, 5.2, "#f9cccc"),
               R=(7.1, 5.2, "#fdeec2"), V=(9.9, 5.2, "#fbd7a8"),
               E=(4.3, 1.9, "#c9ead2"), A=(9.9, 1.9, "#ddd0ee"))
    w, h = 1.55, 0.95
    for nm, (x, y, col) in box.items():
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.06",
                                    fc=col, ec="0.25", lw=1.0))
        ax.text(x, y, f"${nm}$", ha="center", va="center", fontsize=15)

    def arr(a, b, lab, off=(0, 0.24), col="0.15", style="-", rad=0.0, ha="center"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11,
                                     lw=1.1, color=col, linestyle=style,
                                     connectionstyle=f"arc3,rad={rad}",
                                     shrinkA=0, shrinkB=0))
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], lab,
                ha=ha, va="center", fontsize=9, color=col)

    # horizontal replication chain
    arr((0.2, 5.2), (0.68, 5.2), r"$\Lambda$", off=(0, 0.26))
    arr((2.30, 5.45), (3.50, 5.45), r"$\beta TV$", off=(0, 0.24), col=C["vc"])
    arr((2.30, 4.95), (3.50, 4.95), r"$kTI$", off=(0, -0.28), col=C["cc"])
    arr((5.10, 5.2), (6.30, 5.2), r"$\alpha I$", off=(0, 0.24))
    arr((7.90, 5.2), (9.10, 5.2), r"$\rho R$", off=(0, 0.24))
    # clearance
    for x, lab in ((1.5, r"$\sigma T$"), (4.3, r"$\delta I$"),
                   (7.1, r"$\mu R$"), (9.9, r"$cV$")):
        arr((x, 5.72), (x, 6.62), lab, off=(0.36, -0.1), style=(0, (4, 2)),
            col="0.45", ha="left")
    for x, lab in ((4.3, r"$bE$"), (9.9, r"$\delta_A A$")):
        arr((x, 1.42), (x, 0.60), lab, off=(0.30, 0.05), style=(0, (4, 2)),
            col="0.45", ha="left")
    arr((2.35, 1.9), (3.50, 1.9), r"$s_E$", off=(0, 0.26))
    # immune couplings
    arr((4.02, 4.72), (4.02, 2.40), r"$\xi IE$", off=(-0.30, 0), col=C["g"],
        ha="right")
    arr((4.58, 2.40), (4.58, 4.72), r"$\gamma EI$", off=(0.30, 0), col=C["eq"],
        ha="left")
    arr((9.62, 4.72), (9.62, 2.40), r"$gV$", off=(-0.30, 0), col=C["g"],
        ha="right")
    arr((10.18, 2.40), (10.18, 4.72), r"$qAV$", off=(0.30, 0), col=C["eq"],
        ha="left")
    hnd = [plt.Line2D([], [], color="0.15", lw=1.2, label="production and infection"),
           plt.Line2D([], [], color=C["cc"], lw=1.2, label="cell-to-cell route"),
           plt.Line2D([], [], color=C["g"], lw=1.2, label="immune stimulation"),
           plt.Line2D([], [], color=C["eq"], lw=1.2, label="immune killing or neutralisation"),
           plt.Line2D([], [], color="0.45", lw=1.2, ls=(0, (4, 2)), label="natural clearance")]
    ax.legend(handles=hnd, loc="upper center", bbox_to_anchor=(0.5, 0.055),
              ncol=3, frameon=False, fontsize=7.6, handlelength=2.2,
              columnspacing=1.4)
    fig.savefig("figs/Fig01_Schematic.png"); plt.close(fig)


# =====================================================================
# Figure 2 - baseline dynamics
# =====================================================================
def fig2():
    t, y = simulate(P, tmax=500.0, n=6001)
    lab = [("T", "cells/mL"), ("I", "cells/mL"), ("R", "copies/mL"),
           ("V", "copies/mL"), ("E", "cells/mL"), ("A", "units/mL")]
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.3))
    for i, ax in enumerate(axs.ravel()):
        ax.plot(t, y[i], color=C["vc"], lw=1.2)
        ax.axhline(Estar[i], color=C["eq"], ls="--", lw=1.0)
        ax.set_xlabel("time (days)")
        ax.set_ylabel(f"${lab[i][0]}$ ({lab[i][1]})")
        ax.set_xlim(0, 500)
        panel(ax, "abcdef"[i], dx=-0.30)
    fig.tight_layout()
    fig.savefig("figs/Fig02_TimeSeries.png"); plt.close(fig)


# =====================================================================
# Figure 3 - global convergence to the DFE
# =====================================================================
def fig3():
    q = perturb(P, bet=8.0e-10, k=1.2e-8)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for I0, ls in zip([50.0, 5e3, 1e5], ["-", "--", ":"]):
        x0 = IC0.copy(); x0[1] = I0
        t, y = simulate(q, x0=x0, tmax=500.0, n=4001)
        axs[0].semilogy(t, np.maximum(y[1], 1e-12), ls, color=C["vc"], lw=1.1,
                        label=rf"$I(0)={I0:.0f}$")
        axs[1].semilogy(t, np.maximum(y[3], 1e-12), ls, color=C["vc"], lw=1.1)
        axs[2].plot(t, y[0], ls, color=C["vc"], lw=1.1)
    axs[2].axhline(T0_of(q), color=C["k"], ls="-.", lw=0.9)
    for a, yl in zip(axs, [r"$I$ (cells/mL)", r"$V$ (copies/mL)", r"$T$ (cells/mL)"]):
        a.set_xlabel("time (days)"); a.set_ylabel(yl); a.set_xlim(0, 500)
    axs[0].legend(frameon=False, fontsize=7)
    for i, a in enumerate(axs):
        panel(a, "abc"[i], dx=-0.28)
    fig.tight_layout(); fig.savefig("figs/Fig03_GlobalDFE.png"); plt.close(fig)


# =====================================================================
# Figure 4 - elasticity of R0
# =====================================================================
def fig4():
    el = S1["elasticity"]
    items = [(k, v) for k, v in el.items() if abs(v) > 1e-12]
    items.sort(key=lambda z: -abs(z[1]))
    names = [TEX[k] for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    cols = [C["cc"] if v > 0 else C["vc"] for v in vals]
    ax.barh(range(len(vals)), vals, color=cols, height=0.65)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(names)
    ax.invert_yaxis(); ax.axvline(0, color="0.2", lw=0.8)
    ax.set_xlabel(r"elasticity $\Upsilon_p^{\mathcal{R}_0}$")
    for i, v in enumerate(vals):
        ax.text(v + (0.04 if v > 0 else -0.04), i, f"{v:+.3f}",
                va="center", ha="left" if v > 0 else "right", fontsize=7)
    ax.set_xlim(-1.35, 1.35)
    fig.tight_layout(); fig.savefig("figs/Fig04_Elasticity.png"); plt.close(fig)


# =====================================================================
# Figure 5 - two-parameter contour maps of R0
# =====================================================================
def fig5():
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    kk = np.linspace(1e-8, 1.6e-7, 260)
    bb = np.linspace(1e-9, 1e-8, 260)
    Z = np.array([[R0_of(perturb(P, k=k_, bet=b_)) for k_ in kk] for b_ in bb])
    cf = axs[0].contourf(kk, bb, Z, 22, cmap="viridis")
    axs[0].contour(kk, bb, Z, [1.0], colors="w", linestyles="--", linewidths=1.6)
    fig.colorbar(cf, ax=axs[0], label=r"$\mathcal{R}_0$")
    axs[0].plot(P["k"], P["bet"], "*", ms=11, mfc="w", mec="k")
    axs[0].set_xlabel(r"$k$  (mL cell$^{-1}$ day$^{-1}$)")
    axs[0].set_ylabel(r"$\beta$  (mL virion$^{-1}$ day$^{-1}$)")
    dd = np.linspace(0.02, 0.9, 260)
    Z2 = np.array([[R0_of(perturb(P, k=k_, del_=d_)) for k_ in kk] for d_ in dd])
    cf2 = axs[1].contourf(kk, dd, Z2, 22, cmap="viridis")
    axs[1].contour(kk, dd, Z2, [1.0], colors="w", linestyles="--", linewidths=1.6)
    fig.colorbar(cf2, ax=axs[1], label=r"$\mathcal{R}_0$")
    axs[1].plot(P["k"], P["del_"], "*", ms=11, mfc="w", mec="k")
    axs[1].set_xlabel(r"$k$  (mL cell$^{-1}$ day$^{-1}$)")
    axs[1].set_ylabel(r"$\delta$  (day$^{-1}$)")
    for i, a in enumerate(axs):
        a.grid(alpha=0.25, color="w", lw=0.4); panel(a, "ab"[i], dx=-0.22)
    fig.tight_layout(); fig.savefig("figs/Fig05_Heatmap.png"); plt.close(fig)


# =====================================================================
# Figure 6 - PRCC
# =====================================================================
def fig6():
    pr = S3["prcc"]["n2000_f30_uniform"]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, key, ttl, boot in zip(
            axs, ["R0", "Istar"],
            [r"PRCC on $\mathcal{R}_0$", r"PRCC on endemic $I^*$"],
            [GS["bootR"], GS["bootI"]]):
        d = pr[key]
        order = sorted(d, key=lambda z: -abs(d[z]))
        vals = [d[n] for n in order]
        idx = [PARAM_NAMES.index(n) for n in order]
        err = np.abs(np.percentile(boot[:, idx], [2.5, 97.5], axis=0)
                     - np.array(vals))
        cols = [C["cc"] if v > 0 else C["vc"] for v in vals]
        ax.barh(range(len(vals)), vals, xerr=err, color=cols, height=0.68,
                error_kw=dict(lw=0.7, ecolor="0.3", capsize=1.6))
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels([TEX[n] for n in order])
        ax.invert_yaxis(); ax.axvline(0, color="0.2", lw=0.8)
        for s in (-0.5, 0.5):
            ax.axvline(s, color="0.55", ls=":", lw=0.8)
        ax.set_xlim(-1.05, 1.05); ax.set_xlabel(ttl)
    for i, a in enumerate(axs):
        panel(a, "ab"[i], dx=-0.20)
    fig.tight_layout(); fig.savefig("figs/Fig06_PRCC.png"); plt.close(fig)


# =====================================================================
# Figure 7 - GSA robustness
# =====================================================================
def fig7():
    pr = S3["prcc"]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9))
    top = ["Lam", "sig", "del_", "k", "alp", "bet", "c"]
    designs = ["n2000_f10_uniform", "n2000_f30_uniform",
               "n2000_f50_uniform", "n2000_f30_lognormal"]
    dlab = [r"$\pm10\%$", r"$\pm30\%$", r"$\pm50\%$", "lognormal"]
    wdt = 0.2
    for j, (dg, lb) in enumerate(zip(designs, dlab)):
        v = [pr[dg]["R0"][n] for n in top]
        axs[0].bar(np.arange(len(top)) + (j - 1.5) * wdt, v, wdt, label=lb)
    axs[0].set_xticks(range(len(top)))
    axs[0].set_xticklabels([TEX[n] for n in top])
    axs[0].set_ylabel(r"PRCC on $\mathcal{R}_0$")
    axs[0].legend(frameon=False, fontsize=6.5, ncol=2)
    axs[0].set_ylim(-1.15, 1.35)

    ns = [500, 1000, 2000, 5000, 10000]
    keys = [f"n{n}_f30_uniform" for n in ns]
    for n_ in top:
        axs[1].plot(ns, [pr[k_]["R0"][n_] for k_ in keys], "o-", ms=3, lw=1.0,
                    label=TEX[n_])
    axs[1].set_xscale("log"); axs[1].set_xlabel("LHS sample size $N$")
    axs[1].set_ylabel(r"PRCC on $\mathcal{R}_0$")
    axs[1].legend(frameon=False, fontsize=6.5, ncol=2, loc="center right")
    axs[1].set_ylim(-1.15, 1.35)

    fr = np.array([0.10, 0.20, 0.30, 0.50])
    med = [S3[f"pi_cc_unif{int(f*100)}"]["median"] for f in fr]
    lo = [S3[f"pi_cc_unif{int(f*100)}"]["q025"] for f in fr]
    hi = [S3[f"pi_cc_unif{int(f*100)}"]["q975"] for f in fr]
    axs[2].errorbar(fr * 100, med,
                    yerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)],
                    fmt="o-", color=C["cc"], ms=4, lw=1.2, capsize=3)
    axs[2].axhline(S3["pi_cc_baseline"], color="0.35", ls="--", lw=1.0)
    axs[2].axhline(0.5, color=C["vc"], ls=":", lw=1.0)
    axs[2].set_xlabel("uniform half-width (%)")
    axs[2].set_ylabel(r"$\pi_{\mathrm{cc}}$" + " (median, 95% interval)")
    axs[2].set_ylim(0.3, 1.0)
    for i, a in enumerate(axs):
        panel(a, "abc"[i], dx=-0.26)
    fig.tight_layout(); fig.savefig("figs/Fig07_GSArobust.png"); plt.close(fig)


# =====================================================================
# Figure 8 - pathway split
# =====================================================================
def fig8():
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8))
    X = GS["X"]
    cc = X[:, 3] * X[:, 0] / (X[:, 1] * X[:, 4])
    vc = (X[:, 2] * X[:, 6] * X[:, 8] * X[:, 0]
          / (X[:, 1] * X[:, 4] * (X[:, 7] + X[:, 8]) * X[:, 9]))
    pic = cc / (cc + vc)
    axs[0].hist(pic, bins=45, color=C["cc"], alpha=0.8, edgecolor="w", lw=0.3)
    for v, cl, ls in ((S3["pi_cc_baseline"], "0.15", "-"),
                      (S3["pi_cc_unif30"]["q025"], C["vc"], "--"),
                      (S3["pi_cc_unif30"]["q975"], C["vc"], "--")):
        axs[0].axvline(v, color=cl, ls=ls, lw=1.2)
    axs[0].set_xlabel(r"$\pi_{\mathrm{cc}}=\mathcal{R}_0^{(\mathrm{cc})}/\mathcal{R}_0$")
    axs[0].set_ylabel("count")

    kk, pk = GS["kk"], GS["pk"]
    axs[1].semilogx(kk, pk, color=C["cc"], lw=1.4)
    axs[1].axvline(P["k"], color="0.35", ls=":", lw=1.0)
    axs[1].axhline(0.5, color=C["vc"], ls="--", lw=1.0)
    axs[1].set_xlabel(r"$k$  (mL cell$^{-1}$ day$^{-1}$)")
    axs[1].set_ylabel(r"$\pi_{\mathrm{cc}}$"); axs[1].set_ylim(0, 1)

    t, y = simulate(P, tmax=500.0, n=6001)
    fcc = P["k"] * y[0] * y[1]
    fvc = P["bet"] * y[0] * y[3]
    axs[2].semilogy(t, fcc, color=C["cc"], lw=1.1, label=r"$kTI$")
    axs[2].semilogy(t, fvc, color=C["vc"], lw=1.1, label=r"$\beta TV$")
    axs[2].set_xlabel("time (days)")
    axs[2].set_ylabel("infection flux (cells mL$^{-1}$ day$^{-1}$)")
    axs[2].legend(frameon=False, fontsize=7); axs[2].set_xlim(0, 500)
    for i, a in enumerate(axs):
        panel(a, "abc"[i], dx=-0.28)
    fig.tight_layout(); fig.savefig("figs/Fig08_Pathway.png"); plt.close(fig)


# =====================================================================
# Figure 9 - uncertainty band of V(t)
# =====================================================================
def fig9():
    rng = np.random.default_rng(7)
    t = np.linspace(0, 300, 1201)
    N = 150
    U = (rng.random((N, 16)) + np.arange(N)[:, None]) / N
    for j in range(16):
        U[:, j] = U[rng.permutation(N), j]
    lo = np.array([BASE[n] * 0.8 for n in PARAM_NAMES])
    hi = np.array([BASE[n] * 1.2 for n in PARAM_NAMES])
    Y = []
    for i in range(N):
        p = as_dict(lo + U[i] * (hi - lo))
        _, y = simulate(p, x0=IC0.copy(), tmax=300.0, n=1201,
                        rtol=1e-8, atol=1e-10)
        Y.append(y[3])
    Y = np.array(Y)
    _, yb = simulate(P, tmax=300.0, n=1201)
    fig, ax = plt.subplots(figsize=(4.9, 3.2))
    ax.fill_between(t, np.percentile(Y, 5, 0), np.percentile(Y, 95, 0),
                    color=C["vc"], alpha=0.22, label="5th-95th percentile")
    ax.semilogy(t, np.median(Y, 0), color=C["vc"], lw=1.3, label="median")
    ax.semilogy(t, yb[3], "--", color=C["eq"], lw=1.1, label="baseline")
    ax.set_xlabel("time (days)"); ax.set_ylabel(r"$V$ (copies/mL)")
    ax.legend(frameon=False, fontsize=7.5); ax.set_xlim(0, 300)
    fig.tight_layout(); fig.savefig("figs/Fig09_UQ.png"); plt.close(fig)


# =====================================================================
# Figure 10 - transcritical bifurcation
# =====================================================================
def fig10():
    ds = np.linspace(0.02, 1.0, 400)
    Is, Vs, R0s = [], [], []
    for d_ in ds:
        q = perturb(P, del_=d_)
        R0s.append(R0_of(q))
        x = endemic_equilibrium(q)
        Is.append(x[1] if x is not None else 0.0)
        Vs.append(x[3] if x is not None else 0.0)
    dstar = S1["delta_star"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
    axs[0].plot(ds, Is, color=C["vc"], lw=1.4); axs[0].set_ylabel(r"$I^*$ (cells/mL)")
    axs[1].plot(ds, Vs, color=C["vc"], lw=1.4); axs[1].set_ylabel(r"$V^*$ (copies/mL)")
    axs[2].plot(ds, R0s, color=C["vc"], lw=1.4); axs[2].set_ylabel(r"$\mathcal{R}_0$")
    axs[2].axhline(1, color=C["eq"], ls="--", lw=1.0)
    axs[2].set_ylim(0, 12)
    axs[2].plot(P["del_"], R0_of(P), "*", ms=10, mfc="w", mec="k")
    for a in axs:
        a.axvline(dstar, color="0.35", ls=":", lw=1.0)
        a.set_xlabel(r"$\delta$ (day$^{-1}$)"); a.set_xlim(0.02, 1.0)
    for i, a in enumerate(axs):
        panel(a, "abc"[i], dx=-0.30)
    fig.tight_layout(); fig.savefig("figs/Fig10_Bifurcation.png"); plt.close(fig)


# =====================================================================
# Figure 11 - treatment-threshold plane
# =====================================================================
def fig11():
    ev = np.linspace(0, 1, 260); ec = np.linspace(0, 1, 260)
    Z = np.array([[R0_tx(P, a_, b_) for a_ in ev] for b_ in ec])
    fig, ax = plt.subplots(figsize=(4.9, 3.6))
    cf = ax.contourf(ev, ec, Z, np.linspace(0, 4.2, 22), cmap="RdYlGn_r",
                     extend="max")
    fig.colorbar(cf, ax=ax, label=r"$\mathcal{R}_0^{\mathrm{tx}}$")
    ax.contour(ev, ec, Z, [1.0], colors="k", linewidths=1.8)
    ax.plot(0.95, 0.0, "o", ms=7, color="#b30000", mec="k", label="virion-route DAA only")
    ax.plot(0.0, 0.95, "s", ms=7, color=C["p"], mec="k", label="cell-to-cell blocker only")
    ax.plot(0.95, 0.95, "^", ms=8, color=C["g"], mec="k", label="combination")
    ax.set_xlabel(r"$\varepsilon_{vc}$ (virion-route efficacy)")
    ax.set_ylabel(r"$\varepsilon_{cc}$ (cell-to-cell efficacy)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7)
    ax.grid(alpha=0.25, color="w", lw=0.4)
    fig.tight_layout(); fig.savefig("figs/Fig11_TreatmentPlane.png"); plt.close(fig)


# =====================================================================
# Figure 12 - treatment simulation
# =====================================================================
def fig12():
    t0, t1, tend = 100.0, 184.0, 400.0
    x0 = Estar.copy()
    regs = [("virion-route DAA", dict(alp=0.05 * P["alp"], rho=0.05 * P["rho"]), "#b30000"),
            ("cell-to-cell blocker", dict(k=0.05 * P["k"]), C["p"]),
            ("combination", dict(alp=0.05 * P["alp"], rho=0.05 * P["rho"],
                                 k=0.05 * P["k"]), C["g"])]
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 4.4))
    axs = axs.ravel()
    for nm, mod, col in regs:
        ta, ya = simulate(P, x0=x0, tmax=t0, n=801)
        tb, yb = simulate(perturb(P, **mod), x0=ya[:, -1], tmax=t1 - t0, n=801)
        tc, yc = simulate(P, x0=yb[:, -1], tmax=tend - t1, n=1601)
        T = np.concatenate([ta, tb + t0, tc + t1])
        Y = np.concatenate([ya, yb, yc], axis=1)
        axs[0].semilogy(T, np.maximum(Y[3], 1e-3), color=col, lw=1.2, label=nm)
        axs[1].plot(T, Y[1], color=col, lw=1.2)
        axs[2].plot(T, Y[0], color=col, lw=1.2)
        axs[3].plot(T, Y[4], color=col, lw=1.2)
    for a in axs:
        a.axvspan(t0, t1, color="0.85", alpha=0.6, zorder=0)
        a.set_xlabel("time (days)"); a.set_xlim(0, tend)
    axs[0].axhline(15, color="0.2", ls=":", lw=1.0)
    axs[0].set_ylabel(r"$V$ (copies/mL, log)")
    axs[0].legend(frameon=False, fontsize=7, loc="lower right")
    axs[1].set_ylabel(r"$I$ (cells/mL)")
    axs[2].set_ylabel(r"$T$ (cells/mL)")
    axs[3].set_ylabel(r"$E$ (cells/mL)")
    for i, a in enumerate(axs):
        panel(a, "abcd"[i], dx=-0.20)
    fig.tight_layout(); fig.savefig("figs/Fig12_Treatment.png"); plt.close(fig)


# =====================================================================
# Figure 13 - eigenvalue scan at E2 (Hopf investigation)
# =====================================================================
def fig13():
    xis, mre = HS["xis"], HS["maxre"]
    dre, dim, dRe = HS["dom_re"], HS["dom_im"], HS["dRe"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
    axs[0].semilogx(xis, mre, color=C["vc"], lw=1.3)
    axs[0].axhline(0, color=C["eq"], ls="--", lw=1.1)
    axs[0].set_xlabel(r"$\xi$  (mL cell$^{-1}$ day$^{-1}$)")
    axs[0].set_ylabel(r"$\max_j\,\Re\,\lambda_j(\xi)$")
    axs[0].set_ylim(min(mre) * 1.15, max(abs(mre)) * 0.6)

    ok = np.abs(dim) > 1e-12
    axs[1].loglog(xis[ok], -dre[ok], color=C["cc"], lw=1.3,
                  label=r"$-\Re\,\lambda_{1,2}$")
    axs[1].loglog(xis[ok], np.abs(dim[ok]), color=C["vc"], lw=1.3,
                  label=r"$|\Im\,\lambda_{1,2}|$")
    axs[1].set_xlabel(r"$\xi$  (mL cell$^{-1}$ day$^{-1}$)")
    axs[1].set_ylabel("magnitude (day$^{-1}$)")
    axs[1].legend(frameon=False, fontsize=7)

    axs[2].semilogx(xis, dRe, color=C["g"], lw=1.3)
    axs[2].axhline(0, color=C["eq"], ls="--", lw=1.0)
    axs[2].set_xlabel(r"$\xi$  (mL cell$^{-1}$ day$^{-1}$)")
    axs[2].set_ylabel(r"$\mathrm{d}\,\Re\lambda_{1,2}/\mathrm{d}\ln\xi$")
    for i, a in enumerate(axs):
        panel(a, "abc"[i], dx=-0.30)
    fig.tight_layout(); fig.savefig("figs/Fig13_EigenScan.png"); plt.close(fig)


# =====================================================================
# Figure 14 - damped oscillation and phase portrait at E2
# =====================================================================
def fig14():
    q = perturb(P, sE=0.0, xi=1e-4)
    x2 = immune_control_equilibrium(q)
    x0 = np.array([0.5 * T0_of(q), 5.0 * x2[1], x2[2], x2[3],
                   0.2 * x2[4], x2[5]])
    t, y = simulate(q, x0=x0, tmax=1500.0, n=30001, rtol=1e-8, atol=1e-10,
                    max_step=0.5)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
    axs[0].plot(t, y[1], color=C["vc"], lw=0.8)
    axs[0].axhline(x2[1], color=C["eq"], ls="--", lw=1.0)
    axs[0].set_xlabel("time (days)"); axs[0].set_ylabel(r"$I$ (cells/mL)")
    axs[0].set_xlim(0, 1500)
    m = t <= 260
    axs[1].plot(t[m], y[1][m], color=C["vc"], lw=1.0)
    axs[1].axhline(x2[1], color=C["eq"], ls="--", lw=1.0)
    axs[1].set_xlabel("time (days)"); axs[1].set_ylabel(r"$I$ (cells/mL)")
    axs[1].set_xlim(0, 260)
    axs[2].plot(y[1], y[4], color=C["vc"], lw=0.6)
    axs[2].plot(x2[1], x2[4], "*", ms=12, color=C["eq"], mec="k")
    axs[2].set_xlabel(r"$I$ (cells/mL)"); axs[2].set_ylabel(r"$E$ (cells/mL)")
    for i, a in enumerate(axs):
        panel(a, "abc"[i], dx=-0.30)
    fig.tight_layout(); fig.savefig("figs/Fig14_Damped.png"); plt.close(fig)


# =====================================================================
# Figure 15 - phase portraits
# =====================================================================
def fig15():
    ics = [(1.0, 1e2), (0.7, 1e3), (0.45, 1e4), (0.25, 5e4), (0.1, 1e5)]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6)); axs = axs.ravel()
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(ics)))
    for (fT, I0), col in zip(ics, cols):
        x0 = np.array([fT * T0_of(P), I0, 0.0, 500.0, P["sE"] / P["b"], 0.0])
        _, y = simulate(P, x0=x0, tmax=600.0, n=12001)
        for a, (i, j) in zip(axs, [(0, 1), (1, 3), (1, 4), (3, 5)]):
            a.plot(y[i], y[j], color=col, lw=0.7)
            a.plot(y[i][0], y[j][0], "o", ms=3.5, color=col)
    for a, (i, j) in zip(axs, [(0, 1), (1, 3), (1, 4), (3, 5)]):
        a.plot(Estar[i], Estar[j], "*", ms=13, color="k")
    lb = [(r"$T$", r"$I$"), (r"$I$", r"$V$"), (r"$I$", r"$E$"), (r"$V$", r"$A$")]
    for i, (a, (xl, yl)) in enumerate(zip(axs, lb)):
        a.set_xlabel(xl); a.set_ylabel(yl); panel(a, "abcd"[i], dx=-0.20)
    fig.tight_layout(); fig.savefig("figs/Fig15_Phase.png"); plt.close(fig)


# =====================================================================
# Figure 16 - practical identifiability
# =====================================================================
def fig16():
    if not os.path.exists("results_s5.json"):
        print("  (skipped: results_s5.json not present)"); return
    S5 = json.load(open("results_s5.json"))
    PZ = np.load("profile.npz", allow_pickle=True)
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.7))
    tob = np.array(S5["design"]["t_obs"])
    est = S5["A_V_only"]["estimates"]
    pfit = perturb(P, **{k_: est[k_] for k_ in ("bet", "k", "alp")})
    td, yd = simulate(pfit, x0=IC0.copy(), tmax=float(tob[-1]), n=4001)
    axs[0].plot(td, np.log10(np.maximum(yd[3], 1e-12)), "-", color=C["eq"],
                lw=1.1, label="best-fit model")
    axs[0].plot(tob, S5["y_obs"], "o", ms=3.6, color="0.2", mec="w", mew=0.4,
                label="synthetic data")
    axs[0].set_xlabel("time (days)"); axs[0].set_ylabel(r"$\log_{10}V$")
    axs[0].legend(frameon=False, fontsize=6.3, loc="lower right")
    axs[0].set_ylim(2.2, 7.2)
    thr = S5["A_V_only"]["nll_threshold"]
    nmin = S5["A_V_only"]["nll"]
    for i, nm in enumerate(["bet", "k", "alp"]):
        a = axs[i + 1]
        g, v = PZ[f"A_g_{nm}"], PZ[f"A_v_{nm}"]
        a.semilogx(g, v - nmin, "-", color=C["vc"], lw=1.3, label="V only")
        gb, vb = PZ[f"B_g_{nm}"], PZ[f"B_v_{nm}"]
        a.semilogx(gb, vb - S5["B_V_and_R"]["nll"], "--", color=C["g"], lw=1.1,
                   label="V and R")
        a.axhline(thr - nmin, color=C["eq"], ls=":", lw=1.1)
        a.axvline(BASE[nm], color="0.35", ls="-.", lw=0.9)
        a.set_xlabel(TEX[nm]); a.set_ylim(-0.3, 12)
        a.set_ylabel(r"$\Delta$ negative log-likelihood" if i == 0 else "")
        if i == 0:
            a.legend(frameon=False, fontsize=6.3, loc="upper center")
    for i, a in enumerate(axs):
        panel(a, "abcd"[i], dx=-0.34, dy=1.16)
    fig.tight_layout(); fig.savefig("figs/Fig16_Identifiability.png"); plt.close(fig)


if __name__ == "__main__":
    for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10,
              fig11, fig12, fig13, fig14, fig15, fig16]:
        print("->", f.__name__, flush=True)
        f()
    print("figures written to figs/")
