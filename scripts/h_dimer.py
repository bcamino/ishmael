"""Dimerised H chain (a = 2.0 Å, PBE/STO-3G, smearing 0.001 Ha) in the 2x cell.

Atom 2 is moved by delta: bonds 2 - delta and 2 + delta Å. The cell keeps the AO map of
the ideal 2x cell (one 1s per site), and the weights are computed with the ideal
translations t_j = 0, a, so they measure how far each orbital is from a pure primitive k.
The weights use the Lowdin-orthogonalised coefficients S^{1/2} c (ish.weights with S).
Saves data/h_dimer.npz.  -> ../figures/figW_h_dimer.png
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from pyscf.pbc import gto
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

A0, HA = 2.0, 27.211386
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})


def dimer_chain(delta):
    c = gto.Cell()
    c.atom = f"H 0 0 0; H {A0 + delta} 0 0"
    c.a = [[2 * A0, 0, 0], [0, 15, 0], [0, 0, 15]]
    c.basis, c.unit, c.dimension, c.verbose = "sto-3g", "A", 1, 0
    c.low_dim_ft_type = "inf_vacuum"
    return c.build()


T = np.array([[0, 0, 0], [A0, 0, 0]])                     # ideal translations of the 2 sites
G2 = np.pi / A0                                           # 2pi/(2a)
deltas = np.round(np.arange(0, 0.401, 0.05), 3)
Kf = np.linspace(0, 1, 41)                                # K in units of 2pi/2a, 0..zone edge/2
Kabs = Kf * G2 / 2 * 2                                    # 0 .. pi/2a
res = {}
for d in deltas:
    R = ish.run(dimer_chain(d), [12, 1, 1], smearing=0.001)
    E, C = ish.bands(R, np.column_stack([Kabs / 2, 0 * Kabs, 0 * Kabs]))
    res[d] = dict(E=R["E"] / 2, Eb=E * HA, C=C,
                  S=ish.overlap(R["cell"], np.column_stack([Kabs / 2, 0 * Kabs, 0 * Kabs])))
    print("delta %.2f  E/atom %.6f Ha  converged %s  gap at pi/2a %.3f eV"
          % (d, R["E"] / 2, R["converged"], (E[-1, 1] - E[-1, 0]) * HA))

Kpts = Kabs / 2                                           # 0 .. pi/(2a)
EF0 = 0.5 * (res[0.0]["Eb"][-1, 0] + res[0.0]["Eb"][-1, 1])  # ideal: half filling at pi/2a


def unfolded(d):
    pts = []
    for iK, K in enumerate(Kpts):
        C = np.array(res[d]["C"][iK], complex)
        E = res[d]["Eb"][iK]
        if abs(E[1] - E[0]) < 1e-4:
            # degenerate pair (zone edge of the ideal chain): the SCF may return any mixture;
            # recombine it into the two orbitals of pure k (eigenvectors of the k projector)
            v = np.exp(1j * K * T[:, 0]) / np.sqrt(2)
            M = C.conj().T @ np.outer(v, v.conj()) @ C
            _, U = np.linalg.eigh(M)
            C = C @ U
        for k in (K, K - G2):                             # the two primitive k of each K
            for b in range(2):
                W = ish.weights(C[:, b], np.array([k, 0, 0]),
                               np.zeros(2, int), T, 1, S=res[d]["S"][iK])[0]
                # -K carries the complex-conjugate orbital: same weight at -k
                pts += [(s * k, res[d]["Eb"][iK, b] - EF0, W, b) for s in (1, -1)]
    return np.array(pts)


data = {d: unfolded(d) for d in deltas}
gap = np.array([res[d]["Eb"][-1, 1] - res[d]["Eb"][-1, 0] for d in deltas])
dE = np.array([(res[d]["E"] - res[0.0]["E"]) * 1000 for d in deltas])   # mHa per atom
for d in (0.10, 0.30):
    P = data[d]
    near = np.abs(np.abs(P[:, 0]) - G2 / 2) < 1e-6
    print("delta %.2f: min of max-weight over K %.3f; weights at pi/2a %s"
          % (d, P[:, 2].reshape(len(Kpts), -1).max(1).min(), np.round(P[near, 2], 3)))
np.savez(os.path.join(HERE, "data", "h_dimer.npz"), deltas=deltas, gap=gap, dE=dE,
         **{"pts_%.2f" % d: data[d] for d in deltas})

# ideal primitive band for reference
P1 = ish.run(ish.chain("H", A0), [24, 1, 1], smearing=0.001)
kf = np.linspace(-np.pi / A0, np.pi / A0, 241)
Ep = ish.bands(P1, np.column_stack([kf, 0 * kf, 0 * kf]))[0][:, 0] * HA - EF0

# isolated H2 (same PBE/STO-3G), as a molecular reference: sigma_g/sigma_u at the short bond
# 2 - delta, and the energy per atom of H2 at its equilibrium bond length
from pyscf import gto as mgto, dft as mdft


def h2(r):
    m = mgto.M(atom=f"H 0 0 0; H {r} 0 0", basis="sto-3g", unit="A", verbose=0)
    mf = mdft.RKS(m); mf.xc = "pbe"
    return mf.kernel(), mf.mo_energy * HA


rs = np.linspace(0.6, 0.9, 31)
eh = [h2(r)[0] for r in rs]
r_eq, E_h2 = rs[int(np.argmin(eh))], min(eh) / 2
dE_h2 = (E_h2 - res[0.0]["E"]) * 1000
print("H2: r_eq %.2f Å, E/atom %.6f Ha, %.1f mHa/atom below the ideal chain" % (r_eq, E_h2, -dE_h2))

fig = plt.figure(figsize=(12, 6.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 0.8], wspace=0.12, hspace=0.45)
show = (0.0, 0.05, 0.10, 0.30)
for j, d in enumerate(show):
    ax = fig.add_subplot(gs[0, j])
    P = data[d]
    ax.plot(kf, Ep, "-", color=MUTED, lw=1, zorder=1)
    s = P[:, 2] > 0.01
    ax.scatter(P[s, 0], P[s, 1], s=30 * P[s, 2], facecolor="none", edgecolor=ORANGE, lw=0.9, zorder=2)
    for x in (-G2 / 2, G2 / 2):
        ax.axvline(x, color=GRID, lw=0.8, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.6, ls=":")
    ax.set_xlim(-np.pi / A0, np.pi / A0); ax.set_xlabel("k (Å$^{-1}$)")
    ax.set_ylim(Ep.min() - 0.6, Ep.max() + 0.6)
    if j == 0:
        ax.set_ylabel("E − E$_F$ (eV)")
    else:
        ax.tick_params(labelleft=False)
    if d > 0:
        mo = h2(A0 - d)[1] - EF0
        for e, nm in zip(mo[:2], ("σ$_g$", "σ$_u$")):
            ax.axhline(e, color=INK, lw=0.9, ls="--", zorder=3)
            ax.text(-np.pi / A0 * 0.97, e + 0.08, nm + " of H$_2$", fontsize=7, color=INK,
                    ha="left", va="bottom", zorder=4)
        print("delta %.2f: H2 at %.2f Å sigma_g %.2f sigma_u %.2f eV" % (d, A0 - d, mo[0], mo[1]))
    lab = "δ = 0 (perfect)" if d == 0 else "δ = %.2f Å" % d
    g = gap[list(deltas).index(d)]
    ax.set_title("(%s) %s" % ("abcd"[j], lab), loc="left", fontsize=10, weight="bold", color=INK)
    ax.text(0.5, 0.02, "metal: no gap" if d == 0 else "gap %.2f eV" % g, transform=ax.transAxes,
            ha="center", va="bottom", fontsize=8, color=INK)
ax = fig.add_subplot(gs[1, :2])
ax.plot(deltas, gap, "o-", color=BLUE, ms=4, lw=1.2)
ax.set_xlabel("δ (Å)"); ax.set_ylabel("gap at π/2a (eV)")
ax.set_title("(e) gap", loc="left", fontsize=10, weight="bold", color=INK)
ax = fig.add_subplot(gs[1, 2:])
ax.plot(deltas, dE, "o-", color=BLUE, ms=4, lw=1.2)
ax.axhline(0, color=MUTED, lw=0.7, ls=":")
ax.annotate("separated H$_2$ (%.2f Å):\n%.0f mHa per atom ↓" % (r_eq, dE_h2),
            xy=(0.98, 0.93), xycoords="axes fraction", ha="right", va="top", fontsize=8,
            color=INK)
ax.set_xlabel("δ (Å)"); ax.set_ylabel("ΔE per atom (mHa)")
ax.set_title("(f) energy", loc="left", fontsize=10, weight="bold", color=INK)
fig.savefig(os.path.join(OUT, "figW_h_dimer.png"), bbox_inches="tight")
print("figure written")
