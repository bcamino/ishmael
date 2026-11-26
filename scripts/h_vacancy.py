"""H chain (a = 2.0 Å, PBE/STO-3G, smearing 0.001 Ha): a vacancy in an 8x supercell,
with and without a ghost 1s function on the empty site.

perfect   8 H                         (reference: weights 0 or 1)
ghost     7 H + ghost H 1s on site 4  (same 8 AOs: the AO map is complete)
noghost   7 H                         (7 AOs: the missing coefficient is set to zero)

Each cell runs on 4 k points (32 primitive k; an even number is needed for 7 electrons); bands are then evaluated on
a fine K grid and unfolded onto the primitive zone. Saves data/h_vacancy_8x.npz.
-> ../figures/figV_h_vacancy.png
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from pyscf.pbc import gto
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

A0, N, VSITE, HA, BOHR = 2.0, 8, 4, 27.211386, 0.52917721092
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})


def chain_cell(labels):
    c = gto.Cell()
    c.atom = "; ".join(f"{l} {j * A0} 0 0" for j, l in enumerate(labels) if l)
    c.a = [[N * A0, 0, 0], [0, 15, 0], [0, 0, 15]]
    c.basis, c.unit, c.dimension, c.verbose = "sto-3g", "A", 1, 0
    c.low_dim_ft_type = "inf_vacuum"
    c.spin = 0          # restricted; smearing shares the odd electron
    return c.build()


labels = {"perfect": ["H"] * N,
          "ghost": ["ghost-H" if j == VSITE else "H" for j in range(N)],
          "noghost": [None if j == VSITE else "H" for j in range(N)]}
sites = {k: [j for j, l in enumerate(v) if l] for k, v in labels.items()}
t = np.arange(N) * A0                                     # primitive translation of each site
res, EF = {}, {}
for name, lab in labels.items():
    cell = chain_cell(lab)
    # 4 k points: restricted PySCF rounds the electrons summed over k to an even number,
    # so an odd count per cell needs an even number of k points (7 x 4 = 28 is exact)
    res[name] = R = ish.run(cell, [4, 1, 1], smearing=0.001)
    assert abs(np.sum(R["mf"].mo_occ) / 4 - cell.nelectron) < 1e-6
    occ = np.array(R["mf"].mo_occ)
    i = np.unravel_index(np.argmin(abs(occ - 1.0)), occ.shape)
    EF[name] = R["eps"][i] * HA
    print("%-8s E = %.8f Ha  converged %s  E_F = %.3f eV  electrons %d"
          % (name, R["E"], R["converged"], EF[name], cell.nelectron))
print("ghost lowers the vacancy energy by %.2f mHa" % (1000 * (res["noghost"]["E"] - res["ghost"]["E"])))

Kf = np.linspace(0, 0.5, 25)                              # fractions of 2pi/(N a)
Kabs = 2 * np.pi * Kf / (N * A0)
data = {}
for name, R in res.items():
    E, C = ish.bands(R, np.column_stack([Kabs, 0 * Kabs, 0 * Kabs]))
    pts = []
    for iK, K in enumerate(Kabs):
        ks = (K + np.arange(N) * 2 * np.pi / (N * A0) + np.pi / A0) % (2 * np.pi / A0) - np.pi / A0
        for b in range(E.shape[1]):
            c = np.zeros(N, complex)
            c[sites[name]] = C[iK][:, b]                  # zero on the empty site (noghost)
            W = np.array([ish.weights(c[:, None], np.array([k, 0, 0]), np.zeros(N, int),
                                     np.column_stack([t, 0 * t, 0 * t]), 1)[0] for k in ks])
            # share of the orbital on the vacancy site (Mulliken, ghost only)
            pts += [(k, E[iK, b] * HA - EF["perfect"], w, b) for k, w in zip(ks, W)]
    data[name] = np.array(pts)
    W = data[name][:, 2].reshape(len(Kabs), -1, N)
    print("%-8s weights: sum over k = 1 for every orbital: %s;  %d of %d orbitals have max W < 0.99"
          % (name, np.allclose(W.sum(2), 1), (W.max(2) < 0.99).sum(), W.shape[0] * W.shape[1]))

# where do the states near E_F live? Mulliken population per site at K = 0
for name in ("ghost", "noghost"):
    R = res[name]
    iG = int(np.argmin(abs(R["kpts"][:, 0])))
    C, S = R["C"][iG], R["S"][iG]
    pop = np.real(C.conj() * (S @ C))
    e = R["eps"][iG] * HA - EF["perfect"]
    print(name, "levels at K = 0 (eV rel. perfect E_F) and population per site:")
    for b in range(C.shape[1]):
        print("   %7.3f  " % e[b] + " ".join("%5.2f" % p for p in pop[:, b]))

np.savez(os.path.join(HERE, "data", "h_vacancy_8x.npz"),
         **{f"{k}_pts": v for k, v in data.items()}, **{f"{k}_E": res[k]["E"] for k in res},
         **{f"{k}_EF": EF[k] for k in EF})

# ------------------------------------------------------------------ figure
kz = np.pi / A0
kf = np.linspace(-0.5, 0.5, 241)
Ep = ish.bands(res["perfect"] | {"mf": ish.run(ish.chain("H", A0), [24, 1, 1], smearing=0.001)["mf"]},
              np.column_stack([2 * np.pi * kf / A0, 0 * kf, 0 * kf]))[0][:, 0] * HA - EF["perfect"]
fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, name, ttl in zip(axs, ("perfect", "ghost", "noghost"),
                         ("(a) perfect 8× cell", "(b) vacancy, ghost 1s on the empty site",
                          "(c) vacancy, no basis function there")):
    P = data[name]
    ax.plot(2 * np.pi * kf / A0, Ep, "-", color=MUTED, lw=1, zorder=1)
    s = P[:, 2] > 0.01
    ax.scatter(P[s, 0], P[s, 1], s=30 * P[s, 2], facecolor="none", edgecolor=ORANGE, lw=0.9, zorder=2)
    ax.axhline(0, color=MUTED, lw=0.7, ls=":")
    ax.set_xlim(-kz, kz); ax.set_xlabel("k (Å$^{-1}$)")
    ax.set_title(ttl, loc="left", fontsize=10, weight="bold", color=INK)
axs[0].set_ylabel("E − E$_F$(perfect) (eV)")
fig.savefig(os.path.join(OUT, "figV_h_vacancy.png"), bbox_inches="tight")
print("figure written")
