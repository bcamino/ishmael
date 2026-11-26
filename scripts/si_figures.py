"""Silicon band figure from data/si_<basis>_n<n>.npz (run si_calc.py first).

figE_si_bands.png  (a) conventional cubic cell on its own path, (b) unfolded onto the
                   primitive fcc path (marker area = weight) over the primitive bands
Usage: python si_figures.py [basis] [n]
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})
basis = sys.argv[1] if len(sys.argv) > 1 else "sto-3g"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2
D = np.load(os.path.join(HERE, "data", f"si_{basis}_n{n}.npz"))
V = float(D["vbm"])
print("E per primitive cell: prim %.8f, conv/4 %.8f, diff %.1e Ha" % (D["EP"], D["EC"] / 4, D["EC"] / 4 - D["EP"]))


def xpath(k):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))]


def corners(k):
    d = np.diff(k, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
    return [0] + [j for j in range(1, len(d)) if not np.allclose(d[j], d[j - 1], atol=1e-8)] + [len(k) - 1]


def path_axes(ax, x, idx, labels, fracs):
    for j in idx:
        ax.axvline(x[j], color=GRID, lw=0.8, zorder=0)
    ax.set_xlim(0, x[-1])
    ax.set_xticks(x[idx]); ax.set_xticklabels([f"{x[j]:.2f}" for j in idx], fontsize=8)
    ax.set_xlabel("distance along path (Å⁻¹)")
    s = ax.secondary_xaxis("top"); s.set_xticks(x[idx])
    s.set_xticklabels([f"{l}\n{f}" for l, f in zip(labels, fracs)], fontsize=6.5)
    s.tick_params(colors=INK, length=0)
    return s


YL = (-14, 10)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1, 1.6], wspace=0.22))
ax = axs[0]
x = xpath(D["cpth"]); idx = corners(D["cpth"])
for b in range(D["Ec"].shape[1]):
    ax.plot(x, D["Ec"][:, b] - V, "-", color=BLUE, lw=1.0)
path_axes(ax, x, idx, ["Γ", "X′", "M′", "Γ", "R′"],
          ["(0,0,0)", "(1/2,0,0)", "(1/2,1/2,0)", "(0,0,0)", "(1/2,1/2,1/2)"])
ax.set_ylim(*YL); ax.set_ylabel("E − E$_F$ (eV)"); ax.axhline(0, color=MUTED, lw=0.7, ls=":")
ax.set_title("(a) Cubic cell (8 Si), own zone", loc="left", fontsize=10.5, weight="bold",
             color=INK, pad=34)

ax = axs[1]
x = xpath(D["pth"]); idx = corners(D["pth"])
for b in range(D["Ep"].shape[1]):
    ax.plot(x, D["Ep"][:, b] - V, "-", color=MUTED, lw=1.0, zorder=1)
xu = xpath(D["upth"])
X = np.repeat(xu[:, None], D["Eu"].shape[1], 1)
sel = D["Wu"] > 0.02
ax.scatter(X[sel], D["Eu"][sel] - V, s=26 * D["Wu"][sel], facecolor="none", edgecolor=ORANGE, lw=1.0, zorder=2)
# fractions in the primitive reciprocal vectors b_i (PySCF fcc cell: a_i = a/2 (0,1,1), ...)
sec = path_axes(ax, x, idx, ["L", "Γ", "X", "W", "K", "Γ"],
          ["(1/2,1/2,1/2)", "(0,0,0)", "(0,1/2,1/2)", "(1/4,1/2,3/4)", "(3/8,3/8,3/4)", "(0,0,0)"])
tl = sec.get_xticklabels(); tl[4].set_ha("left")   # W and K are close
ax.set_ylim(*YL); ax.tick_params(labelleft=False); ax.axhline(0, color=MUTED, lw=0.7, ls=":")
ax.plot([], [], "-", color=MUTED, label="primitive fcc cell")
ax.scatter([], [], s=26, facecolor="none", edgecolor=ORANGE, label="cubic cell, unfolded (area ∝ W)")
ax.legend(loc="upper center", fontsize=8, ncol=2, bbox_to_anchor=(0.5, -0.14))
ax.set_title("(b) Unfolded onto the primitive fcc zone", loc="left", fontsize=10.5, weight="bold",
             color=INK, pad=34)
fig.savefig(os.path.join(OUT, "figE_si_bands.png"), bbox_inches="tight"); plt.close(fig)

W = D["Wu"]
print("weights: %d > 0.999, %d between 1e-3 and 0.999 (of %d)" % ((W > 0.999).sum(), ((W > 1e-3) & (W < 0.999)).sum(), W.size))
dE = [abs(D["Epu"][j] - D["Eu"][j, b]).min() for j in range(len(xu)) for b in np.where(W[j] > 0.5)[0]]
print("max |E_unfolded - E_prim| = %.2e eV" % max(dE))
g = D["convGamma"] - V
print("conv Gamma levels (eV rel. VBM), valence:", np.round(g[int(D["nocc"]) * 4 - 16:int(D["nocc"]) * 4], 3))
