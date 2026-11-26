"""Graphene vacancy figures. Needs data/graphene_a2.46.npz (graphene_calc.py),
data/graphene_vacancy_3x3.npz (graphene_vacancy.py) and data/graphene_vacancy_states.npz
(graphene_vacancy_states.py).

figV_graphene_vacancy.png  2x2: folded bands (supercell path, top) and unfolded bands
                           (primitive path, bottom) for the perfect 3x3 cell (left) and the
                           cell with one vacancy (right). Colour: share of each orbital on
                           the three C atoms next to the vacancy; unfolded marker area: W.
figV2_vacancy_states.png   the Gamma orbitals near E_F that the vacancy introduces, as
                           |psi|^2 in the plane of the sheet (sigma) and 0.7 Å above it (pi)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})
CMAP = LinearSegmentedColormap.from_list("bulk_to_vac", ["#2a78d6", "#9aa7b8", "#eb6834", "#b3200e"])
NORM = Normalize(0, 0.8)
P = np.load(os.path.join(HERE, "data", "graphene_a2.46.npz"))
V = np.load(os.path.join(HERE, "data", "graphene_vacancy_3x3.npz"))
S = np.load(os.path.join(HERE, "data", "graphene_vacancy_states.npz"))
occ, eps = P["P_occ"], P["P_eps"]
EFp = eps[np.unravel_index(np.argmin(abs(occ - 1.0)), occ.shape)]
EFv = float(S["EF"])


def xpath(k):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))]


YL = (-22, 12)
fig, axs = plt.subplots(2, 2, figsize=(11, 9.0), sharey=True,
                        gridspec_kw=dict(wspace=0.08, hspace=0.32))
# ---- folded, own supercell path
xs = xpath(P["ks"]); cs = [0, 20, 30, 54]
ax = axs[0, 0]
for n in range(P["Es"].shape[1]):
    ax.plot(xs, P["Es"][:, n] - EFp, "-", color=CMAP(0.0), lw=0.9)
ax.set_title("(a) perfect 3×3 supercell: folded", loc="left", fontsize=10.5, weight="bold", color=INK)
ax = axs[0, 1]
xv = xpath(S["ks"])
X = np.repeat(xv[:, None], S["Es"].shape[1], 1)
o = np.argsort(S["Sh_s"].ravel())                    # vacancy states drawn on top
ax.scatter(X.ravel()[o], (S["Es"] - EFv).ravel()[o], c=S["Sh_s"].ravel()[o], cmap=CMAP, norm=NORM,
           s=5, lw=0)
ax.set_title("(b) with one vacancy: folded", loc="left", fontsize=10.5, weight="bold", color=INK)
for ax, x in ((axs[0, 0], xs), (axs[0, 1], xv)):
    ax.set_xlim(0, x[-1]); ax.set_xticks(x[cs]); ax.set_xticklabels(["Γ", "M′", "K′", "Γ"])
# ---- unfolded, primitive path
xu = xpath(P["ku"]); cu = [0, 30, 45, 80]; xp = xpath(P["kp"])
for ax, E, W, EF, sh, ttl in ((axs[1, 0], P["Eu"], P["Wu"], EFp, None, "(c) perfect: unfolded"),
                             (axs[1, 1], V["Eu"], V["Wu"], EFv, S["Sh_u"], "(d) with one vacancy: unfolded")):
    for n in range(P["Ep"].shape[1]):
        ax.plot(xp, P["Ep"][:, n] - EFp, "-", color=GRID, lw=1.2, zorder=0)
    Xu = np.repeat(xu[:, None], E.shape[1], 1)
    m = W > 0.02
    col = np.zeros(E.shape) if sh is None else sh
    o = np.argsort(col[m])
    ax.scatter(Xu[m][o], (E - EF)[m][o], s=30 * W[m][o], c=col[m][o], cmap=CMAP, norm=NORM,
               lw=0, zorder=2)
    ax.set_xlim(0, xu[-1]); ax.set_xticks(xu[cu]); ax.set_xticklabels(["Γ", "M", "K", "Γ"])
    ax.set_title(ttl, loc="left", fontsize=10.5, weight="bold", color=INK)
for ax in axs.ravel():
    ax.set_ylim(*YL); ax.axhline(0, color=MUTED, lw=0.7, ls=":")
    for t in ax.get_xticks():
        ax.axvline(t, color=GRID, lw=0.8, zorder=0)
axs[0, 0].set_ylabel("E − E$_F$ (eV)"); axs[1, 0].set_ylabel("E − E$_F$ (eV)")
cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axs, shrink=0.6, pad=0.02)
cb.set_label("share of the orbital on the 3 C atoms next to the vacancy")
fig.savefig(os.path.join(OUT, "figV_graphene_vacancy.png"), bbox_inches="tight"); plt.close(fig)

# ---- vacancy states at Gamma in real space
eG, shG = S["eG"], S["shG"]
groups = []                                          # degenerate sets (within 5 meV)
for i, e in enumerate(eG):
    if groups and abs(e - eG[groups[-1][0]]) < 5e-3:
        groups[-1].append(i)
    else:
        groups.append([i])
u, ctr, pos = S["u"], S["ctr"], S["pos"]
A = S["A"]
imgs = np.array([p + i * A[0] + j * A[1] for p in pos for i in (-1, 0, 1) for j in (-1, 0, 1)])
near = np.all(abs(imgs[:, :2] - ctr[:2]) < u[-1], axis=1)
imgs = imgs[near]
fig, axs = plt.subplots(2, len(groups), figsize=(3.3 * len(groups), 6.6))
for c, g in enumerate(groups):
    for r, (mp, lab) in enumerate(((S["map0"], "in the plane (σ)"), (S["map7"], "0.7 Å above (π)"))):
        ax = axs[r, c]
        rho = sum(abs(mp[i]) ** 2 for i in g)
        vmax = max(sum(abs(S["map0"][i]) ** 2 for i in g).max(), sum(abs(S["map7"][i]) ** 2 for i in g).max())
        ax.imshow(rho, origin="lower", extent=[u[0], u[-1], u[0], u[-1]], cmap="Oranges",
                  vmin=0, vmax=vmax)
        ax.plot(imgs[:, 0] - ctr[0], imgs[:, 1] - ctr[1], "o", ms=3, color=INK, alpha=0.6)
        for i_ in (-1, 0, 1):                       # the vacancy and its periodic images
            for j_ in (-1, 0, 1):
                v = i_ * A[0] + j_ * A[1]
                if abs(v[0]) < u[-1] and abs(v[1]) < u[-1]:
                    ax.plot(v[0], v[1], "x", ms=8, color="#2a78d6", mew=2)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title("E − E$_F$ = %+.2f eV%s\n%.0f%% on the 3 neighbours"
                         % (eG[g[0]], " (×%d)" % len(g) if len(g) > 1 else "",
                            100 * np.mean(shG[g])), fontsize=9.5, color=INK)
        if c == 0:
            ax.set_ylabel(lab, fontsize=9.5, color=INK)
fig.suptitle("Orbitals at Γ near the Fermi level, |ψ|² summed over degenerate sets (×: the vacancy and its periodic images)",
             fontsize=10.5, weight="bold", color=INK, y=1.0)
fig.savefig(os.path.join(OUT, "figV2_vacancy_states.png"), bbox_inches="tight"); plt.close(fig)
print("figures written; Gamma levels:", [(round(eG[g[0]], 3), len(g), round(float(np.mean(shG[g])), 2)) for g in groups])
