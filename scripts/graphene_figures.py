"""Graphene figures from data/graphene_a2.46.npz (run graphene_calc.py first).

figC_graphene_bands.png   (a) 3x3 bands on its own path, (b) unfolded onto the primitive
                          path (marker area = weight) over the primitive bands
figD_graphene_coeffs.png  p_z coefficients of one 3x3 pi orbital on the 18 atoms, as the
                          code writes them and after removing the cell phase e^{-ik.t_j}
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

HA = 27.211386
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})
D = np.load(os.path.join(HERE, "data", "graphene_a2.46.npz"))

# Fermi level: the half-occupied (Dirac) level of the primitive grid
occ, eps = D["P_occ"], D["P_eps"]
i = np.unravel_index(np.argmin(abs(occ - 1.0)), occ.shape)
EF = eps[i]
print("E_F (Dirac point) = %.4f eV; occupation there %.3f" % (EF, occ[i]))
print("E per primitive cell: prim %.8f, 3x3/9 %.8f, diff %.1e Ha"
      % (D["EprimSCF"], D["EscSCF"] / 9, D["EscSCF"] / 9 - D["EprimSCF"]))


def xpath(k):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))]


def corners(frac):
    """Indices of the high-symmetry points (where the path changes direction)."""
    d = np.diff(frac, axis=0)
    idx = [0]
    for j in range(1, len(d)):
        if not np.allclose(d[j], d[j - 1], atol=1e-9):
            idx.append(j)
    return idx + [len(frac) - 1]


def path_axes(ax, x, idx, labels, fracs):
    for j in idx:
        ax.axvline(x[j], color=GRID, lw=0.8, zorder=0)
    ax.set_xlim(0, x[-1])
    ax.set_xticks(x[idx]); ax.set_xticklabels([f"{x[j]:.2f}" for j in idx], fontsize=8)
    ax.set_xlabel("distance along path (Å⁻¹)")
    s = ax.secondary_xaxis("top"); s.set_xticks(x[idx])
    s.set_xticklabels([f"{l}\n{f}" for l, f in zip(labels, fracs)], fontsize=7)
    s.tick_params(colors=INK, length=0)


fr_lab = ["(0, 0)", "(1/2, 0)", "(1/3, 1/3)", "(0, 0)"]
YL = (-22, 26.5)   # all valence and conduction bands; the C 1s (-263 eV) are left out
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1, 1.6], wspace=0.2))
ax = axs[0]
xs = xpath(D["ks"]); idx = corners(D["sf"])
for n in range(D["Es"].shape[1]):
    ax.plot(xs, D["Es"][:, n] - EF, "-", color=BLUE, lw=1.0)
path_axes(ax, xs, idx, ["Γ", "M′", "K′", "Γ"], fr_lab)
ax.set_ylim(*YL); ax.set_ylabel("E − E$_F$ (eV)"); ax.axhline(0, color=MUTED, lw=0.7, ls=":")
ax.set_title("(a) 3×3 supercell, own zone", loc="left", fontsize=10.5, weight="bold", color=INK, pad=34)

ax = axs[1]
xp = xpath(D["kp"]); idx = corners(D["pf"])
for n in range(D["Ep"].shape[1]):
    ax.plot(xp, D["Ep"][:, n] - EF, "-", color=MUTED, lw=1.0, zorder=1)
xu = xpath(D["ku"])
X = np.repeat(xu[:, None], D["Eu"].shape[1], 1)
sel = D["Wu"] > 0.02
ax.scatter(X[sel], D["Eu"][sel] - EF, s=26 * D["Wu"][sel], facecolor="none", edgecolor=ORANGE,
           lw=1.0, zorder=2)
path_axes(ax, xp, idx, ["Γ", "M", "K", "Γ"], fr_lab)
ax.set_ylim(*YL); ax.tick_params(labelleft=False); ax.axhline(0, color=MUTED, lw=0.7, ls=":")
ax.plot([], [], "-", color=MUTED, label="primitive cell")
ax.scatter([], [], s=26, facecolor="none", edgecolor=ORANGE, label="3×3 supercell, unfolded (area ∝ W)")
ax.legend(loc="upper center", fontsize=8, ncol=2, bbox_to_anchor=(0.5, -0.14))
ax.set_title("(b) Unfolded onto the primitive zone", loc="left", fontsize=10.5, weight="bold",
             color=INK, pad=34)
fig.savefig(os.path.join(OUT, "figC_graphene_bands.png"), bbox_inches="tight"); plt.close(fig)

# checks for the text
W = D["Wu"]
print("unfolded weights: %d orbitals with W > 0.999, %d with 1e-3 < W < 0.999 (of %d)"
      % ((W > 0.999).sum(), ((W > 1e-3) & (W < 0.999)).sum(), W.size))
dE = []
for j in range(len(xu)):
    for b in np.where(W[j] > 0.5)[0]:
        dE.append(abs(D["Epu"][j] - D["Eu"][j, b]).min())
print("max |E_unfolded - E_prim| = %.2e eV" % max(dE))
iG = int(np.argmin(np.linalg.norm(D["S_kfrac"], axis=1)))
near = D["S_eps"][iG][abs(D["S_eps"][iG] - EF) < 0.05]
print("3x3 Gamma levels within 50 meV of E_F:", np.round(near - EF, 5))

# ------------------------------------------------------------------ coefficients
prim = ish.graphene()
sc = ish.supercell(prim, [3, 3, 1])
lab = prim.ao_labels()
PZ = [j for j, l in enumerate(lab) if l.split()[-1] == "2pz"]      # pz of atoms A, B
prim_ao, trans = ish.ao_map(prim, sc)
res = dict(cell=sc, kpts=D["S_kpts"], eps=D["S_eps"] / HA, C=D["S_C"])
U = ish.unfold(prim, res)
best = None
for iK, u in enumerate(U):
    if np.allclose(u["K"], 0):
        continue
    C = u["C"]
    for b in range(C.shape[1]):
        pz = np.isin(prim_ao, PZ)
        w = np.sum(abs(C[pz, b]) ** 2) / np.sum(abs(C[:, b]) ** 2)
        if w > 0.99 and u["W"][:, b].max() > 0.999 and u["E"][b] * HA < EF:
            score = np.linalg.norm(u["K"])
            if best is None or score > best[0]:
                best = (score, iK, b, int(u["W"][:, b].argmax()))
_, iK, b, m = best
u = U[iK]; k = u["k"][m]
pzidx = np.where(np.isin(prim_ao, PZ))[0]
c = u["C"][pzidx, b]
sub = np.array([PZ.index(prim_ao[j]) for j in pzidx])
tj = trans[pzidx]
ao_atom = np.searchsorted(sc.aoslice_by_atom()[:, 2], pzidx, side="right") - 1
pos = sc.atom_coords()[ao_atom] * 0.52917721092
stripped = c * np.exp(-1j * tj @ k)
Bp = 2 * np.pi * np.linalg.inv(prim.lattice_vectors() * 0.52917721092).T
kf = k @ np.linalg.inv(Bp)
print("coeff figure: K = %s (3x3 frac), band %d, E - E_F = %.3f eV, k = %.3f 1/Å, prim frac (%.4f, %.4f)"
      % (np.round(D["S_kfrac"][iK][:2], 3), b, u["E"][b] * HA - EF, np.linalg.norm(k), kf[0], kf[1]))
for s in (0, 1):
    v = stripped[sub == s]
    print("  sublattice %s: |a| %.4f-%.4f, phase spread %.4f deg" %
          ("AB"[s], abs(v).min(), abs(v).max(), np.degrees(np.ptp(np.angle(v * np.conj(v[0]))))))
dphi = np.degrees(np.angle(stripped[sub == 1][0] / stripped[sub == 0][0]))
print("  B relative to A: %.2f deg" % dphi)

A = sc.lattice_vectors() * 0.52917721092
fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw=dict(wspace=0.05))
ref = stripped[np.argmin(np.linalg.norm(pos, axis=1))]
glob = np.conj(ref) / abs(ref)
ttls = ("(a) p$_z$ coefficients as the code writes them",
        r"(b) after multiplying by $e^{-i\mathbf{k}\cdot\mathbf{t}_j}$ (cell phase)")
for ax, vals, ttl in zip(axs, (c * glob, stripped * glob), ttls):
    for p in range(len(pos)):
        for q in range(p + 1, len(pos)):
            if abs(np.linalg.norm(pos[p] - pos[q]) - 1.42) < 0.05:
                ax.plot(*zip(pos[p][:2], pos[q][:2]), color=GRID, lw=2, zorder=0)
    cn = np.array([[0, 0, 0], A[0], A[0] + A[1], A[1], [0, 0, 0]])
    ax.plot(cn[:, 0], cn[:, 1], ":", color=MUTED, lw=0.8)
    f = 1.1 / abs(vals).max()
    for p, v, s in zip(pos, vals, sub):
        col = BLUE if s == 0 else ORANGE
        ax.plot(*p[:2], "o", ms=4, color=col)
        ax.annotate("", xy=(p[0] + f * v.real, p[1] + f * v.imag), xytext=p[:2],
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, mutation_scale=9))
    allx = np.r_[pos[:, 0], cn[:, 0]]; ally = np.r_[pos[:, 1], cn[:, 1]]
    ax.set_xlim(allx.min() - 1.3, allx.max() + 1.3); ax.set_ylim(ally.min() - 1.3, ally.max() + 1.3)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(ttl, loc="left", fontsize=10.5, weight="bold", color=INK)
axs[1].plot([], [], "o", color=BLUE, label="sublattice A")
axs[1].plot([], [], "o", color=ORANGE, label="sublattice B")
axs[1].legend(loc="lower right", fontsize=8, bbox_to_anchor=(1.12, -0.02))
fig.savefig(os.path.join(OUT, "figD_graphene_coeffs.png"), bbox_inches="tight"); plt.close(fig)
print("figures written")
