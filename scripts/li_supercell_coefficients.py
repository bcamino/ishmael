"""Coefficients of the Li chain in the 2x supercell, drawn as arrows (ESI, Li section).

Reads data/li_chain_2x_a3.0_nk12.npz (written by li_chain_figures.py) and takes the
orbitals at K = 1/12 of 2pi/A. For the lower sigma band (from piece 1 of the primitive
zone, k = K) and its folded partner (piece 2, k = K - pi/a) it draws, for every AO of
the two atoms, the coefficient as the code returns it and after removal of the cell phase
e^{-ik t_j}: every AO of atom 2 is turned by the same angle, and after the removal the
two atoms carry identical coefficients, the primitive a_mu(k)/sqrt2.

-> figures/figLi6_supercell_coefficients.png
"""
import os
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#cfcdc6"
GREEN = "#1baa7d"
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

A0 = 3.0                                    # primitive lattice parameter (Å)
HA = 27.211386
AO = ["1s", "2s", "2p$_x$"]                 # the AOs of a sigma band (2p_y, 2p_z are zero)

d = np.load(os.path.join(HERE, "data", "li_chain_2x_a3.0_nk12.npz"))
kf = d["kfrac"][:, 0]
iK = int(np.argmin(abs(kf - 1 / 12)))
K = d["kpts"][iK, 0]                        # 1/Å
C = d["C"][iK]
pr = np.load(os.path.join(HERE, "data", "li_chain_prim_a3.0_nk24.npz"))
iF = np.argmin(abs(pr["occ"][:, 1] - 1.0))
EF = pr["eps"][iF, 1] * HA                  # half-filled level, as in li_chain_figures.py
E = d["eps"][iK] * HA - EF                  # energies relative to E_F


def unfolded_k(c):
    """The candidate k (K or K - pi/a) for which atom 2 equals atom 1 after the phase."""
    best = None
    for k in (K, K - np.pi / A0):
        s = c[:5] + c[5:] * np.exp(-1j * k * A0)
        w = np.vdot(s, s).real / (2 * np.vdot(c, c).real)
        if best is None or w > best[1]:
            best = (k, w)
    return best


# the two sigma bands below the Fermi level region: largest 2s and largest 2p_x valence
val = [n for n in range(C.shape[1]) if abs(C[0, n]) < 0.5]          # skip the 1s core
sig = [n for n in val if abs(C[3, n]) + abs(C[4, n]) < 0.1]         # sigma: no 2p_y, 2p_z
bands = sorted(sig, key=lambda n: E[n])[:2]

fig, axs = plt.subplots(1, 2, figsize=(12.6, 3.9), gridspec_kw=dict(wspace=0.22))
for ax, n, tag in zip(axs, bands, "ab"):
    c = C[:, n].copy()
    mu0 = int(np.argmax(abs(c[:3])))
    c = c * np.exp(-1j * np.angle(c[mu0]))                  # largest AO of atom 1: real > 0
    k, w = unfolded_k(c)
    cs = c.copy(); cs[5:] = c[5:] * np.exp(-1j * k * A0)    # remove the cell phase, t_2 = a
    L = 0.36                                                # arrows show the phase only
    cols = [(0, c[:5]), (1, c[5:]), (2.6, cs[:5]), (3.6, cs[5:])]
    for x, cc in cols:
        for r, mu in enumerate(range(3)):
            y = -r
            z = L * cc[mu] / abs(cc[mu])
            ax.add_patch(plt.Circle((x, y), L, fill=False, color=GRID, lw=0.8))
            if abs(cc[mu]) > 1e-3:
                ax.annotate("", xy=(x + z.real, y + z.imag), xytext=(x, y), zorder=3,
                            arrowprops=dict(arrowstyle="-|>", lw=1.8, mutation_scale=11,
                                            color=GREEN if x < 2 else INK,
                                            shrinkA=0, shrinkB=0))
    for r, lab in enumerate(AO):
        ax.text(-0.6, -r, lab, ha="right", va="center", fontsize=10, color=INK)
        ax.text(4.3, -r, f"|c| = {abs(c[r]):.3f}", ha="left", va="center", fontsize=8.5,
                color=MUTED)
    for x, lab in ((0, "atom 1"), (1, "atom 2"), (2.6, "atom 1"), (3.6, "atom 2")):
        ax.text(x, 0.75, lab, ha="center", fontsize=8.5, color=MUTED)
    ax.text(0.5, 1.2, "coefficients $c_{\\mu j}$", ha="center", fontsize=10, color=INK)
    ax.text(3.1, 1.2, "$c_{\\mu j}\\,e^{-ikt_j}$", ha="center", fontsize=10, color=INK)
    turn = np.degrees(np.angle(c[6] / c[1])) if abs(c[1]) > 1e-3 else np.nan
    piece = "piece 1, k = K" if abs(k - K) < 1e-9 else "piece 2, k = K − π/a"
    ax.set_title(f"({tag}) lower σ band, {piece} = {k:+.3f} Å$^{{-1}}$\n"
                 f"E − E$_F$ = {E[n]:.2f} eV; atom 2 turned by {np.degrees(k * A0):+.0f}° "
                 f"on every AO; W = {w:.3f}",
                 loc="left", fontsize=9.5, weight="bold", color=INK)
    ax.set_xlim(-1.5, 5.6); ax.set_ylim(-2.5, 1.45)
    ax.set_aspect("equal"); ax.axis("off")
    print(f"band {n}: E = {E[n]:.3f} eV, k = {k:.4f} 1/Å, W = {w:.6f}, "
          f"|c| atom 1 = {np.round(abs(c[:3]), 4)}, "
          f"arg c(atom1) = {np.round(np.degrees(np.angle(c[:3])), 1)}")

fig.savefig(os.path.join(OUT, "figLi6_supercell_coefficients.png"), bbox_inches="tight",
            dpi=300)
print("K = %.4f 1/Å (%.4f of 2pi/A); figure written" % (K, kf[iK]))
