"""The problem unfolding solves (H chain, a = 2.0 Å, PBE/STO-3G, smearing 0.001 Ha):
the same chain computed in the primitive cell and in the 2x supercell gives the same
energy, but two different-looking band structures.

(a) primitive cell: one band over -pi/a < k <= pi/a
(b) 2x supercell: two bands over -pi/2a < K <= pi/2a
Same energy axis and the same k scale in 1/Å.  -> ../figures/figP_problem_2x.png
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

A0, HA = 2.0, 27.211386
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID, SHADE = "#1f1f1e", "#6b6a64", "#e4e3de", "#f1f0ec"
BLUE = "#2a78d6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})

prim = ish.chain("H", A0)
P = ish.run(prim, [24, 1, 1], smearing=0.001)
S = ish.run(ish.supercell(prim, [2, 1, 1]), [12, 1, 1], smearing=0.001)
occ = np.array(P["mf"].mo_occ)[:, 0]
EF = P["eps"][np.argmin(abs(occ - 1.0)), 0] * HA
print("E per atom: primitive %.8f Ha, 2x %.8f Ha, difference %.1e Ha"
      % (P["E"], S["E"] / 2, S["E"] / 2 - P["E"]))

kz = np.pi / A0
k = np.linspace(-kz, kz, 241)
Ep = ish.bands(P, np.column_stack([k, 0 * k, 0 * k]))[0][:, 0] * HA - EF
K = np.linspace(-kz, kz, 241)                 # beyond the 2x zone: the bands repeat
Es = ish.bands(S, np.column_stack([K, 0 * K, 0 * K]))[0] * HA - EF
inside = abs(K) <= kz / 2 + 1e-9
print("2x bands span %.3f .. %.3f eV; primitive %.3f .. %.3f eV"
      % (Es[inside].min(), Es[inside].max(), Ep.min(), Ep.max()))

fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, gridspec_kw=dict(wspace=0.16))
ax = axs[0]
ax.plot(k, Ep, "-", color=INK, lw=2)
ax.set_title("(a) Primitive cell, 1 atom: one band", loc="left", fontsize=10.5,
             weight="bold", color=INK, pad=28)
ax.set_ylabel("E − E$_F$ (eV)")
ax = axs[1]
for sgn in (-1, 1):
    ax.axvspan(sgn * kz / 2, sgn * kz, color=SHADE, lw=0)
    ax.text(sgn * 0.72 * kz, Ep.max() + 0.05, "outside the 2×\nBrillouin zone", ha="center",
            va="top", fontsize=7.5, color=MUTED, zorder=5,
            bbox=dict(fc=SHADE, ec="none", pad=1.5))
for n in range(Es.shape[1]):
    ax.plot(K[inside], Es[inside, n], "-", color=BLUE, lw=2)
    for sgn in (-1, 1):
        out = (sgn * K >= kz / 2 - 1e-9)
        ax.plot(K[out], Es[out, n], "-", color=BLUE, lw=1.4, alpha=0.55)
ax.set_title("(b) 2× supercell, 2 atoms: two bands", loc="left", fontsize=10.5,
             weight="bold", color=INK, pad=28)
for ax, edge, A in zip(axs, (kz, kz / 2), (A0, 2 * A0)):
    ax.axhline(0, color=MUTED, lw=0.7, ls=":")
    for x in (-edge, edge):
        ax.axvline(x, color=GRID, lw=0.9, ls="--")
    ax.set_xlim(-kz * 1.02, kz * 1.02)
    ticks = [-kz, -kz / 2, 0, kz / 2, kz]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.3f}".replace("-", "−") if t else "0" for t in ticks], fontsize=8.5)
    ax.set_xlabel("k (Å$^{-1}$)")
    top = ax.secondary_xaxis("top")
    top.set_xticks(ticks)
    fr = {1: "1/2", 0.5: "1/4"} if A == A0 else {1: "1", 0.5: "1/2"}
    lab = []
    for t in ticks:
        f = t / kz
        lab.append("0" if f == 0 else ("−" if f < 0 else "") + fr[abs(f)])
    top.set_xticklabels(lab, fontsize=8.5)
    top.set_xlabel("fraction of 2π/a" if A == A0 else "fraction of 2π/2a (2× cell)",
                   fontsize=8.5, color=MUTED)
    top.tick_params(colors=MUTED)
fig.savefig(os.path.join(OUT, "figP_problem_2x.png"), bbox_inches="tight")
print("figure written")
