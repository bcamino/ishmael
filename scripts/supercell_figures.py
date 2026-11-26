"""Figures for Section 3.4 (the same orbital written by a supercell).

figF_cells_phases.png   (a) the primitive cell and the 2x, 3x, 4x supercells of the
                        H chain; (b) how the Bloch phase e^{ikR} of the primitive
                        cell splits into e^{iKL} (one per supercell) times the
                        phases carried by the supercell coefficients c_j.
(Fig. 1, the folded and unfolded bands, is made by pyscf_unfolding/paper_figures_sec35.py.)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from kaxis import frac_str

A0, HA2EV = 2.0, 27.211386
INK, MUTED, GRID, SHADE = "#1f1f1e", "#6b6a64", "#e4e3de", "#f1f0ec"
STYLE = {1: (INK, "o", "primitive"), 2: ("#2a78d6", "s", "2×"),
         3: ("#eb6834", "^", "3×"), 4: ("#1baf7a", "D", "4×")}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})


def arrow(ax, x, y, ph, length, color, lw=1.4):
    """Complex number length*ph drawn in its own small complex plane centred at (x, y):
    unit circle and Re/Im axes, equal aspect, so every arrow is drawn to the same scale."""
    c = ax.inset_axes([x - 0.75, y - 0.55, 1.5, 1.1], transform=ax.transData)
    t = np.linspace(0, 2 * np.pi, 120)
    c.plot(np.cos(t), np.sin(t), color=GRID, lw=0.9)
    c.plot([-1.25, 1.25], [0, 0], color=MUTED, lw=0.5)
    c.plot([0, 0], [-1.25, 1.25], color=MUTED, lw=0.5)
    z = length * ph
    c.annotate("", xy=(z.real, z.imag), xytext=(0, 0),
               arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=8,
                               shrinkA=0, shrinkB=0))
    c.set_xlim(-1.3, 1.3); c.set_ylim(-1.3, 1.3); c.set_aspect("equal"); c.axis("off")


# ===================================================================== Figure F
fig = plt.figure(figsize=(11, 9.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.22)
natom = 8
xs = np.arange(natom) * A0

# (a) cells
ax = fig.add_subplot(gs[0])
for row, N in enumerate((1, 2, 3, 4)):
    y = -row * 1.6
    col = STYLE[N][0]
    A = N * A0
    for l in range(int(np.ceil(natom / N)) + 1):
        x0 = l * A - A0 / 2
        if x0 > xs[-1] + A0 / 2:
            break
        ref = l == 0
        ax.add_patch(Rectangle((x0, y - 0.3), A, 0.6, fill=ref, fc=col if ref else "none",
                               alpha=0.15 if ref else 1, ec=col, lw=1.4 if ref else 0.8,
                               ls="-" if ref else "--"))
        if x0 + A / 2 < xs[-1] + 1:
            lab = "L = 0" if l == 0 else ("L = A" if l == 1 else f"L = {l}A")
            ax.text(x0 + A / 2, y + 0.36, lab, ha="center", fontsize=7, color=MUTED)
    for n, x in enumerate(xs):
        ax.plot(x, y, "o", ms=9, mfc="white", mec=INK, mew=1.2, zorder=5)
        if n < N and N > 1:
            ax.text(x, y - 0.5, f"j={n+1}\n$t_{n+1}$={n*A0:.0f} Å", ha="center", va="top",
                    fontsize=6.5, color=col)
    name = "primitive, a = 2 Å" if N == 1 else f"{N}× supercell, A = {N}a = {N*A0:.0f} Å"
    ax.text(-1.6, y, name, ha="right", va="center", fontsize=9, color=INK)
ax.set_xlim(-9.5, xs[-1] + 1.0)
ax.set_ylim(-5.6, 0.6)
ax.axis("off")
ax.set_title("(a) The cells used for the H chain: one atom every a = 2 Å; the reference "
             "cell is shaded, its periodic copies are dashed", loc="left", fontsize=10.5,
             weight="bold", color=INK)

# (b) phase split for the 2x cell
kf = 1 / 8                     # primitive fraction; theta = ka = 45 deg
th = 2 * np.pi * kf
N = 2
c2 = STYLE[2][0]
ax = fig.add_subplot(gs[1])
rows = [
    ("primitive cell\n" r"$a(k)\,e^{ikR}$, $R = na$", [np.exp(1j * th * n) for n in range(natom)], INK, 1.0),
    ("2× supercell: phase\non supercell vectors\n" r"$e^{iKL}$, $L = 0, A, 2A,\dots$",
     None, c2, 1.0),
    ("2× supercell: printed\ncoefficients (same in\nevery supercell)\n"
     r"$c_j(K) = a(k)\,e^{ikt_j}/\sqrt{2}$", [np.exp(1j * th * (n % N)) / np.sqrt(2) for n in range(natom)],
     c2, 1.0),
    ("product\n" r"$e^{iKL}\,c_j(K) = a(k)\,e^{ikR}/\sqrt{2}$",
     [np.exp(1j * th * n) / np.sqrt(2) for n in range(natom)], INK, 1.0),
]
for r, (lab, phs, col, _) in enumerate(rows):
    y = -r * 1.55
    ax.text(-1.6, y, lab, ha="right", va="center", fontsize=8.5, color=INK)
    for l in range(natom // N):
        x0 = l * N * A0 - A0 / 2
        if r > 0:
            ax.add_patch(Rectangle((x0, y - 0.68), N * A0, 1.36, fill=(l % 2 == 0), fc=SHADE,
                                   ec=GRID, lw=0.8))
    if r == 1:   # one arrow per supercell, drawn at its centre
        for l in range(natom // N):
            xc = l * N * A0 + A0 / 2
            arrow(ax, xc, y + 0.1, np.exp(1j * th * N * l), 1.0, col, lw=1.6)
            ax.text(xc, y - 0.62, f"{(np.degrees(th) * N * l) % 360:.0f}°", ha="center",
                    fontsize=7.5, color=col)
    else:
        for n, x in enumerate(xs):
            ph = phs[n]
            arrow(ax, x, y + 0.1, ph / abs(ph), abs(ph), col)
            ax.text(x, y - 0.62, f"{np.degrees(np.angle(ph)) % 360:.0f}°", ha="center",
                    fontsize=7.5, color=col)
ax.text(xs[-1] + 1.2, -1 * 1.55, "×", fontsize=16, color=INK, ha="center", va="center")
ax.text(xs[-1] + 1.2, -2.5 * 1.55, "=", fontsize=16, color=INK, ha="center", va="center")
ax.set_xlim(-9.5, xs[-1] + 1.6)
ax.set_ylim(-5.4, 1.0)
ax.axis("off")
ax.set_title(f"(b) One orbital, two bookkeepings: k = {th/A0:.3f} Å⁻¹ "
             f"({frac_str(kf)} of 2π/a, θ = ka = 45° per atom; K = k, i.e. "
             f"{frac_str(N*kf)} of 2π/A, 90° per supercell)",
             loc="left", fontsize=10.5, weight="bold", color=INK)
fig.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "figF_cells_phases.png"), bbox_inches="tight")
plt.close(fig)
