"""SI figure: what each factor of a contracted Gaussian AO does (Eq. ao).

figS_gaussian_orbitals.png
  top row   : angular part x^l y^m z^n (pure combinations for d and f) times one
              Gaussian, as maps in a plane through the nucleus; dashed = nodal lines
  bottom row: (g) the exponent alpha sets the radial extent; (h) contraction: three
              Gaussians fitted to a Slater 1s (H STO-3G).
"""
import os
import numpy as np
import matplotlib.pyplot as plt

BOHR = 0.529177
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE, GREEN, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#8a52c9"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})

fig = plt.figure(figsize=(13.5, 8.0))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.05], hspace=0.5, wspace=0.42)

L = 2.2                                   # Å, half-width of the maps
u = np.linspace(-L, L, 301)
U, V = np.meshgrid(u, u)
alpha = 1.0 / BOHR ** 2 * 0.5             # one Gaussian, alpha = 0.5 bohr^-2 (in Å^-2)
G = np.exp(-alpha * (U ** 2 + V ** 2))
maps = [("s", "", "xy", np.ones_like(U), "l+m+n = 0\nno angular node"),
        ("p$_x$", "$x$", "xy", U, "1: one nodal plane"),
        ("d$_{xy}$", "$xy$", "xy", U * V, "2: two nodal planes"),
        ("d$_{x^2-y^2}$", "$(x^2-y^2)$", "xy", U ** 2 - V ** 2, "2: nodes along\nthe diagonals"),
        ("d$_{z^2}$", "$(2z^2-x^2-y^2)$", "xz", 2 * V ** 2 - U ** 2, "2: two nodal cones\n(xz plane shown)"),
        ("f$_{x(x^2-3y^2)}$", "$(x^3-3xy^2)$", "xy", U ** 3 - 3 * U * V ** 2, "3: three nodal planes")]
for i, (name, poly, plane, P, note) in enumerate(maps):
    ax = fig.add_subplot(gs[0, i])
    Z = P * G
    Z = Z / abs(Z).max()
    ax.pcolormesh(U, V, Z, cmap="RdBu_r", vmin=-1, vmax=1, shading="auto")
    if i > 0:
        ax.contour(U, V, P, levels=[0], colors=INK, linewidths=0.8, linestyles="--")
    ax.contour(U, V, Z, levels=[-0.5, -0.1, 0.1, 0.5], colors=INK, linewidths=0.4, alpha=0.5)
    ax.plot(0, 0, "o", ms=3, color=INK)
    ax.set_aspect("equal")
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
    ax.tick_params(labelsize=7)
    ax.set_xlabel(f"{plane[0]} (Å)", fontsize=8, labelpad=1)
    if i == 0:
        ax.set_ylabel(f"{plane[1]} (Å)", fontsize=8)
    ax.set_title(f"{name}:  {poly}" + r"$\,e^{-\alpha r^2}$", fontsize=9, color=INK)
    ax.text(0.5, -0.36, note, transform=ax.transAxes, ha="center", va="top", fontsize=7.5,
            color=MUTED)
fig.text(0.07, 0.95, "(a)–(f) The polynomial x$^l$y$^m$z$^n$ sets the shape and the nodes "
         "(one Gaussian, α = 0.5 bohr$^{-2}$; red > 0, blue < 0, dashed: nodal lines, "
         "dot: nucleus)", fontsize=10, weight="bold", color=INK)

r = np.linspace(0, 3.0, 600)              # Å
rb = r / BOHR
# (g) exponent
ax = fig.add_subplot(gs[1, 0:3])
for a, col in ((5.0, BLUE), (1.0, ORANGE), (0.2, GREEN)):
    g = (2 * a / np.pi) ** 0.75 * np.exp(-a * rb ** 2)
    ax.plot(r, g / g.max(), "-", color=col, lw=1.8, label=f"α = {a:g} bohr$^{{-2}}$")
ax.set_xlabel("distance from the nucleus r (Å)")
ax.set_ylabel("e$^{-αr^2}$ (scaled to 1)")
ax.legend(fontsize=8)
ax.set_title("(g) The exponent α sets the size:\nlarge α compact, small α diffuse",
             loc="left", fontsize=9.5, weight="bold", color=INK)

# (h) contraction: H STO-3G vs Slater 1s, zeta = 1.24
ax = fig.add_subplot(gs[1, 3:6])
ALPHA = np.array([3.42525091, 0.62391373, 0.16885540])
D = np.array([0.15432897, 0.53532814, 0.44463454])
NRM = (2 * ALPHA / np.pi) ** 0.75
prims = [d * n * np.exp(-a * rb ** 2) for a, d, n in zip(ALPHA, D, NRM)]
for p, a, col in zip(prims, ALPHA, ("#9aa0a6", "#6f8fb8", "#2a78d6")):
    ax.plot(r, p, "-", color=col, lw=1.0, label=f"d$_i$N$_i$e$^{{-α_i r^2}}$, α$_i$ = {a:.3g}")
ax.plot(r, sum(prims), "-", color=INK, lw=2.0, label="contracted 1s (sum)")
zeta = 1.24
ax.plot(r, np.sqrt(zeta ** 3 / np.pi) * np.exp(-zeta * rb), ":", color=ORANGE, lw=1.8,
        label="Slater 1s, ζ = 1.24 (target):\ncusp at r = 0 not reproduced")
ax.set_xlim(0, 3.0)
ax.set_xlabel("r (Å)")
ax.set_ylabel("χ (bohr$^{-3/2}$)")
ax.legend(fontsize=7.5)
ax.set_title("(h) The coefficients d$_i$ add three Gaussians\ninto one AO (H STO-3G 1s)", loc="left", fontsize=9.5, weight="bold", color=INK)

fig.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "figS_gaussian_orbitals.png"), bbox_inches="tight")
print("saved")
