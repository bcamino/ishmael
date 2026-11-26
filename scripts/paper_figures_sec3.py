"""Figures for Sections 3.1-3.3 of the paper: the H chain (a = 2.0 Å, STO-3G).

figA_ao_to_bloch.png    (a) H 1s STO-3G and its Gaussians, (b) overlaps with neighbours,
                        (c) a copy of the 1s orbital on every atom
figA2_bloch.png         Bloch function phi^k(x) at k = 0, 1/8, 1/4, 1/2 of 2pi/a, with the
                        phase arrows e^{ikR} and the next-atom rotation
figH_bloch_surface.png  Re phi^k(x) for all k: 3D surface and top view
Basis and overlaps from PySCF; written to ../figures/ (the paper's graphics path).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from pyscf import gto

A0 = 2.0                                # Å
BOHR = 0.52917721092
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE = "#2a78d6", "#eb6834"
PRIMS = ("#9aa0a6", "#6f8fb8", "#2a78d6")
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})

bas = gto.basis.load("sto-3g", "H")[0][1:]
ALPHA = np.array([p[0] for p in bas])            # bohr^-2
DCOEF = np.array([p[1] for p in bas])
NORM = (2 * ALPHA / np.pi) ** 0.75


def prim_gauss(x, i):
    return DCOEF[i] * NORM[i] * np.exp(-ALPHA[i] * (np.asarray(x) / BOHR) ** 2)


def ao(x):
    return sum(prim_gauss(x, i) for i in range(3))


def overlap(R):
    if R == 0:
        return 1.0
    m = gto.M(atom=f"H 0 0 0; H {R} 0 0", basis="sto-3g", unit="A", spin=0, verbose=0)
    return m.intor("int1e_ovlp")[0, 1]


def frac_str(f):
    from fractions import Fraction
    fr = Fraction(f).limit_denominator(48)
    return "0" if fr == 0 else f"{fr.numerator}/{fr.denominator}"


def bloch(x, k, nmin=-6, nmax=14):
    return sum(np.exp(1j * k * n * A0) * ao(x - n * A0) for n in range(nmin, nmax))


def g_factor(k):
    """Bloch function at a nucleus divided by e^{ikR}: sum_j chi(ja) cos(kja) / chi(0)."""
    return sum(ao(j * A0) * np.cos(k * j * A0) for j in range(-8, 9)) / ao(0)


# ===================================================================== Figure A
fig = plt.figure(figsize=(11, 6.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.75], hspace=0.45, wspace=0.25)
ax = fig.add_subplot(gs[0, 0])
r = np.linspace(0, 3.0, 600)
for i in range(3):
    ax.plot(r, prim_gauss(r, i), "-", color=PRIMS[i], lw=1.2,
            label=f"d={DCOEF[i]:.3f}, α={ALPHA[i]:.3f}")
ax.plot(r, ao(r), "-", color=INK, lw=2.2, label="contracted 1s")
ax.axvline(A0 / 2, color=MUTED, ls=":", lw=0.8)
ax.axvline(A0, color=MUTED, ls=":", lw=0.8)
ax.text(A0 / 2 + 0.03, ao(0) * 0.30, "a/2", color=MUTED, fontsize=8)
ax.text(A0 + 0.03, ao(0) * 0.30, "a (next\natom)", color=MUTED, fontsize=8)
ax.set_xlabel("r (Å)")
ax.set_ylabel("χ$_{1s}$(r)  (bohr$^{-3/2}$)")
ax.legend(fontsize=7.5, loc="upper right")
ax.set_title("(a) H 1s, STO-3G: 3 Gaussians", loc="left", fontsize=10.5, weight="bold",
             color=INK)

ax = fig.add_subplot(gs[0, 1])
Rs = np.arange(0, 5) * A0
Ss = [overlap(R) for R in Rs]
ax.bar(range(5), Ss, color=[INK] + [BLUE] * 4, width=0.55)
for i, s in enumerate(Ss):
    ax.text(i, s * 1.6, f"{s:.2g}" if i else "1", ha="center", fontsize=8, color=INK)
ax.set_yscale("log")
ax.set_ylim(1e-10, 5)
ax.set_xticks(range(5), [f"{R:g} Å\n(R = {i}a)" for i, R in enumerate(Rs)], fontsize=8)
ax.set_ylabel("S(R) = ⟨χ$_{1s}$(x)|χ$_{1s}$(x − R)⟩")
ax.set_title("(b) Overlap with neighbours", loc="left", fontsize=10.5, weight="bold",
             color=INK)

ax = fig.add_subplot(gs[1, :])
x = np.linspace(-1.0, 16.8, 3000)
for n in range(0, 9):
    ax.fill_between(x, ao(x - n * A0) / ao(0), color=BLUE, alpha=0.12, lw=0)
    ax.plot(x, ao(x - n * A0) / ao(0), "-", color=BLUE, lw=1.3)
    ax.plot(n * A0, -0.08, "o", color=INK, ms=5, clip_on=False)
    ax.text(n * A0, -0.3, f"R = {n}a", ha="center", fontsize=7.5, color=MUTED)
ax.set_xlim(x[0], x[-1]); ax.set_ylim(-0.38, 1.15)
ax.set_yticks([0, 1]); ax.spines["left"].set_bounds(0, 1)
ax.set_ylabel("χ$_{1s}$(x − R) / χ$_{1s}$(0)")
ax.set_xlabel("position along the chain x (Å)   (one H atom every 2 Å)")
ax.set_title("(c) A copy of the 1s orbital on every atom of the chain", loc="left",
             fontsize=10.5, weight="bold", color=INK)
fig.savefig(os.path.join(OUT, "figA_ao_to_bloch.png"), bbox_inches="tight")
plt.close(fig)

# ===================================================================== Figure A2
fig, axs = plt.subplots(4, 1, figsize=(10.5, 7.6), sharex=True, gridspec_kw=dict(hspace=0.22))
x = np.linspace(-1.0, 16.8, 2500)
for row, kf in enumerate((0, 1 / 8, 1 / 4, 1 / 2)):
    ax = axs[row]
    k = 2 * np.pi * kf / A0
    phi = bloch(x, k) / (ao(0) * g_factor(k))     # value e^{ikR} at every nucleus
    ax.plot(x, np.cos(k * x), ":", color=BLUE, lw=1.0, label="cos kx")
    ax.plot(x, np.sin(k * x), ":", color=ORANGE, lw=1.0, label="sin kx")
    ax.plot(x, phi.real, "-", color=BLUE, lw=1.7, label="Re φᵏ")
    ax.plot(x, phi.imag, "--", color=ORANGE, lw=1.4, label="Im φᵏ")
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    tc = np.linspace(0, 2 * np.pi, 120)
    for n in range(0, 9):
        ph = np.exp(1j * k * n * A0)
        ax.plot(n * A0, 0, "o", ms=4.5, mfc="white", mec=INK, mew=1.0, zorder=5)
        # e^{ikR} of this atom in its own small complex plane: unit circle, Re and Im axes
        c = ax.inset_axes([n * A0 - 0.75, 1.0, 1.5, 1.6], transform=ax.transData)
        c.plot(np.cos(tc), np.sin(tc), color=GRID, lw=0.9)
        c.plot([-1.25, 1.25], [0, 0], color=MUTED, lw=0.5)
        c.plot([0, 0], [-1.25, 1.25], color=MUTED, lw=0.5)
        c.annotate("", xy=(ph.real, ph.imag), xytext=(0, 0),
                   arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=7,
                                   shrinkA=0, shrinkB=0))
        if n == 0:
            c.text(1.3, -0.1, "Re", fontsize=6, color=MUTED, va="center")
            c.text(0.08, 1.3, "Im", fontsize=6, color=MUTED)
        c.set_xlim(-1.3, 1.3); c.set_ylim(-1.3, 1.3); c.set_aspect("equal"); c.axis("off")
    ax.set_ylim(-1.3, 2.85); ax.set_yticks([-1, 0, 1]); ax.set_xlim(x[0], x[-1])
    ax.text(1.0, 1.0, f"k = {k:.3f} Å⁻¹ = {frac_str(kf)} of 2π/a,  θ = ka = {360*kf:.0f}°",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK)
    ins = ax.inset_axes([1.01, 0.04, 0.13, 0.92])
    t = np.linspace(0, 2 * np.pi, 200)
    ins.plot(np.cos(t), np.sin(t), color=GRID, lw=1)
    ins.plot([-1.25, 1.3], [0, 0], color=MUTED, lw=0.6); ins.plot([0, 0], [-1.25, 1.25], color=MUTED, lw=0.6)
    ins.annotate("", xy=(1, 0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, mutation_scale=7,
                                  shrinkA=0, shrinkB=0))
    th = 2 * np.pi * kf
    ins.annotate("", xy=(np.cos(th), np.sin(th)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, mutation_scale=8,
                                  shrinkA=0, shrinkB=0))
    if kf > 0:
        tt = np.linspace(0, th, 50)
        ins.plot(0.45 * np.cos(tt), 0.45 * np.sin(tt), color=ORANGE, lw=1)
    ins.text(1.05, -0.32, "Re", fontsize=6.5, color=MUTED)
    ins.text(0.06, 1.05, "Im", fontsize=6.5, color=MUTED)
    ins.text(0.05, -1.75, f"R = a vs R = 0:\nθ = {360*kf:.0f}°", fontsize=7, color=INK, ha="center")
    ins.set_xlim(-1.3, 1.4); ins.set_ylim(-2.1, 1.3); ins.set_aspect("equal"); ins.axis("off")
    if row == 0:
        ax.set_title(r"Bloch function $\phi^k(x) = \sum_R e^{ikR}\chi(x-R)$   "
                     r"(circles: $e^{ikR}$ of each atom in the complex plane)",
                     loc="left", fontsize=10.5, weight="bold", color=INK)
        ax.legend(loc="lower left", ncol=4, fontsize=8, bbox_to_anchor=(0.0, -0.05))
axs[-1].set_xlabel("position along the chain x (Å)   (open circles: H nuclei, one every 2 Å)")
fig.savefig(os.path.join(OUT, "figA2_bloch.png"), bbox_inches="tight")
plt.close(fig)

# ===================================================================== Figure H (surface)
natom = 8
x = np.linspace(-1.0, (natom - 1) * A0 + 1.0, 500)
kz = np.pi / A0
kk = np.linspace(0, kz, 121)
XX, KK = np.meshgrid(x, kk)
Z = np.array([(bloch(x, k) / ao(0)).real for k in kk])
vmax = np.abs(Z).max()
fig = plt.figure(figsize=(13.5, 5.6))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.plot_surface(XX, KK, Z, cmap="RdBu_r", vmin=-vmax, vmax=vmax, rstride=2, cstride=3,
                linewidth=0, antialiased=True, alpha=0.95)
for n in range(natom):
    ax.plot([n * A0] * 2, [0, kz], [-vmax * 1.15] * 2, color=INK, lw=0.8)
ax.set_xlabel("position x (Å)"); ax.set_ylabel("k (Å⁻¹)"); ax.set_zlabel("Re φᵏ(x)")
ax.set_yticks([0, kz / 4, kz / 2, 3 * kz / 4, kz])
ax.set_yticklabels([f"{v:.3f}" if v else "0" for v in (0, kz / 4, kz / 2, 3 * kz / 4, kz)],
                   fontsize=8)
ax.set_zlim(-vmax * 1.15, vmax * 1.15)
ax.view_init(elev=32, azim=-62)
ax.set_title("(a) Re φᵏ(x): one copy of H 1s per atom, rotated by e$^{ikR}$", loc="left",
             fontsize=10, weight="bold", color=INK)
ax = fig.add_subplot(1, 2, 2)
im = ax.pcolormesh(XX, KK, Z, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
for n in range(natom):
    ax.axvline(n * A0, color=INK, lw=0.5, alpha=0.4)
for f in (0, 1 / 8, 1 / 4, 1 / 2):
    k = 2 * np.pi * f / A0
    ax.axhline(k, color=INK, lw=0.8, ls="--")
    ax.text(x[-1] + 0.1, k, f"{frac_str(f)} ({360*f:.0f}°)", va="center", fontsize=7.5,
            color=INK)
ax.set_xlabel("position x (Å)   (thin lines: H nuclei)"); ax.set_ylabel("k (Å⁻¹)")
ax.set_xlim(x[0], x[-1])
cb = fig.colorbar(im, ax=ax, pad=0.13, shrink=0.85); cb.set_label("Re φᵏ(x)")
ax.set_title("(b) Seen from above; dashed: the four k of Fig. 2 (units of 2π/a)",
             loc="left", fontsize=10, weight="bold", color=INK)
fig.savefig(os.path.join(OUT, "figH_bloch_surface.png"), bbox_inches="tight")
plt.close(fig)

print("S(R):", [f"{s:.3g}" for s in Ss])
print("chi(a/2)/chi(0) = %.3f, chi(a)/chi(0) = %.3f" % (ao(A0 / 2) / ao(0), ao(A0) / ao(0)))
print("g(k) at 0, 1/8, 1/4, 1/2:", [round(g_factor(2 * np.pi * f / A0), 3) for f in (0, 1/8, 1/4, 1/2)])

# ===================================================================== Figure B (Sec. 3.3)
d = np.load(os.path.join(HERE, "data", "h_chain_prim_a2.0_nk24.npz"))
kf, eps, Cc = d["kfrac"][:, 0], d["eps"][:, 0] * 27.211386, np.abs(d["C"][:, 0, 0])
sel = (kf >= -1e-9) | (abs(kf + 0.5) < 1e-9)      # keep k >= 0 and the zone edge -1/2
kf, eps, Cc = abs(kf[sel]), eps[sel], Cc[sel]
o = np.argsort(kf); kf, eps, Cc = kf[o], eps[o], Cc[o]
kabs = 2 * np.pi * kf / A0
Sn = [overlap(n * A0) for n in range(7)]
kk = np.linspace(0, np.pi / A0, 300)
Sk = np.array([1 + 2 * sum(Sn[n] * np.cos(k * n * A0) for n in range(1, 7)) for k in kk])
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw=dict(wspace=0.28))
for ax in axs:
    sec = ax.secondary_xaxis("top", functions=(lambda x: x * A0 / (2 * np.pi),
                                               lambda f: f * 2 * np.pi / A0))
    sec.set_xticks([0, 1 / 8, 1 / 4, 3 / 8, 1 / 2])
    sec.set_xticklabels(["0", "1/8", "1/4", "3/8", "1/2"], fontsize=8)
    sec.set_xlabel("k (units of 2π/a)", fontsize=9)
    ax.set_xlim(0, np.pi / A0); ax.set_xlabel("k (Å⁻¹)")
    ax.axvline(np.pi / (2 * A0), color=MUTED, lw=0.7, ls=":")
ax = axs[0]
ax.plot(kk, 1 / np.sqrt(Sk), "-", color=MUTED, lw=1.5, label="1/√S(k), from the AO overlaps")
ax.plot(kabs, Cc, "o", ms=6, mfc="none", mec=INK, mew=1.3, label="coefficient from the SCF")
ax.set_ylabel("coefficient a(k) of H 1s")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("(a) Size of the coefficient", loc="left", fontsize=10.5, weight="bold",
             color=INK, pad=28)
ax = axs[1]
EF = eps[np.argmin(abs(kf - 0.25))]
eps = eps - EF                                   # energies relative to E_F
lo, hi = eps.min() - 0.8, eps.max() + 0.8
ax.fill_between([0, np.pi / (2 * A0)], lo, hi, color=GRID, alpha=0.5, lw=0)
ax.plot(kabs, eps, "o-", color=INK, ms=4, lw=1.5)
ax.axhline(0, color=MUTED, lw=0.8, ls="--")
ax.text(np.pi / A0 - 0.03, 0.15, "E$_F$", ha="right", fontsize=9, color=MUTED)
ax.text(0.05, hi - 0.6, "occupied", fontsize=8.5, color=MUTED)
Skf = lambda f: 1 + 2 * sum(Sn[n] * np.cos(2 * np.pi * f * n) for n in range(1, 7))
for f, txt, dx, dy in ((0, f"bonding\nS(k) = {Skf(0):.2f}", 6, 12),
                       (0.25, f"S(k) = {Skf(0.25):.2f}", -8, 10),
                       (0.5, f"antibonding\nS(k) = {Skf(0.5):.2f}", -14, -48)):
    i = np.argmin(abs(kf - f))
    ax.annotate(txt, (kabs[i], eps[i]), xytext=(dx, dy), textcoords="offset points",
                fontsize=8, color=INK, ha="left" if f == 0 else "right")
ax.set_ylim(lo, hi); ax.set_ylabel("ε(k) − E$_F$ (eV)")
ax.set_title("(b) Eigenvalue", loc="left", fontsize=10.5, weight="bold", color=INK, pad=28)
fig.savefig(os.path.join(OUT, "figB_printed_coefficients.png"), bbox_inches="tight")
plt.close(fig)
print("figB written")
