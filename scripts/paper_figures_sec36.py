"""Figures for Section 3.6 (H chain, a = 2.0 Å, PBE/STO-3G), from the PySCF data in data/.

fig7_phase_stripped.png    4x cell at K = 1/3 of 2pi/A: (a) each band's coefficients, as
                           returned and after removing exp(-i k_m t_j); (b) the lowest band
                           tested against each candidate k_m, with the stripped arrows
                           added head to tail (their sum gives the weight W_m)
fig6_realspace_orbital.png psi_k(x) built from the coefficients of the 1x-4x cells
"""
import os, sys
from fractions import Fraction
import numpy as np
import matplotlib.pyplot as plt
from pyscf import gto
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

A0, HA, BOHR = 2.0, 27.211386, 0.52917721092
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
COL = {1: INK, 2: "#2a78d6", 3: "#eb6834", 4: "#1baf7a"}
LAB = {1: "primitive (1×)", 2: "2× supercell", 3: "3× supercell", 4: "4× supercell"}
NK = {1: 24, 2: 12, 3: 8, 4: 6}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})

bas = gto.basis.load("sto-3g", "H")[0][1:]
ALPHA = np.array([p[0] for p in bas]); DCOEF = np.array([p[1] for p in bas])


def ao(x):
    r2 = (np.asarray(x, float) / BOHR) ** 2
    return sum(d * (2 * a / np.pi) ** 0.75 * np.exp(-a * r2) for d, a in zip(DCOEF, ALPHA))


def frac_str(f):
    fr = Fraction(float(f)).limit_denominator(48)
    if fr == 0:
        return "0"
    s = f"{abs(fr.numerator)}" if fr.denominator == 1 else f"{abs(fr.numerator)}/{fr.denominator}"
    return ("−" if fr < 0 else "") + s


prim = ish.chain("H", A0)


def load(N):
    tag = "prim_a2.0_nk24" if N == 1 else f"{N}x_a2.0_nk{NK[N]}"
    d = np.load(os.path.join(HERE, "data", f"h_chain_{tag}.npz"))
    cell = prim if N == 1 else ish.supercell(prim, [N, 1, 1])
    return dict(cell=cell, kpts=d["kpts"], C=d["C"], eps=d["eps"])


data = {N: load(N) for N in (1, 2, 3, 4)}
unf = {N: ish.unfold(prim, data[N]) for N in (2, 3, 4)}


def chain_coeffs(N, kf, natoms):
    """Coefficient of the orbital with primitive k = kf (fraction of 2pi/a) on atoms
    n = -natoms..natoms at x = n a: c_n = exp(i K L) c_j with n a = L + t_j."""
    ns = np.arange(-natoms, natoms + 1)
    if N == 1:
        return ns * A0, np.exp(2j * np.pi * kf * ns)
    k = 2 * np.pi * kf / A0
    for u in unf[N]:
        for m in range(len(u["k"])):
            for sign in (1, -1):
                if abs(sign * u["k"][m, 0] - k) < 1e-6:
                    b = np.argmax(u["W"][m])
                    if u["W"][m, b] < 0.99:
                        continue
                    c = u["C"][:, b]
                    K = u["K"][0]
                    vals = []
                    for n in ns:
                        l, j = divmod(n, N)
                        v = np.exp(1j * K * l * N * A0) * c[j]
                        vals.append(v if sign == 1 else np.conj(v))
                    return ns * A0, np.array(vals)
    raise ValueError((N, kf))


def orbital(N, kf, x, natoms=20):
    xa, c = chain_coeffs(N, kf, natoms)
    c = c / c[len(c) // 2]
    psi = np.sum(c[:, None] * ao(x[None, :] - xa[:, None]), axis=0)
    return psi / abs(psi).max()


# ===================================================================== Figure 6
xmax = 16.0
x = np.linspace(-1.0, xmax, 3000)
fig, axs = plt.subplots(5, 2, figsize=(11, 8.6), sharex=True,
                        gridspec_kw=dict(hspace=0.25, wspace=0.08, height_ratios=[0.7, 1, 1, 1, 1]))
for col, kf in enumerate((1 / 12, 1 / 4)):
    k = 2 * np.pi * kf / A0
    ax = axs[0, col]
    for n in range(0, int(xmax / A0) + 1):
        ax.plot(x, ao(x - n * A0) / ao(0.0), color=MUTED, lw=1)
    ax.set_ylim(-0.05, 1.15); ax.set_yticks([])
    ax.set_title(f"k = {k:.3f} Å⁻¹ = {frac_str(kf)} of 2π/a   (θ = {360*kf:.0f}° per atom)",
                 loc="left", fontsize=10.5, color=INK, weight="bold")
    if col == 0:
        ax.set_ylabel("H 1s AOs", rotation=0, ha="right", va="center", color=INK)
    for row, N in enumerate((1, 2, 3, 4), start=1):
        ax = axs[row, col]
        if N > 1:
            for p in range(0, int(xmax / (N * A0)) + 2, 2):
                ax.axvspan(-A0 / 2 + p * N * A0, -A0 / 2 + (p + 1) * N * A0, color=GRID, alpha=0.6, lw=0)
        ax.plot(x, np.cos(k * x), ":", color=MUTED, lw=1)
        psi = orbital(N, kf, x)
        ax.plot(x, psi.real, "-", color=COL[N], lw=1.8, label="Re ψ")
        ax.plot(x, psi.imag, "--", color=COL[N], lw=1.4, label="Im ψ")
        ax.set_ylim(-1.25, 1.25); ax.set_yticks([-1, 0, 1])
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        Kf = (N * kf + 0.5) % 1.0 - 0.5
        ax.text(0.01, 0.05, f"K = {frac_str(Kf)} (units of 2π/{N if N > 1 else ''}a)",
                transform=ax.transAxes, fontsize=8, color=INK)
        if col == 0:
            ax.set_ylabel(LAB[N].replace(" supercell", "\nsupercell"), rotation=0, ha="right",
                          va="center", color=INK)
        else:
            ax.tick_params(labelleft=False)
        if row == 1 and col == 1:
            ax.plot([], [], ":", color=MUTED, lw=1, label="cos kx")
            ax.legend(loc="lower right", ncol=3, fontsize=8, bbox_to_anchor=(1, 1.0))
for ax in axs[-1]:
    ax.set_xlabel("position along the chain x (Å)"); ax.set_xlim(-1.0, xmax)
fig.savefig(os.path.join(OUT, "fig6_realspace_orbital.png"), bbox_inches="tight")
plt.close(fig)
devs = {N: abs(orbital(N, 1 / 12, x) - orbital(1, 1 / 12, x)).max() for N in (2, 3, 4)}
print("fig6: max deviations", {N: f"{v:.1e}" for N, v in devs.items()})

# ===================================================================== Figure 7
N = 4
d = data[N]
Kfr = d["kpts"][:, 0] * N * A0 / (2 * np.pi)
iK = np.argmin(abs(Kfr - 1 / 3))
u = unf[N][iK]
K = u["K"][0]
xj = np.arange(N) * A0
order = np.argsort(u["E"])
fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw=dict(wspace=0.32))
col = COL[4]


def arrows(ax, xs, c, y, color, scale=1.0):
    ax.quiver(xs, np.full_like(xs, y, dtype=float), c.real, c.imag, angles="uv",
              scale_units="inches", scale=4.8 / scale, width=0.007, headwidth=4,
              color=color, pivot="middle")
    ax.plot(xs, np.full_like(xs, y, dtype=float), "o", ms=2.5, color=MUTED, zorder=0)


ax = axs[0]
for row, b in enumerate(order):
    y = 3 - row
    m = np.argmax(u["W"][:, b]); km = u["k"][m, 0]
    raw = u["C"][:, b] / abs(u["C"][:, b]).max()
    stripped = raw * np.exp(-1j * km * xj)
    stripped *= np.exp(-1j * np.angle(stripped[0]))
    arrows(ax, xj, raw * np.exp(-1j * np.angle(raw[0])), y, col)
    arrows(ax, xj + 10.0, stripped, y, INK)
    ax.text(16.6, y, f"k = {km:+.3f} Å⁻¹\n   = {frac_str(km*A0/(2*np.pi))} (prim.)\n"
            f"E = {u['E'][b]*HA:.3f} eV", va="center", fontsize=8, color=INK)
ax.text(xj.mean(), 3.75, "coefficients $c_j$", ha="center", fontsize=9, color=INK)
ax.text(xj.mean() + 10, 3.75, r"$c_j\,e^{-ik t_j}$", ha="center", fontsize=9, color=INK)
ax.set_xlim(-4.5, 21); ax.set_ylim(-0.6, 4.0); ax.set_yticks([])
ax.set_xticks(list(xj) + list(xj + 10)); ax.set_xticklabels([f"{v:g}" for v in xj] * 2, fontsize=8)
ax.set_xlabel("atom position $t_j$ in the supercell (Å)"); ax.spines["left"].set_visible(False)
ax.set_title(f"(a) 4× cell, K = {K:.3f} Å⁻¹ = 1/3 of 2π/A: removing the\n"
             "position phase leaves one coefficient on every atom", loc="left", fontsize=10.5,
             color=INK, weight="bold")

ax = axs[1]
b = order[0]
raw = u["C"][:, b] / abs(u["C"][:, b]).max()
m0 = np.argmax(u["W"][:, b])
for row, m in enumerate(np.argsort(u["k"][:, 0])):
    y = 3 - row
    km = u["k"][m, 0]
    s = raw * np.exp(-1j * km * xj)
    s *= np.exp(-1j * np.angle(s[0]))
    good = m == m0
    arrows(ax, xj, s, y, INK if good else MUTED)
    # head-to-tail sum of the stripped arrows
    L = 0.85                                   # x units per unit arrow
    yscale = 0.30                              # y units per x unit (panel aspect)
    p = np.array([8.4, y - (0.15 if not good else 0.0)])
    pts = [p.copy()]
    for z in s:
        p = p + L * np.array([z.real, yscale * z.imag])
        pts.append(p.copy())
    pts = np.array(pts)
    for a_, b_ in zip(pts[:-1], pts[1:]):
        ax.annotate("", xy=b_, xytext=a_, arrowprops=dict(arrowstyle="-|>", color=col if good
                    else MUTED, lw=1.3, mutation_scale=8))
    W = u["W"][m, b]
    ax.text(12.6, y, f"k = {frac_str(km*A0/(2*np.pi))}:  W = {W:.3f}", va="center", fontsize=9,
            color=INK, weight="bold" if good else "normal")
ax.text(xj.mean(), 3.75, r"$c_j\,e^{-ik t_j}$", ha="center", fontsize=9, color=INK)
ax.text(10.0, 3.75, "added head to tail", ha="center", fontsize=9, color=INK)
ax.set_xlim(-4.5, 17.5); ax.set_ylim(-0.7, 4.0); ax.set_yticks([])
ax.set_xticks(xj); ax.set_xticklabels([f"{v:g}" for v in xj], fontsize=8)
ax.set_xlabel("atom position $t_j$ in the supercell (Å)"); ax.spines["left"].set_visible(False)
ax.set_title(f"(b) Lowest band ({u['E'][b]*HA:.3f} eV) tested against each\n"
             "candidate k: only the right one gives a straight line", loc="left", fontsize=10.5,
             color=INK, weight="bold")
fig.savefig(os.path.join(OUT, "fig7_phase_stripped.png"), bbox_inches="tight")
plt.close(fig)
print("fig7: K =", K, "W of lowest band:", np.round(u["W"][:, order[0]], 4))
