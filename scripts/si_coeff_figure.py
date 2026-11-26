"""Silicon coefficient figure from data/si_conv_gamma.npz (run si_coeff_run.py first).

figF_si_coeffs.png
 (a) valence coefficients (3s, 3p) of one orbital at Gamma of the cubic cell that comes from
     X = 2pi/a (0,0,1), as the code writes them: 8 atoms = 4 primitive cells x (A, B);
 (b) the same after multiplying by exp(-i k.t_j): the four cells become identical;
 (c) the primitive coefficients sqrt(N) c e^{-ik.t} (atoms A and B) of three orbitals:
     bottom of the valence band (Gamma), the X level, top of the valence band (Gamma).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.dpi": 150})
CMAP = LinearSegmentedColormap.from_list("div", [ORANGE, "#ffffff", BLUE])

d = np.load(os.path.join(HERE, "data", "si_conv_gamma.npz"))
E, C, W, ks, tr = d["E"] - float(d["vbm"]), d["C"], d["W"], d["k"], d["trans"]
A0 = 5.431
VAL = [2, 6, 7, 8]                                    # 3s, 3px, 3py, 3pz of each atom
AOL = ["3s", "3p$_x$", "3p$_y$", "3p$_z$"]
NAT, NAO, N = 8, 9, 4


def pure_px(b0):
    """Top of the valence band is three-fold degenerate (any mixture of the x, y, z
    partners): take the combination with no 3p_y, 3p_z on atom 1."""
    set_ = [b for b in range(len(E)) if abs(E[b] - E[b0]) < 1e-3]
    Cs = C[:, set_]
    M = Cs[[7, 8], :]                                 # 3py, 3pz of atom 0
    u = np.linalg.svd(M)[2].conj()[-1]
    c = Cs @ u
    return c * np.exp(-1j * np.angle(c[np.argmax(abs(c))]))


def phased(b):
    if b == bGt:
        return pure_px(b)
    c = C[:, b]
    return c * np.exp(-1j * np.angle(c[np.argmax(abs(c))]))   # largest coefficient real > 0


def valence(c):
    return c.reshape(NAT, NAO)[:, VAL]


def band_of(emin, emax, m):
    """First orbital in the energy window with weight 1 on candidate m."""
    for b in range(len(E)):
        if emin < E[b] < emax and W[m, b] > 0.99:
            return b
    raise ValueError


mX = int(np.argmin(np.linalg.norm(ks - 2 * np.pi / A0 * np.array([0, 0, 1]), axis=1)))
bX = [b for b in range(len(E)) if -10 < E[b] < -8 and W[mX, b] > 0.99][1]
bG0 = band_of(-20, -11, 0)
bGt = band_of(-0.1, 0.1, 0)
E[abs(E) < 5e-3] = 0.0
kX = ks[mX]
tatom = tr[::NAO]                                     # primitive cell t_j of each atom
cell_lab = ["(0,0,0)", "(1,1,0)", "(1,0,1)", "(0,1,1)"]
rows = []
for j in range(NAT):
    t = tuple(int(round(x)) for x in tatom[j] / (A0 / 2))
    rows.append("%s %s" % (str(t).replace(" ", ""), "A" if j % 2 == 0 else "B"))

cX = phased(bX)
raw = valence(cX)
strip = valence(np.exp(-1j * (tr @ kX)) * cX)
assert abs(raw.imag).max() < 1e-6 and abs(strip.imag).max() < 1e-6
lim = 0.5
norm = TwoSlopeNorm(0, -lim, lim)


def heat(ax, M, ylabels, title, fs=8):
    ax.imshow(M.real, cmap=CMAP, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j].real
            ax.text(j, i, "0" if abs(v) < 5e-4 else f"{v:+.3f}", ha="center", va="center",
                    fontsize=fs, color=INK)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(AOL)
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(ylabels, fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, M.shape[1]), minor=True)
    ax.set_yticks(np.arange(-.5, M.shape[0]), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    ax.set_title(title, fontsize=9, color=INK, loc="left")


fig = plt.figure(figsize=(12, 4.6))
gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 1.05], wspace=0.45, hspace=0.9)
ax1 = fig.add_subplot(gs[:, 0]); ax2 = fig.add_subplot(gs[:, 1])
ph = np.exp(-1j * (tatom @ kX)).real
heat(ax1, raw, rows, "(a) as the code writes it\n" r"$c_{\mu j}$, $E-E_F$ = %.2f eV" % E[bX])
heat(ax2, strip, ["%s   ×(%+d)" % (r, p) for r, p in zip(rows, ph)],
     "(b) " r"$c_{\mu j}\,e^{-i\mathbf{k}\cdot\mathbf{t}_j}$, $\mathbf{k}$ = X = $\frac{2\pi}{a}(0,0,1)$")
for ax in (ax1, ax2):
    for y in (1.5, 3.5, 5.5):
        ax.axhline(y, color=MUTED, lw=0.8)
ax1.set_ylabel(r"primitive cell $\mathbf{t}_j$ (units of $a/2$), atom", fontsize=9)
for i, (b, name) in enumerate(((bG0, r"$\Gamma$, bottom of the valence band"),
                               (bX, "X, the level of (a, b)"),
                               (bGt, r"$\Gamma$, top of the valence band"))):
    ax = fig.add_subplot(gs[i, 2])
    m = 0 if b != bX else mX
    c = phased(b)
    prim = np.sqrt(N) * valence(np.exp(-1j * (tr @ ks[m])) * c)[:2]
    heat(ax, prim, ["A", "B"], "(c%d) %s, %.2f eV" % (i + 1, name, E[b] + 0.0), fs=8)
    if i < 2:
        ax.set_xticklabels([])
fig.text(0.69, 0.985, r"(c) primitive coefficients $\sqrt{N}\,c_{\mu j}e^{-i\mathbf{k}\cdot\mathbf{t}_j}$",
         fontsize=9, color=INK, va="top")
fig.savefig(os.path.join(OUT, "figF_si_coeffs.png"), bbox_inches="tight")
print("bands: bottom %d (%.2f), X %d (%.2f), top %d (%.2f)" % (bG0, E[bG0], bX, E[bX], bGt, E[bGt]))
for b in (bG0, bX, bGt):
    c = C[:, b]; Sc = d["S"] @ c
    print("band %d: valence share of c+Sc %.3f" % (b, np.real(sum(
        (c.conj() * Sc).reshape(NAT, NAO)[:, VAL].sum() for _ in [0]))))
