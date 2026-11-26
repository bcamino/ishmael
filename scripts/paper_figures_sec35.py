"""Fig. 1 of Section 3.5 (H chain, a = 2.0 Å, PBE/STO-3G): folded and unfolded bands.

The SCF of each cell is run on its own grid (24/N k points, the same primitive k as the
24-point primitive grid); the bands are then evaluated on a fine grid from the converged
density (mf.get_bands), and the supercell orbitals are unfolded with ishmael.
-> ../figures/fig1_bands_folded_unfolded.png
"""
import os, sys
from fractions import Fraction
import numpy as np
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

A0, HA, BOHR = 2.0, 27.211386, 0.52917721092
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID, SHADE = "#1f1f1e", "#6b6a64", "#e4e3de", "#f1f0ec"
STYLE = {2: ("#2a78d6", "s", "2×"), 3: ("#eb6834", "^", "3×"), 4: ("#1baf7a", "D", "4×")}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})


def frac_str(f):
    fr = Fraction(float(f)).limit_denominator(48)
    if fr == 0:
        return "0"
    s = f"{abs(fr.numerator)}" if fr.denominator == 1 else f"{abs(fr.numerator)}/{fr.denominator}"
    return ("−" if fr < 0 else "") + s


def bands(res, kfr):
    """Bands of a converged run at fractional k (along the chain), in eV, plus orbitals."""
    cell = res["cell"]
    kpts = cell.get_abs_kpts(np.array([[f, 0, 0] for f in kfr]))
    e, c = res["mf"].get_bands(kpts)
    return kpts / BOHR, np.array(e) * HA, np.array(c)


prim = ish.chain("H", A0)
P = ish.run(prim, [24, 1, 1], smearing=0.001)
occ = np.array(P["mf"].mo_occ)[:, 0]
EF = P["eps"][np.argmin(abs(occ - 1.0)), 0] * HA          # the half-filled level, k = pi/2a
kz = np.pi / A0
kfine = np.linspace(-0.5, 0.5, 241)
_, Ep, _ = bands(P, kfine)
kpf = 2 * np.pi * kfine / A0

runs = {}
for N in (2, 3, 4):
    sc = ish.supercell(prim, [N, 1, 1])
    runs[N] = ish.run(sc, [24 // N, 1, 1], smearing=0.001)

PIECE = ("#2a78d6", "#eb6834", "#1baf7a", "#8e5cd9")      # colour of piece 1..4
Epr = Ep[:, 0] - EF                                       # energies relative to E_F
fig = plt.figure(figsize=(11, 10.2))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.15], hspace=0.62, wspace=0.12)
ylo, yhi = Epr.min() - 0.4, Epr.max() + 0.6


def kaxis(ax, N, bottom_label):
    ax.set_xlim(-kz * 1.02, kz * 1.02)
    ax.set_xticks([-kz, -kz / 2, 0, kz / 2, kz])
    ax.set_xticklabels(["", "−0.785", "0", "0.785", "1.571"], fontsize=7.5)
    if bottom_label:
        ax.set_xlabel("k (Å⁻¹)")
    ax.set_ylim(ylo, yhi)
    ax.axhline(0, color=MUTED, lw=0.7, ls=":")


K0 = 2 * np.pi * (2 / 24) / (2 * A0)                     # worked example of Sec. 3.4
for c, N in enumerate((2, 3, 4)):
    R = runs[N]
    edge = np.pi / (N * A0)
    T = np.column_stack([np.arange(N) * A0, np.zeros(N), np.zeros(N)])
    piece = lambda kk: np.minimum((np.abs(kk) / edge + 1e-9).astype(int), N - 1)
    # ---- row 1: the primitive band, cut into N pieces
    ax = fig.add_subplot(gs[0, c])
    pc = piece(kpf)
    for m in range(N):
        for sgn in (-1, 1):
            sel = (pc == m) & (sgn * kpf >= -1e-12)
            ax.plot(kpf[sel], Epr[sel], "-", color=PIECE[m], lw=2.4)
        ax.text((m + 0.5) * edge, yhi - 0.15, f"{m+1}", ha="center", va="top", fontsize=8,
                color=PIECE[m], weight="bold")
        ax.text(-(m + 0.5) * edge, yhi - 0.15, f"{m+1}", ha="center", va="top", fontsize=8,
                color=PIECE[m], weight="bold")
    for m in range(1, N):
        for sgn in (-1, 1):
            ax.axvline(sgn * m * edge, color=GRID, lw=0.8)
    kaxis(ax, N, False)
    ax.set_title(f"primitive band, cut into {N} pieces", loc="left", fontsize=9, color=INK)
    if c == 0:
        ax.set_ylabel("E − E$_F$ (eV)")
    else:
        ax.tick_params(labelleft=False)
    # ---- row 2: the N x supercell bands in its own zone, coloured by the piece they unfold to
    ax2 = fig.add_subplot(gs[1, c])
    for sgn in (-1, 1):
        ax2.axvspan(sgn * edge, sgn * kz * 1.02, color=SHADE, lw=0)
    Kf = np.linspace(-0.5, 0.5, 81)
    Kc, Es, Cs = bands(R, Kf)
    for iK in range(len(Kf)):
        Kx = Kc[iK, 0]
        cands = Kx + 2 * np.pi * np.arange(N) / (N * A0)
        cands = (cands + kz) % (2 * kz) - kz
        for n in range(N):
            gaps = np.abs(Es[iK] - Es[iK, n]); gaps[n] = np.inf
            if gaps.min() < 1e-3:              # degenerate pair (K = 0, zone edge): any mixture
                continue
            W = [ish.weights(Cs[iK][:, n], np.array([q, 0, 0]), np.zeros(N, int), T, 1)[0]
                 for q in cands]
            assert max(W) > 0.999
            m = int(piece(np.array([cands[int(np.argmax(W))]]))[0])
            assert m == n                     # band n of the supercell is piece n+1
    for n in range(N):
        ax2.plot(Kc[:, 0], Es[:, n] - EF, "-", color=PIECE[n], lw=2.4)
    for sgn in (-1, 1):
        ax2.axvline(sgn * edge, color=MUTED, lw=0.9, ls="--")
    kaxis(ax2, N, True)
    ax2.set_title(f"{N}× supercell: the same {N} pieces in its zone", loc="left", fontsize=9,
                  color=INK)
    if c == 0:
        ax2.set_ylabel("E − E$_F$ (eV)")
    else:
        ax2.tick_params(labelleft=False)
    if N == 2:   # the two orbitals of the worked example: same K, two pieces
        _, e2x, _ = bands(R, [1 / 12])
        for n, kk in ((0, K0), (1, K0 - kz)):
            ax2.plot(K0, e2x[0, n] - EF, "o", ms=6, mfc="white", mec=INK, mew=1.4, zorder=6)
            ax.plot(kk, e2x[0, n] - EF, "o", ms=6, color=INK, zorder=6)
fig.text(0.07, 0.905, "(a) Folding: each piece of the primitive band becomes one band of "
         "the supercell", fontsize=10, color=INK, weight="bold")

ax = fig.add_subplot(gs[2, :])
ax.plot(kpf, Epr, "-", color=INK, lw=2, label="primitive band", zorder=1)
for N in (2, 3, 4):
    col, mk, lab = STYLE[N]
    R = runs[N]
    nK = {2: 7, 3: 5, 4: 4}[N]                                  # K points in 0..1/2 of 2pi/A,
    Kf = (np.arange(nK) + 0.25 + 0.25 * (N - 2) / 2) / (2 * nK)  # offset so the cells differ
    Kc, Es, Cs = bands(R, Kf)
    res = dict(cell=R["cell"], kpts=Kc, C=Cs, eps=Es / HA)
    pts = []
    for u in ish.unfold(prim, res):
        for b in range(len(u["E"])):
            for m in range(len(u["k"])):
                if u["W"][m, b] > 0.5:
                    pts.append((u["k"][m, 0], u["E"][b] * HA - EF))
                    pts.append((-u["k"][m, 0], u["E"][b] * HA - EF))    # time reversal: -k
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], mk, ls="none", ms=7 - N * 0.6, mfc="none", mec=col,
            mew=1.4, label=f"{lab} supercell, unfolded")
ax.axhline(0, color=MUTED, lw=0.7, ls=":")
ax.set_xlim(-kz, kz)
ax.set_xticks([-kz, -kz / 2, 0, kz / 2, kz])
ax.set_xticklabels(["−1.571", "−0.785", "0", "0.785", "1.571"])
ax.set_xlabel("k (Å⁻¹)")
s = ax.secondary_xaxis("top", functions=(lambda k: k * A0 / (2 * np.pi), lambda f: f * 2 * np.pi / A0))
t = np.arange(-0.5, 0.5 + 1e-9, 1 / 8)
s.set_xticks(t); s.set_xticklabels([frac_str(v) for v in t], fontsize=8)
s.set_xlabel("k (units of 2π/a, primitive)", fontsize=9)
ax.set_ylabel("E − E$_F$ (eV)"); ax.set_ylim(ylo, yhi + 0.6)
ax.legend(loc="upper center", ncol=4, fontsize=8.5)
ax.set_title("(b) Unfolded: supercell orbitals at K points of each cell's own grid, placed at "
             "their primitive k, land on the primitive band", loc="left", fontsize=10, color=INK, weight="bold", pad=34)
fig.savefig(os.path.join(OUT, "fig1_bands_folded_unfolded.png"), bbox_inches="tight")
print("fig1 written; E_F = %.3f eV" % EF)
