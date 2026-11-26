"""Build videos.ipynb: animations for the paper, collected in one notebook so that we can
choose which to keep. Each video is one section; it computes what it needs (all 1D H chain,
seconds to minutes), saves a GIF to notebooks/videos/ and shows it inline.

Run:  python make_videos_nb.py           (writes videos.ipynb)
      jupyter nbconvert --to notebook --execute --inplace videos.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bcamino/ishmael/blob/main/notebooks/videos.ipynb)

# Videos: folding and unfolding in motion

Candidate animations for the paper and its Supporting Information. Each section computes
its own data with PySCF (the 1D H chain of the paper, $a = 2.0$ Å, PBE/STO-3G), saves a GIF
in `videos/` and shows it below. Re-run a section to regenerate its video.
""")

code(r"""
import os, sys
if "google.colab" in sys.modules:                   # on Google Colab: install PySCF and ishmael
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyscf",
                    "git+https://github.com/bcamino/ishmael"], check=True)
else:
    sys.path.insert(0, os.path.abspath(".."))       # the ishmael package of this repository
import warnings
warnings.filterwarnings("ignore", message="Electron number")   # odd electron count with spin 0: expected here
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from IPython.display import Image, display
import ishmael as ish
from ishmael.unfold import ao_map, candidate_k, weights, resolve_degenerate
from pyscf.pbc import dft, scf

HA, BOHR = 27.211386, 0.52917721092
A0 = 2.0
os.makedirs("videos", exist_ok=True)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE, GREEN, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#8e5cd9"
COLS = [BLUE, ORANGE, GREEN, VIOLET]
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 100})


def save_and_show(anim, name, fps=1.5):
    path = os.path.join("videos", name)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(anim._fig)
    display(Image(filename=path))
""")

# ============================================================================ video 1
md(r"""
## 1. The SCF, cycle by cycle: folded and unfolded

The 4× supercell of the H chain is started from a density in which electrons have been
moved between atoms (pattern $+,+,-,-$ on the four atoms, 0.3 electron). This density breaks
the translation by one atom, so in the first cycles the supercell orbitals are **not** pure
primitive-$k$ states: their unfolding weights are spread. As the SCF converges the density
becomes uniform again and every weight returns to 0 or 1.

The energy axis rescales from frame to frame: in the first cycles the band is several times
wider than at convergence. Panels: (a) the supercell bands at its own $K$ points (folded); (b) the same orbitals unfolded
onto the primitive zone, marker area = weight, over the converged primitive band; (c) the
coefficients of the lowest orbital at one $K$, as arrows on the four atoms, after removing
the phase of its primitive $k$ (all parallel = pure); (d) electrons on each atom; (e) energy
convergence.
""")

code(r"""
N, NK, SIGMA = 4, 24, 0.001
PATTERN, AMP = [+1, +1, -1, -1], 0.3

prim = ish.chain("H", A0)
P = ish.run(prim, [NK, 1, 1], smearing=SIGMA)
occ = np.array(P["mf"].mo_occ)[:, 0]
EF = P["eps"][np.argmin(abs(occ - 1.0)), 0] * HA
kz = np.pi / A0
kf = np.linspace(-kz, kz, 241)
Ep = ish.bands(P, np.column_stack([kf, 0 * kf, 0 * kf]))[0][:, 0] * HA - EF

sc = ish.supercell(prim, [N, 1, 1])
kpts = sc.make_kpts([NK // N, 1, 1], wrap_around=True)
mf = dft.KRKS(sc, kpts).density_fit()
mf.xc = "pbe"
mf = scf.addons.smearing_(mf, sigma=SIGMA, method="fermi")
mf.max_cycle, mf.verbose, mf.conv_tol = 100, 0, 1e-10
S = np.array(mf.get_ovlp())
frames = []


def cb(env):
    dm = np.array(env["dm"])
    pop = np.einsum("kij,kji->i", dm, S).real / len(kpts)
    e, o = np.array(env["mo_energy"]) * HA, np.array(env["mo_occ"])
    ef = 0.5 * (e[o > 1.0].max() + e[o < 1.0].min()) if (o < 1.0).any() else e.max()
    frames.append(dict(eps=e - ef, eps_ha=np.array(env["mo_energy"]), C=np.array(env["mo_coeff"]),
                       E=env["e_tot"], pop=pop))


mf.callback = cb
dm0 = np.array(mf.get_init_guess())
for j, s in enumerate(PATTERN):
    dm0[:, j, j] *= 1 + AMP * s
mf.kernel(dm0)
print("converged %s in %d cycles; E per atom - primitive = %.2e Ha"
      % (mf.converged, len(frames), mf.e_tot / N - P["E"]))

prim_ao, trans = ao_map(prim, sc)
Kc = kpts / BOHR
cand = [candidate_k(prim, sc, K) for K in Kc]
for f in frames:
    pts = []
    f["C"] = np.array([resolve_degenerate(f["C"][iK], f["eps_ha"][iK], cand[iK], prim_ao, trans, 1)
                       for iK in range(len(Kc))])
    for iK in range(len(Kc)):
        for k in cand[iK]:
            w = weights(f["C"][iK], k, prim_ao, trans, 1)
            for e, wb in zip(f["eps"][iK], w):
                if wb > 0.01:
                    pts.append((k[0], e, wb))
    f["unf"] = np.array(pts)
    f["minpure"] = min(max(weights(f["C"][iK], k, prim_ao, trans, 1)[b] for k in cand[iK])
                       for iK in range(len(Kc)) for b in range(N))

iK0 = 1                                    # K point whose lowest orbital is shown as arrows
Econv = mf.e_tot
""")

code(r"""
def draw(i):
    f = frames[i]
    for a in axs:
        a.cla()
    ax = axs[0]                                           # (a) folded
    ax.axvspan(-kz, -kz / N, color="#f1f0ec", lw=0); ax.axvspan(kz / N, kz, color="#f1f0ec", lw=0)
    for iK, K in enumerate(Kc[:, 0]):
        for s_ in (1, -1):
            ax.plot([s_ * K] * N, f["eps"][iK], "o", ms=5, color=INK)
    ylim = (min(Ep.min(), f["eps"].min()) - 1, max(Ep.max(), f["eps"].max()) + 1)
    ax.set_xlim(-kz, kz); ax.set_ylim(*ylim)
    ax.axhline(0, color=MUTED, lw=0.7, ls=":")
    ax.set_xlabel("K (Å$^{-1}$)"); ax.set_ylabel("E − E$_F$ of this cycle (eV)")
    ax.set_title("(a) 4× cell, folded", loc="left", weight="bold", color=INK)
    ax = axs[1]                                           # (b) unfolded
    ax.plot(kf, Ep, "-", color=GRID, lw=4, zorder=0)
    u = f["unf"]
    for s_ in (1, -1):
        ax.scatter(s_ * u[:, 0], u[:, 1], s=60 * u[:, 2], color=BLUE, lw=0, alpha=0.85)
    ax.set_xlim(-kz, kz); ax.set_ylim(*ylim)
    ax.axhline(0, color=MUTED, lw=0.7, ls=":")
    ax.set_xlabel("k (Å$^{-1}$)")
    ax.set_title("(b) unfolded (area ∝ W); smallest max W = %.3f" % f["minpure"],
                 loc="left", weight="bold", color=INK)
    ax = axs[2]                                           # (c) stripped coefficients
    c = f["C"][iK0][:, 0]
    k = cand[iK0][int(np.argmax([weights(f["C"][iK0], q, prim_ao, trans, 1)[0] for q in cand[iK0]]))]
    st = c * np.exp(-1j * trans @ k)
    st = st * np.conj(st[0]) / abs(st[0]) / np.abs(st).max()
    t = np.linspace(0, 2 * np.pi, 100)
    for j in range(N):
        ax.plot(j * 3 + np.cos(t), np.sin(t), color=GRID, lw=0.8)
        ax.annotate("", xy=(j * 3 + st[j].real, st[j].imag), xytext=(j * 3, 0),
                    arrowprops=dict(arrowstyle="-|>", color=COLS[j], lw=1.6, shrinkA=0, shrinkB=0))
    ax.set_xlim(-1.4, 3 * N - 1.6); ax.set_ylim(-1.4, 1.4); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(c) one orbital, phase removed", loc="left", weight="bold", color=INK)
    ax = axs[3]                                           # (d) populations
    ax.bar(np.arange(1, N + 1), f["pop"] - 1, color=COLS, width=0.6)
    pm = max(0.2, 1.1 * max(abs(fr["pop"] - 1).max() for fr in frames))
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_ylim(-pm, pm); ax.set_xticks(range(1, N + 1))
    ax.set_xlabel("H atom"); ax.set_ylabel("electrons − 1")
    ax.set_title("(d) electrons on each atom", loc="left", weight="bold", color=INK)
    ax = axs[4]                                           # (e) convergence
    dE = np.array([abs(fr["E"] - Econv) for fr in frames]) + 1e-12
    ax.semilogy(np.arange(1, len(frames) + 1), dE, "o-", color=MUTED, ms=3, lw=0.8)
    ax.semilogy([i + 1], [dE[i]], "o", color=INK, ms=7)
    ax.set_ylim(1e-11, 10); ax.set_xlabel("SCF cycle"); ax.set_ylabel("|E − E$_{conv}$| (Ha)")
    ax.set_title("(e) cycle %d of %d" % (i + 1, len(frames)), loc="left", weight="bold", color=INK)


fig = plt.figure(figsize=(14, 7.5))
gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1], hspace=0.45, wspace=0.3)
axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1:]), fig.add_subplot(gs[1, 0]),
       fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]
anim = FuncAnimation(fig, draw, frames=len(frames), interval=700)
save_and_show(anim, "01_scf_h4.gif", fps=1.5)
""")

# ============================================================================ shared
md(r"""
## Shared ingredients for videos 2–6

The STO-3G H 1s function, a converged 4× supercell (the one of video 1) and a helper that
unfolds orbitals of the 4× cell.
""")

code(r"""
from pyscf import gto as mgto
bas = mgto.basis.load("sto-3g", "H")[0][1:]
ALPHA = np.array([p[0] for p in bas]); DCOEF = np.array([p[1] for p in bas])
NORM = (2 * ALPHA / np.pi) ** 0.75


def chi(x):
    # H 1s (STO-3G) along the chain axis, x in Å, bohr^-3/2
    r = np.asarray(x) / BOHR
    return sum(d * n * np.exp(-a * r ** 2) for a, d, n in zip(ALPHA, DCOEF, NORM))


S4 = dict(mf=mf)                               # the converged 4x cell of video 1
T4 = np.column_stack([np.arange(N) * A0, np.zeros(N), np.zeros(N)])


def frac(f, den=48):
    from fractions import Fraction
    fr = Fraction(float(f)).limit_denominator(den)
    return "0" if fr == 0 else ("−" if fr < 0 else "") + f"{abs(fr.numerator)}/{fr.denominator}"
""")

# ============================================================================ video 2
md(r"""
## 2. Building a Bloch function

$k$ sweeps from $\Gamma$ to the zone edge. Top: the phase factor $e^{ikR}$ of each atom, as an
arrow in its own complex plane. Bottom: the real and imaginary parts of
$\phi^k(x) = \sum_R e^{ikR}\chi_{1s}(x-R)$ along the chain, with $\cos kx$ and $\sin kx$
(dotted). At $k = 0$ every copy is in phase (bonding); at $k = \pi/a$ neighbours alternate
(antibonding).
""")

code(r"""
x = np.linspace(-1.0, 16.8, 1500)
natom = 9
ks = np.linspace(0, np.pi / A0, 37)


def bloch(x, k):
    return sum(np.exp(1j * k * n * A0) * chi(x - n * A0) for n in range(-6, natom + 6))


fig = plt.figure(figsize=(12, 5.2))
gs = fig.add_gridspec(2, 1, height_ratios=[0.7, 1.4], hspace=0.15)
axa, axb = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
tc = np.linspace(0, 2 * np.pi, 100)


def draw2(i):
    k = ks[i]
    axa.cla(); axb.cla()
    for n in range(natom):
        ph = np.exp(1j * k * n * A0)
        cx = n * A0
        axa.plot(cx + 0.7 * np.cos(tc), 0.7 * np.sin(tc), color=GRID, lw=0.8)
        axa.plot([cx - 0.8, cx + 0.8], [0, 0], color=MUTED, lw=0.4)
        axa.plot([cx, cx], [-0.8, 0.8], color=MUTED, lw=0.4)
        axa.annotate("", xy=(cx + 0.7 * ph.real, 0.7 * ph.imag), xytext=(cx, 0),
                     arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, shrinkA=0, shrinkB=0))
    axa.set_xlim(x[0], x[-1]); axa.set_ylim(-0.9, 0.9); axa.set_aspect("equal"); axa.axis("off")
    axa.set_title("k = %.3f Å$^{-1}$ = %s of 2π/a,   rotation per atom θ = ka = %.0f°"
                  % (k, frac(k * A0 / (2 * np.pi)), np.degrees(k * A0)), loc="left",
                  weight="bold", color=INK)
    phi = bloch(x, k) / bloch(np.array([0.0]), k)[0].real
    axb.plot(x, np.cos(k * x), ":", color=BLUE, lw=1); axb.plot(x, np.sin(k * x), ":", color=ORANGE, lw=1)
    axb.plot(x, phi.real, "-", color=BLUE, lw=2, label="Re φᵏ"); axb.plot(x, phi.imag, "--", color=ORANGE, lw=1.8, label="Im φᵏ")
    axb.plot(np.arange(natom) * A0, np.zeros(natom), "o", ms=5, mfc="white", mec=INK)
    axb.axhline(0, color=GRID, lw=0.8); axb.set_xlim(x[0], x[-1]); axb.set_ylim(-1.4, 1.4)
    axb.set_xlabel("position along the chain x (Å)"); axb.legend(loc="upper right", fontsize=8.5, ncol=2)


anim = FuncAnimation(fig, draw2, frames=len(ks), interval=150)
save_and_show(anim, "02_bloch_function.gif", fps=6)
""")

# ============================================================================ video 3
md(r"""
## 3. Folding and unfolding

The primitive band is cut into $N$ pieces at multiples of $\pi/Na$ (one colour per piece).
Each piece slides by a multiple of $2\pi/Na$ into the supercell zone (shaded outside), and
then slides back: folding and unfolding are the same move, done in opposite directions.
""")

code(r"""
PIECE = [BLUE, ORANGE, GREEN, VIOLET]
s_vals = np.r_[np.zeros(6), np.linspace(0, 1, 24), np.ones(10), np.linspace(1, 0, 24), np.zeros(4)]
fig, axs3 = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, gridspec_kw=dict(wspace=0.08))


def draw3(i):
    s = s_vals[i]
    for ax, Nc in zip(axs3, (2, 3, 4)):
        ax.cla()
        edge = np.pi / (Nc * A0)
        ax.axvspan(-kz, -edge, color="#f1f0ec", lw=0); ax.axvspan(edge, kz, color="#f1f0ec", lw=0)
        G = 2 * edge                                          # supercell reciprocal vector
        piece = np.minimum((np.abs(kf) / edge + 1e-9).astype(int), Nc - 1)
        for m in range(Nc):
            for sgn in (-1, 1):
                sel = (piece == m) & (sgn * kf >= -1e-12)
                kk = kf[sel]
                n_shift = np.round(sgn * (m + 0.5) * edge / G)     # one shift for the whole piece
                Kfold = kk - n_shift * G                          # its place in the small zone
                ax.plot(kk + s * (Kfold - kk), Ep[sel], "-", color=PIECE[m], lw=2.4)
        for sgn in (-1, 1):
            ax.axvline(sgn * edge, color=MUTED, lw=0.8, ls="--")
        ax.set_xlim(-kz, kz); ax.axhline(0, color=MUTED, lw=0.6, ls=":")
        ax.set_xlabel("k (Å$^{-1}$)")
        ax.set_title("%d× supercell" % Nc, loc="left", weight="bold", color=INK)
    axs3[0].set_ylabel("E − E$_F$ (eV)")
    stage = "folding" if (i < 40 and s > 0) else ("unfolding" if s > 0 else "")
    fig.suptitle("Primitive band cut into N pieces  %s" % ("→ " + stage if stage else ""),
                 x=0.12, ha="left", weight="bold", color=INK)


anim = FuncAnimation(fig, draw3, frames=len(s_vals), interval=120)
save_and_show(anim, "03_folding_unfolding.gif", fps=8)
""")

# ============================================================================ video 4
md(r"""
## 4. Removing the phase: the unfolding test

The lowest orbital of the 4× cell at $K = 0.262$ Å$^{-1}$ ($\tfrac13$ of $2\pi/4a$) is tested
against its four candidate primitive wavevectors. In each row the coefficient on atom $j$ is
turned back by $e^{-ik_m t_j}$ (left); on the right the turned arrows are added head to tail.
For the right $k$ they line up and the sum is as long as possible ($W = 1$); for the others
they close into a polygon and the sum vanishes ($W = 0$).
""")

code(r"""
K0 = 2 * np.pi * (1 / 3) / (N * A0)
E4, C4 = ish.bands(S4, np.array([[K0, 0, 0], [K0 + 1e-3, 0, 0]]))
c = C4[0][:, 0]
cand4 = candidate_k(prim, sc, np.array([K0, 0, 0]))[:, 0]
cand4 = cand4[np.argsort(cand4)]
s_vals = np.r_[np.zeros(4), np.linspace(0, 1, 24), np.ones(14)]
fig, axs4 = plt.subplots(len(cand4), 2, figsize=(10, 9), gridspec_kw=dict(width_ratios=[2.2, 1], hspace=0.35))


def draw4(i):
    s = s_vals[i]
    for r, k in enumerate(cand4):
        ax, axs_ = axs4[r]
        ax.cla(); axs_.cla()
        st = c * np.exp(-1j * k * T4[:, 0] * s)
        st = st / np.abs(c).max()
        for j in range(N):
            ax.plot(j * 3 + np.cos(tc), np.sin(tc), color=GRID, lw=0.8)
            ax.annotate("", xy=(j * 3 + st[j].real, st[j].imag), xytext=(j * 3, 0),
                        arrowprops=dict(arrowstyle="-|>", color=COLS[j], lw=1.6, shrinkA=0, shrinkB=0))
        ax.set_xlim(-1.3, 3 * N - 1.7); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")
        Wk = abs(st.sum()) ** 2 / (N * np.sum(abs(st) ** 2))
        ax.set_title("candidate k = %.3f Å$^{-1}$ (%s of 2π/a)" % (k, frac(k * A0 / (2 * np.pi))),
                     loc="left", fontsize=9.5, color=INK)
        p0 = 0j
        for j in range(N):
            axs_.annotate("", xy=((p0 + st[j]).real, (p0 + st[j]).imag), xytext=(p0.real, p0.imag),
                          arrowprops=dict(arrowstyle="-|>", color=COLS[j], lw=1.4, shrinkA=0, shrinkB=0))
            p0 += st[j]
        axs_.set_xlim(-2.5, 4.5); axs_.set_ylim(-3, 3); axs_.set_aspect("equal"); axs_.axis("off")
        axs_.set_title("sum: W = %.2f" % Wk, loc="left", fontsize=9.5,
                       weight="bold" if Wk > 0.5 else "normal", color=INK)
    fig.suptitle("Turning each coefficient back by e$^{-ik t_j}$  (%.0f%% of the way)" % (100 * s),
                 x=0.1, ha="left", weight="bold", color=INK)


anim = FuncAnimation(fig, draw4, frames=len(s_vals), interval=120)
save_and_show(anim, "04_phase_removal.gif", fps=8)
""")

# ============================================================================ video 5
md(r"""
## 5. Dimerising the chain: from metal to gap

Atom 2 of the 2× cell moves by $\delta$ from 0 to 0.4 Å. The supercell orbitals are unfolded
onto the primitive zone (marker area = weight) over the band of the ideal chain. A gap opens
at $\pm\pi/2a$, shadow bands grow, and the two bands approach the $\sigma_g$ and $\sigma_u$
levels of an isolated H$_2$ with the short bond length (dashed).
""")

code(r"""
from pyscf.pbc import gto as pgto
from pyscf import dft as mdft


def dimer_chain(d):
    c_ = pgto.Cell()
    c_.atom = f"H 0 0 0; H {A0 + d} 0 0"
    c_.a = [[2 * A0, 0, 0], [0, 15, 0], [0, 0, 15]]
    c_.basis, c_.unit, c_.dimension, c_.verbose = "sto-3g", "A", 1, 0
    c_.low_dim_ft_type = "inf_vacuum"
    return c_.build()


def h2_levels(r):
    m_ = mgto.M(atom=f"H 0 0 0; H {r} 0 0", basis="sto-3g", unit="A", verbose=0)
    mf_ = mdft.RKS(m_); mf_.xc = "pbe"; mf_.kernel()
    return mf_.mo_energy * HA


T2 = np.array([[0, 0, 0], [A0, 0, 0]])
deltas = np.round(np.arange(0, 0.401, 0.02), 3)
Kd = np.linspace(0, np.pi / (2 * A0), 31)
dframes = []
for d in deltas:
    R_ = ish.run(dimer_chain(d), [12, 1, 1], smearing=0.001)
    E_, C_ = ish.bands(R_, np.column_stack([Kd, 0 * Kd, 0 * Kd]))
    pts = []
    for iK, K in enumerate(Kd):
        Cm = np.array(C_[iK], complex)
        if abs(E_[iK, 1] - E_[iK, 0]) < 1e-4:           # degenerate pair: recombine
            v = np.exp(1j * K * T2[:, 0]) / np.sqrt(2)
            _, U = np.linalg.eigh(Cm.conj().T @ np.outer(v, v.conj()) @ Cm)
            Cm = Cm @ U
        for k in (K, K - np.pi / A0):
            w = weights(Cm, np.array([k, 0, 0]), np.zeros(2, int), T2, 1)
            for b in range(2):
                for sg in (1, -1):
                    pts.append((sg * k, E_[iK, b] * HA - EF, w[b]))
    gap = (E_[-1, 1] - E_[-1, 0]) * HA
    mo = h2_levels(A0 - d) - EF if d > 0 else None
    dframes.append(dict(d=d, pts=np.array(pts), gap=gap, mo=mo))
print("dimer frames:", len(dframes))
fig, ax5 = plt.subplots(figsize=(8, 4.8))


def draw5(i):
    f = dframes[i]
    ax5.cla()
    ax5.plot(kf, Ep, "-", color=GRID, lw=3, zorder=0)
    p_ = f["pts"]; m = p_[:, 2] > 0.01
    ax5.scatter(p_[m, 0], p_[m, 1], s=30 * p_[m, 2], color=ORANGE, lw=0, zorder=2)
    if f["mo"] is not None:
        for e, nm in zip(f["mo"][:2], ("σ$_g$", "σ$_u$")):
            ax5.axhline(e, color=INK, lw=0.9, ls="--")
            ax5.text(-kz * 0.98, e + 0.08, nm + " of H$_2$", fontsize=8, color=INK)
    for x_ in (-np.pi / (2 * A0), np.pi / (2 * A0)):
        ax5.axvline(x_, color=GRID, lw=0.8)
    ax5.axhline(0, color=MUTED, lw=0.6, ls=":")
    ax5.set_xlim(-kz, kz); ax5.set_ylim(Ep.min() - 0.8, Ep.max() + 0.8)
    ax5.set_xlabel("k (Å$^{-1}$)"); ax5.set_ylabel("E − E$_F$ (eV)")
    ax5.set_title("δ = %.2f Å   (bonds %.2f and %.2f Å)    gap at π/2a = %.2f eV"
                  % (f["d"], A0 - f["d"], A0 + f["d"], f["gap"]), loc="left", weight="bold", color=INK)


anim = FuncAnimation(fig, draw5, frames=len(dframes), interval=250)
save_and_show(anim, "05_dimerisation.gif", fps=4)
""")

# ============================================================================ video 6
md(r"""
## 6. One orbital, two cells, in real space

$k$ sweeps from $\Gamma$ to the zone edge. Top: the crystalline orbital of the primitive cell,
$a(k)\sum_R e^{ikR}\chi_{1s}(x-R)$. Bottom: the same orbital built from the coefficients of the
4× supercell, $\sum_L e^{iKL}\sum_j c_j(K)\chi_{1s}(x-t_j-L)$, at the $K$ and band onto which
$k$ folds, multiplied by $\sqrt N = 2$ because the supercell normalises the orbital over four
atoms instead of one (the factor $1/\sqrt N$ of the paper). The two curves coincide at every frame (global phase fixed on the atom at
$x = 0$); only the labels differ.
""")

code(r"""
x = np.linspace(-1.0, 22.8, 1500)
ks6 = np.linspace(0.02, np.pi / A0 - 0.02, 30)
G4 = 2 * np.pi / (N * A0)
fr6 = []
for k in ks6:
    Kk = k - np.round(k / G4) * G4
    Ep_, Cp_ = ish.bands(P, np.array([[k, 0, 0], [k + 1e-3, 0, 0]]))
    psi_p = Cp_[0][0, 0] * sum(np.exp(1j * k * n * A0) * chi(x - n * A0) for n in range(-6, 18))
    E4_, C4_ = ish.bands(S4, np.array([[Kk, 0, 0], [Kk + 1e-3, 0, 0]]))
    w = weights(C4_[0], np.array([k, 0, 0]), np.zeros(N, int), T4, 1)
    b = int(np.argmax(w)); cc = C4_[0][:, b]
    psi_s = np.sqrt(N) * sum(np.exp(1j * Kk * l * N * A0) * cc[j] * chi(x - j * A0 - l * N * A0)
                             for l in range(-2, 6) for j in range(N))   # x sqrt(N): per primitive cell
    i0 = np.argmin(abs(x))
    psi_p = psi_p * np.conj(psi_p[i0]) / abs(psi_p[i0])
    psi_s = psi_s * np.conj(psi_s[i0]) / abs(psi_s[i0])
    fr6.append(dict(k=k, K=Kk, b=b, w=w[b], pp=psi_p, ps=psi_s, diff=np.abs(psi_p - psi_s).max()))
print("largest difference primitive vs 4x: %.1e" % max(f["diff"] for f in fr6))
fig, axs6 = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True, gridspec_kw=dict(hspace=0.35))


def draw6(i):
    f = fr6[i]
    for ax, ps, ttl in ((axs6[0], f["pp"], "primitive cell:  k = %.3f Å$^{-1}$ = %s of 2π/a"
                         % (f["k"], frac(f["k"] * A0 / (2 * np.pi)))),
                        (axs6[1], f["ps"], "4× supercell (× √4):  K = %.3f Å$^{-1}$ = %s of 2π/4a, band %d, W = %.3f"
                         % (f["K"], frac(f["K"] * N * A0 / (2 * np.pi)), f["b"] + 1, f["w"]))):
        ax.cla()
        for l in range(0, 6, 2):
            ax.axvspan(l * N * A0 - A0 / 2, (l + 1) * N * A0 - A0 / 2, color="#f1f0ec", lw=0)
        ax.plot(x, ps.real, "-", color=BLUE, lw=1.8, label="Re ψ")
        ax.plot(x, ps.imag, "--", color=ORANGE, lw=1.5, label="Im ψ")
        ax.plot(np.arange(12) * A0, np.zeros(12), "o", ms=4, mfc="white", mec=INK)
        ax.axhline(0, color=GRID, lw=0.8); ax.set_ylim(-0.75, 0.75); ax.set_xlim(x[0], x[-1])
        ax.set_title(ttl, loc="left", weight="bold", color=INK, fontsize=10)
    axs6[0].legend(loc="upper right", fontsize=8.5, ncol=2)
    axs6[1].set_xlabel("x (Å)   (shaded: alternate 4× supercells)")


anim = FuncAnimation(fig, draw6, frames=len(fr6), interval=200)
save_and_show(anim, "06_same_orbital_two_cells.gif", fps=5)
""")

md(r"""
## Further ideas

- **Graphene**: the Dirac cones of K and K$'$ folding onto $\Gamma$ of the $3\times3$ cell.
- **Si–Ge**: the sixteen configurations one after the other, ordered by Ge content.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(HERE, "videos.ipynb"))
print("written videos.ipynb with", len(cells), "cells")
