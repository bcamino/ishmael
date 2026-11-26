"""Li chain (a = 3.0 Å, PBE/STO-3G, smearing 0.001 Ha): several AOs per atom.

figLi1_aos.png       (a) Li 1s, 2s, 2p (STO-3G); (b) overlaps between neighbours, by AO pair;
                     (c) the three kinds of neighbour overlap: s-s, p-sigma, p-pi
figLi2_bands.png     bands of the primitive chain coloured by orbital character
figLi3_coeffs.png    (a) s and p character of the two sigma bands vs k; (b) |a_2px/a_2s| and
                     its phase (always +-90 deg)
figLi4_orbitals.png  crystalline orbitals Re/Im psi_k(x, y) in a plane through the chain
figLi5_supercell.png 2x supercell: (a) bands over the folded primitive bands, (b) unfolded,
                     coloured by character
Data in data/li_chain_*.npz; numbers for the text are printed.
"""
import os, sys
from fractions import Fraction
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from pyscf import gto
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

A0, HA, BOHR = 3.0, 27.211386, 0.52917721092
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID, SHADE = "#1f1f1e", "#6b6a64", "#e4e3de", "#f1f0ec"
C_CORE, C_S, C_PS, C_PP = "#6b6a64", "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})
LABS = ["1s", "2s", "2p$_x$", "2p$_y$", "2p$_z$"]


def frac_str(f):
    fr = Fraction(float(f)).limit_denominator(48)
    if fr == 0:
        return "0"
    s = f"{abs(fr.numerator)}" if fr.denominator == 1 else f"{abs(fr.numerator)}/{fr.denominator}"
    return ("−" if fr < 0 else "") + s


def top_axis(ax, A=A0, ticks=(0, 1 / 8, 1 / 4, 3 / 8, 1 / 2), label="k (units of 2π/a)"):
    s = ax.secondary_xaxis("top", functions=(lambda x: x * A / (2 * np.pi), lambda f: f * 2 * np.pi / A))
    s.set_xticks(ticks); s.set_xticklabels([frac_str(t) for t in ticks], fontsize=8)
    s.set_xlabel(label, fontsize=9)


def character(C, S):
    """Mulliken populations per AO of every orbital: [nao, nmo], columns sum to 1."""
    return np.real(C.conj() * (S @ C))


def colour(pop):
    """Mix the character colours: core, s, p-sigma, p-pi (pop has 5 AO entries)."""
    w = np.array([pop[0], pop[1], pop[2], pop[3] + pop[4]]).clip(0)
    w = w / w.sum()
    cols = np.array([to_rgb(c) for c in (C_CORE, C_S, C_PS, C_PP)])
    return tuple(w @ cols)


# ------------------------------------------------------------------ calculations
prim = ish.chain("Li", A0)
P = ish.run(prim, [24, 1, 1], smearing=0.001)
occ = np.array(P["mf"].mo_occ)
EF = 0.5 * (max(P["eps"][occ > 1.5]) + min(P["eps"][occ < 0.5])) * HA
iF = np.argmin(abs(occ[:, 1] - 1.0)); EF = P["eps"][iF, 1] * HA       # half-filled level
kfine = np.linspace(0, 0.5, 121)
kpts_f = prim.get_abs_kpts(np.array([[f, 0, 0] for f in kfine]))
Ef, Cf = P["mf"].get_bands(kpts_f)
Ef, Cf = np.array(Ef) * HA - EF, np.array(Cf)              # energies relative to E_F
YLO, YHI = -4.2 - EF, 10 - EF                               # same window as before, shifted
Sf = np.array(prim.pbc_intor("int1e_ovlp", kpts=kpts_f))
popf = np.array([character(Cf[i], Sf[i]) for i in range(len(kfine))])     # [nk, nao, nmo]
kabs = 2 * np.pi * kfine / A0
np.savez(os.path.join(HERE, "data", "li_chain_prim_a3.0_nk24.npz"), kfrac=P["kfrac"], kpts=P["kpts"],
         eps=P["eps"], C=P["C"], S=P["S"], E=P["E"], occ=occ)

sc = ish.supercell(prim, [2, 1, 1])
R2 = ish.run(sc, [12, 1, 1], smearing=0.001)
np.savez(os.path.join(HERE, "data", "li_chain_2x_a3.0_nk12.npz"), kfrac=R2["kfrac"], kpts=R2["kpts"],
         eps=R2["eps"], C=R2["C"], E=R2["E"])
U2 = ish.unfold(prim, R2)
W2 = np.array([u["W"] for u in U2])
print(f"primitive E = {P['E']:.8f} Ha; 2x E/2 - E_prim = {(R2['E']/2 - P['E'])*1e6:+.3f} uHa; "
      f"sum W in [{W2.sum(1).min():.6f}, {W2.sum(1).max():.6f}], min max W = {W2.max(1).min():.6f}")
print(f"E_F = {EF:.3f} eV")

# ================================================================== Figure Li1: AOs
bas = gto.basis.load("sto-3g", "Li")


def radial(shell, r):
    l = shell[0]
    rb = r / BOHR
    return sum(c * (2 * a / np.pi) ** 0.75 * (2 * np.sqrt(a)) ** l * rb ** l * np.exp(-a * rb ** 2)
               for a, c in shell[1:])


fig = plt.figure(figsize=(12, 7.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.62], hspace=0.55, wspace=0.28)
ax = fig.add_subplot(gs[0, 0])
r = np.linspace(0, 4.5, 800)
for sh, lab, col in zip(bas, ("1s (core) ÷ 5", "2s", "2p (along its axis)"), (C_CORE, C_S, C_PS)):
    v = radial(sh, r)
    v = v / np.sqrt(np.trapezoid(4 * np.pi * (r / BOHR) ** 2 * v ** 2 * (1 / 3 if sh[0] else 1), r / BOHR))
    if sh[0] == 0 and sh is bas[0]:
        v = v / 5
    ax.plot(r, v, "-", color=col, lw=1.8, label=lab)
for d, t in ((A0 / 2, "a/2"), (A0, "a (next atom)")):
    ax.axvline(d, color=MUTED, lw=0.8, ls=":"); ax.text(d + 0.05, 0.24, t, fontsize=8, color=MUTED)
ax.axhline(0, color=GRID, lw=0.8)
ax.set_xlabel("r (Å)"); ax.set_ylabel("χ (bohr$^{-3/2}$)"); ax.legend(fontsize=8)
ax.set_title("(a) Li AOs, STO-3G:\n1s + an sp shell (2s, 2p$_{x,y,z}$)", loc="left", fontsize=10,
             weight="bold", color=INK)

m2 = gto.M(atom=f"Li 0 0 0; Li {A0} 0 0", basis="sto-3g", unit="A", spin=0, verbose=0)
S2 = m2.intor("int1e_ovlp")
pairs = [("1s–1s", 0, 5, C_CORE), ("2s–2s", 1, 6, C_S), ("2s–2p$_x$", 1, 7, C_PS),
         ("2p$_x$–2p$_x$ (σ)", 2, 7, C_PS), ("2p$_y$–2p$_y$ (π)", 3, 8, C_PP)]
ax = fig.add_subplot(gs[0, 1])
vals = [S2[i, j] for _, i, j, _ in pairs]
ax.bar(range(len(pairs)), vals, color=[p[3] for p in pairs], width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + (0.02 if v >= 0 else -0.06), f"{v:+.3f}" if abs(v) > 1e-3 else f"{v:.0e}",
            ha="center", fontsize=8, color=INK)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(range(len(pairs))); ax.set_xticklabels([p[0] for p in pairs], rotation=30, ha="right", fontsize=8)
ax.set_ylabel("⟨χ$_\\mu$(0)|χ$_\\nu$(a)⟩")
ax.set_title("(b) Overlap with the first neighbour\n(a = 3 Å)", loc="left", fontsize=10,
             weight="bold", color=INK)
print("first-neighbour overlaps:", {p[0]: round(v, 4) for p, v in zip(pairs, vals)})

# (c) the three geometries of neighbour overlap as maps
X, Y = np.meshgrid(np.linspace(-1.8, A0 + 1.8, 260), np.linspace(-2.2, 2.2, 160))
coords = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)] / BOHR
ao2 = m2.eval_gto("GTOval_sph", coords)
sub = gs[1, :].subgridspec(1, 3, wspace=0.08)
for r_, (name, i, j, sign) in enumerate((("2s + 2s: σ, bonding", 1, 6, 1),
                                         ("2p$_x$ + 2p$_x$: σ, antibonding", 2, 7, 1),
                                         ("2p$_y$ + 2p$_y$: π, bonding", 3, 8, 1))):
    ax = fig.add_subplot(sub[r_])
    Z = (ao2[:, i] + sign * ao2[:, j]).reshape(X.shape)
    vm = abs(Z).max()
    ax.pcolormesh(X, Y, Z, cmap="RdBu_r", vmin=-vm, vmax=vm, shading="auto")
    ax.contour(X, Y, Z, levels=[0], colors=INK, linewidths=0.6, linestyles="--")
    ax.plot([0, A0], [0, 0], "o", ms=3, color=INK)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.01, 0.97, name, transform=ax.transAxes, va="top", fontsize=8, color=INK)
    if r_ == 0:
        ax.set_title("(c) The same AO on two neighbouring atoms, added in phase (as at k = 0); "
                     "red > 0, blue < 0, dashed: nodes", loc="left", fontsize=10, weight="bold",
                     color=INK)

fig.savefig(os.path.join(OUT, "figLi1_aos.png"), bbox_inches="tight")
plt.close(fig)

# ================================================================== Figure Li2: bands
fig, (axt, axb) = plt.subplots(2, 1, figsize=(7.5, 6.4), sharex=True,
                               gridspec_kw=dict(height_ratios=[3, 1], hspace=0.08))
for ax in (axt, axb):
    for n in range(Ef.shape[1]):
        cols = [colour(popf[i, :, n]) for i in range(len(kfine))]
        ax.scatter(kabs, Ef[:, n], c=cols, s=9, lw=0)
    ax.axvline(np.pi / (2 * A0), color=MUTED, lw=0.7, ls=":")
axt.axhline(0, color=MUTED, lw=0.8, ls="--")
axt.text(np.pi / A0, 0.2, "E$_F$ ", ha="right", fontsize=9, color=MUTED)
axt.set_ylim(YLO, YHI); axb.set_ylim(-48.6 - EF, -48.2 - EF)
axt.spines["bottom"].set_visible(False); axb.spines["top"].set_visible(False)
axt.tick_params(bottom=False)
axb.set_xlim(0, np.pi / A0); axb.set_xlabel("k (Å⁻¹)")
axt.set_ylabel("E − E$_F$ (eV)"); axb.set_ylabel("core")
top_axis(axt)
for c, l in ((C_S, "2s"), (C_PS, "2p$_x$ (σ)"), (C_PP, "2p$_y$, 2p$_z$ (π)"), (C_CORE, "1s (core)")):
    axt.scatter([], [], c=c, s=25, label=l)
axt.legend(loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.0))
i0 = np.argmin(abs(kfine - 0.3))
axt.annotate("lower σ band:\n2s at Γ → 2p$_x$ at π/a", (kabs[i0], Ef[i0, 1]), xytext=(-110, -38),
             textcoords="offset points", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
i1 = np.argmin(abs(kfine - 0.12))
axt.annotate("upper σ band:\n2p$_x$ at Γ → 2s at π/a", (kabs[i1], Ef[i1, 4]), xytext=(25, 8),
             textcoords="offset points", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
i2 = np.argmin(abs(kfine - 0.2))
pi_b = [n for n in range(Ef.shape[1]) if popf[i2, 3, n] + popf[i2, 4, n] > 0.5][0]
axt.annotate("π bands (doubly degenerate)", (kabs[i2], Ef[i2, pi_b]), xytext=(-20, 40),
             textcoords="offset points", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
axb.text(0.02, -48.27 - EF, "1s core band: width %.0f meV" % ((Ef[:, 0].max() - Ef[:, 0].min()) * 1000),
         fontsize=8, color=INK)
axt.set_title("Li chain, a = 3.0 Å: bands coloured by orbital character", loc="left",
              fontsize=10.5, weight="bold", color=INK, pad=30)
fig.savefig(os.path.join(OUT, "figLi2_bands.png"), bbox_inches="tight")
plt.close(fig)
print("core band width (meV):", (Ef[:, 0].max() - Ef[:, 0].min()) * 1000)

# ================================================================== Figure Li3: coefficients
# follow the two sigma bands by character (they are bands 1 and the highest sigma one)
sig = []
for i in range(len(kfine)):
    pis = popf[i, 3] + popf[i, 4]
    idx = [n for n in range(Ef.shape[1]) if pis[n] < 0.5 and popf[i, 0, n] < 0.5]
    sig.append(sorted(idx, key=lambda n: Ef[i, n]))
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw=dict(wspace=0.3))
for b, (ls, name) in enumerate((("-", "lower σ band"), ("--", "upper σ band"))):
    ps = np.array([popf[i, 1, sig[i][b]] for i in range(len(kfine))])
    pp = np.array([popf[i, 2, sig[i][b]] for i in range(len(kfine))])
    axs[0].plot(kabs, ps, ls, color=C_S, lw=1.8, label=f"{name}: 2s")
    axs[0].plot(kabs, pp, ls, color=C_PS, lw=1.8, label=f"{name}: 2p$_x$")
    ratio = np.array([Cf[i, 2, sig[i][b]] / Cf[i, 1, sig[i][b]] for i in range(len(kfine))])
    ok = (kfine > 0.01) & (kfine < 0.49)
    axs[1].plot(kabs[ok], abs(ratio[ok]), ls, color=INK, lw=1.6, label=f"{name}")
    if b == 0:
        ph = np.degrees(np.angle(ratio[ok]))
        print("phase of a_2px/a_2s, lower sigma band: %.2f to %.2f deg" % (ph.min(), ph.max()))
iF2 = np.argmin(abs(kfine - 0.25))
for ax in axs:
    ax.axvline(np.pi / (2 * A0), color=MUTED, lw=0.7, ls=":")
    ax.set_xlim(0, np.pi / A0); ax.set_xlabel("k (Å⁻¹)"); top_axis(ax)
axs[0].set_ylabel("character (Mulliken population)"); axs[0].set_ylim(-0.03, 1.05)
axs[0].legend(fontsize=7.5, loc="center left")
axs[0].set_title("(a) s and p character of the σ bands", loc="left", fontsize=10.5,
                 weight="bold", color=INK, pad=28)
axs[1].set_yscale("log"); axs[1].set_ylabel("|a$_{2p_x}$ / a$_{2s}$|")
axs[1].legend(fontsize=8)
axs[1].set_title("(b) Ratio of the coefficients (its phase is ±90° at every k)", loc="left",
                 fontsize=10.5, weight="bold", color=INK, pad=28)
fig.savefig(os.path.join(OUT, "figLi3_coeffs.png"), bbox_inches="tight")
plt.close(fig)
print("lower sigma band at k_F: 2s %.2f, 2px %.2f" % (popf[iF2, 1, sig[iF2][0]], popf[iF2, 2, sig[iF2][0]]))

# ================================================================== Figure Li4: orbitals
nat = 9
chainmol = gto.M(atom="; ".join(f"Li {n*A0} 0 0" for n in range(-3, nat + 3)), basis="sto-3g",
                 unit="A", spin=1 if (nat + 6) % 2 else 0, verbose=0)
X, Y = np.meshgrid(np.linspace(-1.5, 3 * A0 + 1.5, 420), np.linspace(-2.6, 2.6, 170))
coords = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)] / BOHR
aos = chainmol.eval_gto("GTOval_sph", coords)                        # [ngrid, 5 * natoms]
ns = np.arange(-3, nat + 3)


def psi_map(kf, n):
    """psi_k(x, y) of band n at fractional k, from the coefficients of the primitive cell."""
    kp = prim.get_abs_kpts(np.array([[kf, 0, 0], [0.137, 0, 0]]))   # 2nd point: a PySCF
    e, c = P["mf"].get_bands(kp)                                    # dtype quirk at Gamma
    c = np.array(c)[0][:, n]
    k = 2 * np.pi * kf / A0
    psi = np.zeros(X.size, complex)
    for i, nn in enumerate(ns):
        psi += np.exp(1j * k * nn * A0) * (aos[:, 5 * i:5 * i + 5] @ c)
    far = (np.min([np.hypot(X - nn * A0, Y) for nn in ns], axis=0) > 0.6).ravel()
    j = np.argmax(np.abs(psi) * far)                                    # global phase fixed
    psi *= np.exp(-1j * np.angle(psi[j]))                               # away from the nuclei
    return psi.reshape(X.shape), np.array(e)[0][n] * HA - EF


cases = [(0.0, 1, "lower σ band, k = 0 (Γ): 2s, bonding"),
         (0.25, 1, "lower σ band, k = π/2a (E$_F$): 2s + 2p$_x$"),
         (0.5, 1, "lower σ band, k = π/a: 2p$_x$, each lobe bonding"),
         (0.0, 2, "π band, k = 0: 2p$_y$, bonding")]
fig, axs = plt.subplots(len(cases), 2, figsize=(12, 1.9 * len(cases) + 0.6),
                        gridspec_kw=dict(hspace=0.45, wspace=0.05))
for r_, (kf, n, title) in enumerate(cases):
    psi, e = psi_map(kf, n)
    far = np.min([np.hypot(X - nn * A0, Y) for nn in ns], axis=0) > 0.6    # away from nuclei
    vm = np.abs(psi)[far].max()
    for c_, (part, name) in enumerate(((psi.real, "Re ψ"), (psi.imag, "Im ψ"))):
        ax = axs[r_, c_]
        ax.pcolormesh(X, Y, part, cmap="RdBu_r", vmin=-vm, vmax=vm, shading="auto")
        if np.abs(part)[far].max() > 0.02 * vm:
            ax.contour(X, Y, part, levels=[0], colors=INK, linewidths=0.5, linestyles="--")
        ax.plot(np.arange(-1, 5) * A0, np.zeros(6), "o", ms=3, color=INK)
        ax.set_xlim(X.min(), X.max()); ax.set_aspect("equal"); ax.set_yticks([])
        if r_ < len(cases) - 1:
            ax.set_xticks([])
        else:
            ax.set_xlabel("x (Å)")
        ax.set_title(f"{name}: {title}  ({e:.2f} eV)" if c_ == 0 else
                     (name if np.abs(part)[far].max() > 0.02 * vm else name + " = 0"),
                     loc="left", fontsize=9, color=INK)
fig.savefig(os.path.join(OUT, "figLi4_orbitals.png"), bbox_inches="tight")
plt.close(fig)

# ================================================================== Figure Li5: 2x supercell
edge = np.pi / (2 * A0)
Kfine2 = np.linspace(0, 0.5, 61)
Kc = sc.get_abs_kpts(np.array([[f, 0, 0] for f in Kfine2]))
Es, _ = R2["mf"].get_bands(Kc)
Es = np.array(Es) * HA - EF
Kdisc = np.array([1, 3, 5]) / 12.0                     # a few K points of the 2x zone (2pi/A)
Kd = sc.get_abs_kpts(np.array([[f, 0, 0] for f in Kdisc]))
Ed, Cd = R2["mf"].get_bands(Kd)
Ed, Cd = np.array(Ed) * HA - EF, np.array(Cd)
Sd = np.array(sc.pbc_intor("int1e_ovlp", kpts=Kd))
prim_ao, trans = ish.ao_map(prim, sc)
res = dict(cell=sc, kpts=Kd / BOHR, C=Cd, eps=Ed / HA)
unfK = ish.unfold(prim, res)
MK = ["o", "s", "D"]

fig = plt.figure(figsize=(12, 4.8))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.12)
ax = fig.add_subplot(gs[0])
ax.axvspan(edge, np.pi / A0, color=SHADE, lw=0)
ax.text(edge / 2, 9.4 - EF, "piece 1", ha="center", fontsize=8, color=MUTED)
ax.text(1.5 * edge, 9.4 - EF, "piece 2", ha="center", fontsize=8, color=MUTED)
for n in range(Ef.shape[1]):
    ax.plot(kabs, Ef[:, n], "-", color=INK, lw=4, alpha=0.15, label="primitive bands" if n == 0 else None)
for n in range(Es.shape[1]):
    ax.plot(Kc[:, 0] / BOHR, Es[:, n], "-", color="#2a78d6", lw=1.4,
            label="2× supercell bands" if n == 0 else None)
for iK, u in enumerate(unfK):
    for b in range(len(u["E"])):
        if YLO < u["E"][b] * HA < YHI:
            ax.plot(u["K"][0], u["E"][b] * HA, MK[iK], ms=5, mfc="white", mec=INK, mew=1.0, zorder=5)
ax.axvline(edge, color="#2a78d6", lw=1, ls="--"); ax.axhline(0, color=MUTED, lw=0.7, ls=":")
ax.text(edge, -3.9 - EF, " zone edge of 2×", fontsize=7.5, color="#2a78d6")
ax.set_xlim(0, np.pi / A0); ax.set_ylim(YLO, YHI)
ax.set_xlabel("k (Å⁻¹)"); ax.set_ylabel("E − E$_F$ (eV)")
ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.93))
s1 = ax.secondary_xaxis("top", functions=(lambda x: x * 2 * A0 / (2 * np.pi), lambda f: f * 2 * np.pi / (2 * A0)))
s1.set_xticks([0, 1 / 4, 1 / 2, 3 / 4, 1]); s1.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"], fontsize=8, color="#2a78d6")
s1.set_xlabel("K (units of 2π/2a, supercell)", fontsize=9, color="#2a78d6")
ax.set_title("(a) Folded: 10 supercell bands at every K\n(symbols: three K points used in (b))",
             loc="left", fontsize=10, weight="bold", color=INK, pad=30)

ax = fig.add_subplot(gs[1])
kk = np.r_[-kabs[::-1], kabs]
for n in range(Ef.shape[1]):
    ax.plot(kk, np.r_[Ef[::-1, n], Ef[:, n]], "-", color=INK, lw=4, alpha=0.12)
for iK, u in enumerate(unfK):
    popK = character(u["C"], Sd[iK])
    popP = np.zeros((5, popK.shape[1])); np.add.at(popP, prim_ao, popK)
    for b in range(len(u["E"])):
        m = np.argmax(u["W"][:, b]); e = u["E"][b] * HA
        if not (YLO < e < YHI):
            continue
        ax.plot(u["k"][m, 0], e, MK[iK], ms=7, color=colour(popP[:, b]), mec=INK, mew=0.6, zorder=5)
    if iK == 1:   # arrows for one K: from the supercell K to the unfolded k
        for b in range(len(u["E"])):
            m = np.argmax(u["W"][:, b]); e = u["E"][b] * HA
            if YLO < e < 10 and abs(u["k"][m, 0] - u["K"][0]) > 1e-6:
                ax.annotate("", xy=(u["k"][m, 0], e), xytext=(u["K"][0], e),
                            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, ls="--",
                                            mutation_scale=8), zorder=4)
                ax.plot(u["K"][0], e, MK[iK], ms=6, mfc="white", mec=MUTED, mew=0.8, zorder=4)
ax.axvspan(-edge, edge, color="#2a78d6", alpha=0.06, lw=0)
ax.axhline(0, color=MUTED, lw=0.7, ls=":")
ax.set_xlim(-np.pi / A0, np.pi / A0); ax.set_ylim(YLO, YHI); ax.set_yticklabels([])
ax.set_xlabel("k (Å⁻¹)")
top_axis(ax, ticks=(-1 / 2, -1 / 4, 0, 1 / 4, 1 / 2), label="k (units of 2π/a, primitive)")
for c, l in ((C_S, "2s"), (C_PS, "2p$_x$ (σ)"), (C_PP, "2p$_{y,z}$ (π)")):
    ax.plot([], [], "o", color=c, ms=6, label=l)
for iK, f in enumerate(Kdisc):
    ax.plot([], [], MK[iK], mfc="white", mec=INK, ms=6, label=f"K = {frac_str(f)} of 2π/2a")
ax.legend(loc="upper center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, -0.13))
ax.set_title("(b) Unfolded: each supercell orbital moved to its primitive k\n(arrows: the orbitals "
             "at K = 1/4 of 2π/2a that move; blue band: supercell zone)", loc="left", fontsize=10,
             weight="bold", color=INK, pad=30)
fig.savefig(os.path.join(OUT, "figLi5_supercell.png"), bbox_inches="tight")
plt.close(fig)

# a worked 2x example: the same phase on every AO of an atom
kf2 = R2["kfrac"][:, 0]
i = np.argmin(abs(kf2 - 1 / 12))
C = R2["C"][i]; E = R2["eps"][i] * HA
print(f"2x, K = {kf2[i]:.4f} of 2pi/A ({R2['kpts'][i,0]:.4f} 1/Å): AO order {sc.ao_labels()}")
for n in range(C.shape[1]):
    c = C[:, n]
    ratios = [c[mu + 5] / c[mu] for mu in range(5) if abs(c[mu]) > 1e-3]
    angs = [np.degrees(np.angle(r_)) for r_ in ratios]
    if E[n] < YHI:
        print(f"  band {n}: E = {E[n]:7.3f} eV, |c| on atom 1 = {np.round(abs(c[:5]), 4)}, "
              f"arg(c_atom2/c_atom1) per AO = {np.round(angs, 2)}")
print("done")
