"""Build the classroom exercise notebooks from one source.

    exercises.ipynb            student version (solution cells replaced by stubs)
    exercises_solutions.ipynb  instructor version (stubs removed, solutions kept)

Each cell is (kind, source, role): kind "md" or "code"; role None (both versions),
"sol" (solutions only) or "stub" (student only). Run:  python make_notebooks.py
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
C = []


def md(s, role=None):
    C.append(("md", s.strip("\n"), role))


def code(s, role=None):
    C.append(("code", s.strip("\n"), role))


def sol(s):
    code(s, "sol")


def stub(s="# YOUR CODE HERE\n"):
    code(s, "stub")


def answer(s):
    md("**Answer.** " + s.strip(), "sol")
    md("**Your answer:** _double-click to write here_", "stub")


# =========================================================================== intro
md(r"""
__BADGE__# Folding and unfolding bands in an LCAO code: exercises

These exercises go with the paper *Band folding and unfolding for chemists: from molecular
orbitals to crystalline orbitals* (section numbers below refer to it). Every calculation runs in a few seconds to a minute on a laptop with
[PySCF](https://pyscf.org), a free Gaussian-basis (LCAO) code with periodic boundary conditions.
The notebook also runs on Google Colab: the first code cell installs PySCF there (about a minute).

**What you will do**

1. Compute the band of Hoffmann's hydrogen chain and compare it with tight binding (§3.1).
2. Build Bloch functions by hand and check how the code normalises them (§3.2–3.3).
3. Compute the same chain in a 2× supercell, see the problem, and read its coefficients (§3.4–3.5).
4. Write your own unfolding routine and test it on 2×, 3× and 4× supercells (§3.6–3.8).
5. Find which wavevectors fold together in graphene and silicon (§4).
6. Repeat the analysis for the Li chain, with five atomic orbitals per atom (SI, §S4).
7. Go beyond the perfect supercell: dimerise the chain and remove an atom (§5).
8. Explore: stretch the chain, change the basis set or the method.

**How to work.** Many exercises begin with **Predict**. Write your prediction *before*
running anything; most of the learning happens when the computer disagrees with you.
Cells marked `# YOUR CODE HERE` are for you to fill in.

**Notation.** As in the paper: $\chi_{1s}$ is the H 1s atomic orbital, $\phi^k$ a Bloch
function, $a(k)$ the coefficient of the primitive cell, $c_j(K)$ the coefficient of atom $j$ of a
supercell at its wavevector $K$, and $W$ the unfolding weight.

**Units.** PySCF works in bohr and hartree. The helper functions below convert to
Å, Å⁻¹ and eV, which we use everywhere. Wavevectors along the chain are also given as
fractions of $2\pi/a$ ("fractional k").
""")

code(r"""
import os, sys
if "google.colab" in sys.modules:                   # on Google Colab: install PySCF and ishmael
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyscf",
                    "git+https://github.com/bcamino/ishmael"], check=True)
else:
    sys.path.insert(0, os.path.abspath(".."))       # the ishmael package of this repository
import numpy as np
import matplotlib.pyplot as plt
from pyscf import gto
from pyscf.pbc import gto as pgto
import warnings
import ishmael as ish

# PySCF warns that one (or three) electrons per cell do not match spin 0; for a closed-shell
# metal with k points this is expected, so we silence it.
warnings.filterwarnings("ignore", message="Electron number")
HA, BOHR = 27.211386, 0.52917721092                # eV per hartree, Å per bohr
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def bands(res, kfrac):
    # Bands (eV) and orbitals of a converged SCF `res` at fractional k along the chain.
    # Returns k (1/Å), energies [nk, nbands], coefficients [nk, nao, nbands].
    kfrac = np.atleast_1d(np.asarray(kfrac, float))
    one = len(kfrac) == 1
    kf = np.append(kfrac, 0.123) if one else kfrac   # get_bands wants >= 2 k points
    kpts = res["cell"].get_abs_kpts(np.array([[f, 0, 0] for f in kf]))
    e, c = res["mf"].get_bands(kpts)
    k, e, c = kpts[:, 0] / BOHR, np.array(e) * HA, np.array(c)
    return (k[:1], e[:1], c[:1]) if one else (k, e, c)


def fermi_level(res):
    # Energy (eV) of the level closest to half occupation (a metal), else the HOMO.
    occ, eps = np.array(res["mf"].mo_occ), res["eps"]
    i = np.unravel_index(np.argmin(abs(occ - 1.0)), occ.shape)
    return eps[i] * HA if abs(occ[i] - 1) < 0.5 else eps[occ > 1].max() * HA
""")

md(r"""
`ish.chain(element, a)` builds a one-dimensional chain (one atom per cell, along *x*), and
`ish.run(cell, [nk, 1, 1], smearing=...)` runs a PBE calculation on `nk` k points. The
result is a dictionary that includes `kpts` (Å⁻¹), `kfrac`, `eps` (orbital energies in
hartree, `[nk, nbands]`), `C` (coefficients, `[nk, nao, nbands]`), `S` (overlap matrices)
and `mf`, the PySCF object itself.

*Why smearing?* The H chain is a metal: its Fermi level falls exactly on a k point of the
grid, where two degenerate orbitals ($\pm k$) share one electron pair. A tiny Fermi smearing
(0.001 Ha ≈ 27 meV) shares it evenly. Without it the code may fill the wrong orbitals.
""")

# =========================================================================== part 1
md(r"""
---
## 1. The band of the hydrogen chain (paper §3.1)

We use a stretched chain, $a = 2.0$ Å, so that neighbouring atoms interact weakly and
the pictures are clean. The basis is STO-3G: one 1s function per atom.

**Exercise 1.1 (Predict).** One atom per cell and one atomic orbital per atom: how many
bands do you expect? At which $k$ is the orbital fully bonding, and at which is it fully
antibonding? How many electrons per cell, and so what fraction of the band is filled?
""")
answer(r"""One band (one AO per cell). Bonding at $k = 0$ (all atoms in phase), antibonding
at the zone edge $k = \pi/a$ (alternating signs). One electron per cell fills half of the band, up to
$k_F = \pi/2a$.""")

code(r"""
a = 2.0
prim = ish.chain("H", a)
P = ish.run(prim, [24, 1, 1], smearing=0.001)       # 24 k points, smeared PBE
print("converged:", P["converged"], "   energy per cell: %.6f Ha" % P["E"])
kf = np.linspace(-0.5, 0.5, 201)                    # fine fractional k grid
k, E, _ = bands(P, kf)
EF = fermi_level(P)                                 # as in the paper, energies are given
E = E - EF                                          # relative to the Fermi level

plt.plot(k, E[:, 0], "k-")
plt.plot(P["kpts"][:, 0], P["eps"][:, 0] * HA - EF, "o", mfc="none", label="SCF k points")
plt.axhline(0, ls=":", c="grey"); plt.text(k[0], 0.1, "$E_F$")
plt.xlabel("k (Å$^{-1}$)"); plt.ylabel("E − E$_F$ (eV)"); plt.legend(); plt.show()
print("E_F = %.3f eV;  band from %.3f to %.3f eV relative to E_F" % (EF, E.min(), E.max()))
""")

md(r"""
**Exercise 1.2 (Tight binding).** With nearest-neighbour interactions only, Hückel theory
with overlap gives
$$E(k) = \frac{\alpha + 2\beta\cos ka}{1 + 2S\cos ka}.$$

1. Compute the overlap $S$ between two H 1s orbitals 2.0 Å apart. Hint: build a molecule
   with `gto.M(atom="H 0 0 0; H 2.0 0 0", basis="sto-3g")` and look at `mol.intor("int1e_ovlp")`.
2. Fit $\alpha$ and $\beta$ to the computed band. Hint: multiply out the denominator; the
   problem becomes a linear least-squares fit.
3. Plot the fit on top of the band. How good is it? Where does it fail, and why?
""")
stub()
sol(r"""
mol = gto.M(atom=f"H 0 0 0; H {a} 0 0", basis="sto-3g")
S1 = mol.intor("int1e_ovlp")[0, 1]
c = np.cos(k * a)
# E (1 + 2 S c) = alpha + 2 beta c  -> linear in (alpha, beta)
M = np.column_stack([np.ones_like(c), 2 * c])
(alpha, beta), *_ = np.linalg.lstsq(M, E[:, 0] * (1 + 2 * S1 * c), rcond=None)
Etb = (alpha + 2 * beta * c) / (1 + 2 * S1 * c)
print("S = %.3f   alpha = %.3f eV   beta = %.3f eV" % (S1, alpha, beta))
print("largest error: %.3f eV" % abs(Etb - E[:, 0]).max())
plt.plot(k, E[:, 0], "k-", lw=3, alpha=0.3, label="PBE")
plt.plot(k, Etb, "r--", label="tight binding")
plt.xlabel("k (Å$^{-1}$)"); plt.ylabel("E − E$_F$ (eV)"); plt.legend(); plt.show()
""")
answer(r"""$S \approx 0.12$, $\alpha \approx -0.1$ eV and $\beta \approx -1.4$ eV, measured from
$E_F$. With overlap, $\beta$ depends on where the zero of energy is: moving the zero by $E_0$
changes $\alpha$ by $-E_0$ and $\beta$ by $-SE_0$ (multiply out the denominator to see why). On
the absolute scale of the code the fit gives $\alpha \approx -3.6$ eV and $\beta \approx
-1.8$ eV. The shape of the band, and the quality of the fit, do not change. The fit is
good to about 0.1 eV everywhere. What remains comes from second neighbours (overlap ≈ 0.002, still not zero) and
from the fact that in DFT $\alpha$ and $\beta$ depend on the density, which the fit treats as
constants. With overlap the band is asymmetric: the antibonding top lies further from $\alpha$
than the bonding bottom.""")

md(r"""
**Exercise 1.3 (Filling).** `P["mf"].mo_occ` holds the occupation of every orbital on the SCF grid.
Find the k points whose orbitals are (i) doubly occupied, (ii) empty, and (iii) half occupied. Express
them in fractions of $2\pi/a$. Does this agree with your answer to 1.1?
""")
stub()
sol(r"""
occ = np.array(P["mf"].mo_occ)[:, 0]
for f, o in sorted(zip(P["kfrac"][:, 0], occ)):
    print("k = %+6.3f (2pi/a)   occupation %.3f" % (f, o))
""")
answer(r"""Occupations are 2 for $|k| < 1/4$, 0 for $|k| > 1/4$, and 1 at $k = \pm 1/4$
(the Fermi wavevector $\pi/2a$), where the two degenerate orbitals share a pair of electrons.""")

# =========================================================================== part 2
md(r"""
---
## 2. Bloch functions and the coefficient (paper §3.2–3.3)

A Bloch function is a sum of copies of one atomic orbital, one copy per cell, each multiplied
by a phase:
$$\phi^k(x) = \sum_R e^{ikR}\,\chi_{1s}(x - R).$$
The cell below evaluates the H 1s orbital (STO-3G) along the chain axis.
""")
code(r"""
atom = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1)
x = np.linspace(-6, 6, 1201)                        # Å, along the chain


def chi1s(x, x0=0.0):
    # H 1s (STO-3G) on the chain axis, centred at x0 (Å).
    r = np.zeros((len(x), 3)); r[:, 0] = (x - x0) / BOHR
    return atom.eval_gto("GTOval", r)[:, 0]


plt.plot(x, chi1s(x)); plt.xlabel("x (Å)"); plt.ylabel(r"$\chi_{1s}(x)$"); plt.show()
""")

md(r"""
**Exercise 2.1.** Write `bloch(k, x, nR=10)`, which returns $\phi^k(x)$ (copies at
$R = -n_R a,\dots,n_R a$). Plot its real and imaginary parts for $k = 0$, $\pi/2a$ and
$\pi/a$.

*Predict first:* which of these is real? Which is purely imaginary on some atoms? How many
cells does each take to repeat?
""")
stub()
sol(r"""
def bloch(k, x, nR=10):
    return sum(np.exp(1j * k * n * a) * chi1s(x, n * a) for n in range(-nR, nR + 1))


fig, axs = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
for ax, (kk, lab) in zip(axs, [(0, "k = 0"), (np.pi / (2 * a), "k = π/2a"), (np.pi / a, "k = π/a")]):
    y = bloch(kk, x)
    ax.plot(x, y.real, label="Re"); ax.plot(x, y.imag, "--", label="Im")
    ax.set_title(lab, fontsize=10, loc="left")
axs[0].legend(); axs[-1].set_xlabel("x (Å)"); plt.tight_layout(); plt.show()
""")
answer(r"""At $k = 0$ and $k = \pi/a$ the phases are $\pm 1$, so $\phi^k$ is real. It repeats
every cell at $k = 0$ and every two cells at $\pi/a$, where it alternates in sign. At $\pi/2a$ the phase
on successive atoms is $1, i, -1, -i$: the real part lives on even atoms, the imaginary part on odd atoms,
and the pattern repeats every four cells.""")

md(r"""
**Exercise 2.2 (Bloch's theorem).** Check numerically that $\phi^k(x + a) = e^{ika}\phi^k(x)$
for a $k$ of your choice. Take care near the ends of the finite sum.
""")
stub()
sol(r"""
kk = 0.37
inner = abs(x) < 3                                   # stay away from the ends of the sum
lhs = bloch(kk, x[inner] + a)
rhs = np.exp(1j * kk * a) * bloch(kk, x[inner])
print("max |phi(x+a) - e^{ika} phi(x)| =", abs(lhs - rhs).max())
""")

md(r"""
**Exercise 2.3 (Normalisation, §3.3).** The overlap of a Bloch function with itself, per cell, is
$$S(k) = \sum_R e^{ikR} S(R) = 1 + 2S_1\cos ka + 2S_2\cos 2ka + \dots$$

1. Get $S(k)$ on the SCF grid from `P["S"]` (one 1×1 matrix per k point), and plot it.
2. PySCF normalises each crystalline orbital per cell. With one AO the orbital is
   $a(k)\phi^k$, so $|a(k)|^2 S(k) = 1$ (Eq. norm of the paper). Check this with `P["C"]`.
3. Why is $a(k)$ largest at the zone edge?
""")
stub()
sol(r"""
Sk = P["S"][:, 0, 0].real
ak = abs(P["C"][:, 0, 0])
order = np.argsort(P["kfrac"][:, 0])
plt.plot(P["kfrac"][order, 0], Sk[order], "o-", label="S(k)")
plt.plot(P["kfrac"][order, 0], ak[order], "s-", label="|a(k)|")
plt.xlabel("k (2π/a)"); plt.legend(); plt.show()
print("max | |a|^2 S(k) - 1 | =", abs(ak**2 * Sk - 1).max())
""")
answer(r"""$S(k)$ runs from $1 + 2S_1 \approx 1.24$ at $\Gamma$ to $1 - 2S_1 \approx 0.77$ at
the zone edge (a weighted sum of exponentials, dominated by $S_1 \approx 0.12$). At the zone edge
neighbouring copies have opposite signs, so their overlap removes density from between the atoms.
The Bloch function is "smaller" and needs a larger coefficient to hold one electron.""")

# =========================================================================== part 3
md(r"""
---
## 3. The supercell and its coefficients (paper §3.4–3.5)

Now we pretend not to know that the chain has one atom per cell, and compute it in a cell of
two atoms, $A = 2a$. The supercell zone is half as wide: it ends at $\pi/2a$. To sample the same
primitive $k$ as before we use half as many k points, 12.
""")
code(r"""
sc2 = ish.supercell(prim, [2, 1, 1])
R2 = ish.run(sc2, [12, 1, 1], smearing=0.001)
print("energy per primitive cell: %.8f (2x)  vs  %.8f Ha (primitive)" % (R2["E"] / 2, P["E"]))
prim_ao, trans = ish.ao_map(prim, sc2)
print("supercell AO -> primitive AO:", prim_ao, "   translation of each copy (Å):", trans[:, 0])
""")

md(r"""
**Exercise 3.1 (Predict, then look: the problem).** How many bands does the 2× cell have? If
the supercell is only a relabelling of the same chain, what should happen to the energy per
primitive cell (see above)? Then plot the band structure of the primitive cell over
$-\pi/a < k \le \pi/a$ next to that of the 2× cell over its own zone, $-\pi/2a < K \le \pi/2a$
(use `bands(R2, ...)` with fractions of $2\pi/2a$). The energies are the same: what is missing?

""")
stub()
sol(r"""
KfS = np.linspace(-0.5, 0.5, 101)
KS, ES, _ = bands(R2, KfS)
ES = ES - EF                                        # same E_F as the primitive cell
fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
axs[0].plot(k, E[:, 0], "k-"); axs[0].set_title("primitive cell: one band", loc="left")
axs[1].plot(KS, ES, "b-"); axs[1].set_title("2× cell: two bands, half the zone", loc="left")
for ax in axs:
    ax.set_xlim(-np.pi / a, np.pi / a); ax.set_xlabel("k (Å$^{-1}$)")
axs[0].set_ylabel("E − E$_F$ (eV)"); plt.show()
""")
answer(r"""Two bands, and the same energy per primitive cell to about $10^{-8}$ Ha: the supercell
describes the same chain. The two band structures contain the same energies, but the 2× plot no
longer says which primitive wavevector each orbital has: at every $K$ there are two orbitals and
nothing tells you which is which. Recovering that wavevector is unfolding.""")

md(r"""
**Exercise 3.2.** Take the K point $K = \tfrac{1}{12}\cdot\tfrac{2\pi}{2a}$.

1. Print the two coefficients $c_1$, $c_2$ (atom at 0 and atom at $a$) of each band, with their
   magnitudes and phases.
2. In the primitive chain the coefficient on the atom at $t$ carries the phase $e^{ikt}$. So the
   angle $\theta = \arg(c_2/c_1)$ is $ka$. Get the primitive $k$ of each band from $\theta$.
3. Check your answer: evaluate the primitive band at that $k$ and compare energies.
4. Which band comes from "piece 1" of the primitive zone ($|k| < \pi/2a$), and which from
   "piece 2"?
""")
stub()
sol(r"""
iK = np.argmin(abs(R2["kfrac"][:, 0] - 1 / 12))
K = R2["kpts"][iK, 0]
print("K = %.4f 1/Å" % K)
for b in range(2):
    c1, c2 = R2["C"][iK][:, b]
    theta = np.angle(c2 / c1)                       # = k a, in (-pi, pi]
    kprim = theta / a
    _, Ep, _ = bands(P, kprim * a / (2 * np.pi))
    print("band %d: E - E_F = %7.4f eV  c1 = %s  c2 = %s  theta = %7.1f deg  k = %+.3f 1/Å  "
          "E_prim(k) - E_F = %7.4f eV" % (b + 1, R2["eps"][iK, b] * HA - EF, np.round(c1, 4),
                                          np.round(c2, 4), np.degrees(theta), kprim, Ep[0, 0] - EF))
""")
answer(r"""Band 1 has $\theta = 15°$, so $k = K = 0.131$ Å⁻¹ (piece 1). Band 2 has
$\theta = 195° \equiv -165°$, so $k = -1.440$ Å⁻¹ (piece 2), the image of $K - 2\pi/2a$. Both
energies match the primitive band at those $k$.""")

md(r"""
**Exercise 3.3 (Think).** The magnitudes $|c_1|$ and $|c_2|$ are equal for both bands. Why must
they be? What would make them different?
""")
answer(r"""In the perfect chain the two atoms of the supercell are equivalent, so a
crystalline orbital with a primitive $k$ puts the same weight on each copy and only the phase
changes. Making the atoms inequivalent breaks this: different elements, a displacement
(Exercise 7.1), or a defect (Exercise 7.2).""")

md(r"""
**Exercise 3.4 (The same orbital, §3.5).** Build band 1 of Exercise 3.2 in real space from its
supercell coefficients,
$$\psi^K(x) = \sum_L e^{iKL}\,\bigl[c_1\chi_{1s}(x - L) + c_2\chi_{1s}(x - a - L)\bigr],$$
and the primitive orbital at the same $k$, $a(k)\,\phi^k(x)$. Fix the arbitrary global phase of
each by making its value at $x = 0$ real and positive. Show that the two functions are the same
once the supercell orbital is multiplied by $\sqrt2$. Where does the $\sqrt2$ come from?
""")
stub()
sol(r"""
c1, c2 = R2["C"][iK][:, 0]
psi_s = sum(np.exp(1j * K * l * 2 * a) * (c1 * chi1s(x, l * 2 * a) + c2 * chi1s(x, a + l * 2 * a))
            for l in range(-6, 7))
_, _, Cp = bands(P, K * a / (2 * np.pi))
psi_p = Cp[0][0, 0] * bloch(K, x)
i0 = np.argmin(abs(x))
psi_s *= np.conj(psi_s[i0]) / abs(psi_s[i0]); psi_p *= np.conj(psi_p[i0]) / abs(psi_p[i0])
inner = abs(x) < 4
print("max |sqrt2 psi_sc - psi_prim| = %.1e" % abs(np.sqrt(2) * psi_s - psi_p)[inner].max())
plt.plot(x, psi_p.real, "k-", lw=3, alpha=0.3, label="primitive, Re")
plt.plot(x, np.sqrt(2) * psi_s.real, "r--", label="√2 × supercell, Re")
plt.plot(x, np.sqrt(2) * psi_s.imag, "b:", label="√2 × supercell, Im")
plt.xlabel("x (Å)"); plt.legend(fontsize=8); plt.show()
""")
answer(r"""The two functions agree to the convergence of the SCF. The supercell orbital is
normalised over a cell of two atoms, so each atom carries half of the weight it has in the
primitive cell: $|c_j|^2 = |a(k)|^2/2$, and $c_j = a(k)\,e^{ikt_j}/\sqrt2$ (Eq. factor of the
paper).""")

# =========================================================================== part 4
md(r"""
---
## 4. Folding, unfolding and the weight (paper §3.6–3.8)

For an orbital with coefficients $c_j$ on copies at $t_j$ ($j = 1\dots N$), the weight of a
primitive $k$ is
$$W_k = \frac{\left|\sum_j e^{-ikt_j} c_j\right|^2}{N\sum_j |c_j|^2}.$$
Removing the phase $e^{ikt_j}$ leaves identical coefficients when the orbital belongs to $k$, so
the sum adds up head to tail ($W = 1$). Otherwise it cancels ($W = 0$). The candidate wavevectors are
$k = K + m\,2\pi/Na$, $m = 0,\dots,N-1$, brought back into $(-\pi/a, \pi/a]$.

**Exercise 4.1.** Write `candidates(K, N)` and `weight(c, k, t)` (one AO per atom, as in the H
chain). Test them on the two bands of Exercise 3.2.
""")
stub(r"""
def candidates(K, N):
    # the N primitive k (1/Å) that fold onto supercell K
    # YOUR CODE HERE
    pass


def weight(c, k, t):
    # unfolding weight of coefficients c (length N) on primitive k, copies at t (Å)
    # YOUR CODE HERE
    pass
""")
sol(r"""
def candidates(K, N):
    ks = K + np.arange(N) * 2 * np.pi / (N * a)
    return (ks + np.pi / a) % (2 * np.pi / a) - np.pi / a      # into [-pi/a, pi/a)


def weight(c, k, t):
    N = len(c)
    return abs(np.sum(np.exp(-1j * k * t) * c)) ** 2 / (N * np.sum(abs(c) ** 2))


for b in range(2):
    c = R2["C"][iK][:, b]
    print("band %d:" % (b + 1), ["k = %+.3f: W = %.3f" % (q, weight(c, q, trans[:, 0]))
                                 for q in candidates(K, 2)])
""")

md(r"""
**Exercise 4.2.** Run the 3× and 4× supercells (on 8 and 6 k points). Unfold every orbital at
every K with your routine. Plot each orbital at the $k$ with the largest weight, on top of the
primitive band. Then list the orbitals whose largest weight is clearly below 1.
""")
stub()
sol(r"""
runs = {2: R2}
for N, nk in [(3, 8), (4, 6)]:
    runs[N] = ish.run(ish.supercell(prim, [N, 1, 1]), [nk, 1, 1], smearing=0.001)

plt.plot(k, E[:, 0], "k-", lw=3, alpha=0.25, label="primitive")
for N, mk in [(2, "s"), (3, "^"), (4, "D")]:
    R = runs[N]
    t = ish.ao_map(prim, R["cell"])[1][:, 0]
    pts = []
    for iK, K in enumerate(R["kpts"][:, 0]):
        ks = candidates(K, N)
        for b in range(N):
            W = np.array([weight(R["C"][iK][:, b], q, t) for q in ks])
            pts.append((ks[W.argmax()], R["eps"][iK, b] * HA - EF))
            if W.max() < 0.99:
                print("%dx  K = %+.3f  band %d  E - E_F = %.3f eV  weights %s"
                      % (N, K, b + 1, R["eps"][iK, b] * HA - EF, np.round(W, 3)))
    pts = np.array(pts)
    plt.plot(pts[:, 0], pts[:, 1], mk, mfc="none", label=f"{N}×, unfolded")
plt.xlabel("k (Å$^{-1}$)"); plt.ylabel("E − E$_F$ (eV)"); plt.legend(); plt.show()
""")

md(r"""
**Exercise 4.3 (Degeneracy).** Some orbitals came out with weights of $\tfrac12, \tfrac12$.
At which K does this happen, in each supercell, and onto which pair of $k$? Why can't the code
tell them apart? Take the 3× cell at $K = 0$:
Show that a suitable mixture of the two degenerate orbitals has $W = 1$. Hint: try
$(\psi_1 \pm i\psi_2)/\sqrt2$, or diagonalise. Compare with `ish.unfold(prim, R)`, which does this for you.
""")
stub()
sol(r"""
R3 = runs[3]
t3 = ish.ao_map(prim, R3["cell"])[1][:, 0]
iK0 = np.argmin(abs(R3["kfrac"][:, 0]))             # K = 0
Cd = R3["C"][iK0][:, 1:3]                           # bands 2 and 3, degenerate
print("energies at K = 0 (eV, relative to E_F):", np.round(R3["eps"][iK0] * HA - EF, 5))
for s in (+1, -1):
    mix = (Cd[:, 0] + s * 1j * Cd[:, 1]) / np.sqrt(2)
    print("mixture %+d i:" % s, np.round([weight(mix, q, t3) for q in candidates(0.0, 3)], 3))
U3 = ish.unfold(prim, R3)
print("ish.unfold weights at K = 0 (rows: candidate k, columns: bands):")
print(np.round(U3[iK0]["W"], 3))
""")
answer(r"""It happens only at $K = 0$ and at the supercell zone edge $K = \pi/Na$, where two
candidates are $\pm k$ of each other: $\pm\pi/2a$ for 2× (that is the Fermi level), $\pm 2\pi/3a$
and $\pm\pi/3a$ for 3×, $\pm\pi/2a$, $\pm\pi/4a$ and $\pm 3\pi/4a$ for 4×. Time reversal gives
$E(k) = E(-k)$, so the two orbitals are degenerate. Any mixture of
degenerate eigenvectors is also an eigenvector, so the diagonaliser returns an arbitrary one: here
the real combinations ($\cos$ and $\sin$ waves), each half $+k$ and half $-k$. A complex
combination $(\psi_1 \pm i\psi_2)/\sqrt2$ gives pure $\pm k$ with $W = 1$. In general one looks,
inside the degenerate set, for the combinations with the largest weight on each candidate $k$,
which is what `ish.unfold` does (§3.8 of the paper).""")

md(r"""
**Exercise 4.4 (The weights always add up to one, §3.8).** Take a vector of $N = 4$ *random*
complex coefficients (not an orbital of anything) and compute its weights on the four candidates
of any $K$. Add them up. Repeat with other random vectors and other $K$. Why is the sum always
exactly 1? *Hint:* think of the four phase patterns $e^{-ik_m t_j}$ as the four SALCs of a ring of
four atoms.
""")
stub()
sol(r"""
rng = np.random.default_rng(1)
t4 = np.arange(4) * a
for trial in range(3):
    c = rng.normal(size=4) + 1j * rng.normal(size=4)
    K0 = rng.uniform(-np.pi / (4 * a), np.pi / (4 * a))
    Ws = [weight(c, q, t4) for q in candidates(K0, 4)]
    print("weights", np.round(Ws, 3), "  sum = %.12f" % sum(Ws))
""")
answer(r"""The four phase patterns $e^{-ik_m t_j}/\sqrt N$ are orthonormal, like the four SALCs of a
ring: projecting any vector onto all of them and adding the squared projections gives back its
length (Parseval's theorem). So the weights are always fractions that add up to one, whatever the
coefficients. For a perfect supercell one of them is 1; for a defective one they are spread.""")

# =========================================================================== part 5 (2D, 3D)
md(r"""
---
## 5. Two and three dimensions: graphene and silicon (paper §4)

Folding in two and three dimensions works exactly as along the chain: a supercell $\mathbf K$
collects the $N$ primitive wavevectors $\mathbf k_m = \mathbf K + \mathbf G_m$, where the
$\mathbf G_m$ are the reciprocal lattice vectors of the supercell that are distinct modulo the
primitive ones. `ish.candidate_k(prim, sc, K)` lists them. No SCF is needed for this part.

**Exercise 5.1 (Graphene).** Build the primitive cell, `ish.graphene()`, and the $3\times3$
supercell, `ish.supercell(gr, [3, 3, 1])`. List the nine primitive wavevectors that fold onto
$\Gamma$ of the supercell, in fractions of the primitive reciprocal vectors. Which of them are the
corners of the zone, K $= (\tfrac13, \tfrac13)$ and K$' = (-\tfrac13, -\tfrac13)$? Why does the
Dirac point appear at $\Gamma$ in a $3\times3$ supercell, and would it in a $2\times2$ one?
""")
stub()
sol(r"""
def to_frac(prim, ks):
    A = prim.lattice_vectors() * BOHR
    B = 2 * np.pi * np.linalg.inv(A).T              # rows: reciprocal vectors (1/Å)
    f = ks @ np.linalg.inv(B)
    return (np.round(f, 4) + 0.5) % 1 - 0.5          # into [-1/2, 1/2)

gr = ish.graphene()
for n in (3, 2):
    grn = ish.supercell(gr, [n, n, 1])
    f = to_frac(gr, ish.candidate_k(gr, grn, np.zeros(3)))[:, :2]
    print("%dx%d: primitive k folding onto Gamma:" % (n, n), [tuple(np.round(v, 3)) for v in f])
""")
answer(r"""In the $3\times3$ cell the nine wavevectors are $(i/3, j/3)$ with $i, j = -1, 0, 1$; they
include $(\tfrac13, \tfrac13)$ = K and $(-\tfrac13, -\tfrac13)$ = K$'$, so the Dirac point is
folded onto $\Gamma$ and appears there as a four-fold level. In a $2\times2$ cell the four
wavevectors are $(i/2, j/2)$: $\Gamma$ and three M points, and the Dirac point stays away from
$\Gamma$. Whether it folds to $\Gamma$ depends on whether the supercell is a multiple of 3.""")

md(r"""
**Exercise 5.2 (Silicon).** The cubic cell of silicon is a supercell of the primitive fcc cell
with the non-diagonal matrix $M = \begin{pmatrix}-1&1&1\\1&-1&1\\1&1&-1\end{pmatrix}$. Build it with
`ish.supercell(si, M)`, where `si = ish.diamond(("Si", "Si"), 5.431)`. How many primitive
wavevectors fold onto $\Gamma$ of the cubic cell? Express them in units of $2\pi/a$ (Cartesian).
Which special points are they?
""")
stub()
sol(r"""
si = ish.diamond(("Si", "Si"), 5.431)
M = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]
cub = ish.supercell(si, M)
ks = ish.candidate_k(si, cub, np.zeros(3))
print("N =", len(ks))
print("k in units of 2pi/a (Cartesian):")
print(np.round(ks * 5.431 / (2 * np.pi), 3))
""")
answer(r"""Four: $\Gamma$ and the three X points, $\tfrac{2\pi}{a}(1,0,0)$, $(0,1,0)$ and $(0,0,1)$ (up
to sign, which is the same point). This is why the X levels of silicon appear at $\Gamma$ of the
cubic cell, each six-fold (two bands at each of three X points), as in the silicon figure of §4.""")

# =========================================================================== part 5
md(r"""
---
## 6. Several orbitals per atom: the Li chain (paper SI, §S4)

Li in STO-3G has five AOs: 1s, 2s, 2p$_x$, 2p$_y$, 2p$_z$. The chain runs along *x*. We use
$a = 3.0$ Å, close to the PBE/STO-3G equilibrium.

**Exercise 6.1 (Predict).** How many bands? How many electrons per cell, and which bands are
full, partly filled and empty? Which AOs can mix at a general $k$, and which cannot? Think about
symmetry about the chain axis.
""")
answer(r"""Five bands; three electrons per cell. The core 1s band is full and very narrow. The lower σ band
(2s at $\Gamma$, 2p$_x$ at the zone edge) holds one electron per cell, so it is half filled. The
two π bands (2p$_y$, 2p$_z$, degenerate) and the upper σ band are empty. 2s and 2p$_x$ (and 1s)
are σ and mix. 2p$_y$ and 2p$_z$ are π and mix with nothing else.""")

code(r"""
aLi = 3.0
li = ish.chain("Li", aLi)
L = ish.run(li, [24, 1, 1], smearing=0.001)
labels = li.ao_labels()
print(labels)
kfL = np.linspace(0, 0.5, 101)
kL, EL, CL = bands(L, kfL)
EFL = fermi_level(L)
EL = EL - EFL                                       # relative to the Fermi level of Li
SL = np.array(li.pbc_intor("int1e_ovlp", kpts=li.get_abs_kpts(np.array([[f, 0, 0] for f in kfL]))))
""")

md(r"""
**Exercise 6.2.** Plot the five bands, with each point coloured by its character. Use the
Mulliken population of each AO, $p_\mu = \mathrm{Re}\,[c_\mu^* (S c)_\mu]$; the populations of
one orbital add up to 1. Plot the core band in a separate panel, because it is about 45 eV
lower. How wide is it, and why?
""")
stub()
sol(r"""
pop = np.real(CL.conj() * np.einsum("kij,kjb->kib", SL, CL))     # [nk, nao, nbands]
groups = {"1s": [0], "2s": [1], "2p$_x$ (σ)": [2], "2p$_{y,z}$ (π)": [3, 4]}
cols = np.array([[0.4, 0.4, 0.4], [0.16, 0.47, 0.84], [0.92, 0.41, 0.2], [0.1, 0.69, 0.48]])
w = np.stack([pop[:, g, :].sum(1) for g in groups.values()], -1).clip(0)   # [nk, nb, 4]
rgb = (w / w.sum(-1, keepdims=True)) @ cols
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 6), sharex=True, height_ratios=[3, 1])
for b in range(5):
    ax = a2 if b == 0 else a1
    ax.scatter(kL, EL[:, b], c=rgb[:, b], s=8)
a1.axhline(0, ls=":", c="grey")
for (name, _), col in zip(groups.items(), cols):
    a1.plot([], [], "o", c=col, label=name)
a1.legend(fontsize=8); a1.set_ylabel("E − E$_F$ (eV)"); a2.set_ylabel("E − E$_F$ (eV)")
a2.set_xlabel("k (Å$^{-1}$)"); plt.show()
print("core band width: %.1f meV" % ((EL[:, 0].max() - EL[:, 0].min()) * 1000))
""")
answer(r"""The core band is only about 30 meV wide. The 1s functions of neighbours 3 Å apart
overlap by about $10^{-6}$, so the core orbitals barely know they are in a crystal. The lower σ band
starts as 2s at $\Gamma$ and ends as 2p$_x$ at the zone edge; the upper σ band does the opposite. They
"swap" character because 2s and 2p$_x$ mix more and more as $k$ grows.""")

md(r"""
**Exercise 6.3 (A phase you can explain).** For the lower σ band at a few $k$ between 0 and
$\pi/a$, print the ratio $a_{2p_x}/a_{2s}$ of the coefficients. What do you notice about its phase?

*Hint:* the Fock matrix element between Bloch functions is
$F_{2s,2p_x}(k) = \sum_R e^{ikR} F_{2s,2p_x}(R)$. What is $F_{2s,2p_x}(-R)$ compared with
$F_{2s,2p_x}(R)$?
""")
stub()
sol(r"""
i2s = next(i for i, l in enumerate(labels) if l.split()[-1] == "2s")
i2px = next(i for i, l in enumerate(labels) if l.split()[-1] == "2px")
for j in (10, 30, 50, 70, 90):
    r = CL[j, i2px, 1] / CL[j, i2s, 1]
    print("k = %.3f (2pi/a)   |a_2px/a_2s| = %.3f   phase = %+6.1f deg"
          % (kfL[j], abs(r), np.degrees(np.angle(r))))
""")
answer(r"""The phase is always $\pm 90°$: the ratio is purely imaginary. A p$_x$ orbital
is odd along $x$, so $F_{2s,2p_x}(-R) = -F_{2s,2p_x}(R)$. The Bloch sum turns into
$2i\sum_{R>0} F(R)\sin kR$, which is imaginary and vanishes at $k = 0$ and $\pi/a$. There the
two σ bands are pure 2s and pure 2p$_x$.""")

md(r"""
**Exercise 6.4 (Li in a 2× cell).** Run the 2× Li supercell on 12 k points. At
$K = \tfrac{1}{12}\cdot\tfrac{2\pi}{2a}$, compute for every orbital the angle
$\arg(c_{\mu,2}/c_{\mu,1})$ separately for each AO $\mu$ that has a sizeable coefficient. Do
the AOs agree? What does that tell you? Then confirm with `ish.unfold` that every weight is 0 or 1.
""")
stub()
sol(r"""
sc2L = ish.supercell(li, [2, 1, 1])
R2L = ish.run(sc2L, [12, 1, 1], smearing=0.001)
pao, tL = ish.ao_map(li, sc2L)
iK = np.argmin(abs(R2L["kfrac"][:, 0] - 1 / 12))
CK = R2L["C"][iK]
for b in range(10):
    ang = [np.degrees(np.angle(CK[pao == m][1, b] / CK[pao == m][0, b]))
           for m in range(5) if abs(CK[pao == m][0, b]) > 0.05]
    print("orbital %2d  E - E_F = %8.3f eV  angles per AO: %s"
          % (b, R2L["eps"][iK, b] * HA - EFL, np.round(ang, 1)))
U2L = ish.unfold(li, R2L)
W = np.concatenate([u["W"].ravel() for u in U2L])
print("weights are all 0 or 1:", np.allclose(W * (1 - W), 0, atol=1e-6))
""")
answer(r"""For a given orbital every AO shows the same angle: $15°$ (piece 1) or $-165°$ (piece 2).
The Bloch phase belongs to the translation, not to the orbital type. So one $k$ describes the
whole set of AOs on an atom, and unfolding works for any basis.""")

# =========================================================================== part 6
md(r"""
---
## 7. Beyond the perfect supercell (paper §5)

Unfolding is used in practice for supercells that are *not* perfect copies of the primitive
cell. The weights are then spread over several $k$, and how far they spread measures how much of
the primitive band structure survives.

**The overlap.** The formula of Part 4 treats the AOs as if they were orthonormal. They are not:
the orbital is normalised as $\mathbf c^\dagger \mathbf S \mathbf c = 1$, not $\sum|c|^2 = 1$. In a
perfect supercell this does not matter, because $\mathbf S$ has the primitive translational
symmetry and does not mix different $k$: every weight is 0 or 1 either way. For a mixed orbital
it does matter, and the weight must be taken on the Löwdin-orthogonalised coefficients
$\mathbf c' = \mathbf S^{1/2}\mathbf c$, with $\mathbf S$ the overlap matrix of the supercell at
the same $K$ (`ish.overlap(cell, K)`). Then the formula of Part 4 applies unchanged to $\mathbf c'$.

### 7.1 A distortion: dimerise the chain
Move every second atom of the 2× cell by $\delta$ along the chain, so the bonds alternate
short–long. The cell is now a real supercell: it is no longer the same chain. Unfold its orbitals
onto the *ideal* primitive cell. Use the ideal translations $t = (0, a)$ in the weight formula.

*Predict first:* what happens at $k = \pi/2a$, where the folded bands meet? What should the
weights look like close to it, and far from it? Does the energy go up or down with $\delta$?

The code below builds the dimerised cell; finish the unfolding and plot each orbital at both
candidate $k$, with marker size proportional to its weight. Then add, as horizontal lines, the
$\sigma_g$ and $\sigma_u$ levels of an isolated H$_2$ molecule with the bond length of the short
bond, $2.0 - \delta$ (same method: `pyscf.dft.RKS` with `xc = "pbe"`).
""")
code(r"""
def dimer_chain(delta, a=2.0):
    cell = pgto.Cell()
    cell.atom = f"H 0 0 0; H {a + delta} 0 0"
    cell.a = [[2 * a, 0, 0], [0, 15, 0], [0, 0, 15]]
    cell.basis, cell.unit, cell.dimension, cell.verbose = "sto-3g", "A", 1, 0
    cell.low_dim_ft_type = "inf_vacuum"
    return cell.build()


delta = 0.15
D = ish.run(dimer_chain(delta), [12, 1, 1], smearing=0.001)
print("dimerised (delta = %.2f Å): energy per atom %.6f Ha vs %.6f Ha ideal"
      % (delta, D["E"] / 2, P["E"]))
""")
stub()
sol(r"""
def lowdin(c, S):
    # Lowdin-orthogonalised coefficients S^{1/2} c
    w, U = np.linalg.eigh(S)
    return (U * np.sqrt(w)) @ U.conj().T @ c


KfD = np.linspace(0, 0.5, 61)                       # fractions of 2pi/2a
KD, ED, CD = bands(D, KfD)
SD = ish.overlap(D["cell"], np.column_stack([KD, 0 * KD, 0 * KD]))   # S(K) of the dimerised cell
ED = ED - EF                                        # E_F of the ideal chain, to compare with its band
t_ideal = np.array([0.0, a])
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(k, E[:, 0], "k-", lw=3, alpha=0.2, label="ideal primitive band")
for iK, K in enumerate(KD):
    for q in candidates(K, 2):
        for b in range(2):
            W = weight(lowdin(CD[iK][:, b], SD[iK]), q, t_ideal)
            ax.scatter([q, -q], [ED[iK, b]] * 2, s=40 * W + 0.5, c="C3")
ax.axvline(np.pi / (2 * a), ls=":", c="grey"); ax.axvline(-np.pi / (2 * a), ls=":", c="grey")
ax.set_xlabel("k (Å$^{-1}$)"); ax.set_ylabel("E − E$_F$ (eV), ideal chain")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1)); plt.show()
gap = ED[-1, 1] - ED[-1, 0]
print("gap at the 2x zone edge: %.2f eV" % gap)
""")
sol(r"""
from pyscf import dft as mdft
mol = gto.M(atom=f"H 0 0 0; H {a - delta} 0 0", basis="sto-3g", verbose=0)
mh = mdft.RKS(mol); mh.xc = "pbe"; mh.kernel()
print("isolated H2 at %.2f Å: sigma_g %.2f eV, sigma_u %.2f eV (relative to E_F of the chain)"
      % (a - delta, *(mh.mo_energy[:2] * HA - EF)))
print("dimerised chain: lower band %.2f to %.2f eV, upper band %.2f to %.2f eV"
      % (ED[:, 0].min(), ED[:, 0].max(), ED[:, 1].min(), ED[:, 1].max()))
""")
answer(r"""A gap opens at $k = \pi/2a$: the two orbitals there are the bonding and antibonding
combinations within the short bonds, each with $W = \tfrac12$ on $k$ and $k - \pi/a$. Far from
$\pi/2a$ the orbitals are still nearly pure primitive $k$, with faint "shadow" copies. The energy
goes *down*: with one electron per atom only the lower half of the split band is filled, and
opening the gap lowers it (a second-order Jahn–Teller distortion, like the rectangular
distortion of cyclobutadiene). The two bands lie around the $\sigma_g$ and $\sigma_u$ levels of
H$_2$: each is the bonding or antibonding orbital of the H$_2$ units, broadened by the coupling
across the long bonds. Try larger $\delta$.""")

md(r"""
### 7.2 A vacancy
Remove one atom from an 8× cell of the H chain. In an LCAO code the basis set then has a hole,
and the AO map has an empty site; the paper's recipe is simply to leave the missing coefficient
out of both sums of the weight. Run the vacancy cell on 4 k points (an even number is needed with
seven electrons per cell), evaluate its bands on a fine grid of $K$, and unfold every orbital onto
the primitive chain with your `weight` function applied to the Löwdin coefficients, putting a
zero coefficient on the empty site.

*Predict first:* what is the largest weight an orbital can keep, if it is barely perturbed by
the vacancy? Do the weights still add up to one over the eight candidates?
""")
code(r"""
N8, VAC = 8, 4
vac = pgto.Cell()
vac.atom = "; ".join(f"H {j * a} 0 0" for j in range(N8) if j != VAC)
vac.a = [[N8 * a, 0, 0], [0, 15, 0], [0, 0, 15]]
vac.basis, vac.unit, vac.dimension, vac.verbose = "sto-3g", "A", 1, 0
vac.low_dim_ft_type = "inf_vacuum"
vac.build()
V = ish.run(vac, [4, 1, 1], smearing=0.001)
print("electrons per cell:", vac.nelectron, "  converged:", V["converged"])
t8 = np.arange(N8) * a                              # ideal positions of the 8 sites
sites = [j for j in range(N8) if j != VAC]
""")
stub()
sol(r"""
KfV = np.linspace(0, 0.5, 21)                        # fractions of 2pi/8a
KV, EV, CV = bands(V, KfV)
SV = ish.overlap(vac, np.column_stack([KV, 0 * KV, 0 * KV]))         # S(K) of the vacancy cell
EV = EV - EF                                        # E_F of the ideal chain, as in 7.1
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(k, E[:, 0], "k-", lw=3, alpha=0.2)
maxW, sums = [], []
for iK, K in enumerate(KV):
    for b in range(EV.shape[1]):
        c = np.zeros(N8, complex); c[sites] = lowdin(CV[iK][:, b], SV[iK])   # 0 on the empty site
        Ws = np.array([weight(c, q, t8) for q in candidates(K, N8)])
        maxW.append(Ws.max()); sums.append(Ws.sum())
        for q, w in zip(candidates(K, N8), Ws):
            if w > 0.01:
                ax.scatter([q, -q], [EV[iK, b]] * 2, s=40 * w, c="C3")
ax.set_xlabel("k (Å$^{-1}$)"); ax.set_ylabel("E − E$_F$ (eV), ideal chain"); plt.show()
print("largest weight: %.3f   (7/8 = %.3f)" % (max(maxW), 7 / 8))
print("weights add up to one for every orbital:", np.allclose(sums, 1))
""")
answer(r"""No orbital keeps a weight of 1: one of the eight copies of the 1s orbital is missing, so
the weight can be at most $7/8$, reached only by an orbital spread evenly over the seven atoms
that remain. Here the largest is about 0.8, because a vacancy in a chain is a strong perturbation:
it cuts the chain into fragments and changes every orbital. The rest of the weight appears as
faint copies at the other candidates. The weights still add up to one, because the sum rule
(Exercise 4.4) holds for any coefficients, including a zero. The vacancy also cuts the chain
into H$_7$ fragments, whose orbitals are flat in $k$ and spread thinly over many wavevectors.
The paper (§5.2) shows the same effects for a vacancy in graphene.""")

md(r"""
---
## 8. Explore

These have no single right answer. Try them, and discuss the results with your neighbours.

### 8.1 Stretch and squeeze the H chain
Compute the bandwidth of the H chain for $a$ = 1.0, 1.5, 2.0, 2.5 and 3.0 Å, and plot it
against the nearest-neighbour overlap $S_1$. Is the relation linear? What does tight binding
predict?
""")
stub()
sol(r"""
rows = []
for aa in (1.0, 1.5, 2.0, 2.5, 3.0):
    Pa = ish.run(ish.chain("H", aa), [24, 1, 1], smearing=0.001)
    _, Ea, _ = bands(Pa, np.linspace(0, 0.5, 41))
    s = gto.M(atom=f"H 0 0 0; H {aa} 0 0", basis="sto-3g").intor("int1e_ovlp")[0, 1]
    rows.append((aa, s, Ea.max() - Ea.min()))
    print("a = %.1f Å   S1 = %.3f   width = %.2f eV" % rows[-1])
rows = np.array(rows)
plt.plot(rows[:, 1], rows[:, 2], "o-"); plt.xlabel("$S_1$"); plt.ylabel("band width (eV)"); plt.show()
""")

md(r"""
### 8.2 More ideas
* Change the basis set of the H chain to `"6-31g"` or `"cc-pvdz"`. How many bands now? Which
  ones are physically meaningful?
* Replace PBE by Hartree–Fock (`ish.run(..., xc="hf")`). What happens to the bandwidth, and to
  the states near $E_F$?
* Dimerise a 4× cell instead of a 2× cell, with the pattern short–long–long–long. Which
  candidates mix now, and where do gaps open?
""")


# =========================================================================== write
def build(keep):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, src, role in C:
        if role is not None and role != keep:
            continue
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    return nb


BADGE = ("[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
         "(https://colab.research.google.com/github/bcamino/ishmael/blob/main/"
         "notebooks/{})\n\n")
for role, name in (("stub", "exercises.ipynb"), ("sol", "exercises_solutions.ipynb")):
    nb = build(role)
    nb.cells[0].source = nb.cells[0].source.replace("__BADGE__", BADGE.format(name))
    nbf.write(nb, os.path.join(HERE, name))
print("written exercises.ipynb and exercises_solutions.ipynb")
