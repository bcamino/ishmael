"""SCF movie: H chain (a = 0.966 Å, PBE/STO-3G, smearing 0.001 Ha), 4x supercell started
from a perturbed density (electrons moved between atoms), followed cycle by cycle.

Each frame: (a) the supercell orbitals unfolded onto the primitive zone (marker area = W),
over the converged primitive band; (b) the electron population of each atom; (c) the energy
convergence. Writes figures/h4_scf_movie.gif and figures/h4_scf_frames.png.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from pyscf.pbc import dft, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ishmael as ish
from ishmael.unfold import ao_map, candidate_k, weights, resolve_degenerate

HA = 27.211386
A0, N, NK, SIGMA = 0.966, 4, 24, 0.001
PATTERN, AMP = [+1, +1, -1, -1], 0.5
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
COLS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a52c9"]
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110})
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(here, "figures"), exist_ok=True)

# ------------------------------------------------------------------ calculations
prim = ish.chain("H", A0)
P = ish.run(prim, [NK, 1, 1], smearing=SIGMA)
EF = P["mf"].mo_energy  # placeholder to keep mf alive
occ = np.array(P["mf"].mo_occ)
eF = 0.5 * (max(e for es, os_ in zip(P["eps"], occ) for e, o in zip(es, os_) if o > 1.0)
            + min(e for es, os_ in zip(P["eps"], occ) for e, o in zip(es, os_) if o < 1.0))
kp = P["kpts"][:, 0]
order = np.argsort(kp)

sc = ish.supercell(prim, [N, 1, 1])
kpts = sc.make_kpts([NK // N, 1, 1], wrap_around=True)
mf = dft.KRKS(sc, kpts).density_fit()
mf.xc = "pbe"
mf = scf.addons.smearing_(mf, sigma=SIGMA, method="fermi")
mf.max_cycle, mf.verbose, mf.conv_tol = 100, 0, 1e-10
frames = []
S = np.array(mf.get_ovlp())


def cb(env):
    dm = np.array(env["dm"])
    pop = np.einsum("kij,kji->i", dm, S).real / len(kpts)
    frames.append(dict(eps=np.array(env["mo_energy"]), C=np.array(env["mo_coeff"]),
                       E=env["e_tot"], pop=pop))


mf.callback = cb
dm0 = np.array(mf.get_init_guess())
for j, s in enumerate(PATTERN):
    dm0[:, j, j] *= 1 + AMP * s
mf.kernel(dm0)
print(f"converged {mf.converged} in {len(frames)} cycles; E/N - E_prim = "
      f"{(mf.e_tot / N - P['E']) * 1e6:+.3f} uHa")

# unfold every cycle
prim_ao, trans = ao_map(prim, sc)
Kc = kpts / ish.run.__globals__["BOHR"]
cand = [candidate_k(prim, sc, K) for K in Kc]
for f in frames:
    pts = []
    for iK in range(len(kpts)):
        C = resolve_degenerate(f["C"][iK], f["eps"][iK], cand[iK], prim_ao, trans, prim.nao_nr())
        for m, k in enumerate(cand[iK]):
            w = weights(C, k, prim_ao, trans, prim.nao_nr())
            for b, (e, wb) in enumerate(zip(f["eps"][iK], w)):
                if wb > 0.01:
                    pts.append((k[0], e, wb))
    f["unf"] = np.array(pts)
    f["purity"] = np.mean([p[2] for p in pts if p[2] > 0.5]) if pts else 0

Econv = mf.e_tot
kz = np.pi / A0


def draw(i, axs):
    f = frames[i]
    ax, axp, axe = axs
    for a in axs:
        a.cla()
    ax.plot(kp[order], P["eps"][order, 0] * HA, "-", color=GRID, lw=5, zorder=0,
            label="primitive cell (converged)")
    u = f["unf"]
    ax.scatter(u[:, 0], u[:, 1] * HA, s=60 * u[:, 2], color=COLS[0], alpha=0.85, lw=0,
               label="4× supercell, unfolded (area ∝ W)")
    ax.axhline(eF * HA, color=MUTED, lw=0.8, ls=":")
    ax.set_xlim(-kz, kz); ax.set_ylim(-16, 30)
    ax.set_xticks([-kz, -kz / 2, 0, kz / 2, kz])
    ax.set_xticklabels([f"{v:.2f}".replace("-", "−") if v else "0"
                        for v in (-kz, -kz / 2, 0, kz / 2, kz)])
    ax.set_xlabel("k (Å⁻¹)"); ax.set_ylabel("energy (eV)")
    sec = ax.secondary_xaxis("top", functions=(lambda x: x * A0 / (2 * np.pi),
                                               lambda y: y * 2 * np.pi / A0))
    sec.set_xticks([-0.5, -0.25, 0, 0.25, 0.5])
    sec.set_xticklabels(["−1/2", "−1/4", "0", "1/4", "1/2"], fontsize=8)
    ax.legend(loc="upper center", fontsize=8)
    ax.set_title(f"(a) SCF cycle {i + 1}: supercell orbitals unfolded", loc="left",
                 fontsize=10, weight="bold", color=INK, pad=24)
    axp.bar(np.arange(1, N + 1), f["pop"] - 1, color=COLS, width=0.6)
    axp.axhline(0, color=MUTED, lw=0.8)
    axp.set_ylim(-0.6, 0.6); axp.set_xticks(range(1, N + 1))
    axp.set_xlabel("H atom in the 4× cell"); axp.set_ylabel("electrons − 1")
    axp.set_title("(b) Electrons on each atom", loc="left", fontsize=10, weight="bold",
                  color=INK)
    dE = np.array([abs(fr["E"] - Econv) for fr in frames]) + 1e-12
    axe.semilogy(np.arange(1, len(frames) + 1), dE, "o-", color=MUTED, ms=3, lw=0.8)
    axe.semilogy([i + 1], [dE[i]], "o", color=INK, ms=7)
    axe.set_xlabel("SCF cycle"); axe.set_ylabel("|E − E$_{converged}$| (Ha)")
    axe.set_ylim(1e-11, 10)
    axe.set_title("(c) Convergence", loc="left", fontsize=10, weight="bold", color=INK)
    return []


fig = plt.figure(figsize=(13, 4.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 0.8, 0.9], wspace=0.32)
axs = [fig.add_subplot(gs[0, j]) for j in range(3)]
anim = FuncAnimation(fig, lambda i: draw(i, axs), frames=len(frames), interval=700)
anim.save(os.path.join(here, "figures", "h4_scf_movie.gif"), writer=PillowWriter(fps=1.5))
plt.close(fig)

# static strip: first, an intermediate and the last cycle
sel = [0, min(2, len(frames) - 1), len(frames) - 1]
fig = plt.figure(figsize=(13, 3.9 * len(sel)))
gs = fig.add_gridspec(len(sel), 3, width_ratios=[1.6, 0.8, 0.9], wspace=0.32, hspace=0.55)
for r, i in enumerate(sel):
    draw(i, [fig.add_subplot(gs[r, j]) for j in range(3)])
fig.savefig(os.path.join(here, "figures", "h4_scf_frames.png"), bbox_inches="tight")
for i, f in enumerate(frames):
    print(f"cycle {i+1:2d}: E - Econv = {f['E']-Econv:+.2e} Ha, populations - 1 = "
          f"{np.round(f['pop']-1, 4)}, mean W of the labelled states = {f['purity']:.4f}")
