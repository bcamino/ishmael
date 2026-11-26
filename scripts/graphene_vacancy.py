"""Graphene 3x3 supercell with one C vacancy (17 C), unfolded onto the primitive zone.

Same model as graphene_calc.py: PBE/STO-3G all-electron, 3D cell with vacuum, range-
separated density fitting, Becke grids, 4x4 k mesh, Fermi smearing 0.001 Ha (restricted,
so the vacancy is treated without spin polarisation). No ghost function: the missing AOs
are simply absent, and the weight uses N = 9 primitive cells and the Lowdin-orthogonalised
coefficients c' = S^{1/2} c (S: overlap of the vacancy cell at that k),

    W(k) = sum_mu | sum_j exp(-i k.t_j) c'_{mu j} |^2 / ( 9 sum |c'|^2 ).

Saves data/graphene_vacancy_3x3.npz; log data/graphene_vacancy.log.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish
from pyscf.pbc import gto
from pyscf.pbc.dft import gen_grid

HA, BOHR, NCELL = 27.211386, 0.52917721092, 9
t0 = time.time()
log = open(os.path.join(HERE, "data", "graphene_vacancy.log"), "w")


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True); log.write(msg + "\n"); log.flush()


prim = ish.graphene()
sc = ish.supercell(prim, [3, 3, 1])
X = sc.atom_coords() * BOHR
ctr = (sc.lattice_vectors() * BOHR)[:2].sum(0) / 2
VAC_SITE = int(np.argmin(np.linalg.norm(X[:, :2] - ctr[:2], axis=1)))   # atom nearest the centre
vac = gto.Cell()
vac.a = (sc.lattice_vectors() * BOHR).tolist()
vac.atom = [["C", tuple(float(v) for v in x)] for j, x in enumerate(X) if j != VAC_SITE]
vac.basis, vac.unit, vac.verbose = "sto-3g", "A", 0
vac.build()
say("vacancy at supercell atom %d, %d atoms, %d AOs, %d electrons"
    % (VAC_SITE, vac.natm, vac.nao_nr(), vac.nelectron))

R = ish.run(vac, [4, 4, 1], smearing=0.001, grids=gen_grid.BeckeGrids(vac), max_cycle=200)
occ = np.array(R["mf"].mo_occ)
say("SCF E = %.8f Ha  converged %s  (%.0f s)" % (R["E"], R["converged"], time.time() - t0))
eps = R["eps"] * HA
iF = np.unravel_index(np.argmin(abs(occ - 1.0)), occ.shape)
EF = eps[iF]
say("E_F (level with occupation closest to 1) = %.4f eV, occupation %.3f" % (EF, occ[iF]))

# primitive path, as in graphene_calc.py
def path(points, n):
    fr = []
    for (a, b), m in zip(zip(points[:-1], points[1:]), n):
        for s in np.linspace(0, 1, m, endpoint=False):
            fr.append((1 - s) * np.array(a) + s * np.array(b))
    fr.append(np.array(points[-1]))
    return np.array(fr)


G, M, K = (0, 0), (0.5, 0), (1 / 3, 1 / 3)
uf = path([G, M, K, G], [30, 15, 35])
kprim = prim.get_abs_kpts(np.column_stack([uf, np.zeros(len(uf))])) / BOHR
E, C = ish.bands(R, kprim)
say("bands on the primitive path done (%.0f s)" % (time.time() - t0))

prim_ao, trans = ish.ao_map(prim, vac)
nao_p = prim.nao_nr()
from scipy.linalg import eigh
Wk = np.zeros(E.shape)
SK = ish.overlap(vac, kprim)
for i, k in enumerate(kprim):
    ph = np.exp(-1j * trans @ k)
    w_, V_ = np.linalg.eigh(SK[i])
    Ci = (V_ * np.sqrt(np.clip(w_, 0, None))) @ V_.conj().T @ np.array(C[i])   # S^{1/2} c
    Amp = np.zeros((nao_p, Ci.shape[1]), complex)          # stripped sums, one column per orbital
    np.add.at(Amp, prim_ao, ph[:, None] * Ci)
    b = 0
    while b < Ci.shape[1]:                                # degenerate sets (within 1e-4 Ha):
        e = b + 1                                         # recombine into the orbitals with
        while e < Ci.shape[1] and abs(E[i, e] - E[i, b]) < 1e-4:   # the largest weight on k
            e += 1
        A, Cg = Amp[:, b:e], Ci[:, b:e]
        Q = A.conj().T @ A / NCELL
        G = Cg.conj().T @ Cg
        Wk[i, b:e] = np.clip(np.sort(eigh(Q, G, eigvals_only=True))[::-1], 0, 1)
        b = e

# where the levels near E_F live: share on the three neighbours of the vacancy, at Gamma
nb = [j for j in range(vac.natm)
      if abs(np.linalg.norm(vac.atom_coords()[j] * BOHR - X[VAC_SITE]) - 1.42) < 0.05]
sl = vac.aoslice_by_atom()
iG = int(np.argmin(np.linalg.norm(R["kfrac"], axis=1)))
Cg, Sg = R["C"][iG], R["S"][iG]
pop = np.real(Cg.conj() * (Sg @ Cg))
onnb = sum(pop[sl[j, 2]:sl[j, 3]].sum(0) for j in nb)
near = np.where(abs(eps[iG] - EF) < 1.5)[0]
say("Gamma levels within 1.5 eV of E_F: E-E_F (eV), share on the 3 neighbours of the vacancy")
for b in near:
    say("   %7.3f   %.2f" % (eps[iG][b] - EF, onnb[b]))
s = Wk > 0.01
say("weights: %d with W > 0.85, %d with 0.01 < W < 0.5 (of %d)"
    % ((Wk > 0.85).sum(), ((Wk > 0.01) & (Wk < 0.5)).sum(), Wk.size))

np.savez(os.path.join(HERE, "data", "graphene_vacancy_3x3.npz"), uf=uf, ku=kprim, Eu=E * HA,
         Wu=Wk, EF=EF, E_scf=R["E"], converged=R["converged"], vac_site=VAC_SITE,
         scf_kfrac=R["kfrac"], scf_eps=eps, Cu=np.array(C), scf_occ=occ, nb_share_gamma=onnb, eps_gamma=eps[iG])
say("saved; total %.0f s" % (time.time() - t0))
