"""Graphene 3x3 + one vacancy: folded bands, vacancy character of every orbital, and the
vacancy-localised orbitals at Gamma in real space.

Re-runs the SCF of graphene_vacancy.py (same model), then
  - bands on the supercell's own path G-M'-K'-G (as graphene_calc.py) and their share on
    the three C atoms next to the vacancy (Mulliken, S(k) at each k);
  - the same share for the orbitals already unfolded onto the primitive path
    (coefficients Cu saved by graphene_vacancy.py);
  - the Gamma orbitals within 1.5 eV of E_F on a grid in the plane of the sheet (z = 0) and
    0.7 Å above it.
Saves data/graphene_vacancy_states.npz.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish
from pyscf.pbc import gto
from pyscf.pbc.dft import gen_grid, numint

HA, BOHR = 27.211386, 0.52917721092
t0 = time.time()
prim = ish.graphene()
sc = ish.supercell(prim, [3, 3, 1])
X = sc.atom_coords() * BOHR
V0 = np.load(os.path.join(HERE, "data", "graphene_vacancy_3x3.npz"))
VAC = int(V0["vac_site"])
vac = gto.Cell()
vac.a = (sc.lattice_vectors() * BOHR).tolist()
vac.atom = [["C", tuple(float(v) for v in x)] for j, x in enumerate(X) if j != VAC]
vac.basis, vac.unit, vac.verbose = "sto-3g", "A", 0
vac.build()
R = ish.run(vac, [4, 4, 1], smearing=0.001, grids=gen_grid.BeckeGrids(vac), max_cycle=200)
occ = np.array(R["mf"].mo_occ)
EF = R["eps"][np.unravel_index(np.argmin(abs(occ - 1.0)), occ.shape)] * HA
print("SCF E = %.8f (%s), E_F %.4f eV, %.0f s" % (R["E"], R["converged"], EF, time.time() - t0), flush=True)

nb = [j for j in range(vac.natm)
      if abs(np.linalg.norm(vac.atom_coords()[j] * BOHR - X[VAC]) - 1.42) < 0.05]
sl = vac.aoslice_by_atom()
nbao = np.concatenate([np.arange(sl[j, 2], sl[j, 3]) for j in nb])


def share(kpts_ang, C):
    """Mulliken population on the three neighbours, per orbital, at each k."""
    S = np.array(vac.pbc_intor("int1e_ovlp", hermi=1, kpts=kpts_ang * BOHR))
    out = []
    for Sk, Ck in zip(S, C):
        pop = np.real(Ck.conj() * (Sk @ Ck))
        out.append(pop[nbao].sum(0))
    return np.array(out)


def path(points, n):
    fr = []
    for (a, b), m in zip(zip(points[:-1], points[1:]), n):
        for s in np.linspace(0, 1, m, endpoint=False):
            fr.append((1 - s) * np.array(a) + s * np.array(b))
    fr.append(np.array(points[-1]))
    return np.array(fr)


G, M, K = (0, 0), (0.5, 0), (1 / 3, 1 / 3)
sf = path([G, M, K, G], [20, 10, 24])
ks = vac.get_abs_kpts(np.column_stack([sf, np.zeros(len(sf))])) / BOHR
Es, Cs = ish.bands(R, ks)
Sh_s = share(ks, Cs)
print("own path done (%.0f s)" % (time.time() - t0), flush=True)
Sh_u = share(V0["ku"], V0["Cu"])                       # unfolded orbitals (primitive path)
print("shares on the primitive path done (%.0f s)" % (time.time() - t0), flush=True)

# Gamma orbitals near E_F on two planes
iG = int(np.argmin(np.linalg.norm(R["kfrac"], axis=1)))
eG = R["eps"][iG] * HA - EF
sel = np.where(abs(eG) < 1.5)[0]
A = vac.lattice_vectors() * BOHR
ctr = X[VAC]
n = 140
u = np.linspace(-6.5, 6.5, n)
U, Vv = np.meshgrid(u, u)
maps = {}
for z in (0.0, 0.7):
    pts = np.column_stack([ctr[0] + U.ravel(), ctr[1] + Vv.ravel(), np.full(U.size, z)])
    ao = numint.eval_ao(vac, pts / BOHR, kpt=np.zeros(3))
    maps[z] = np.array([(ao @ R["C"][iG][:, b]).reshape(n, n) for b in sel])
shG = share(np.zeros((1, 3)), [R["C"][iG]])[0]
for b in sel:
    print("Gamma level %7.3f eV, share on neighbours %.2f" % (eG[b], shG[b]))
pos = vac.atom_coords() * BOHR
np.savez(os.path.join(HERE, "data", "graphene_vacancy_states.npz"), sf=sf, ks=ks, Es=Es * HA,
         Sh_s=Sh_s, Sh_u=Sh_u, EF=EF, eG=eG[sel], shG=shG[sel], map0=maps[0.0], map7=maps[0.7],
         u=u, ctr=ctr, pos=pos, A=A, vac_xyz=X[VAC])
print("saved; total %.0f s" % (time.time() - t0))
