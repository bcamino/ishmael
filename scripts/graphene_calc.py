"""Graphene (a = 2.46 Å, PBE/STO-3G, smearing 0.001 Ha): primitive cell and 3x3 supercell.

Primitive SCF on 12x12 k points, 3x3 SCF on 4x4 (the same primitive k). Saves to
data/graphene_a2.46.npz:
  prim path bands, supercell bands on its own path, supercell orbitals at primitive k on
  the primitive path (unfolded weights), and the 3x3 SCF grid orbitals for the
  coefficient figure.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish
from pyscf.pbc.dft import gen_grid

HA, BOHR = 27.211386, 0.52917721092
t0 = time.time()


def path(points, n):
    """Fractional path through points with about n points per Å⁻¹ ... per segment count."""
    fr, seg = [], []
    for (a, b), m in zip(zip(points[:-1], points[1:]), n):
        for s in np.linspace(0, 1, m, endpoint=False):
            fr.append((1 - s) * np.array(a) + s * np.array(b))
    fr.append(np.array(points[-1]))
    return np.array(fr)


def bands_at(res, frac):
    cell = res["cell"]
    f3 = np.column_stack([frac, np.zeros(len(frac))])
    kpts = cell.get_abs_kpts(f3) / BOHR
    e, c = ish.bands(res, kpts)
    return kpts, e, c


prim = ish.graphene()
# all-electron C: atom-centred (Becke) grids, identical in every cell (the uniform FFT grid
# gives cell-shape-dependent integration errors of ~10 mHa)
P = ish.run(prim, [12, 12, 1], smearing=0.001, grids=gen_grid.BeckeGrids(prim), max_cycle=150)
print("prim E = %.8f Ha  converged %s  (%.0f s)" % (P["E"], P["converged"], time.time() - t0))
occ = np.array(P["mf"].mo_occ)
EF = P["mf"].get_fermi() * HA if hasattr(P["mf"], "get_fermi") else None
iK = [i for i, f in enumerate(P["kfrac"]) if np.allclose(np.mod(f[:2], 1), [1 / 3, 1 / 3], atol=1e-6)][0]
print("prim at K (eV):", np.round(P["eps"][iK] * HA, 4), "occ", np.round(occ[iK], 3))

G, M, K = (0, 0), (0.5, 0), (1 / 3, 1 / 3)
pf = path([G, M, K, G], [60, 30, 70])
kp, Ep, Cp = bands_at(P, pf)

sc = ish.supercell(prim, [3, 3, 1])
S = ish.run(sc, [4, 4, 1], smearing=0.001, grids=gen_grid.BeckeGrids(sc), max_cycle=150)
print("3x3 E/9 = %.8f Ha  diff %.2e  converged %s  (%.0f s)" %
      (S["E"] / 9, S["E"] / 9 - P["E"], S["converged"], time.time() - t0))
iG = int(np.argmin(np.linalg.norm(S["kfrac"], axis=1)))
print("3x3 at Gamma near E_F (eV):", np.round(S["eps"][iG][50:60] * HA, 4))

sf = path([G, M, K, G], [20, 10, 24])                 # supercell's own path (its fractions)
ks, Es, Cs = bands_at(S, sf)
print("own path done (%.0f s)" % (time.time() - t0))

uf = path([G, M, K, G], [30, 15, 35])                 # primitive path for the unfolding
kprim = prim.get_abs_kpts(np.column_stack([uf, np.zeros(len(uf))])) / BOHR
_, Eu, Cu = bands_at(S, sc.get_scaled_kpts(kprim * BOHR)[:, :2])
U = ish.unfold(prim, dict(cell=sc, kpts=kprim, eps=Eu, C=Cu))
Bp = 2 * np.pi * np.linalg.inv(prim.lattice_vectors() * BOHR).T
Wu = []
for u, k in zip(U, kprim):
    d = [np.linalg.norm(((q - k) @ np.linalg.inv(Bp))[:2] - np.round(((q - k) @ np.linalg.inv(Bp))[:2]))
         for q in u["k"]]
    Wu.append(u["W"][int(np.argmin(d))])                 # weight of the path k itself
Wu = np.array(Wu)
print("unfolding done (%.0f s)" % (time.time() - t0))

# primitive bands at the same k, for the eigenvalue check
_, Epu, _ = bands_at(P, uf)

np.savez(os.path.join(HERE, "data", "graphene_a2.46.npz"),
         pf=pf, kp=kp, Ep=Ep * HA, Cp=Cp, sf=sf, ks=ks, Es=Es * HA, uf=uf, ku=kprim, Eu=Eu * HA,
         Wu=Wu, Epu=Epu * HA, EprimSCF=P["E"], EscSCF=S["E"],
         P_kfrac=P["kfrac"], P_eps=P["eps"] * HA, P_occ=occ,
         S_kfrac=S["kfrac"], S_kpts=S["kpts"], S_eps=S["eps"] * HA, S_C=S["C"], S_occ=np.array(S["mf"].mo_occ),
         sc_coords=sc.atom_coords() * BOHR, sc_A=sc.lattice_vectors() * BOHR,
         prim_coords=prim.atom_coords() * BOHR, prim_A=prim.lattice_vectors() * BOHR)
print("saved; total %.0f s" % (time.time() - t0))
