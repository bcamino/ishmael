"""Silicon (a = 5.431 Å, PBE, all-electron STO-3G on Becke grids): fcc primitive cell (2 atoms) and conventional cubic cell (8).

The cubic cell is the supercell A_conv = M A_prim with the non-diagonal
M = [[-1,1,1],[1,-1,1],[1,1,-1]] (det 4). It runs on an n x n x n mesh; the primitive cell
runs on exactly the 4 n^3 primitive k that unfold from it, so the two calculations are the
same crystal sampled the same way. Usage: python si_calc.py [basis] [n]
-> data/si_<basis>_n<n>.npz
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish
from pyscf.pbc.dft import gen_grid

HA, BOHR = 27.211386, 0.52917721092
basis = sys.argv[1] if len(sys.argv) > 1 else "sto-3g"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2
t0 = time.time()
M = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]

prim = ish.silicon(basis=basis)
if basis.startswith("gth"):
    prim.pseudo = "gth-pbe"; prim.build()
conv = ish.supercell(prim, M)
if basis.startswith("gth"):
    conv.pseudo = "gth-pbe"; conv.build()
print("prim nao %d, conv nao %d, conv atoms %d" % (prim.nao_nr(), conv.nao_nr(), conv.natm))
print("conv lattice (Å):\n", np.round(conv.lattice_vectors() * BOHR, 4))

Kc = conv.make_kpts([n, n, n], wrap_around=True) / BOHR
kp = np.concatenate([ish.candidate_k(prim, conv, K) for K in Kc])
print("conv %d k  ->  prim %d k" % (len(Kc), len(kp)))

# all-electron: atom-centred (Becke) grids; the uniform FFT grid would need ~600^3 points
P = ish.run(prim, None, kpts=kp, grids=gen_grid.BeckeGrids(prim))
print("prim E = %.8f Ha converged %s (%.0f s)" % (P["E"], P["converged"], time.time() - t0))
C4 = ish.run(conv, [n, n, n], grids=gen_grid.BeckeGrids(conv))
print("conv E/4 = %.8f Ha, diff %.1e Ha, converged %s (%.0f s)"
      % (C4["E"] / 4, C4["E"] / 4 - P["E"], C4["converged"], time.time() - t0))

nocc = prim.nelectron // 2
vbm = P["eps"][:, nocc - 1].max() * HA
print("VBM %.4f eV, CBM %.4f eV" % (vbm, P["eps"][:, nocc].min() * HA))

u = 2 * np.pi / 5.431


def segs(points, counts):
    out = []
    for (a, b), m in zip(zip(points[:-1], points[1:]), counts):
        for s in np.linspace(0, 1, m, endpoint=False):
            out.append((1 - s) * np.array(a) + s * np.array(b))
    out.append(np.array(points[-1]))
    return u * np.array(out)                            # cartesian 1/Å


L, G, X, W, K = [.5, .5, .5], [0, 0, 0], [1, 0, 0], [1, .5, 0], [.75, .75, 0]
pth = segs([L, G, X, W, K, G], [17, 20, 10, 7, 21])
Ep = ish.bands(P, pth)[0] * HA
print("primitive path done (%.0f s)" % (time.time() - t0))
Xs, Ms, Rs = [.5, 0, 0], [.5, .5, 0], [.5, .5, .5]
cpth = segs([G, Xs, Ms, G, Rs], [12, 12, 17, 15])
Ec = ish.bands(C4, cpth)[0] * HA
print("conventional path done (%.0f s)" % (time.time() - t0))

upth = segs([L, G, X, W, K, G], [9, 10, 5, 4, 11])
Eu, Cu = ish.bands(C4, upth)
U = ish.unfold(prim, dict(cell=conv, kpts=upth, eps=Eu, C=Cu))
Bp = 2 * np.pi * np.linalg.inv(prim.lattice_vectors() * BOHR).T
Wu = []
for uu, k in zip(U, upth):
    d = [np.linalg.norm((q - k) @ np.linalg.inv(Bp) - np.round((q - k) @ np.linalg.inv(Bp))) for q in uu["k"]]
    Wu.append(uu["W"][int(np.argmin(d))])
Epu = ish.bands(P, upth)[0] * HA
print("unfolding done (%.0f s)" % (time.time() - t0))

iG = int(np.argmin(np.linalg.norm(C4["kpts"], axis=1)))
np.savez(os.path.join(HERE, "data", f"si_{basis}_n{n}.npz"), pth=pth, Ep=Ep, cpth=cpth, Ec=Ec,
         upth=upth, Eu=Eu * HA, Wu=np.array(Wu), Epu=Epu, vbm=vbm, EP=P["E"], EC=C4["E"],
         convGamma=C4["eps"][iG] * HA, nocc=nocc)
print("saved (%.0f s)" % (time.time() - t0))
