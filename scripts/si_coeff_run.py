"""Conventional cubic Si cell (8 atoms, PBE/STO-3G all-electron, Becke grids, 2x2x2 mesh as
in si_calc.py): save the orbitals at Gamma of the cubic cell, unfolded (degenerate sets
resolved to pure primitive k). -> data/si_conv_gamma.npz"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish
from pyscf.pbc.dft import gen_grid
HA, BOHR = 27.211386, 0.52917721092
t0 = time.time()
prim = ish.silicon()
conv = ish.supercell(prim, [[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
R = ish.run(conv, [2, 2, 2], grids=gen_grid.BeckeGrids(conv))
print("E/4 %.8f Ha converged %s (%.0f s)" % (R["E"] / 4, R["converged"], time.time() - t0))
iG = int(np.argmin(np.linalg.norm(R["kpts"], axis=1)))
U = ish.unfold(prim, dict(cell=conv, kpts=R["kpts"][iG:iG + 1], eps=R["eps"][iG:iG + 1],
                         C=R["C"][iG:iG + 1]), tol=1e-4)[0]
nocc = conv.nelectron // 2
vbm = R["eps"][:, nocc - 1].max() * HA
prim_ao, trans = ish.ao_map(prim, conv)
np.savez(os.path.join(HERE, "data", "si_conv_gamma.npz"), E=U["E"] * HA, C=U["C"], W=U["W"],
         k=U["k"], vbm=vbm, prim_ao=prim_ao, trans=trans, labels=np.array(conv.ao_labels()),
         coords=conv.atom_coords() * BOHR, S=ish.overlap(conv, R["kpts"][iG:iG + 1])[0])
print("saved (%.0f s)" % (time.time() - t0))
