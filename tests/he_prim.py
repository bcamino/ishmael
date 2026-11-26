"""Test 1: He chain, primitive cell, true 1D (cell.dimension = 1), PBE/STO-3G.
Checks the normalisation convention against CRYSTAL: a(k) = 1/sqrt(S(k))."""
import time
import numpy as np
from pyscf.pbc import gto, dft

a = 2.0
cell = gto.Cell()
cell.atom = "He 0 0 0"
cell.a = [[a, 0, 0], [0, 15.0, 0], [0, 0, 15.0]]     # Å; y, z are not periodic
cell.dimension = 1
cell.low_dim_ft_type = "inf_vacuum"
cell.basis = "sto-3g"
cell.unit = "A"
cell.verbose = 3
cell.build()

kpts = cell.make_kpts([24, 1, 1], wrap_around=True)
t0 = time.time()
mf = dft.KRKS(cell, kpts).density_fit()
mf.xc = "pbe"
E = mf.kernel()
print(f"E = {E:.8f} Ha in {time.time()-t0:.1f} s, converged {mf.converged}")

S = mf.get_ovlp()                      # S(k) per k point, 1x1 here
kfrac = cell.get_scaled_kpts(kpts)[:, 0]
order = np.argsort(kfrac)
print("  k (2pi/a)    S(k)       |a(k)|     1/sqrt(S)   eps (Ha)")
for i in order:
    if kfrac[i] < -1e-9:
        continue
    c = mf.mo_coeff[i][0, 0]
    print(f"  {kfrac[i]:7.4f}  {S[i][0,0].real:9.6f}  {abs(c):9.6f}  {1/np.sqrt(S[i][0,0].real):9.6f}"
          f"  {mf.mo_energy[i][0]:9.5f}")
np.savez("he_prim.npz", kfrac=kfrac, eps=np.array(mf.mo_energy), C=np.array(mf.mo_coeff),
         S=np.array(S), E=E)
