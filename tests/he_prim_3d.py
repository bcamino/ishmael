"""Test 1b: same chain as a 3D cell with vacuum, to check the dimension=1 result."""
import sys, numpy as np
from pyscf.pbc import gto, dft
vac = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
cell = gto.Cell(atom="He 0 0 0", a=[[2.0, 0, 0], [0, vac, 0], [0, 0, vac]], basis="sto-3g",
                unit="A", verbose=0).build()
kpts = cell.make_kpts([24, 1, 1], wrap_around=True)
mf = dft.KRKS(cell, kpts).density_fit(); mf.xc = "pbe"
E = mf.kernel()
kf = cell.get_scaled_kpts(kpts)[:, 0]
e = np.array([m[0] for m in mf.mo_energy])
print(f"3D, vacuum {vac:4.1f} Å: E = {E:.8f}  eps(Gamma) = {e[np.argmin(abs(kf))]:.5f}  "
      f"eps(1/4) = {e[np.argmin(abs(kf-0.25))]:.5f}  width = {(e.max()-e.min())*27.2114:.3f} eV")
