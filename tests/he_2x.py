"""Test 2: He chain, 2x supercell (1D). Phase convention: band 1 at K = 1/12 of 2pi/A
(= k of 1/24 of 2pi/a = 0.131 1/Å) should have |c| sqrt2 = 0.9704 and c2/c1 = e^{+-i 15 deg}."""
import numpy as np
from pyscf.pbc import gto, dft
from pyscf.pbc.tools import super_cell

prim = gto.Cell(atom="He 0 0 0", a=[[2.0, 0, 0], [0, 15.0, 0], [0, 0, 15.0]], basis="sto-3g",
                unit="A", dimension=1, low_dim_ft_type="inf_vacuum", verbose=0).build()
sc = super_cell(prim, [2, 1, 1])
sc.dimension, sc.low_dim_ft_type = 1, "inf_vacuum"
sc.build()
print("supercell atoms (Å):", sc.atom_coords(unit="A")[:, 0], " dimension", sc.dimension)
kpts = sc.make_kpts([12, 1, 1], wrap_around=True)
mf = dft.KRKS(sc, kpts).density_fit(); mf.xc = "pbe"
E = mf.kernel()
print(f"E = {E:.8f} Ha  (2 x primitive = {2*-2.82919107:.8f})")
kf = sc.get_scaled_kpts(kpts)[:, 0]
for target in (1 / 12, -1 / 12):
    i = np.argmin(abs(kf - target))
    C, e = mf.mo_coeff[i], mf.mo_energy[i]
    print(f"K = {kf[i]:+.4f} of 2pi/A  (|K| = {abs(kf[i])*2*np.pi/4.0:.3f} 1/Å)")
    for n in range(2):
        c1, c2 = C[0, n], C[1, n]
        print(f"   band {n+1}: eps = {e[n]:.5f} Ha, |c1| sqrt2 = {abs(c1)*np.sqrt(2):.4f}, "
              f"|c2| sqrt2 = {abs(c2)*np.sqrt(2):.4f}, arg(c2/c1) = {np.degrees(np.angle(c2/c1)):+.2f} deg")
