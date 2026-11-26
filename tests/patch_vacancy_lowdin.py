"""Recompute the graphene-vacancy weights with the Lowdin metric from the saved coefficients
(same code as graphene_vacancy.py, without repeating the SCF); the plain weights are kept
as Wu_plain."""
import os, sys
import numpy as np
from scipy.linalg import eigh
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish
from pyscf.pbc import gto
BOHR, NCELL = 0.52917721092, 9
f = os.path.join(HERE, "data", "graphene_vacancy_3x3.npz")
d = dict(np.load(f))
prim = ish.graphene(); sc = ish.supercell(prim, [3, 3, 1])
X = sc.atom_coords() * BOHR; vs = int(d["vac_site"])
vac = gto.Cell(); vac.a = (sc.lattice_vectors() * BOHR).tolist()
vac.atom = [["C", tuple(float(v) for v in x)] for j, x in enumerate(X) if j != vs]
vac.basis, vac.unit, vac.verbose = "sto-3g", "A", 0; vac.build()
trans_ao = ish.ao_map(prim, vac); prim_ao, trans = trans_ao; nao_p = prim.nao_nr()
kprim, E, C = d["ku"], d["Eu"] / 27.211386, d["Cu"]
SK = ish.overlap(vac, kprim)
Wk = np.zeros(E.shape)
for i, k in enumerate(kprim):
    ph = np.exp(-1j * trans @ k)
    w_, V_ = np.linalg.eigh(SK[i])
    Ci = (V_ * np.sqrt(np.clip(w_, 0, None))) @ V_.conj().T @ np.array(C[i])
    Amp = np.zeros((nao_p, Ci.shape[1]), complex)
    np.add.at(Amp, prim_ao, ph[:, None] * Ci)
    b = 0
    while b < Ci.shape[1]:
        e = b + 1
        while e < Ci.shape[1] and abs(E[i, e] - E[i, b]) < 1e-4:
            e += 1
        A, Cg = Amp[:, b:e], Ci[:, b:e]
        Wk[i, b:e] = np.clip(np.sort(eigh(A.conj().T @ A / NCELL, Cg.conj().T @ Cg,
                                          eigvals_only=True))[::-1], 0, 1)
        b = e
if "Wu_plain" not in d:
    d["Wu_plain"] = d["Wu"]
d["Wu"] = Wk
np.savez(f, **d)
print("max |W_L - W_plain| %.3f; largest W %.4f; W>0.85: %d of %d (%.2f%%)"
      % (abs(Wk - d["Wu_plain"]).max(), Wk.max(), (Wk > .85).sum(), Wk.size,
         100 * (Wk > .85).mean()))
