"""Plain-coefficient vs overlap (S) unfolding weights for the defective cells, from saved
coefficients (no SCF): graphene 3x3 vacancy and the Si(1-x)Ge(x) classes."""
import os, sys, glob
import numpy as np
from scipy.linalg import eigh
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish
from pyscf.pbc import gto
BOHR = 0.52917721092

# ---------------------------------------------------------------- graphene vacancy
d = np.load(os.path.join(HERE, "data", "graphene_vacancy_3x3.npz"))
prim = ish.graphene(); sc = ish.supercell(prim, [3, 3, 1])
X = sc.atom_coords() * BOHR; vs = int(d["vac_site"])
vac = gto.Cell(); vac.a = (sc.lattice_vectors() * BOHR).tolist()
vac.atom = [["C", tuple(float(v) for v in x)] for j, x in enumerate(X) if j != vs]
vac.basis, vac.unit, vac.verbose = "sto-3g", "A", 0; vac.build()
pa, tr = ish.ao_map(prim, vac); nao = prim.nao_nr()
ku, E, Cu = d["ku"], d["Eu"] / 27.211386, d["Cu"]
SK = ish.overlap(vac, ku)
Wp, Ws, Wl = np.zeros(E.shape), np.zeros(E.shape), np.zeros(E.shape)
for i, k in enumerate(ku):
    C, S = Cu[i], SK[i]
    ph = np.exp(-1j * tr @ k)
    A = np.zeros((nao, C.shape[1]), complex); np.add.at(A, pa, ph[:, None] * C)
    PC = np.exp(1j * tr @ k)[:, None] * A[pa] / 9
    w_, V_ = np.linalg.eigh(S); Sh = (V_ * np.sqrt(np.clip(w_, 0, None))) @ V_.conj().T
    L = Sh @ C
    AL = np.zeros((nao, C.shape[1]), complex); np.add.at(AL, pa, ph[:, None] * L)
    b = 0
    while b < C.shape[1]:
        e = b + 1
        while e < C.shape[1] and abs(E[i, e] - E[i, b]) < 1e-4:
            e += 1
        Cg = C[:, b:e]
        Wp[i, b:e] = np.sort(eigh(A[:, b:e].conj().T @ A[:, b:e] / 9, Cg.conj().T @ Cg,
                                  eigvals_only=True))[::-1]
        M = Cg.conj().T @ S @ PC[:, b:e]; M = (M + M.conj().T) / 2
        Ws[i, b:e] = np.sort(eigh(M, Cg.conj().T @ S @ Cg, eigvals_only=True))[::-1]
        Wl[i, b:e] = np.sort(eigh(AL[:, b:e].conj().T @ AL[:, b:e] / 9,
                                  L[:, b:e].conj().T @ L[:, b:e], eigvals_only=True))[::-1]
        b = e
EF = float(d["EF"]); Er = d["Eu"] - EF
win = abs(Er) < 3
print("graphene vacancy: plain matches saved %.1e" % abs(np.clip(Wp, 0, 1) - d["Wu"]).max())
print("  all levels:        max |dW| %.3f, mean |dW| %.4f, min W_S %.3f"
      % (abs(Ws - Wp).max(), abs(Ws - Wp).mean(), Ws.min()))
print("  Lowdin vs plain:   max |dW| %.3f (|E-EF|<3 eV: %.3f), Lowdin vs S max %.3f, min W_L %.3f"
      % (abs(Wl - Wp).max(), abs(Wl - Wp)[win].max(), abs(Wl - Ws).max(), Wl.min()))
print("  largest W_L within 1 eV of E_F %.3f; W_L>0.85: %d" % (Wl[abs(Er) < 1].max(), (Wl > .85).sum()))
print("  |E-EF| < 3 eV:     max |dW| %.3f" % abs(Ws - Wp)[win].max())
print("  largest W within 1 eV of E_F: plain %.3f  S %.3f"
      % (Wp[abs(Er) < 1].max(), Ws[abs(Er) < 1].max()))
print("  counts W>0.85: plain %d S %d;  0.01<W<0.5: plain %d S %d"
      % ((Wp > .85).sum(), (Ws > .85).sum(), ((Wp > .01) & (Wp < .5)).sum(),
         ((Ws > .01) & (Ws < .5)).sum()))

# ---------------------------------------------------------------- Si-Ge
psi = ish.diamond(("Si", "Si"), 5.43)
for f in sorted(glob.glob(os.path.join(HERE, "data", "sige", "sige_pbe_c*.npz"))):
    s = np.load(f); a = float(s["a"])
    cell = ish.diamond_cubic(["Ge" if b else "Si" for b in s["bits"]], a)
    prim = ish.diamond(("Si", "Si"), a)
    kp = s["kpath"]; Bi = np.linalg.inv(2 * np.pi * np.linalg.inv(prim.lattice_vectors() * BOHR).T)
    res = dict(cell=cell, kpts=kp, eps=s["eps"] / 27.211386, C=s["C"])
    out = {}
    for m in ("plain", "S", "lowdin"):
        U = ish.unfold(prim, res, tol=1e-4, ignore_species=True, metric=m)
        W = []
        for u, k in zip(U, kp):
            dd = [np.linalg.norm((q - k) @ Bi - np.round((q - k) @ Bi)) for q in u["k"]]
            W.append(u["W"][int(np.argmin(dd))])
        out[m] = np.array(W)
    n = int(s["nocc"]); Ev = s["eps"] - float(s["vbm"]); win = (Ev > -3) & (Ev < 4)
    dW = abs(out["lowdin"] - out["plain"]); dS = abs(out["S"] - out["plain"])
    print("Si-Ge %s x=%.3f: Lowdin-plain max %.3f (window -3..4 eV %.3f, mean %.4f), "
          "W_L in [%.3f, %.3f];  S-plain window %.3f"
          % (os.path.basename(f)[-7:-4], float(s["x"]), dW.max(), dW[win].max(), dW[win].mean(),
             out["lowdin"].min(), out["lowdin"].max(), dS[win].max()))
    np.save(f.replace(".npz", "_W_lowdin.npy"), out["lowdin"])
