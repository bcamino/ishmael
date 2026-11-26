"""He chain: primitive (24 k) and 2x/3x/4x supercells (24/N k), unfolded and compared."""
import sys, time
import numpy as np
sys.path.insert(0, ".")
import ishmael as ish

t0 = time.time()
prim = ish.chain("He", 2.0)
P = ish.run(prim, [24, 1, 1])
kp = P["kpts"][:, 0]
print(f"primitive: E = {P['E']:.8f} Ha, converged {P['converged']} ({time.time()-t0:.1f} s)")
for N in (2, 3, 4):
    t0 = time.time()
    sc = ish.supercell(prim, [N, 1, 1])
    R = ish.run(sc, [24 // N, 1, 1])
    U = ish.unfold(prim, R)
    W = np.array([u["W"] for u in U])                    # [nK, N, nb]
    sums = W.sum(axis=1)
    errs = []
    for u in U:
        for b in range(len(u["E"])):
            m = np.argmax(u["W"][:, b])
            k = u["k"][m, 0]
            ip = np.argmin(abs(((kp - k) + np.pi / 2) % (np.pi) - np.pi / 2) + 0 * kp) \
                if False else np.argmin(np.minimum(abs(kp - k), abs(abs(kp) - abs(k))))
            errs.append(abs(u["E"][b] - P["eps"][ip, 0]))
    print(f"{N}x: E/N - E_prim = {(R['E']/N - P['E'])*1e6:+.2f} uHa | sum W in "
          f"[{sums.min():.6f}, {sums.max():.6f}] | max W per orbital >= "
          f"{W.max(axis=1).min():.6f} | max |E_unf - E_prim| = {max(errs)*1e6:.2f} uHa "
          f"({time.time()-t0:.1f} s)")

# ---- k2gamma round trip: fold primitive k orbitals into a Gamma supercell, unfold back
from pyscf.pbc.tools import k2gamma
P4 = ish.run(prim, [4, 1, 1])
scell, phase = k2gamma.get_phase(prim, P4["mf"].kpts, kmesh=[4, 1, 1])
scell.dimension, scell.low_dim_ft_type = 1, "inf_vacuum"; scell.build()
# supercell orbitals c = sum_k phase_{R,k} a(k): Gamma-point orbitals of the 4x cell
Ck = P4["C"]                                          # [nk, nao, nmo]
Cg = np.einsum("Rk,kum->Rukm", phase, Ck).reshape(4 * prim.nao_nr(), -1)
fake = dict(cell=scell, kpts=np.zeros((1, 3)), C=Cg[None], eps=np.ravel(P4["eps"])[None])
U = ish.unfold(prim, fake, resolve=False)[0]
kin = np.ravel(P4["kpts"][:, 0])
kout = U["k"][np.argmax(U["W"], axis=0), 0]
print("k2gamma round trip: k in  =", np.round(kin, 4))
print("                    k out =", np.round(kout, 4), " W =", np.round(U["W"].max(axis=0), 6))
