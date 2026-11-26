"""H chain (a = 0.966 Å, PBE/STO-3G, metal): primitive and 2x/3x/4x on equivalent k grids,
with and without smearing; unfolding checks as for He. Saves data/h_chain_*.npz."""
import sys, time, os
import numpy as np
sys.path.insert(0, ".")
import ishmael as ish
os.makedirs("data", exist_ok=True)
nk = int(sys.argv[1]) if len(sys.argv) > 1 else 24
sigma = float(sys.argv[2]) if len(sys.argv) > 2 else 0.001
sig = None if sigma == 0 else sigma
tag = f"nk{nk}_s{sigma:g}"
prim = ish.chain("H", 0.966)
t0 = time.time()
P = ish.run(prim, [nk, 1, 1], smearing=sig, max_cycle=200)
kp = P["kpts"][:, 0]
print(f"[{tag}] primitive: E = {P['E']:.8f} Ha, converged {P['converged']}, "
      f"{P['mf'].cycles if hasattr(P['mf'],'cycles') else '?'} cycles ({time.time()-t0:.1f} s)")
np.savez(f"data/h_chain_prim_{tag}.npz", kpts=P["kpts"], eps=P["eps"], C=P["C"], E=P["E"])
for N in (2, 3, 4):
    t0 = time.time()
    sc = ish.supercell(prim, [N, 1, 1])
    R = ish.run(sc, [nk // N, 1, 1], smearing=sig, max_cycle=200, record=True)
    U = ish.unfold(prim, R)
    W = np.array([u["W"] for u in U])
    errs = []
    for u in U:
        for b in range(len(u["E"])):
            m = np.argmax(u["W"][:, b]); k = u["k"][m, 0]
            ip = np.argmin(np.minimum(abs(kp - k), abs(abs(kp) - abs(k))))
            errs.append(abs(u["E"][b] - P["eps"][ip, 0]))
    q = R["mf"].mulliken_meta(verbose=0)[1] if False else None
    nc = len(R["cycles"])
    Ecyc = np.array([c["E"] for c in R["cycles"]])
    print(f"[{tag}] {N}x: converged {R['converged']} in {nc} cycles | E/N - E_prim = "
          f"{(R['E']/N - P['E'])*1e6:+.2f} uHa | sum W [{W.sum(1).min():.6f},{W.sum(1).max():.6f}]"
          f" | min max W {W.max(1).min():.6f} | max dE_unf {max(errs)*1e6:.2f} uHa | "
          f"energy jumps > 1 mHa in SCF: {(abs(np.diff(Ecyc)) > 1e-3).sum()} ({time.time()-t0:.1f} s)")
    np.savez(f"data/h_chain_{N}x_{tag}.npz", kpts=R["kpts"], eps=R["eps"], C=R["C"], E=R["E"],
             Ecyc=Ecyc, eps_cyc=np.array([c["eps"] for c in R["cycles"]]))
