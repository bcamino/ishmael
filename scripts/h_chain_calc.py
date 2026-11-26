"""H chain of the paper (a = 2.0 Å, PBE/STO-3G, Fermi smearing 0.001 Ha): primitive cell
on 24 k points and the 2x, 3x, 4x supercells on the equivalent grids (24/N k points).
Saves data/h_chain_prim_a2.0_nk24.npz and data/h_chain_<N>x_a2.0_nk<24/N>.npz, read by
paper_figures_sec3*.py. Run this first."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

A0, NK = 2.0, 24
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
prim = ish.chain("H", A0)
for N in (1, 2, 3, 4):
    cell = prim if N == 1 else ish.supercell(prim, [N, 1, 1])
    R = ish.run(cell, [NK // N, 1, 1], smearing=0.001)
    tag = "prim" if N == 1 else f"{N}x"
    out = dict(kfrac=R["kfrac"], kpts=R["kpts"], eps=R["eps"], C=R["C"], E=R["E"])
    if N == 1:
        out["S"] = R["S"]
    np.savez(os.path.join(HERE, "data", f"h_chain_{tag}_a{A0}_nk{NK // N}.npz"), **out)
    print(f"{tag}: E per primitive cell {R['E'] / N:.8f} Ha, converged {R['converged']}")
