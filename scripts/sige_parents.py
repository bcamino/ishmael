"""Primitive Si and Ge (PBE or PBE0, gth-dzvp/gth-pbe) bands on a fine L-G-X-W-K-G path,
for the background lines of the Si-Ge figures. 4x4x4 SCF.
Usage: python sige_parents.py [xc=pbe]  ->  data/sige/parents_<xc>.npz"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish
from sige_alloy import path, A_SI, A_GE

HA = 27.211386
xc = sys.argv[1] if len(sys.argv) > 1 else "pbe"
L, G, X, W, K = [.5, .5, .5], [0, 0, 0], [1, 0, 0], [1, .5, 0], [.75, .75, 0]
out = {}
for el, a in (("Si", A_SI), ("Ge", A_GE)):
    R = ish.run(ish.diamond((el, el), a), [4, 4, 4], xc=xc, smearing=0.001)
    kp = path([L, G, X, W, K, G], [45, 50, 25, 20, 55], a)
    E = ish.bands(R, kp)[0] * HA
    out[el + "_E"], out[el + "_x"] = E - E[:, 3].max(), kp * a / (2 * np.pi)
    print(el, "converged", R["converged"], "gap on path %.3f eV" % (E[:, 4].min() - E[:, 3].max()))
np.savez(os.path.join(HERE, "data", "sige", f"parents_{xc}.npz"), **out)
