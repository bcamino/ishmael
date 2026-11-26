"""Si(1-x)Ge(x) in the 8-atom cubic diamond cell: one symmetry-distinct configuration.

The 2^8 = 256 Si/Ge decorations of the 8 sites fall into 16 classes under the 192
symmetry permutations of the cell (rotations of the cube combined with translations that
map the diamond sites onto themselves). Classes are numbered by number of Ge, then by the
smallest bit pattern. gth-dzvp/gth-pbe gives Si and Ge the same 13 AOs, so the AO map
onto the primitive cell ignores species and no ghost functions are needed.

Lattice parameter from Vegard's law (Si 5.431, Ge 5.658 Å). SCF on a 2x2x2 mesh of the
cubic cell (= 32 primitive k), then the supercell orbitals at the k of the primitive path
L-G-X-W-K-G, unfolded onto the primitive (2-atom) cell.

Usage: python sige_alloy.py <class 0-15 | list> [xc=pbe]   ->  data/sige/sige_<xc>_c<NN>.npz
"""
import os, sys, time, itertools
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

HA, BOHR = 27.211386, 0.52917721092
A_SI, A_GE = 5.431, 5.658
FCC = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
SITES = np.array([f for p in FCC for f in (p, p + 0.25)])          # order of diamond_cubic


def symmetry_permutations():
    """Permutations of the 8 sites induced by the space-group operations of the cell."""
    perms = set()
    for P in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3)); R[range(3), P] = s
            for t in SITES - SITES[0] @ R.T:                       # candidate translations
                img = (SITES @ R.T + t) % 1.0
                perm = []
                for x in img:
                    d = np.abs((SITES - x + 0.5) % 1.0 - 0.5).sum(1)
                    if d.min() > 1e-6:
                        break
                    perm.append(int(d.argmin()))
                else:
                    perms.add(tuple(perm))
    return [np.array(p) for p in sorted(perms)]


def classes():
    """Symmetry-distinct configurations: list of (bit tuple, multiplicity), by n_Ge."""
    perms = symmetry_permutations()
    seen, out = set(), []
    for bits in sorted(itertools.product((0, 1), repeat=8), key=lambda b: (sum(b), b[::-1])):
        if bits in seen:
            continue
        orbit = {tuple(np.array(bits)[p]) for p in perms}
        seen |= orbit
        out.append((bits, len(orbit)))
    return out, len(perms)


def path(points, counts, a):
    out = []
    for (p, q), m in zip(zip(points[:-1], points[1:]), counts):
        for s in np.linspace(0, 1, m, endpoint=False):
            out.append((1 - s) * np.array(p) + s * np.array(q))
    out.append(np.array(points[-1]))
    return 2 * np.pi / a * np.array(out)                          # cartesian 1/Å


if __name__ == "__main__":
    C, nperm = classes()
    if sys.argv[1] == "list":
        print("%d symmetry permutations, %d classes" % (nperm, len(C)))
        for i, (b, m) in enumerate(C):
            print("%2d  nGe %d  %s  multiplicity %d" % (i, sum(b), "".join(map(str, b)), m))
        sys.exit()
    ic = int(sys.argv[1]); xc = sys.argv[2] if len(sys.argv) > 2 else "pbe"
    bits, mult = C[ic]
    x = sum(bits) / 8
    a = (1 - x) * A_SI + x * A_GE
    species = ["Ge" if b else "Si" for b in bits]
    t0 = time.time()
    cell = ish.diamond_cubic(species, a)
    prim = ish.diamond(("Si", "Si"), a)
    print("class %d  %s  x = %.3f  mult %d  a = %.4f Å  nao %d  xc %s"
          % (ic, "".join(map(str, bits)), x, mult, a, cell.nao_nr(), xc), flush=True)

    R = ish.run(cell, [2, 2, 2], xc=xc, smearing=0.001)
    nocc = cell.nelectron // 2
    print("SCF E = %.8f Ha  converged %s  (%.0f s)" % (R["E"], R["converged"], time.time() - t0),
          flush=True)

    L, G, X, W, K = [.5, .5, .5], [0, 0, 0], [1, 0, 0], [1, .5, 0], [.75, .75, 0]
    kp = path([L, G, X, W, K, G], [9, 10, 5, 4, 11], a)
    E, Cb = ish.bands(R, kp)
    print("bands at %d k done (%.0f s)" % (len(kp), time.time() - t0), flush=True)

    U = ish.unfold(prim, dict(cell=cell, kpts=kp, eps=E, C=Cb), tol=1e-4, ignore_species=True)
    Bp = 2 * np.pi * np.linalg.inv(prim.lattice_vectors() * BOHR).T
    Wk = []
    for u, k in zip(U, kp):
        d = [np.linalg.norm((q - k) @ np.linalg.inv(Bp) - np.round((q - k) @ np.linalg.inv(Bp)))
             for q in u["k"]]
        Wk.append(u["W"][int(np.argmin(d))])                      # weight of the path k itself
    Wk = np.array(Wk)
    vbm = E[:, nocc - 1].max() * HA
    cbm = E[:, nocc].min() * HA
    print("VBM %.3f eV  CBM %.3f eV  gap(path) %.3f eV  total %.0f s"
          % (vbm, cbm, cbm - vbm, time.time() - t0))

    os.makedirs(os.path.join(HERE, "data", "sige"), exist_ok=True)
    np.savez(os.path.join(HERE, "data", "sige", "sige_%s_c%02d.npz" % (xc, ic)),
             bits=bits, mult=mult, x=x, a=a, xc=xc, E_scf=R["E"], converged=R["converged"],
             kpath=kp, eps=E * HA, W=Wk, C=Cb, nocc=nocc, vbm=vbm,
             scf_kpts=R["kpts"], scf_eps=R["eps"] * HA, time=time.time() - t0)
