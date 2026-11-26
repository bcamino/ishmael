"""Band unfolding for Gaussian-basis (LCAO) supercell calculations.

A supercell orbital with coefficients c_{mu j} (AO mu of the primitive cell, copy j at the
primitive translation t_j) belongs to the primitive wavevector k if

    c_{mu j} = exp(i k.t_j) a_mu(k) / sqrt(N)          (Eq. factor of the paper)

i.e. if removing the phase exp(-i k.t_j) leaves the same coefficient on every copy. The
weight of k is the fraction of the orbital that survives this projection,

    W_k = sum_mu | sum_j exp(-i k.t_j) c_{mu j} |^2 / ( N sum_{mu j} |c_{mu j}|^2 ),

and the N candidate k = K + G (G a reciprocal vector of the supercell) have weights that
add up to 1. This is the inverse of pyscf.pbc.tools.k2gamma, whose phase matrix is
exp(i k.R)/sqrt(N).

The formula above measures the orbital with the plain coefficients, as if the AOs were
orthonormal. The AOs overlap, and the share of each k in the actual normalisation
c^+ S c of the orbital is

    W_k = Re( c^+ S P_k c ) / c^+ S c,      (P_k c)_{mu j} = exp(i k.t_j) [sum_j' ...]/N,

with S the supercell overlap matrix at K (metric="S"), or, equivalently for a perfect
supercell, the plain formula applied to the Lowdin-orthogonalised coefficients S^{1/2} c
(metric="lowdin", the default). For a perfect supercell S commutes with P_k and all three
definitions give the same 0/1 weights. They differ for mixed orbitals in defective or
alloyed cells; there "S" behaves like a Mulliken population and can go negative, while
"lowdin" stays in [0, 1] and still sums to 1 over the N candidates.
"""
import numpy as np

BOHR = 0.52917721092


def ao_map(prim, sc, tol=1e-4, ignore_species=False):
    """For every supercell AO: (index of the matching primitive AO, translation t in Å).

    Each supercell atom is matched to the primitive atom it is a lattice translate of.
    ignore_species=True matches by position only (substitutional alloys whose elements
    carry the same AO set, e.g. Si and Ge in GTH basis sets)."""
    A = prim.lattice_vectors() * BOHR
    inv = np.linalg.inv(A)
    per = np.arange(3) < prim.dimension
    xp = prim.atom_coords() * BOHR
    xs = sc.atom_coords() * BOHR
    p_slices = prim.aoslice_by_atom()
    s_slices = sc.aoslice_by_atom()
    prim_ao, trans = np.zeros(sc.nao_nr(), int), np.zeros((sc.nao_nr(), 3))
    for j in range(sc.natm):
        for i in range(prim.natm):
            if not ignore_species and prim.atom_symbol(i) != sc.atom_symbol(j):
                continue
            f = (xs[j] - xp[i]) @ inv
            if np.allclose(f[per], np.round(f[per]), atol=tol) and np.allclose(f[~per], 0, atol=tol):
                t = np.round(f) * per @ A
                p0, p1 = p_slices[i, 2:]
                s0, s1 = s_slices[j, 2:]
                assert p1 - p0 == s1 - s0, "different basis on equivalent atoms"
                prim_ao[s0:s1] = np.arange(p0, p1)
                trans[s0:s1] = t
                break
        else:
            raise ValueError(f"supercell atom {j} is not a translate of a primitive atom")
    return prim_ao, trans


def candidate_k(prim, sc, K):
    """The N primitive wavevectors k = K + G that fold onto the supercell K (1/Å),
    each brought to its shortest image modulo the primitive reciprocal lattice."""
    per = np.arange(3) < prim.dimension
    Bp = 2 * np.pi * np.linalg.inv(prim.lattice_vectors() * BOHR).T
    Bs = 2 * np.pi * np.linalg.inv(sc.lattice_vectors() * BOHR).T
    N = int(round(abs(np.linalg.det(sc.lattice_vectors()[per][:, per]) /
                      np.linalg.det(prim.lattice_vectors()[per][:, per]))))
    ks, seen = [], set()
    r = N + 1
    for n in np.ndindex(*(2 * r + 1 if p else 1 for p in per)):
        nn = np.zeros(3)
        nn[per] = np.array(n)[: per.sum()] - r
        k = K + nn @ Bs
        f = k @ np.linalg.inv(Bp)
        key = tuple(np.round(f[per] % 1.0, 6) % 1.0)
        if key in seen:
            continue
        seen.add(key)
        ks.append(shortest_image(k, Bp, per))
    assert len(ks) == N, (len(ks), N)
    return np.array(ks)


def shortest_image(k, Bp, per):
    f = k @ np.linalg.inv(Bp)
    f[per] -= np.round(f[per])
    k = f @ Bp
    best = k
    for n in np.ndindex(*(3 if p else 1 for p in per)):
        nn = np.zeros(3)
        nn[per] = np.array(n)[: per.sum()] - 1
        q = k - nn @ Bp
        if np.linalg.norm(q) < np.linalg.norm(best) - 1e-9:
            best = q
    return best


def overlap(cell, kpts):
    """Supercell AO overlap matrices S(K) [nk, nao, nao] at k points in 1/Å (cartesian)."""
    kpts = np.atleast_2d(kpts)
    return np.array(cell.pbc_intor("int1e_ovlp", hermi=1, kpts=kpts * BOHR))


def weights(c, k, prim_ao, trans, nao_prim, S=None, N=None, metric="lowdin"):
    """Unfolding weight of the orbital(s) c [nao_sc, nb] on the primitive k (1/Å).
    S: supercell overlap at the K of c; with S the weight is the share of k in c^+ S c,
    without it the plain-coefficient weight. N: number of primitive cells (default:
    supercell AOs / primitive AOs, which is wrong when AOs are missing, e.g. vacancies).
    metric (with S): "lowdin", the plain formula on the Lowdin-orthogonalised coefficients
    S^{1/2} c, always in [0, 1]; or "S", Re(c^+ S P_k c)/c^+ S c, Mulliken-like, which can
    go negative when S lacks the primitive translational symmetry (alloys)."""
    c = np.atleast_2d(c.T).T
    ph = np.exp(-1j * trans @ k)                      # e^{-i k.t_j}
    if N is None:
        N = len(prim_ao) // nao_prim
    proj = np.zeros((nao_prim, c.shape[1]), complex)
    np.add.at(proj, prim_ao, ph[:, None] * c)         # sum over copies j for each mu
    if S is None:
        return np.sum(abs(proj) ** 2, axis=0) / (N * np.sum(abs(c) ** 2, axis=0))
    if metric == "lowdin":                            # orthogonalise, then the plain formula
        w, V = np.linalg.eigh(S)
        cl = (V * np.sqrt(np.clip(w, 0, None))) @ (V.conj().T @ c)    # S^{1/2} c
        return weights(cl, k, prim_ao, trans, nao_prim, None, N)
    Pc = np.exp(1j * trans @ k)[:, None] * proj[prim_ao] / N     # P_k c
    num = np.real(np.sum(c.conj() * (S @ Pc), axis=0))
    return num / np.real(np.sum(c.conj() * (S @ c), axis=0))


def projector(k, prim_ao, trans, nao_prim):
    """Matrix of the projector onto primitive wavevector k in the supercell AO space."""
    N = len(prim_ao) // nao_prim
    v = np.exp(1j * trans @ k) / np.sqrt(N)          # e^{ik.t_j}/sqrt(N)
    same = prim_ao[:, None] == prim_ao[None, :]
    return same * np.outer(v, v.conj())


def resolve_degenerate(C, E, ks, prim_ao, trans, nao_prim, tol=1e-5, S=None):
    """Rotate degenerate orbitals so that each one belongs to a single primitive k.

    A diagonaliser may return any mixture of degenerate orbitals (e.g. +k and -k folded
    onto the same K); diagonalising sum_m m P_m inside the degenerate set separates them,
    as one forms exp(+-2 pi i/3) combinations by hand for a degenerate pair of a ring.
    With S the projector is applied to the Lowdin-orthogonalised orbitals S^{1/2} c and the
    rotation keeps them S-orthonormal, so the weights summed over the set are unchanged."""
    C = C.copy()
    if S is not None:
        w, V = np.linalg.eigh(S)
        Sh = (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T       # S^{1/2}
    Ps = [projector(k, prim_ao, trans, nao_prim) for k in ks]
    Z = sum((m + 1) * P for m, P in enumerate(Ps))
    b = 0
    while b < len(E):
        e = b + 1
        while e < len(E) and abs(E[e] - E[b]) < tol:
            e += 1
        if e - b > 1 and S is not None:
            from scipy.linalg import eigh
            Cs = Sh @ C[:, b:e]                         # Lowdin-orthogonalised set
            _, U = eigh(Cs.conj().T @ Z @ Cs, Cs.conj().T @ Cs)
            C[:, b:e] = C[:, b:e] @ U
        elif e - b > 1:
            Cs = C[:, b:e]
            Q, _ = np.linalg.qr(Cs)                    # orthonormal basis of the set
            w, U = np.linalg.eigh(Q.conj().T @ Z @ Q)
            Cn = Q @ U
            # restore the original norm of the orbitals (S-normalised, not unit-norm)
            Cn *= np.sqrt(np.sum(abs(Cs) ** 2) / (e - b)) / np.linalg.norm(Cn, axis=0)
            C[:, b:e] = Cn
        b = e
    return C


def unfold(prim, res, resolve=True, tol=1e-5, ignore_species=False, metric="lowdin"):
    """Unfold every orbital of a supercell result (from run.run) onto the primitive zone.
    Returns a list (one entry per supercell K) of dicts: K, k [N,3], E [nb], W [N, nb], C.
    With resolve=True degenerate orbitals are first rotated to pure k (see
    resolve_degenerate); they remain eigenvectors with the same energy.
    metric: "lowdin" (default) or "S" weight with the overlap matrix, computed at each K
    (see weights); "plain" uses the coefficients alone (exact only for orthonormal AOs)."""
    sc = res["cell"]
    prim_ao, trans = ao_map(prim, sc, ignore_species=ignore_species)
    nao = prim.nao_nr()
    SK = overlap(sc, res["kpts"]) if metric != "plain" else [None] * len(res["kpts"])
    out = []
    for iK, K in enumerate(res["kpts"]):
        ks = candidate_k(prim, sc, K)
        C, E = res["C"][iK], res["eps"][iK]
        if resolve:
            C = resolve_degenerate(C, E, ks, prim_ao, trans, nao, tol, SK[iK])
        W = np.array([weights(C, k, prim_ao, trans, nao, SK[iK], metric=metric) for k in ks])
        out.append(dict(K=K, k=ks, E=E, W=W, C=C))
    return out
