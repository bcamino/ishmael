"""SCF wrapper: k-point Kohn-Sham (or HF) on a k mesh, results as plain numpy arrays,
with an optional record of every SCF cycle (for the SCF movie)."""
import numpy as np
from pyscf.pbc import dft, scf, df

BOHR = 0.52917721092


def kmesh_for(cell, n):
    """k mesh with n points along each periodic direction."""
    n = np.atleast_1d(n)
    if len(n) == 1:
        n = [int(n[0]) if i < cell.dimension else 1 for i in range(3)]
    return [int(x) for x in n]


def run(cell, kmesh, xc="pbe", smearing=None, record=False, conv_tol=1e-10,
        conv_tol_grad=1e-6, kpts=None, **kw):
    """Run a k-point SCF. Returns a dict of arrays:
       kpts (1/Å, cartesian), kfrac (fractions of the cell's reciprocal vectors),
       eps [nk, nmo] (Ha), C [nk, nao, nmo], S [nk, nao, nao], E (Ha), mf,
       and, if record=True, 'cycles': list of dicts (eps, C, E) for every SCF cycle.
       kpts: optional explicit k points (1/Å, cartesian [nk, 3]) instead of the mesh."""
    if kpts is None:
        kpts = cell.make_kpts(kmesh, wrap_around=True)
    else:
        kpts = np.asarray(kpts) * BOHR                   # 1/Å -> 1/bohr
    if xc.lower() == "hf":
        mf = scf.KRHF(cell, kpts).density_fit()
    else:
        mf = dft.KRKS(cell, kpts).density_fit()
        mf.xc = xc
    if cell.dimension == 3:
        mf.with_df = df.RSGDF(cell, kpts)    # range-separated DF: faster, more robust in 3D
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = conv_tol_grad     # also converge the orbitals, not only the energy
    for k, v in kw.items():
        setattr(mf, k, v)
    if smearing is not None:
        mf = scf.addons.smearing_(mf, sigma=smearing, method="fermi")
    cycles = []
    if record:
        def cb(env):
            cycles.append(dict(eps=np.array(env["mo_energy"]), C=np.array(env["mo_coeff"]),
                               E=env["e_tot"], occ=np.array(env["mo_occ"])))
        mf.callback = cb
    E = mf.kernel()
    out = dict(cell=cell, kmesh=kmesh, kpts=kpts / BOHR, kfrac=cell.get_scaled_kpts(kpts),
               eps=np.array(mf.mo_energy), C=np.array(mf.mo_coeff),
               S=np.array(mf.get_ovlp()), E=E, converged=mf.converged, mf=mf)
    if record:
        out["cycles"] = cycles
    return out


def bands(res, kpts):
    """Bands (Ha) and coefficients of a converged run at arbitrary k (1/Å, cartesian [nk,3]).

    Duplicate k points are evaluated once, and a single k is padded with a dummy one
    (get_bands needs two)."""
    kpts = np.atleast_2d(kpts)
    key = np.round(kpts, 8)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    q = uniq if len(uniq) > 1 else np.vstack([uniq, uniq + [1e-3, 0, 0]])
    mf = res["mf"]
    if mf.cell.dimension == 3 and isinstance(mf.with_df, (df.RSGDF, df.GDF)):
        # RSGDF rebuilt for new k writes into its existing integral file and fails, and
        # cannot give exact exchange at band k: use a fresh RSGDF (pure functionals) or
        # plain GDF (hybrids, e.g. PBE0), which reproduces the SCF eigenvalues. A fresh
        # object on every call: a GDF reused for new band k keeps stale integrals and fails
        hybrid = getattr(mf, "xc", "hf").lower() == "hf" or mf._numint.hybrid_coeff(mf.xc) != 0
        mf.with_df = (df.GDF if hybrid else df.RSGDF)(mf.cell, mf.kpts)
    e, c = mf.get_bands(q * BOHR)
    e, c = np.array(e)[: len(uniq)], np.array(c)[: len(uniq)]
    inv = np.ravel(inv)
    return e[inv], c[inv]
