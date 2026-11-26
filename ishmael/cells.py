"""Cells used in the paper: primitive cells and their supercells, built with PySCF.

Low-dimensional systems use PySCF's true 1D/2D treatment (cell.dimension = 1 or 2,
low_dim_ft_type = "inf_vacuum"); the non-periodic lattice vectors only set the size of
the box used for the integration grids.
"""
import numpy as np
from pyscf.pbc import gto
from pyscf.pbc.tools import super_cell

VAC = 15.0      # Å, box size in the non-periodic directions


def _finish(cell, dimension):
    cell.dimension = dimension
    if dimension < 3:
        cell.low_dim_ft_type = "inf_vacuum"
    cell.unit = "A"
    cell.verbose = 0
    return cell.build()


def chain(element="He", a=2.0, basis="sto-3g", spin=0):
    """Linear chain along x, one atom per cell, lattice parameter a (Å)."""
    cell = gto.Cell()
    cell.atom = f"{element} 0 0 0"
    cell.a = [[a, 0, 0], [0, VAC, 0], [0, 0, VAC]]
    cell.basis = basis
    cell.spin = spin
    return _finish(cell, 1)


def graphene(a=2.46, basis="sto-3g", dimension=3):
    """Graphene sheet in the xy plane, two C atoms per cell.

    dimension=3 (default) treats the sheet as a 3D cell with VAC Å of vacuum and is used
    with range-separated density fitting. PySCF's true 2D treatment (dimension=2) only has
    plain GDF, which on dense k meshes (12x12) converged to a symmetry-broken state
    19 mHa too high."""
    cell = gto.Cell()
    a1 = np.array([a, 0, 0])
    a2 = np.array([-a / 2, a * np.sqrt(3) / 2, 0])     # 120 deg: K = (1/3, 1/3)
    cell.a = [a1.tolist(), a2.tolist(), [0.0, 0.0, VAC]]
    d = (a1 + 2 * a2) / 3                               # second atom at (1/3, 2/3), 1.42 Å
    cell.atom = [["C", (0.0, 0.0, 0.0)], ["C", tuple(float(x) for x in d)]]
    cell.basis = basis
    return _finish(cell, dimension)


def silicon(a=5.431, basis="sto-3g"):
    """Si in the fcc primitive cell (two atoms), conventional lattice parameter a (Å)."""
    cell = gto.Cell()
    cell.a = (0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])).tolist()
    cell.atom = [["Si", (0, 0, 0)], ["Si", (a / 4, a / 4, a / 4)]]
    cell.basis = basis
    return _finish(cell, 3)


def diamond(species=("Si", "Si"), a=5.431, basis="gth-dzvp", pseudo="gth-pbe"):
    """Diamond structure in the fcc primitive cell (two atoms, any species)."""
    cell = gto.Cell()
    cell.a = (0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])).tolist()
    cell.atom = [[species[0], (0.0, 0.0, 0.0)], [species[1], (a / 4, a / 4, a / 4)]]
    cell.basis = basis
    if pseudo:
        cell.pseudo = pseudo
    return _finish(cell, 3)


def diamond_cubic(species, a, basis="gth-dzvp", pseudo="gth-pbe"):
    """Conventional cubic diamond cell (8 sites), species[i] on site i.

    Site order: the fcc points 0, (0,1/2,1/2), (1/2,0,1/2), (1/2,1/2,0), each followed by
    its partner at +(1/4,1/4,1/4)."""
    fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    frac = [f for p in fcc for f in (p, p + 0.25)]
    cell = gto.Cell()
    cell.a = (a * np.eye(3)).tolist()
    cell.atom = [[sp, tuple(float(x) for x in a * f)] for sp, f in zip(species, frac)]
    cell.basis = basis
    if pseudo:
        cell.pseudo = pseudo
    return _finish(cell, 3)


def supercell(prim, M):
    """Supercell with lattice vectors A_sc = M @ A_prim (rows), M an integer matrix.

    A diagonal M (e.g. [2,1,1]) uses pyscf.pbc.tools.super_cell; a general M (e.g. the
    conventional cell of Si) is built by filling the new cell with primitive images.
    """
    M = np.atleast_1d(np.array(M, dtype=int))
    if M.ndim == 1:
        sc = super_cell(prim, list(M))
    else:
        A = prim.lattice_vectors() * 0.52917721092     # bohr -> Å
        Asc = M @ A
        inv = np.linalg.inv(Asc)
        coords = prim.atom_coords(unit="A")
        atoms, seen = [], set()
        r = int(np.abs(M).sum()) + 1
        for n in np.ndindex(*(2 * r + 1,) * 3):
            t = (np.array(n) - r) @ A
            for (sym, _), x in zip(prim._atom, coords):
                f = (x + t) @ inv
                f = np.round(f, 8) % 1.0
                key = (sym, tuple(np.round(f, 6) % 1.0))
                if key not in seen:
                    seen.add(key)
                    atoms.append([prim.atom_symbol(_sym_index(prim, sym)),
                                  tuple(float(v) for v in f @ Asc)])
        sc = gto.Cell()
        sc.a = Asc.tolist()
        sc.atom = atoms
        sc.basis = prim.basis
        sc.spin = prim.spin * int(round(abs(np.linalg.det(M))))
        sc.unit = "A"                    # coordinates above are in Å
    # (super_cell returns coordinates in bohr with the matching unit; keep it)
    sc.dimension = prim.dimension
    if prim.dimension < 3:
        sc.low_dim_ft_type = "inf_vacuum"
    sc.verbose = 0
    return sc.build()


def _sym_index(cell, sym):
    return next(i for i in range(cell.natm) if cell._atom[i][0] == sym)
