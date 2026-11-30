"""The cells simulated for graphene and silicon, built from the same cell objects as the
calculations (ishmael.cells).

Two rows, sized for one column of text:
(a) graphene, primitive cell (2 C)        (b) graphene, 3x3 supercell (18 C)
(c) silicon, primitive fcc cell (2 Si)    (d) silicon, conventional cubic cell (8 Si)
-> ../figures/figT_cells_gr_si.png
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

BOHR = 0.52917721092
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#cfcdc6"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def cell_data(cell):
    return cell.lattice_vectors() * BOHR, cell.atom_coords() * BOHR


def bonds(ax, pos, dmax, **kw):
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            if np.linalg.norm(pos[i] - pos[j]) < dmax:
                ax.plot(*zip(pos[i][:2], pos[j][:2]), **kw)


def graphene_panel(ax, cell, title, n_env=5):
    A, X = cell_data(cell)
    # environment: the infinite sheet around the cell, in grey
    prim = ish.graphene()
    Ap, Xp = cell_data(prim)
    env = np.array([x + i * Ap[0] + j * Ap[1] for i in range(-n_env, n_env + 1)
                    for j in range(-n_env, n_env + 1) for x in Xp])
    lo = -0.6 * (A[0] + A[1]) + np.array([-1.5, -1.5, 0]); hi = 1.0 * (A[0] + A[1])
    ctr = (A[0] + A[1]) / 2
    keep = np.linalg.norm(env[:, :2] - ctr[:2], axis=1) < np.linalg.norm(A[0][:2] + A[1][:2]) * 0.62 + 2.5
    env = env[keep]
    bonds(ax, env, 1.5, color=GRID, lw=1.0, zorder=0)
    ax.plot(env[:, 0], env[:, 1], "o", ms=3, color=GRID, zorder=1)
    corners = np.array([[0, 0, 0], A[0], A[0] + A[1], A[1], [0, 0, 0]])
    ax.fill(corners[:, 0], corners[:, 1], color=BLUE, alpha=0.08, zorder=0)
    ax.plot(corners[:, 0], corners[:, 1], "-", color=BLUE, lw=1.4, zorder=2)
    Ap0, Xp0 = cell_data(ish.graphene())
    fB = (Xp0[1] @ np.linalg.inv(Ap0))[:2] % 1          # fractional position of sublattice B
    fr = (X @ np.linalg.inv(Ap0))[:, :2] % 1
    sub = (np.linalg.norm((fr - fB + 0.5) % 1 - 0.5, axis=1) < 1e-3).astype(int)
    for x, s_ in zip(X, sub):
        ax.plot(x[0], x[1], "o", ms=7, color=BLUE if s_ == 0 else ORANGE, mec="white", mew=0.8,
                zorder=3)
    for v, lab in ((A[0], "$\\mathbf{a}_1$" if len(X) == 2 else "$\\mathbf{A}_1$"),
                   (A[1], "$\\mathbf{a}_2$" if len(X) == 2 else "$\\mathbf{A}_2$")):
        ax.annotate("", xy=v[:2], xytext=(0, 0), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, shrinkA=0, shrinkB=0))
        ax.text(*(v[:2] * 1.08), lab, fontsize=9, color=INK, ha="center", va="center")
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10, weight="bold", color=INK, y=1.0)


def box3d(ax, A, origin=np.zeros(3), **kw):
    o = origin
    for e in [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]:
        pts = []
        for idx in e:
            b = [(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1]
            pts.append(o + b[0] * A[0] + b[1] * A[1] + b[2] * A[2])
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], **kw)


def si_panel(ax, show_prim_atoms, title):
    a = 5.431
    cub = ish.diamond_cubic(["Si"] * 8, a)
    Ac, Xc = cell_data(cub)
    prim = ish.diamond(("Si", "Si"), a)
    Ap, Xp = cell_data(prim)
    box3d(ax, Ac, color=MUTED if show_prim_atoms else BLUE, lw=0.9 if show_prim_atoms else 1.4,
          ls="--" if show_prim_atoms else "-")
    if show_prim_atoms:
        box3d(ax, Ap, color=BLUE, lw=1.6)
    # all atoms of the cubic cell plus the images on its faces/corners, for the bonds
    imgs = np.array([x + i * Ac[0] + j * Ac[1] + k * Ac[2] for x in Xc
                     for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    imgs = imgs[np.all((imgs > -1e-6) & (imgs < a + 1e-6), axis=1)]
    imgs = np.unique(np.round(imgs, 6), axis=0)
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            if np.linalg.norm(imgs[i] - imgs[j]) < 2.5:
                ax.plot(*zip(imgs[i], imgs[j]), color=GRID, lw=1.2)
    cellatoms = Xp if show_prim_atoms else Xc
    ref = {tuple(np.round(x, 4)) for x in cellatoms}
    for x in imgs:
        inside = tuple(np.round(x, 4)) in ref
        ax.scatter(*x, s=55 if inside else 22, color=(ORANGE if show_prim_atoms else BLUE)
                   if inside else GRID, edgecolor="white", linewidth=0.6, depthshade=False)
    ax.view_init(elev=18, azim=-62)
    ax.set_box_aspect((1, 1, 1), zoom=1.3); ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=10, weight="bold", color=INK, y=1.0)


# two rows, sized for one column of text: graphene on the first row, silicon on the second
fig = plt.figure(figsize=(5.2, 5.6))
gs = fig.add_gridspec(2, 2, hspace=0.05, wspace=0.08)
panels = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
          fig.add_subplot(gs[1, 0], projection="3d"), fig.add_subplot(gs[1, 1], projection="3d")]
graphene_panel(panels[0], ish.graphene(), "")
graphene_panel(panels[1], ish.supercell(ish.graphene(), [3, 3, 1]), "")
si_panel(panels[2], True, "")
si_panel(panels[3], False, "")
# titles on a common baseline in each row (equal-aspect panels shrink by different amounts)
fig.canvas.draw()
titles = ["(a) graphene: 2 C", "(b) graphene 3×3: 18 C",
          "(c) Si, fcc: 2 Si", "(d) Si, cubic: 8 Si"]
for row in (0, 1):
    axs = panels[2 * row:2 * row + 2]
    top = max(ax.get_position().y1 for ax in axs)
    for ax, t in zip(axs, titles[2 * row:2 * row + 2]):
        x0 = gs[row, axs.index(ax)].get_position(fig).x0
        fig.text(x0, top + 0.01, t, fontsize=10, weight="bold", color=INK, ha="left",
                 va="bottom")
fig.savefig(os.path.join(OUT, "figT_cells_gr_si.png"), bbox_inches="tight", dpi=300)
print("figure written")
