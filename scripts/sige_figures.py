"""Si(1-x)Ge(x) figures from data/sige/sige_<xc>_cNN.npz (run sige_alloy.py first).

figX_sige_bands_<xc>.png   unfolded bands of selected classes on the primitive path
figY_sige_edges_<xc>.png   (a) conduction-band edges at L, Gamma, X and (b) Bloch character
                           against composition, every class (marker area ~ multiplicity)
Usage: python sige_figures.py [xc=pbe] [classes to plot, default 0,9,7,15]
"""
import os, sys, glob
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})
xc = sys.argv[1] if len(sys.argv) > 1 else "pbe"
show = [int(c) for c in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 9, 7, 15]
TOL = 1e-4      # Ha: PySCF splits symmetry-degenerate levels by up to ~1 meV here


def reweight(d):
    """Weights of the path k, re-unfolded from the saved coefficients with a degeneracy
    tolerance TOL (the driver used 1e-5 Ha, which leaves degenerate X levels unresolved)."""
    sys.path.insert(0, HERE)
    import ishmael as ish
    BOHR = 0.52917721092
    a = float(d["a"])
    cell = ish.diamond_cubic(["Ge" if b else "Si" for b in d["bits"]], a)
    prim = ish.diamond(("Si", "Si"), a)
    kp = d["kpath"]
    U = ish.unfold(prim, dict(cell=cell, kpts=kp, eps=d["eps"] / 27.211386, C=d["C"]),
                  tol=TOL, ignore_species=True)
    Bi = np.linalg.inv(2 * np.pi * np.linalg.inv(prim.lattice_vectors() * BOHR).T)
    W = []
    for u, k in zip(U, kp):
        dd = [np.linalg.norm((q - k) @ Bi - np.round((q - k) @ Bi)) for q in u["k"]]
        W.append(u["W"][int(np.argmin(dd))])
    return np.array(W)


D = {}
for f in sorted(glob.glob(os.path.join(HERE, "data", "sige", f"sige_{xc}_c*.npz"))):
    cache = f.replace(".npz", "_W.npy")
    d = np.load(f)
    D[int(f[-6:-4])] = dd = {k: d[k] for k in d.files if k != "C"}
    if not os.path.exists(cache):
        np.save(cache, reweight(d))
    dd["W"] = np.load(cache)
print("classes found:", sorted(D))

CORNERS = [0, 9, 19, 24, 28, 39]                 # L G X W K G (counts 9,10,5,4,11)
LABELS = ["L", "Γ", "X", "W", "K", "Γ"]
iL, iG, iX = 0, 9, 19


def xpath(k):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))]


def cb_edge(d, ik, emax=4.0):
    """Conduction edge at path point ik (eV, rel. VBM): the lowest conduction level whose
    weight on that k is at least half the largest conduction weight there (within emax of
    the VBM). A folded level that only borrows a little weight from k is skipped."""
    n = int(d["nocc"])
    e, w = d["eps"][ik, n:] - float(d["vbm"]), d["W"][ik, n:]
    ok = e < emax
    if not np.any(ok):
        return np.nan
    e, w = e[ok], w[ok]
    return e[w >= 0.5 * w.max()].min()


def bloch(d, emin=-3.0, emax=0.01):
    """Share of the unfolded weight in the top 3 eV of the valence band that sits in sharp
    states (W > 0.5): 1 for a perfect crystal, lower as disorder spreads the weight."""
    E = d["eps"] - float(d["vbm"])
    w = d["W"][(E > emin) & (E < emax)]
    return w[w > 0.5].sum() / w.sum()


pf = os.path.join(HERE, "data", "sige", f"parents_{xc}.npz")
PAR = np.load(pf) if os.path.exists(pf) else None

# ------------------------------------------------------------------ unfolded bands
show = [c for c in show if c in D]
if show:
    ncol = min(len(show), 4); nrow = int(np.ceil(len(show) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.9 * nrow), sharey=True,
                            gridspec_kw=dict(wspace=0.08, hspace=0.45))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs[len(show):]:
        ax.axis("off")
    for ia, (ax, c) in enumerate(zip(axs, show)):
        d = D[c]
        x = xpath(d["kpath"]) * float(d["a"]) / (2 * np.pi)       # 2pi/a units: same for all x
        E = d["eps"] - float(d["vbm"]); W = d["W"]
        if PAR is not None:
            for el, ls in (("Si", "-"), ("Ge", "--")):
                xp = xpath(PAR[el + "_x"])
                for n in range(PAR[el + "_E"].shape[1]):
                    ax.plot(xp, PAR[el + "_E"][:, n], ls, color=MUTED, lw=0.7, alpha=0.6, zorder=0,
                            label=("primitive " + el) if (n == 0 and ax is axs[0]) else None)
        X = np.repeat(x[:, None], E.shape[1], 1)
        s = W > 0.02
        ax.scatter(X[s], E[s], s=18 * W[s], facecolor="none", edgecolor=ORANGE, lw=0.8)
        for j in CORNERS:
            ax.axvline(x[j], color=GRID, lw=0.8, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.7, ls=":")
        ax.set_xlim(0, x[-1]); ax.set_xticks(x[CORNERS]); ax.set_xticklabels(LABELS)
        ax.set_ylim(-6, 5)
        bits = "".join(str(int(b)) for b in d["bits"])
        ax.set_title("class %d, x = %.3g\n%s  (×%d)" % (c, float(d["x"]), bits, int(d["mult"])),
                     loc="left", fontsize=9, color=INK)
        if ia % ncol == 0:
            ax.set_ylabel("E − E$_F$ (eV)")
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=8.5, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.06 if nrow > 1 else -0.08))
    fig.savefig(os.path.join(OUT, f"figX_sige_bands_{xc}.png"), bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ edges vs composition
rows = []
for c, d in sorted(D.items()):
    rows.append((c, float(d["x"]), int(d["mult"]), cb_edge(d, iL), cb_edge(d, iG), cb_edge(d, iX),
                 float(d["eps"][:, int(d["nocc"])].min() - d["vbm"]), bloch(d), float(d["E_scf"])))
    print("class %2d x %.3f mult %2d  CB L %6.3f  G %6.3f  X %6.3f  gap %6.3f  Bloch %.3f"
          % rows[-1][:8])
R = np.array(rows)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(wspace=0.3, width_ratios=[1.5, 1]))
ax = axs[0]
# every conduction level within 3 eV of the VBM at L, Gamma, X; marker area = weight on that k.
# Classes of equal x are spread slightly sideways so that they can be told apart.
for col, ik, lab, dx in ((GREEN, iL, "L", -0.012), (BLUE, iG, "Γ", 0.0), (ORANGE, iX, "X", 0.012)):
    xs, es, ws = [], [], []
    for c, d in sorted(D.items()):
        same = sorted(k for k, v in D.items() if abs(float(v["x"]) - float(d["x"])) < 1e-6)
        off = (same.index(c) - (len(same) - 1) / 2) * 0.006
        n = int(d["nocc"])
        e = d["eps"][ik, n:] - float(d["vbm"]); w = d["W"][ik, n:]
        m = (e < 3.0) & (w > 0.05)
        xs += [float(d["x"]) + dx + off] * m.sum(); es += list(e[m]); ws += list(w[m])
    ax.scatter(xs, es, s=40 * np.array(ws), facecolor="none", edgecolor=col, lw=1.0, label=lab)
ax.plot(R[:, 1], R[:, 6], "_", color=INK, ms=14, mew=1.5, label="lowest conduction level")
ax.set_xlabel("x (Ge fraction)"); ax.set_ylabel("E − E$_F$ (eV)")
ax.set_ylim(0, 3.05)
ax.legend(fontsize=8, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.15))
ax.set_title("(a) conduction levels at L, Γ, X (area ∝ W)", loc="left", fontsize=10, weight="bold",
             color=INK)
ax = axs[1]
ax.scatter(R[:, 1], R[:, 7], s=6 * np.sqrt(R[:, 2]) * 4, color=BLUE, alpha=0.8)
for r in rows:
    ax.annotate(str(r[0]), (r[1], r[7]), xytext=(4, 2), textcoords="offset points", fontsize=7,
                color=MUTED)
ax.set_xlabel("x (Ge fraction)"); ax.set_ylabel("weight in sharp states (W > 0.5)")
ax.set_title("(b) Bloch character", loc="left", fontsize=10, weight="bold", color=INK)
fig.savefig(os.path.join(OUT, f"figY_sige_edges_{xc}.png"), bbox_inches="tight"); plt.close(fig)
np.savetxt(os.path.join(HERE, "data", "sige", f"sige_{xc}_summary.txt"), R,
           header="class x mult CB_L CB_G CB_X gap Bloch E_scf", fmt="%.5f")
print("figures written")
