"""Figures for Section 3.4 (H chain, a = 2.0 Å): supercell coefficients times sqrt(N) at
their unfolded k, against the primitive coefficient 1/sqrt(S(k)).  -> figB2_supercell_coefficients.png"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from pyscf import gto
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ishmael as ish

A0 = 2.0
OUT = os.path.join(HERE, "figures")
INK, MUTED = "#1f1f1e", "#6b6a64"
STYLE = {2: ("#2a78d6", "s", "2×"), 3: ("#eb6834", "^", "3×"), 4: ("#1baf7a", "D", "4×")}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})
prim = ish.chain("H", A0)
Sn = [1.0] + [gto.M(atom=f"H 0 0 0; H {n*A0} 0 0", basis="sto-3g", unit="A", spin=0,
                    verbose=0).intor("int1e_ovlp")[0, 1] for n in range(1, 6)]
kk = np.linspace(0, np.pi / A0, 300)
Sk = 1 + 2 * sum(Sn[n] * np.cos(kk * n * A0) for n in range(1, 6))
P = np.load(os.path.join(HERE, "data", "h_chain_prim_a2.0_nk24.npz"))
fig, ax = plt.subplots(figsize=(6.2, 3.9))
ax.plot(kk, 1 / np.sqrt(Sk), "-", color=MUTED, lw=1.5, label="1/√S(k), from the AO overlaps")
kp = np.abs(P["kpts"][:, 0]); ax.plot(kp, np.abs(P["C"][:, 0, 0]), "o", ms=6, mfc="none",
                                      mec=INK, mew=1.3, ls="none", label="primitive cell")
for N, nk in ((2, 12), (3, 8), (4, 6)):
    d = np.load(os.path.join(HERE, "data", f"h_chain_{N}x_a2.0_nk{nk}.npz"))
    sc = ish.supercell(prim, [N, 1, 1])
    res = dict(cell=sc, kpts=d["kpts"], C=d["C"], eps=d["eps"])
    pts = []
    for u in ish.unfold(prim, res):
        for b in range(u["C"].shape[1]):
            m = np.argmax(u["W"][:, b])
            pts.append((abs(u["k"][m, 0]), np.mean(np.abs(u["C"][:, b])) * np.sqrt(N)))
    pts = np.array(pts)
    col, mk, lab = STYLE[N]
    ax.plot(pts[:, 0], pts[:, 1], mk, ms=7 - 1.2 * N, color=col, ls="none",
            label=f"{lab}: |c$_j$| × √{N}")
ax.set_xlim(0, np.pi / A0); ax.set_xlabel("k (Å⁻¹)"); ax.set_ylabel("coefficient of H 1s")
sec = ax.secondary_xaxis("top", functions=(lambda x: x * A0 / (2 * np.pi), lambda f: f * 2 * np.pi / A0))
sec.set_xticks([0, 1 / 8, 1 / 4, 3 / 8, 1 / 2]); sec.set_xticklabels(["0", "1/8", "1/4", "3/8", "1/2"], fontsize=8)
sec.set_xlabel("k (units of 2π/a)", fontsize=9)
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Supercell coefficients × √N vs the primitive one", loc="left", fontsize=10.5,
             weight="bold", color=INK, pad=28)
fig.savefig(os.path.join(OUT, "figB2_supercell_coefficients.png"), bbox_inches="tight")
print("figB2 written")
