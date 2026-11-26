"""Banner for the repository (docs/ishmael_banner.png, 2560 x 1280, twice the GitHub social-preview
size): the white whale rising from a sea of folded bands.

The sea is the band of the H chain folded into a 4x supercell, repeated along the width:
four bands in every supercell zone, criss-crossing like waves. The whale's back is the
unfolded primitive band, a half period of the cosine band, traced by points; the spout
is a spray of unfolded points sized by their weight.
"""
import os
import logging
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Polygon

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs")
os.makedirs(OUT, exist_ok=True)

NIGHT, DEEP = "#0b1a2e", "#123150"
SEA = ["#1d4a73", "#25618f", "#2f79a8", "#4b95c0"]
BONE, BONE_D, FOAM = "#f3eee2", "#d9d1bf", "#e8f1f7"
avail = {f.name for f in fm.fontManager.ttflist}
SERIF = next((f for f in ("Big Caslon", "Baskerville", "Georgia") if f in avail), "serif")

fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
X0, X1, Y0, Y1 = -1.0, 17.0, -3.2, 5.8
ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.axis("off")

# night sky: vertical gradient
grad = np.linspace(0, 1, 256)[:, None]
from matplotlib.colors import LinearSegmentedColormap
sky = LinearSegmentedColormap.from_list("sky", [DEEP, NIGHT])
ax.imshow(grad, extent=[X0, X1, Y0, Y1], origin="lower", cmap=sky, aspect="auto", zorder=0)

# ------------------------------------------------------------------ the whale
# drawn in local coordinates (head front at u = 0, tail stock at u = 1), then placed facing
# right with the head at XH, so the spout rises into the empty corner of the banner
WL = 0.55                                         # waterline
XH, LEN = 15.2, 8.0                               # head front and body length
place = lambda u: XH - u * LEN


def top(u):
    """Sperm-whale profile: a flat, boxy head, then the back, which is the cosine band
    from its top (zone edge) to its bottom (Gamma)."""
    head = 2.05 - 0.10 * (u / 0.3) ** 2
    back = 1.25 + 0.70 * np.cos(np.pi * (u - 0.3) / 0.7)
    return np.where(u < 0.3, head, back) * (1 - np.exp(-((u + 0.004) / 0.012)))


def bottom(u):
    return 0.15 - 0.55 * np.sin(np.pi * np.clip(u / 0.95, 0, 1)) ** 0.8 + 0.35 * u


u = np.linspace(0, 1, 400)
yt, yb = top(u), bottom(u)
yt[0] = yb[0] = 0.9                               # blunt front of the head
body = np.r_[np.c_[place(u), yt], np.c_[place(u[::-1]), yb[::-1]]]
ax.add_patch(Polygon(body, closed=True, fc=BONE, ec="none", zorder=3))
ax.fill_between(place(u), yb, yb + 0.35 * (yt - yb), color=BONE_D, lw=0, zorder=3.1)

# the fluke, raised behind the tail stock: a stem and two curved lobes with a notch


def bez(p0, p1, p2, n=40):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)


C, H = 1.05, 1.0 / LEN                            # tail axis (local u); H: 1 unit across
fl = np.r_[bez((C - 0.06, 0.30), (C - 0.3 * H, 0.85), (C - 0.25 * H, 1.15)),   # stem, left
           bez((C - 0.25 * H, 1.15), (C - 0.8 * H, 1.30), (C - 1.25 * H, 1.85)),  # left lobe
           bez((C - 1.25 * H, 1.85), (C - 0.55 * H, 1.70), (C, 1.52)),
           bez((C, 1.52), (C + 0.55 * H, 1.70), (C + 1.25 * H, 1.85)),            # right lobe
           bez((C + 1.25 * H, 1.85), (C + 0.8 * H, 1.30), (C + 0.25 * H, 1.15)),
           bez((C + 0.25 * H, 1.15), (C + 0.3 * H, 0.85), (C + 0.02, 0.30))]      # stem, right
ax.add_patch(Polygon(np.c_[place(fl[:, 0]), fl[:, 1]], closed=True, fc=BONE, ec="none",
                     zorder=3))
ax.plot(place(0.32), 1.18, "o", ms=5, color="#3b3a36", zorder=3.2)        # eye

# the unfolded band along the back: points of the primitive band
ub = np.linspace(0.3, 1.0, 24)
ax.scatter(place(ub), top(ub) + 0.16, s=26, color=FOAM, edgecolor="none", zorder=4,
           alpha=0.95)

# the spout: unfolded points rising from the blowhole, smaller as they spread
rng = np.random.default_rng(7)
bx, by = place(0.04), top(np.array([0.04]))[0]
for side in (-1, 1):
    t = np.linspace(0.05, 1, 22)
    px = bx + side * (0.25 * t + 0.9 * t ** 2.2)
    py = by + 0.25 + 2.4 * t - 1.1 * t ** 2
    w = 1 - 0.75 * t
    ax.scatter(px + rng.normal(0, 0.03, t.size), py + rng.normal(0, 0.03, t.size),
               s=70 * w, color=FOAM, alpha=0.55 + 0.4 * w, edgecolor="none", zorder=4)

# ------------------------------------------------------------------ the sea: folded bands
N, cellw = 4, 1.15                                # 4x folding, one supercell zone per wave
K = np.linspace(-0.5, 0.5, 60)                    # K in units of the supercell zone
x = np.arange(X0 - cellw, X1 + cellw, cellw)
ax.fill_between([X0, X1], Y0, WL, color=SEA[0], zorder=5, alpha=0.92)
for layer, (depth, amp, col, lw, al) in enumerate(((WL - 0.05, 0.42, SEA[3], 1.6, 0.95),
                                                    (WL - 1.05, 0.38, SEA[2], 1.4, 0.75),
                                                    (WL - 2.0, 0.34, SEA[1], 1.2, 0.6),
                                                    (WL - 2.85, 0.30, SEA[1], 1.0, 0.45))):
    shift = 0.5 * cellw * (layer % 2)
    for x0 in x:
        for m in range(N):
            k = (K + m) / N                       # primitive k (units of 2pi/a) folded onto K
            e = -np.cos(2 * np.pi * k)            # the cosine band of the chain
            ax.plot(x0 + shift + K * cellw, depth + amp * e, color=col, lw=lw,
                    alpha=al, zorder=6, solid_capstyle="round")
# foam on the waterline where the whale breaks the surface
fx = np.linspace(place(1.35), place(-0.08), 70)
ax.scatter(fx, WL + 0.38 + 0.08 * rng.normal(size=fx.size), s=rng.uniform(4, 22, fx.size),
           color=FOAM, alpha=0.6, edgecolor="none", zorder=6.5)

# ------------------------------------------------------------------ title
ax.text(-0.2, 4.35, "ISHMAEL", fontfamily=SERIF, fontsize=86, color=BONE, va="center",
        ha="left", zorder=7)
ax.text(-0.1, 3.05, "In Supercells, Hidden Momenta Are Easily Located", fontfamily=SERIF,
        fontsize=21, color="#c9d6e2", va="center", ha="left", style="italic", zorder=7)
ax.text(-0.1, 2.35, "band folding and unfolding for chemists", fontfamily=SERIF,
        fontsize=16, color="#8fa9c0", va="center", ha="left", zorder=7)

fig.savefig(os.path.join(OUT, "ishmael_banner.png"), dpi=200, facecolor=NIGHT)
print("written docs/ishmael_banner.png")
