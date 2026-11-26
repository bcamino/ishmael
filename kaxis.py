"""Label wavevectors in both units: Å⁻¹ (bottom axis) and fractional
coordinates of the cell's own reciprocal lattice vector 2π/A (top axis)."""
from fractions import Fraction
import numpy as np


def frac_str(f, max_den=48):
    """0.25 -> '1/4', -0.5 -> '−1/2', 0 -> '0'."""
    fr = Fraction(float(f)).limit_denominator(max_den)
    if fr == 0:
        return "0"
    s = f"{abs(fr.numerator)}" if fr.denominator == 1 else f"{abs(fr.numerator)}/{fr.denominator}"
    return ("−" if fr < 0 else "") + s


def k_label(k, A, sym="k"):
    """'k = 0.262 Å⁻¹ = 1/12' for k in 1/Å and cell length A in Å."""
    return f"{sym} = {k:.3f} Å⁻¹ = {frac_str(k * A / (2 * np.pi))}"


def frac_axis(ax, A, step, label=None, fontsize=8):
    """Top axis in fractional units of 2π/A, ticks every `step` (a fraction)."""
    to_f = lambda k: k * A / (2 * np.pi)
    to_k = lambda f: f * 2 * np.pi / A
    sec = ax.secondary_xaxis("top", functions=(to_f, to_k))
    lo, hi = sorted(to_f(np.array(ax.get_xlim())))
    ticks = np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1) * step
    sec.set_xticks(ticks)
    sec.set_xticklabels([frac_str(t) for t in ticks], fontsize=fontsize)
    sec.tick_params(colors="#6b6a64")
    if label:
        sec.set_xlabel(label, fontsize=fontsize + 1)
    return sec
