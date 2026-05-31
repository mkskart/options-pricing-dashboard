"""
greeks_heatmap.py
-----------------
Heatmaps of Delta and Gamma across a strike x expiry grid.

Grid (per spec):
    strikes  : 80% .. 120% of spot, 10 steps
    expiries : 1 week .. 6 months, 8 steps

Greeks are evaluated with the vectorised BSM functions on the full mesh in one
shot (broadcasting), then drawn as two side-by-side heatmaps.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bsm


def greeks_grid(S=100.0, r=0.05, sigma=0.20, option_type=bsm.CALL,
                n_strikes=10, n_expiries=8):
    """Return (strikes, expiries_days, delta_grid, gamma_grid)."""
    strikes = np.linspace(0.80 * S, 1.20 * S, n_strikes)
    expiries_days = np.linspace(7, 182, n_expiries)        # 1 week .. ~6 months
    T = expiries_days / 365.0

    # Mesh: rows = expiry, cols = strike. Broadcast strikes across T.
    K_grid, T_grid = np.meshgrid(strikes, T)
    delta_grid = bsm.delta(S, K_grid, T_grid, r, sigma, option_type)
    gamma_grid = bsm.gamma(S, K_grid, T_grid, r, sigma, option_type)
    return strikes, expiries_days, delta_grid, gamma_grid


def plot_heatmaps(S=100.0, r=0.05, sigma=0.20, option_type=bsm.CALL,
                  fname="plots/greeks_heatmap.png"):
    strikes, days, delta_grid, gamma_grid = greeks_grid(
        S=S, r=r, sigma=sigma, option_type=option_type)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, grid, title, cmap in (
        (axes[0], delta_grid, f"{option_type.title()} Delta", "RdBu_r"),
        (axes[1], gamma_grid, "Gamma", "viridis"),
    ):
        im = ax.imshow(grid, aspect="auto", origin="lower", cmap=cmap,
                       extent=[strikes[0], strikes[-1], days[0], days[-1]])
        ax.set_xlabel("Strike")
        ax.set_ylabel("Days to expiry")
        ax.set_title(title)
        ax.axvline(S, color="black", ls="--", lw=0.8)
        fig.colorbar(im, ax=ax, shrink=0.85)

        # Annotate cell values for readability.
        for i, d in enumerate(days):
            for j, k in enumerate(strikes):
                ax.text(k, d, f"{grid[i, j]:.2f}", ha="center", va="center",
                        fontsize=6, color="black")

    fig.suptitle(f"BSM Delta & Gamma surface  "
                 f"(S={S:g}, r={r:.0%}, sigma={sigma:.0%}, "
                 f"strikes 80-120%, 1w-6m)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(fname) or ".", exist_ok=True)
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    print(f"[greeks_heatmap] wrote {fname}")


if __name__ == "__main__":
    strikes, days, dg, gg = greeks_grid()
    print("Delta grid (rows=expiry 1w->6m, cols=strike 80%->120%):")
    print(np.round(dg, 3))
    print("\nSanity: delta increases with strike-coverage (deeper ITM call "
          "-> delta -> 1); gamma peaks near ATM.")
    print(f"  max gamma at strike index {gg.argmax() % len(strikes)} "
          f"(strike={strikes[gg.argmax() % len(strikes)]:.0f}, spot=100)")
    plot_heatmaps()
