"""
surface.py
----------
Build and plot the implied-volatility surface from a cleaned options chain.

Axes: strike (x), days-to-expiry (y), implied vol (z). We render both a
matplotlib 3D scatter/trisurf (saved to plots/) and an interactive Plotly HTML
surface. By default we use out-of-the-money options on each side (OTM puts below
spot, OTM calls above), which carry the most reliable quotes and give the
cleanest smile/skew.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bsm


def _otm_slice(chain: pd.DataFrame, moneyness_band=(0.80, 1.20)) -> pd.DataFrame:
    """Keep OTM options near the money: OTM puts (K<spot), OTM calls (K>=spot)."""
    spot = chain["spot"].iloc[0]
    otm = chain[((chain["type"] == bsm.PUT) & (chain["strike"] < spot)) |
                ((chain["type"] == bsm.CALL) & (chain["strike"] >= spot))]
    lo, hi = moneyness_band
    otm = otm[(otm["moneyness"] >= lo) & (otm["moneyness"] <= hi)]
    return otm.copy()


def plot_surface_matplotlib(chain: pd.DataFrame, fname: str):
    """3D trisurf of IV over (strike, days-to-expiry)."""
    data = _otm_slice(chain)
    if len(data) < 10:
        print("[surface] too few points for a surface plot")
        return

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")
    x, y, z = data["strike"].values, data["days"].values, data["iv"].values * 100
    surf = ax.plot_trisurf(x, y, z, cmap="viridis", alpha=0.85,
                           linewidth=0.2, edgecolor="grey")
    ax.scatter(x, y, z, c="black", s=4, alpha=0.3)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Days to expiry")
    ax.set_zlabel("Implied vol (%)")
    spot = chain["spot"].iloc[0]
    ax.set_title(f"SPY implied-volatility surface  (spot={spot:.2f}, OTM quotes)")
    fig.colorbar(surf, shrink=0.5, aspect=12, label="IV (%)")
    ax.view_init(elev=22, azim=-60)
    fig.tight_layout()
    os.makedirs(os.path.dirname(fname) or ".", exist_ok=True)
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    print(f"[surface] wrote {fname}")


def plot_surface_plotly(chain: pd.DataFrame, fname: str):
    """Interactive Plotly mesh surface saved as standalone HTML."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("[surface] plotly not installed; skipping interactive surface")
        return

    data = _otm_slice(chain)
    if len(data) < 10:
        return

    fig = go.Figure(data=[go.Mesh3d(
        x=data["strike"], y=data["days"], z=data["iv"] * 100,
        intensity=data["iv"] * 100, colorscale="Viridis", opacity=0.9,
        colorbar_title="IV (%)")])
    spot = chain["spot"].iloc[0]
    fig.update_layout(
        title=f"SPY implied-volatility surface (spot={spot:.2f})",
        scene=dict(xaxis_title="Strike", yaxis_title="Days to expiry",
                   zaxis_title="Implied vol (%)"))
    os.makedirs(os.path.dirname(fname) or ".", exist_ok=True)
    fig.write_html(fname)
    print(f"[surface] wrote {fname}")


def plot_smile(chain: pd.DataFrame, fname: str, n_expiries: int = 4):
    """2D vol smile: IV vs moneyness for the nearest few expiries."""
    data = _otm_slice(chain, moneyness_band=(0.75, 1.25))
    expiries = sorted(data["expiry"].unique())[:n_expiries]

    fig, ax = plt.subplots(figsize=(11, 6))
    for exp in expiries:
        d = data[data["expiry"] == exp].sort_values("moneyness")
        ax.plot(d["moneyness"], d["iv"] * 100, "o-", ms=3, lw=1,
                label=f"{exp} ({d['days'].iloc[0]:.0f}d)")
    ax.axvline(1.0, color="grey", ls="--", lw=0.8, label="ATM")
    ax.set_xlabel("Moneyness (strike / spot)")
    ax.set_ylabel("Implied vol (%)")
    ax.set_title("SPY volatility smile / skew by expiry")
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(fname) or ".", exist_ok=True)
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    print(f"[surface] wrote {fname}")


if __name__ == "__main__":
    from implied_vol import fetch_chain

    chain = fetch_chain("SPY", max_expiries=10)
    if chain.empty:
        print("No usable quotes; cannot build surface.")
    else:
        plot_surface_matplotlib(chain, "plots/iv_surface.png")
        plot_surface_plotly(chain, "plots/iv_surface.html")
        plot_smile(chain, "plots/iv_smile.png")
