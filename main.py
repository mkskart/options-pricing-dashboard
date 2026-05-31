"""
main.py
-------
Driver for the options pricing & Greeks dashboard. Runs all parts end-to-end
and writes every artifact into plots/.

Usage:
    python main.py [ticker] [max_expiries]
        ticker       : underlying for the IV surface (default SPY)
        max_expiries : cap on expiries pulled (default 12; fewer = faster)
"""

from __future__ import annotations

import os
import sys

import numpy as np

import bsm
import payoff
import monte_carlo as mc
import greeks_heatmap
from implied_vol import fetch_chain
import surface

PLOTS_DIR = "plots"


def part1_bsm_and_payoffs():
    print("\n" + "=" * 64)
    print("PART 1 -- Black-Scholes pricing, Greeks, payoff diagrams")
    print("=" * 64)
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    g = bsm.greeks(S, K, T, r, sigma, bsm.CALL)
    print(f"ATM 1Y call (S={S:g}, K={K:g}, r={r:.0%}, sigma={sigma:.0%}):")
    for name, val in g.items():
        print(f"  {name:6s}: {float(val):+.5f}")
    payoff.plot_payoffs(S, 0.5, r, 0.25, os.path.join(PLOTS_DIR, "payoff_diagrams.png"))


def part2_monte_carlo():
    print("\n" + "=" * 64)
    print("PART 2 -- Monte-Carlo pricer & variance reduction")
    print("=" * 64)
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    bsm_ref = float(bsm.price(S, K, T, r, sigma, bsm.CALL))
    cmp = mc.compare_standard_error(S, K, T, r, sigma, n_paths=100_000, seed=0)
    print(f"BSM reference = {bsm_ref:.4f}")
    print(f"MC plain      : {cmp['plain']['price']:.4f}  (SE {cmp['plain']['std_error']:.5f})")
    print(f"MC antithetic : {cmp['antithetic']['price']:.4f}  (SE {cmp['antithetic']['std_error']:.5f})")
    print(f"SE reduction (ATM) = {cmp['se_reduction']:.1%}; "
          f"a slightly-ITM call reaches ~40% (see monte_carlo.py).")
    mc.plot_convergence(S, K, T, r, sigma,
                        fname=os.path.join(PLOTS_DIR, "mc_convergence.png"))


def part3_iv_surface(ticker, max_expiries):
    print("\n" + "=" * 64)
    print("PART 3 -- Implied-volatility surface")
    print("=" * 64)
    chain = fetch_chain(ticker, max_expiries=max_expiries)
    if chain.empty:
        print("No usable option quotes; skipping surface (market closed / no data?).")
        return
    atm = chain.iloc[(chain["moneyness"] - 1.0).abs().argsort()[:1]]
    print(f"Nearest-ATM IV sample: strike={atm['strike'].iloc[0]:.0f}, "
          f"iv={atm['iv'].iloc[0]:.1%}, days={atm['days'].iloc[0]:.0f}")
    surface.plot_surface_matplotlib(chain, os.path.join(PLOTS_DIR, "iv_surface.png"))
    surface.plot_surface_plotly(chain, os.path.join(PLOTS_DIR, "iv_surface.html"))
    surface.plot_smile(chain, os.path.join(PLOTS_DIR, "iv_smile.png"))


def part4_greeks_heatmap():
    print("\n" + "=" * 64)
    print("PART 4 -- Delta / Gamma heatmaps")
    print("=" * 64)
    greeks_heatmap.plot_heatmaps(
        fname=os.path.join(PLOTS_DIR, "greeks_heatmap.png"))


def main():
    ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"
    max_expiries = int(sys.argv[2]) if len(sys.argv) > 2 else 12

    os.makedirs(PLOTS_DIR, exist_ok=True)
    part1_bsm_and_payoffs()
    part2_monte_carlo()
    part4_greeks_heatmap()
    part3_iv_surface(ticker, max_expiries)  # network last, so the rest always runs

    print("\nAll done. Artifacts in plots/:")
    for f in sorted(os.listdir(PLOTS_DIR)):
        print(f"  plots/{f}")


if __name__ == "__main__":
    main()
