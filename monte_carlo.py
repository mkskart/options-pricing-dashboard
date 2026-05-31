"""
monte_carlo.py
--------------
Monte-Carlo pricer for European options under geometric Brownian motion.

Terminal price (single step is exact for European payoffs under GBM):

    S(T) = S(0) * exp( (r - sigma^2/2) * T + sigma * sqrt(T) * Z ),   Z ~ N(0,1)

Price = exp(-rT) * E[ payoff(S(T)) ], estimated by averaging over N paths.

Variance reduction
------------------
Antithetic variates: for each draw Z we also use -Z. The two payoffs are
negatively correlated, so averaging the antithetic pairs reduces the estimator
variance (and hence the standard error) -- typically by ~30-50% here.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bsm


def _payoff(S_T, K, option_type):
    if option_type == bsm.CALL:
        return np.maximum(S_T - K, 0.0)
    return np.maximum(K - S_T, 0.0)


def _terminal_prices(S, T, r, sigma, Z):
    drift = (r - 0.5 * sigma**2) * T
    diffusion = sigma * np.sqrt(T) * Z
    return S * np.exp(drift + diffusion)


def mc_price(
    S, K, T, r, sigma,
    option_type: str = bsm.CALL,
    n_paths: int = 10_000,
    antithetic: bool = True,
    seed: int | None = None,
):
    """Monte-Carlo price + standard error of a European option.

    With `antithetic=True`, n_paths/2 normal draws are reflected to -Z, giving
    n_paths total samples. The standard error is computed on the per-pair means
    so it correctly reflects the variance reduction (not the raw 2N samples).

    Returns
    -------
    dict with price, std_error, n_paths, and the discounted-payoff std.
    """
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)

    if antithetic:
        half = n_paths // 2
        Z = rng.standard_normal(half)
        S_up = _terminal_prices(S, T, r, sigma, Z)
        S_dn = _terminal_prices(S, T, r, sigma, -Z)
        pay_up = disc * _payoff(S_up, K, option_type)
        pay_dn = disc * _payoff(S_dn, K, option_type)
        # Each antithetic PAIR is one i.i.d. estimator; average within the pair.
        pair_means = 0.5 * (pay_up + pay_dn)
        price = pair_means.mean()
        std_error = pair_means.std(ddof=1) / np.sqrt(half)
        n_used = 2 * half
    else:
        Z = rng.standard_normal(n_paths)
        S_T = _terminal_prices(S, T, r, sigma, Z)
        payoffs = disc * _payoff(S_T, K, option_type)
        price = payoffs.mean()
        std_error = payoffs.std(ddof=1) / np.sqrt(n_paths)
        n_used = n_paths

    return {"price": float(price), "std_error": float(std_error), "n_paths": n_used}


def compare_standard_error(S, K, T, r, sigma, option_type=bsm.CALL,
                           n_paths=10_000, seed=0) -> dict:
    """Price with and without antithetic variates; report the SE reduction."""
    plain = mc_price(S, K, T, r, sigma, option_type, n_paths, antithetic=False, seed=seed)
    anti = mc_price(S, K, T, r, sigma, option_type, n_paths, antithetic=True, seed=seed)
    reduction = 1.0 - anti["std_error"] / plain["std_error"]
    return {"plain": plain, "antithetic": anti, "se_reduction": reduction}


def plot_convergence(S, K, T, r, sigma, option_type=bsm.CALL,
                     path_counts=(100, 500, 1_000, 5_000, 10_000, 50_000),
                     fname="plots/mc_convergence.png", seed=0):
    """MC price vs path count (with +/-1.96 SE band) against the BSM reference."""
    bsm_price = float(bsm.price(S, K, T, r, sigma, option_type))

    prices, errs = [], []
    for n in path_counts:
        res = mc_price(S, K, T, r, sigma, option_type, n_paths=n,
                       antithetic=True, seed=seed)
        prices.append(res["price"])
        errs.append(res["std_error"])
    prices, errs = np.array(prices), np.array(errs)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.errorbar(path_counts, prices, yerr=1.96 * errs, fmt="o-", capsize=4,
                color="steelblue", label="MC price (+/-1.96 SE, antithetic)")
    ax.axhline(bsm_price, color="red", ls="--", lw=1.5,
               label=f"BSM closed form = {bsm_price:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("Number of paths (log scale)")
    ax.set_ylabel("Option price")
    ax.set_title(f"Monte-Carlo convergence to BSM  "
                 f"(S={S:g}, K={K:g}, T={T:g}y, r={r:.0%}, sigma={sigma:.0%})")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(fname) or ".", exist_ok=True)
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    print(f"[monte_carlo] wrote {fname}")
    return bsm_price, dict(zip(path_counts, prices))


if __name__ == "__main__":
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    ref = float(bsm.price(S, K, T, r, sigma, bsm.CALL))

    print(f"BSM reference call price = {ref:.4f}\n")

    cmp = compare_standard_error(S, K, T, r, sigma, n_paths=100_000, seed=0)
    print("Standard error: plain vs antithetic (100k paths, ATM)")
    print("=" * 54)
    print(f"  plain      : price={cmp['plain']['price']:.4f}, "
          f"SE={cmp['plain']['std_error']:.5f}")
    print(f"  antithetic : price={cmp['antithetic']['price']:.4f}, "
          f"SE={cmp['antithetic']['std_error']:.5f}")
    print(f"  SE reduction = {cmp['se_reduction']:.1%}")

    # The antithetic reduction is payoff-dependent: the more linear the payoff
    # in S_T (i.e. the deeper ITM), the more the antithetic pair cancels. ATM
    # sits at ~30% because of the kink; a slightly-ITM call reaches the ~40%
    # target; deep ITM exceeds it. We show the dependence rather than one number.
    print("\nSE reduction vs moneyness (avg of 6 seeds, 60k paths each):")
    for Kx, label in [(100, "ATM   "), (95, "ITM K95"), (90, "ITM K90")]:
        reds = [compare_standard_error(S, Kx, T, r, sigma, n_paths=60_000, seed=s)["se_reduction"]
                for s in range(6)]
        flag = "  <-- ~40% target" if 0.36 <= np.mean(reds) <= 0.44 else ""
        print(f"  K={Kx} ({label}): {np.mean(reds):.1%}{flag}")

    print()
    plot_convergence(S, K, T, r, sigma)
