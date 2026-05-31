"""
payoff.py
---------
Expiration P&L visualiser for single options and multi-leg structures.

A position is a list of legs; each leg is a dict:
    {"type": "call"|"put", "strike": K, "qty": +1/-1, "premium": p}
qty > 0 is long (you paid premium), qty < 0 is short (you received premium).
P&L at expiration = sum over legs of  qty * (intrinsic_value(S_T) - premium).

Helpers build the four required structures (call, put, bull call spread, iron
condor) and `plot_payoffs` draws their P&L curves.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bsm


def _intrinsic(option_type: str, S_T, K):
    if option_type == bsm.CALL:
        return np.maximum(S_T - K, 0.0)
    return np.maximum(K - S_T, 0.0)


def payoff(legs: list[dict], S_T):
    """Net P&L at expiration across all legs, for spot(s) S_T."""
    S_T = np.asarray(S_T, dtype=float)
    total = np.zeros_like(S_T)
    for leg in legs:
        intrinsic = _intrinsic(leg["type"], S_T, leg["strike"])
        total += leg["qty"] * (intrinsic - leg["premium"])
    return total


# --------------------------------------------------------------------------- #
# Structure builders. Premiums default to the fair BSM value so the curves are
# realistic; pass explicit premiums to override.
# --------------------------------------------------------------------------- #
def _prem(S, K, T, r, sigma, ot):
    return float(bsm.price(S, K, T, r, sigma, ot))


def long_call(S, K, T, r, sigma):
    return [{"type": bsm.CALL, "strike": K, "qty": 1, "premium": _prem(S, K, T, r, sigma, bsm.CALL)}]


def long_put(S, K, T, r, sigma):
    return [{"type": bsm.PUT, "strike": K, "qty": 1, "premium": _prem(S, K, T, r, sigma, bsm.PUT)}]


def bull_call_spread(S, K_long, K_short, T, r, sigma):
    """Long lower-strike call, short higher-strike call (net debit)."""
    return [
        {"type": bsm.CALL, "strike": K_long, "qty": 1, "premium": _prem(S, K_long, T, r, sigma, bsm.CALL)},
        {"type": bsm.CALL, "strike": K_short, "qty": -1, "premium": _prem(S, K_short, T, r, sigma, bsm.CALL)},
    ]


def iron_condor(S, K_put_long, K_put_short, K_call_short, K_call_long, T, r, sigma):
    """Short put spread + short call spread (net credit, profits in a range).

    Strikes ordered: K_put_long < K_put_short < K_call_short < K_call_long.
    """
    return [
        {"type": bsm.PUT, "strike": K_put_long, "qty": 1, "premium": _prem(S, K_put_long, T, r, sigma, bsm.PUT)},
        {"type": bsm.PUT, "strike": K_put_short, "qty": -1, "premium": _prem(S, K_put_short, T, r, sigma, bsm.PUT)},
        {"type": bsm.CALL, "strike": K_call_short, "qty": -1, "premium": _prem(S, K_call_short, T, r, sigma, bsm.CALL)},
        {"type": bsm.CALL, "strike": K_call_long, "qty": 1, "premium": _prem(S, K_call_long, T, r, sigma, bsm.CALL)},
    ]


def plot_payoffs(S, T, r, sigma, fname, spread=0.4):
    """Draw the four required payoff diagrams in a 2x2 grid."""
    lo, hi = S * (1 - spread), S * (1 + spread)
    S_T = np.linspace(lo, hi, 400)

    structures = {
        "Long Call (K=ATM)": long_call(S, S, T, r, sigma),
        "Long Put (K=ATM)": long_put(S, S, T, r, sigma),
        "Bull Call Spread": bull_call_spread(S, S * 0.97, S * 1.05, T, r, sigma),
        "Iron Condor": iron_condor(S, S * 0.85, S * 0.93, S * 1.07, S * 1.15, T, r, sigma),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (title, legs) in zip(axes.ravel(), structures.items()):
        pnl = payoff(legs, S_T)
        ax.plot(S_T, pnl, lw=2, color="navy")
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(S, color="grey", ls="--", lw=0.8, label=f"spot={S:g}")
        ax.fill_between(S_T, pnl, 0, where=(pnl >= 0), color="green", alpha=0.15)
        ax.fill_between(S_T, pnl, 0, where=(pnl < 0), color="red", alpha=0.15)
        for leg in legs:
            ax.axvline(leg["strike"], color="orange", ls=":", lw=0.7)
        ax.set_title(title)
        ax.set_xlabel("Underlying at expiry $S_T$")
        ax.set_ylabel("P&L ($)")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Expiration P&L  (S={S:g}, T={T:g}y, r={r:.0%}, sigma={sigma:.0%}, "
                 f"premiums at fair BSM value)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(fname) or ".", exist_ok=True)
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    print(f"[payoff] wrote {fname}")


if __name__ == "__main__":
    S, T, r, sigma = 100.0, 0.5, 0.05, 0.25

    # Quick numeric sanity: long call max loss = premium; profitable above K+prem
    legs = long_call(S, 100, T, r, sigma)
    prem = legs[0]["premium"]
    print(f"Long call premium = {prem:.4f}")
    print(f"P&L at S_T=80  : {float(payoff(legs, 80)):+.4f}  (expect -premium)")
    print(f"P&L at S_T=100 : {float(payoff(legs, 100)):+.4f}  (expect -premium)")
    print(f"P&L at S_T=120 : {float(payoff(legs, 120)):+.4f}  (expect 20-premium)")

    # Iron condor: max profit = net credit, achieved between short strikes
    ic = iron_condor(S, 85, 93, 107, 115, T, r, sigma)
    net_credit = -sum(leg["qty"] * leg["premium"] for leg in ic)
    print(f"\nIron condor net credit = {net_credit:+.4f}")
    print(f"P&L at S_T=100 (centre): {float(payoff(ic, 100)):+.4f}  (~max profit)")
    print(f"P&L at S_T=70  (tail)  : {float(payoff(ic, 70)):+.4f}  (~max loss)")

    plot_payoffs(S, T, r, sigma, "plots/payoff_diagrams.png")
