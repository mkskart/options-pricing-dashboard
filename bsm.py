"""
bsm.py
------
Black-Scholes-Merton closed-form option pricing and analytical Greeks.

Pure NumPy/SciPy implementation (no QuantLib). All functions are vectorised:
S, K, T, r, sigma may be scalars or NumPy arrays that broadcast together.

Conventions
-----------
- T is in years, r and sigma are annualised (decimals, e.g. 0.05 = 5%).
- option_type is "call" or "put".
- Greeks are returned in trader-friendly units:
    Delta : dPrice/dS                       (per $1 of spot)
    Gamma : d2Price/dS2                      (per $1 of spot)
    Vega  : dPrice/dsigma  / 100             (per 1 vol point, i.e. +1%)
    Theta : dPrice/dT      / 365             (per calendar day, time decay)
    Rho   : dPrice/dr      / 100             (per 1% change in rate)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

CALL = "call"
PUT = "put"


def _d1_d2(S, K, T, r, sigma):
    """Black-Scholes d1, d2. Assumes T > 0 and sigma > 0."""
    S, K, T, r, sigma = map(np.asarray, (S, K, T, r, sigma))
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def _check_type(option_type: str) -> str:
    ot = option_type.lower()
    if ot not in (CALL, PUT):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    return ot


def price(S, K, T, r, sigma, option_type: str = CALL):
    """Black-Scholes-Merton price of a European option."""
    ot = _check_type(option_type)
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    disc = np.exp(-r * T)
    if ot == CALL:
        return S * norm.cdf(d1) - K * disc * norm.cdf(d2)
    return K * disc * norm.cdf(-d2) - S * norm.cdf(-d1)


def delta(S, K, T, r, sigma, option_type: str = CALL):
    """dPrice/dS. Call delta in (0, 1); put delta in (-1, 0)."""
    ot = _check_type(option_type)
    d1, _ = _d1_d2(S, K, T, r, sigma)
    if ot == CALL:
        return norm.cdf(d1)
    return norm.cdf(d1) - 1.0


def gamma(S, K, T, r, sigma, option_type: str = CALL):
    """d2Price/dS2. Identical for calls and puts."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    S, T, sigma = map(np.asarray, (S, T, sigma))
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def vega(S, K, T, r, sigma, option_type: str = CALL):
    """dPrice/dsigma per 1 vol point (+1%). Identical for calls and puts."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    S, T = np.asarray(S), np.asarray(T)
    return S * norm.pdf(d1) * np.sqrt(T) / 100.0


def theta(S, K, T, r, sigma, option_type: str = CALL):
    """dPrice/dT expressed per calendar day (the daily time-decay)."""
    ot = _check_type(option_type)
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    S, K, T, r, sigma = map(np.asarray, (S, K, T, r, sigma))
    disc = np.exp(-r * T)
    term1 = -(S * norm.pdf(d1) * sigma) / (2.0 * np.sqrt(T))
    if ot == CALL:
        annual = term1 - r * K * disc * norm.cdf(d2)
    else:
        annual = term1 + r * K * disc * norm.cdf(-d2)
    return annual / 365.0


def rho(S, K, T, r, sigma, option_type: str = CALL):
    """dPrice/dr per 1% change in the risk-free rate."""
    ot = _check_type(option_type)
    _, d2 = _d1_d2(S, K, T, r, sigma)
    K, T, r = np.asarray(K), np.asarray(T), np.asarray(r)
    disc = np.exp(-r * T)
    if ot == CALL:
        return K * T * disc * norm.cdf(d2) / 100.0
    return -K * T * disc * norm.cdf(-d2) / 100.0


def greeks(S, K, T, r, sigma, option_type: str = CALL) -> dict:
    """All five Greeks (plus price) in one call, as a dict."""
    return {
        "price": price(S, K, T, r, sigma, option_type),
        "delta": delta(S, K, T, r, sigma, option_type),
        "gamma": gamma(S, K, T, r, sigma, option_type),
        "vega": vega(S, K, T, r, sigma, option_type),
        "theta": theta(S, K, T, r, sigma, option_type),
        "rho": rho(S, K, T, r, sigma, option_type),
    }


if __name__ == "__main__":
    # Sanity checks ---------------------------------------------------------
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20

    print("ATM 1Y option (S=K=100, r=5%, sigma=20%)")
    print("=" * 44)
    for ot in (CALL, PUT):
        g = greeks(S, K, T, r, sigma, ot)
        print(f"\n{ot.upper()}")
        for name, val in g.items():
            print(f"  {name:6s}: {float(val):+.6f}")

    # ACCEPTANCE TEST: ATM call delta ~ 0.5.
    # The "ATM delta ~ 0.5" rule of thumb holds when d1 ~ 0, i.e. for a
    # short-dated option with r ~ 0 (so carry doesn't push it ITM-forward).
    # We check that canonical case, then show how rates/maturity move it.
    print("\n" + "=" * 44)
    print("ACCEPTANCE: ATM call delta ~ 0.5")
    short_atm = float(delta(100, 100, 30 / 365, 0.0, 0.20, CALL))
    print(f"  short-dated, r=0 (30d): delta = {short_atm:.4f}  <-- ~0.50 check")
    assert abs(short_atm - 0.5) < 0.02, "ATM call delta should be ~0.5"
    print(f"  1Y, r=5%             : delta = "
          f"{float(delta(S, K, T, r, sigma, CALL)):.4f}  "
          f"(higher: positive carry raises d1)")
    print("  PASS")

    # Put-call parity: C - P = S - K*exp(-rT)
    c = float(price(S, K, T, r, sigma, CALL))
    p = float(price(S, K, T, r, sigma, PUT))
    parity_lhs, parity_rhs = c - p, S - K * np.exp(-r * T)
    print(f"Put-call parity: C-P = {parity_lhs:.6f}, "
          f"S-K*e^(-rT) = {parity_rhs:.6f}, "
          f"diff = {abs(parity_lhs - parity_rhs):.2e}")

    # Delta relationship: call_delta - put_delta = 1
    cd, pd_ = float(delta(S, K, T, r, sigma, CALL)), float(delta(S, K, T, r, sigma, PUT))
    print(f"call_delta - put_delta = {cd - pd_:.6f}  (expected 1.0)")
