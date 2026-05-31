"""
implied_vol.py
--------------
Back out Black-Scholes implied volatility and pull/clean an options chain.

IV is found by numerically inverting the BSM price: we solve
    BSM_price(sigma) - market_price = 0
for sigma with Brent's method (`scipy.optimize.brentq`), which is robust and
bracketed. Vega is strictly positive, so price is monotonic in sigma and the
root is unique within a sensible bracket.

`fetch_chain` pulls the SPY chain across all expiries via yfinance and filters
out unusable quotes: zero bid, zero volume/open-interest, and prices below
intrinsic value (which would imply negative time value / no real solution).
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import bsm

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None


def implied_vol(market_price, S, K, T, r, option_type=bsm.CALL,
                lo=1e-4, hi=5.0):
    """Invert BSM for sigma via Brent's method. Returns NaN if no valid root.

    A root is bracketed only if the market price sits between the zero-vol
    (intrinsic) and high-vol bounds; otherwise the quote is unpriceable and we
    return NaN rather than forcing a number.
    """
    if T <= 0 or market_price <= 0:
        return np.nan

    intrinsic = bsm.price(S, K, T, r, lo, option_type)   # ~ discounted intrinsic
    upper = bsm.price(S, K, T, r, hi, option_type)
    if not (intrinsic - 1e-8 <= market_price <= upper + 1e-8):
        return np.nan

    def objective(sigma):
        return float(bsm.price(S, K, T, r, sigma, option_type)) - market_price

    try:
        return float(brentq(objective, lo, hi, maxiter=200, xtol=1e-8))
    except (ValueError, RuntimeError):
        return np.nan


def _mid_price(row) -> float:
    """Mid price when both sides quote; else last price as a fallback."""
    bid, ask = row.get("bid", 0.0), row.get("ask", 0.0)
    if bid > 0 and ask > 0:
        return 0.5 * (bid + ask)
    return float(row.get("lastPrice", 0.0))


def fetch_chain(ticker: str = "SPY", r: float = 0.05,
                max_expiries: int | None = None) -> pd.DataFrame:
    """Download and clean an options chain; compute IV for each surviving quote.

    Returns a tidy DataFrame: [expiry, T, type, strike, market_price, spot, iv].
    """
    if yf is None:
        raise ImportError("yfinance is not installed; run: pip install yfinance")

    tk = yf.Ticker(ticker)
    spot = float(tk.history(period="1d")["Close"].iloc[-1])
    expiries = tk.options
    if max_expiries is not None:
        expiries = expiries[:max_expiries]
    print(f"[implied_vol] {ticker} spot={spot:.2f}, "
          f"{len(expiries)} expiries available")

    today = datetime.now(timezone.utc).date()
    rows = []
    for exp in expiries:
        T = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days / 365.0
        if T <= 0:
            continue
        try:
            chain = tk.option_chain(exp)
        except Exception as exc:
            print(f"[implied_vol] skip {exp}: {exc}")
            continue

        for opt_type, df in ((bsm.CALL, chain.calls), (bsm.PUT, chain.puts)):
            if df is None or df.empty:
                continue
            d = df.copy()
            d["market_price"] = d.apply(_mid_price, axis=1)

            # ---- Quote filters --------------------------------------------
            vol = d.get("volume", pd.Series(0, index=d.index)).fillna(0)
            oi = d.get("openInterest", pd.Series(0, index=d.index)).fillna(0)
            bid = d.get("bid", pd.Series(0, index=d.index)).fillna(0)
            keep = (bid > 0) & (d["market_price"] > 0) & ((vol > 0) | (oi > 0))

            if opt_type == bsm.CALL:
                intrinsic = np.maximum(spot - d["strike"], 0.0)
            else:
                intrinsic = np.maximum(d["strike"] - spot, 0.0)
            keep &= d["market_price"] >= intrinsic  # drop sub-intrinsic quotes

            d = d[keep]
            for _, row in d.iterrows():
                iv = implied_vol(row["market_price"], spot, row["strike"], T, r, opt_type)
                if np.isnan(iv) or iv <= 1e-3 or iv >= 4.99:
                    continue
                rows.append({
                    "expiry": exp, "T": T, "days": round(T * 365),
                    "type": opt_type, "strike": float(row["strike"]),
                    "moneyness": float(row["strike"]) / spot,
                    "market_price": float(row["market_price"]),
                    "spot": spot, "iv": iv,
                })

    out = pd.DataFrame(rows)
    print(f"[implied_vol] {len(out)} clean quotes with solved IV "
          f"across {out['expiry'].nunique() if not out.empty else 0} expiries")
    return out


if __name__ == "__main__":
    # Round-trip test: price a known option, then recover its sigma.
    S, K, T, r, true_sigma = 100.0, 105.0, 0.5, 0.05, 0.27
    mkt = float(bsm.price(S, K, T, r, true_sigma, bsm.CALL))
    recovered = implied_vol(mkt, S, K, T, r, bsm.CALL)
    print("IV inversion round-trip")
    print("=" * 30)
    print(f"  true sigma      = {true_sigma:.4f}")
    print(f"  price @ true    = {mkt:.4f}")
    print(f"  recovered sigma = {recovered:.4f}")
    print(f"  abs error       = {abs(recovered - true_sigma):.2e}")

    print("\nFetching live SPY chain (first 6 expiries)...")
    chain = fetch_chain("SPY", max_expiries=6)
    if not chain.empty:
        print(chain[["expiry", "type", "strike", "moneyness", "market_price", "iv"]]
              .head(10).to_string(index=False))
