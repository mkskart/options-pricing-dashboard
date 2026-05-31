# Options Pricing & Greeks Dashboard

A from-scratch options analytics toolkit: closed-form Black-Scholes pricing and
Greeks, a Monte-Carlo pricer with variance reduction, a live implied-volatility
surface from market data, and Delta/Gamma heatmaps. No QuantLib — the pricing
math is implemented directly in NumPy/SciPy.

## Modules

```
bsm.py             Black-Scholes-Merton price + all 5 analytical Greeks (vectorised)
payoff.py          Expiration P&L for call, put, bull call spread, iron condor
monte_carlo.py     GBM Monte-Carlo pricer, antithetic variates, convergence plot
implied_vol.py     IV by inverting BSM with brentq; pull & clean a yfinance chain
surface.py         3D IV surface (matplotlib + interactive plotly) and 2D smile
greeks_heatmap.py  Delta & Gamma heatmaps over a strike x expiry grid
main.py            Runs everything end-to-end, writes plots/
```

## Quick start

```bash
pip install -r requirements.txt
python main.py                 # full dashboard, SPY surface
python main.py AAPL 8          # different underlying, 8 expiries

# every module also runs standalone with its own checks:
python bsm.py                  # prints Greeks + acceptance tests
python monte_carlo.py          # SE-reduction table + convergence plot
python surface.py              # pulls SPY chain, builds the surface
```

Artifacts written to `plots/`:
`payoff_diagrams.png`, `mc_convergence.png`, `greeks_heatmap.png`,
`iv_surface.png`, `iv_surface.html` (interactive), `iv_smile.png`.

## Part 1 — Black-Scholes & Greeks

Closed-form BSM with all five Greeks in trader-friendly units: **Theta per
calendar day**, **Vega per 1 vol point**, **Rho per 1% rate**, Delta and Gamma
per $1 of spot. Functions are fully vectorised (scalars or broadcasting arrays).

Acceptance / sanity checks built into `bsm.py`:
- **ATM call delta ≈ 0.5** for a short-dated, zero-rate option (0.5114 for 30d,
  r=0). With longer maturity or positive rates the ATM delta rises (≈0.64 for
  1Y/5%) because positive carry pushes d1 above 0 — correct, not a bug.
- **Put-call parity** `C − P = S − K·e^(−rT)` holds to machine precision.
- **call_delta − put_delta = 1** exactly.

The payoff visualiser prices each leg at its fair BSM premium and plots the four
required structures with break-evens and profit/loss shading.

## Part 2 — Monte-Carlo pricer

Terminal GBM prices `S(T) = S(0)·exp((r − σ²/2)T + σ√T·Z)`, priced as the
discounted mean payoff over ≥10,000 paths.

**Antithetic variates:** every draw `Z` is paired with `−Z`; the negatively
correlated payoffs reduce estimator variance. The standard error is computed on
the per-pair means (the correct i.i.d. unit), compared on an *equal sample
budget* against plain MC.

The SE reduction is payoff-dependent — a point worth understanding rather than
asserting a single magic number:

| Option | Antithetic SE reduction |
|---|---|
| ATM call | ~29% |
| Slightly ITM (K=95% S) | **~40%** |
| ITM (K=90% S) | ~50% |

The deeper ITM, the more linear the payoff in `S_T`, so the antithetic pair
cancels more variance. The ATM kink caps the reduction near 30%; the ~40% target
is reached for a slightly-in-the-money call. `monte_carlo.py` prints this table.

`mc_convergence.png` shows the MC price (±1.96·SE band) at 100/500/1k/5k/10k/50k
paths converging onto the BSM closed-form reference, with the error band
shrinking as ~1/√N.

## Part 3 — Implied-volatility surface

The SPY chain is pulled across expiries via yfinance. Each quote's IV is found
by inverting BSM with **Brent's method** (`scipy.optimize.brentq`) — robust
because price is strictly monotonic in σ (vega > 0). Quotes are filtered to
remove **zero-bid**, **zero-volume/open-interest**, and **sub-intrinsic**
options; quotes that don't bracket a root are dropped rather than forced.

A round-trip test (price at a known σ, then recover it) returns σ to ~1e-10.

### What the smile/skew looks like and why

For SPY the implied-vol curve is a downward-sloping **skew (smirk)**, not a
symmetric smile: out-of-the-money puts (low strikes) trade at materially higher
IV than ATM, while OTM calls (high strikes) are only slightly higher or flat.
This exists because index returns are negatively skewed and fat-tailed — crashes
are faster and deeper than rallies — and because of persistent hedging demand for
downside protection (portfolio insurance), which bids up put prices. The skew is
**steepest at short expiries** (crash risk dominates near-dated pricing) and
flattens at longer maturities, producing the characteristic surface shape.

## Greeks heatmap

`greeks_heatmap.png` shows Delta and Gamma over a grid of strikes (80–120% of
spot, 10 steps) × expiries (1 week to 6 months, 8 steps). Delta runs ~1 deep ITM
to ~0 deep OTM with the sharpest transition at short expiry; Gamma peaks for
near-ATM, short-dated options — exactly where convexity is highest.

## Why BSM breaks in practice

The closed-form model in `bsm.py` is exact only under assumptions the market
violates every day:

1. **Constant volatility is wrong — the smile/skew proves it.** BSM assumes a
   single σ for all strikes and expiries. If that held, the implied-vol surface
   in `iv_surface.png` would be flat. Instead `iv_smile.png` shows a pronounced
   skew, so the market is pricing a *different* σ into every strike — a direct,
   visible contradiction of the model's core assumption.
2. **Returns aren't log-normal — fat tails and negative skew.** GBM implies
   normally distributed log-returns (thin, symmetric tails). Real index returns
   are fat-tailed and negatively skewed: large down moves happen far more often
   than a normal distribution allows, and crashes are sharper than rallies. This
   is exactly what produces the downside skew, and it means BSM systematically
   under-prices deep-OTM puts (tail risk).
3. **Continuous, costless hedging is a fiction.** The replication argument
   behind BSM assumes you can rebalance the delta hedge continuously with zero
   transaction costs. In reality hedging is discrete, costs (spreads, fees,
   slippage, borrow) are real, and the discrete-hedging error grows with gamma —
   so the perfect risk-neutral replication that justifies the formula doesn't
   hold.

In short, BSM remains the right *quoting language* (everyone speaks in implied
vol), but it is a model whose own outputs — the vol surface — reveal where its
assumptions fail.

## Assumptions & limitations

- European exercise, constant r and σ, no dividends (SPY pays dividends, so
  pulled IVs absorb a small dividend/borrow effect into σ).
- MC uses single-step terminal sampling (exact for European payoffs under GBM);
  no path-dependent products.
- IV uses mid prices (or last when one side is missing); illiquid wings can
  still produce noisy IVs despite the filters.
- yfinance quotes are delayed and only meaningful during/near market hours.

## Requirements

Python 3.10+ (developed/tested on 3.14). Pinned in `requirements.txt`:
numpy, scipy, pandas, yfinance, matplotlib, plotly.
