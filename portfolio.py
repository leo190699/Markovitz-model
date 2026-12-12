"""Estimate a constrained EUR frontier and track its minimum with whole shares."""

import cvxpy as cp
import numpy as np
import pandas as pd
from pypfopt.expected_returns import ema_historical_return
from pypfopt.risk_models import CovarianceShrinkage
from scipy.optimize import Bounds, LinearConstraint, milp

HOLDINGS = {
    "SAN.PA": 20,
    "VIV.PA": 12,
    "RMS.PA": 7,
    "BN.PA": 5,
    "2B78.DE": 68,
    "AAPL": 15,
    "AED.BR": 13,
    "BFIT.AS": 17,
    "BX": 5,
    "EVO.ST": 4,
    "ENPH": 5,
    "IGLN.L": 43,
    "IESE.AS": 17,
    "IQQH.DE": 58,
    "MC.PA": 3,
    "MRK": 13,
    "MSFT": 8,
    "NESN.SW": 5,
    "OGN": 1,
    "RCF.F": 5,
}

# Listing currency, not fund domicile or stock exchange location.
CURRENCY = dict.fromkeys(HOLDINGS, "EUR")
CURRENCY.update(dict.fromkeys(["AAPL", "BX", "ENPH", "IGLN.L", "MRK", "MSFT", "OGN"], "USD"))
CURRENCY.update({"NESN.SW": "CHF", "EVO.ST": "SEK"})
BOUNDS = (0.02, 0.10)


def _positive(frame):
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Prices and FX rates must be positive and finite.")


def to_eur(prices, fx, currencies):
    """Match quotes by label and use only FX observations available by that date."""
    for frame in (prices, fx):
        if not frame.index.is_unique or not frame.columns.is_unique or frame.index.hasnans:
            raise ValueError("Dates and tickers must be present and unique.")
    required = set(currencies).difference(prices.columns)
    if required:
        raise ValueError(f"Missing tickers: {sorted(required)}")
    euro = prices.loc[:, list(currencies)].astype(float).sort_index()
    rates = fx.sort_index().astype(float)
    for symbol, currency in currencies.items():
        if euro[symbol].isna().all():
            raise ValueError(f"No prices for {symbol}. Check the ticker and date range.")
        if currency == "EUR":
            continue
        if currency not in rates or rates[currency].isna().all():
            raise ValueError(f"No EUR conversion rates for {currency}.")
        rate = (
            rates[currency]
            .dropna()
            .reindex(euro.index, method="ffill", tolerance=pd.Timedelta(days=5))
        )
        euro[symbol] = euro[symbol] * rate
    euro = euro.dropna(how="any")
    if len(euro) < 3:
        raise ValueError("Fewer than three complete price dates after FX alignment.")
    _positive(euro)
    return euro


def historical_prices(start="2024-06-04", end="2024-12-05", download=None):
    """Return adjusted EUR prices for estimation and closing EUR quotes for valuation."""
    if download is None:
        from yfinance import download
    kwargs = dict(start=start, end=end, auto_adjust=False, progress=False, group_by="column")
    stocks = download(list(HOLDINGS), **kwargs)
    fx_symbols = {f"{ccy}EUR=X": ccy for ccy in sorted(set(CURRENCY.values()) - {"EUR"})}
    rates = download(list(fx_symbols), **kwargs)
    if stocks.empty or rates.empty:
        raise ValueError("Empty market download. Verify connectivity and the requested dates.")
    fx = rates["Close"].rename(columns=fx_symbols)
    adjusted = to_eur(stocks["Adj Close"], fx, CURRENCY)
    close = to_eur(stocks["Close"], fx, CURRENCY)
    dates = adjusted.index.intersection(close.index)
    if len(dates) < 3:
        raise ValueError("Insufficient common dates for estimation and valuation.")
    return adjusted.loc[dates], close.loc[dates[-1]]


def simulated_prices(seed=42):
    """Generate an offline example with fictional instruments and EUR prices."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-06-04", periods=128)
    symbols = [f"Asset {i+1:02d}" for i in range(20)]
    returns = rng.normal(0.0002, 0.005, (128, 1)) + rng.normal(
        0, np.linspace(0.006, 0.019, 20), (128, 20)
    )
    prices = pd.DataFrame(
        np.geomspace(12, 340, 20) * np.exp(returns.cumsum(axis=0)), columns=symbols, index=dates
    )
    return prices, prices.iloc[-1], dict(zip(symbols, HOLDINGS.values()))


def value_holdings(last, holdings):
    if not last.index.is_unique or set(holdings) != set(last.index):
        raise ValueError("Each price must have one matching share count.")
    _positive(last)
    shares = pd.Series(holdings, dtype=float).reindex(last.index)
    if not np.isfinite(shares).all() or (shares < 0).any() or shares.sum() == 0:
        raise ValueError("Share counts must be nonnegative and total value positive.")
    values = last * shares
    return float(values.sum()), values / values.sum()


def estimate(prices):
    """Annualized EMA returns and constant-correlation Ledoit-Wolf covariance."""
    _positive(prices)
    if not prices.index.is_monotonic_increasing or not prices.index.is_unique:
        raise ValueError("Provide unique price dates in chronological order.")
    mu = ema_historical_return(prices, frequency=252)
    cov = CovarianceShrinkage(prices, frequency=252).ledoit_wolf(
        shrinkage_target="constant_correlation"
    )
    return mu, cov


def frontier(mu, covariance, bounds=BOUNDS, points=41):
    """Trace efficient portfolios using achieved risk, including the minimum-variance point."""
    lower, upper = bounds
    n = len(mu)
    if not (0 <= lower <= upper <= 1 and n * lower <= 1 <= n * upper) or points < 2:
        raise ValueError("Infeasible weight bounds or too few frontier points.")
    if not mu.index.is_unique or not covariance.index.is_unique or not covariance.columns.is_unique:
        raise ValueError("Each asset label must be unique.")
    cov = covariance.loc[mu.index, mu.index].to_numpy(dtype=float)
    means = mu.to_numpy(dtype=float)
    if not np.isfinite(cov).all() or not np.isfinite(means).all() or not np.allclose(cov, cov.T):
        raise ValueError("Expected finite means and a finite symmetric covariance.")
    weights = cp.Variable(n)
    target = cp.Parameter()
    risk = cp.quad_form(weights, cov)
    constraints = [cp.sum(weights) == 1, weights >= lower, weights <= upper]
    problem = cp.Problem(cp.Minimize(risk), constraints + [means @ weights >= target])

    def solve(value):
        target.value = float(value)
        problem.solve(solver="CLARABEL")
        if problem.status != cp.OPTIMAL:
            raise RuntimeError(f"Frontier solve failed: {problem.status}")
        w = weights.value.copy()
        if (
            (w < lower - 1e-6).any()
            or (w > upper + 1e-6).any()
            or abs(w.sum() - 1) > 1e-6
            or means @ w < value - 1e-6
        ):
            raise RuntimeError("Frontier solution violates the portfolio constraints.")
        return w

    minimum = solve(means.min())
    # A linear objective with uniform bounds is maximized by filling in descending mean order.
    highest = np.full(n, float(lower))
    for j in np.argsort(-means):
        highest[j] += min(upper - lower, max(0, 1 - highest.sum()))
    start, stop = means @ minimum, means @ highest
    portfolios = [minimum]
    if stop > start + 1e-9:
        portfolios.extend(solve(v) for v in np.linspace(start, stop, points)[1:])
    curve = pd.DataFrame(
        [{"Volatility": np.sqrt(max(w @ cov @ w, 0)), "Return": means @ w} for w in portfolios]
    )
    return pd.Series(minimum, index=mu.index, name="Minimum variance"), curve


def allocate_whole_shares(target, prices, budget, bounds=BOUNDS):
    """Minimize absolute EUR deviations under hard per-asset and cash constraints."""
    if (
        not target.index.is_unique
        or not prices.index.is_unique
        or set(target.index) != set(prices.index)
    ):
        raise ValueError("Expected one target and one price per asset.")
    _positive(prices)
    lower, upper = bounds
    if not 0 <= lower <= upper <= 1 or not np.isfinite(budget) or budget <= 0:
        raise ValueError("Invalid weight bounds or budget.")
    if (
        not np.isfinite(target).all()
        or (target < 0).any()
        or not np.isclose(target.sum(), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Target weights must be finite, nonnegative and sum to one.")
    p = prices.reindex(target.index).to_numpy(dtype=float)
    n = len(p)
    low = np.ceil(lower * budget / p - 1e-10)
    high = np.floor(upper * budget / p + 1e-10)
    if (low > high).any() or low @ p > budget + 1e-7:
        raise ValueError("No feasible whole-share allocation within these bounds and budget.")
    # Variables are integer shares followed by nonnegative absolute deviations.
    values, eye = np.diag(p), np.eye(n)
    goals = target.to_numpy() * budget
    matrix = np.vstack([np.c_[values, -eye], np.c_[-values, -eye], np.r_[p, np.zeros(n)]])
    result = milp(
        c=np.r_[np.zeros(n), np.ones(n)],
        integrality=np.r_[np.ones(n), np.zeros(n)],
        bounds=Bounds(np.r_[low, np.zeros(n)], np.r_[high, np.full(n, np.inf)]),
        constraints=LinearConstraint(matrix, -np.inf, np.r_[goals, -goals, budget]),
    )
    if not result.success:
        raise RuntimeError(f"Integer allocation failed: {result.message}")
    shares = np.rint(result.x[:n]).astype(int)
    cash = float(budget - p @ shares)
    if cash < -1e-7 or (shares < low).any() or (shares > high).any():
        raise RuntimeError("Integer solution violates its budget or bounds.")
    return pd.Series(shares, index=target.index, name="Target shares"), max(cash, 0.0)
