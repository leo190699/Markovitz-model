"""Small deterministic tests without live downloads."""

import numpy as np
import pandas as pd
import pytest

from portfolio import (
    CURRENCY,
    HOLDINGS,
    allocate_whole_shares,
    estimate,
    frontier,
    historical_prices,
    simulated_prices,
    to_eur,
    value_holdings,
)


def test_ticker_alignment():
    value, weights = value_holdings(pd.Series({"B": 30, "A": 10}), {"A": 3, "B": 1})
    assert value == 60
    assert weights.to_dict() == {"A": 0.5, "B": 0.5}


def test_fx_is_causal_and_does_not_fill_stale_data():
    dates = pd.date_range("2024-01-01", periods=9)
    prices = pd.DataFrame({"X": 100.0}, index=dates)
    rates = pd.DataFrame({"USD": [0.8, 0.9]}, index=dates[[1, 2]])
    result = to_eur(prices, rates, {"X": "USD"})
    assert result.index.equals(dates[1:-1])
    assert result.X.tolist() == [80] + [90] * 6


def test_download_contract_and_valuation_currency():
    dates = pd.bdate_range("2024-11-01", periods=10)
    calls = []

    def fixture(tickers, **kwargs):
        calls.append(kwargs)
        if "USDEUR=X" in tickers:
            rates = pd.DataFrame({"USDEUR=X": 0.9, "SEKEUR=X": 0.08, "CHFEUR=X": 1.05}, index=dates)
            return pd.concat({"Close": rates}, axis=1)
        close = pd.DataFrame(100.0, columns=list(reversed(tickers)), index=dates)
        return pd.concat({"Close": close, "Adj Close": close * 0.95}, axis=1)

    data, last = historical_prices(download=fixture)
    assert all(call["auto_adjust"] is False for call in calls)
    assert last["IGLN.L"] == pytest.approx(90)
    assert data["IGLN.L"].iloc[-1] == pytest.approx(85.5)
    assert last["EVO.ST"] == pytest.approx(8)
    assert last["RMS.PA"] == 100
    assert set(last.index) == set(HOLDINGS) == set(CURRENCY)


def test_missing_prices_stop_instead_of_dropping_an_asset():
    prices = pd.DataFrame({"X": [np.nan] * 5}, index=pd.date_range("2024-01-01", periods=5))
    with pytest.raises(ValueError, match="No prices"):
        to_eur(prices, pd.DataFrame(), {"X": "EUR"})


def test_minimum_and_maximum_return_under_bounds():
    mu = pd.Series([0.03, 0.05, 0.12], index=list("ABC"))
    cov = pd.DataFrame(np.eye(3), index=mu.index, columns=mu.index)
    w, curve = frontier(mu, cov.loc[list("CAB"), list("CAB")], (0.1, 0.6), 8)
    np.testing.assert_allclose(w, np.ones(3) / 3, atol=1e-6)
    assert curve.Volatility.iloc[0] == pytest.approx(1 / np.sqrt(3))
    assert curve.Return.iloc[-1] == pytest.approx(0.1 * 0.03 + 0.3 * 0.05 + 0.6 * 0.12)
    assert (curve.Volatility.diff().dropna() >= -1e-7).all()


def test_expensive_asset_requires_a_share_and_cash_stays_nonnegative():
    prices = pd.Series({"B": 10.0, "A": 75.0})
    counts, cash = allocate_whole_shares(pd.Series({"A": 0.02, "B": 0.98}), prices, 1000, (0.02, 1))
    assert counts["A"] == 1
    assert counts @ prices + cash == pytest.approx(1000)
    assert cash >= 0


def test_whole_share_infeasibility_is_explicit():
    with pytest.raises(ValueError, match="No feasible"):
        allocate_whole_shares(pd.Series([0.5, 0.5]), pd.Series([60, 60]), 100, (0.02, 0.6))


def test_end_to_end_offline():
    data, last, shares = simulated_prices()
    budget, _ = value_holdings(last, shares)
    mu, cov = estimate(data)
    continuous, _ = frontier(mu, cov)
    counts, cash = allocate_whole_shares(continuous, last, budget)
    assert continuous.between(0.02 - 1e-6, 0.10 + 1e-6).all()
    assert (counts * last / budget).between(0.02, 0.10).all()
    assert counts @ last + cash == pytest.approx(budget)
    assert counts.dtype.kind == "i"
