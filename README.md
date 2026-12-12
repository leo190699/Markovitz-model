# Minimum-variance portfolio in euros

[Open the notebook](minimum_Volatility.ipynb) to compare the initial holdings, a continuous minimum-variance portfolio and a whole-share allocation. All 20 positions must stay between **2% and 10%** of starting equity. The code reports the remaining cash and the trade needed for each position.

![Illustrative efficient frontier based on synthetic prices](efficient_frontier.png)

## Run locally

Use Python 3.11–3.13 from the repository root.

```bash
git clone https://github.com/leo190699/Markovitz-model.git
cd Markovitz-model
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m jupyter lab minimum_Volatility.ipynb
```

The notebook and tests work offline after installation. The default example uses 128 simulated price dates, fictional identifiers and seed 42. The three committed graphs illustrate that example. New figures go to `output/simulated/` or `output/historical/`.

## Reproduce the historical study

Set `USE_MARKET_DATA = True` in the first code cell, then run all cells. The download covers 4 June 2024 through 4 December 2024 inclusive. The original 20 tickers, quantities and listing currencies are in [portfolio.py](portfolio.py). The [issuer's listing table](https://www.ishares.com/uk/individual/en/products/258441/ishares-physical-gold) lists IGLN.L in USD. Each FX series is quoted in EUR per unit of the foreign currency.

Adjusted prices drive the return estimates. Closing prices on the last common date determine portfolio value and share counts. Quotes are aligned by ticker. FX conversion uses only quotes available on or before that date, with a five-day maximum age. Missing tickers cause an error. Historical availability and corporate-action adjustments depend on the data provider.

## Method and limitations

1. Estimate annualized covariance with constant-correlation Ledoit–Wolf shrinkage. Estimate exponential mean returns for the frontier.
2. Minimize $w^\top\Sigma w$ with full investment and per-asset bounds. Trace efficient portfolios up to the maximum feasible return and plot the achieved volatility.
3. Solve a separate mixed-integer linear program minimizing the absolute euro distance from the target under the same bounds and a cash budget. The solution may retain cash. Infeasibility raises an error.

The whole-share step tracks the continuous solution. It does not directly minimize integer portfolio variance. Estimating 20 return series from six months of data makes the frontier sensitive to the sample window. The calculation excludes trading costs and taxes.

[Compare weights](weights_comparison_real_name.png) · [Inspect target share counts](shares_allocation.png)
