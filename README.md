# Cryptocurrency Pairs Trading: LSTM–XGBoost

Research starter repository for the WQU MScFE690 project:

**A Hybrid LSTM–XGBoost Framework for Cryptocurrency Pairs Trading: Evaluating Predictive Value, Hedge-Ratio Stability and Transaction Costs.**

## Governing research design

- Market/data: Binance Spot hourly OHLCV.
- Period: 1 January 2024–31 December 2025 (UTC).
- Assets: `BTCUSDT`, `ETHUSDT`, `BNBUSDT`, `SOLUSDT`.
- Predefined candidate pairs:
  - BTCUSDT–ETHUSDT
  - BTCUSDT–BNBUSDT
  - ETHUSDT–BNBUSDT
  - BTCUSDT–SOLUSDT
  - ETHUSDT–SOLUSDT
- Benchmarks: Z-score statistical strategy, LSTM-only, XGBoost-only and hybrid LSTM–XGBoost.
- Main test: whether an out-of-sample LSTM forecast of next-hour spread change adds value to an otherwise comparable XGBoost classifier.

## Repository status

This is an initial research-code scaffold. Modules are provided for data loading, pair screening, spread construction, model experiments and backtesting. **No profitability or model-performance result is claimed by this repository.** Run the data checks and screening on the downloaded data before reporting any empirical findings.

## Quick start

Use Python 3.10 or 3.11.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Download hourly candles from Binance public market data or use the Binance Spot public klines endpoint through the loader. Save one CSV per symbol in `data/raw/` using the naming convention:

`BTCUSDT_1h_2024-01-01_2025-12-31.csv`

Expected columns: `open_time`, `open`, `high`, `low`, `close`, `volume`. Timestamps must be UTC. Do not commit large raw datasets unless required; see `data/README.md`.

## Run checks

```bash
python -m src.data_loader --data-dir data/raw
python -m src.pair_screening --data-dir data/raw --output results/pair_screening.csv
```

The data loader validates timestamps and hourly frequency. The screening script reports Engle–Granger cointegration p-values, estimated hedge ratios, spread half-life and a simple rolling hedge-ratio stability measure. Screening rules and thresholds must be fixed using the project protocol before inspecting test-period outcomes.

## Important methodology safeguards

1. Split data chronologically. Never randomly shuffle time-series observations.
2. Estimate scalers, hedge ratios, labels and model parameters using training/formation data only.
3. Generate LSTM predictions out-of-fold or walk-forward before using them as XGBoost features. Do not feed in-sample fitted predictions into the classifier.
4. Apply multiple-testing correction to a clearly defined family of pair-window tests.
5. Include fees and slippage in every strategy comparison.
6. Binance Spot OHLCV does not, by itself, establish the availability or cost of shorting. Specify a supported short mechanism or report the limitation; do not silently assume cost-free short sales.
7. Do not describe this scaffold as a completed or validated trading system.

## Project layout

```text
data/       Data provenance and local-data instructions
notebooks/  Reproducible data inspection notebook
src/        Python source modules
results/    Output location (generated results are not committed)
```

## Data and reproducibility

See `data/README.md`. Public historical market data is supplied by Binance. The project should retain download dates, source URLs, symbol, interval, timezone and file checksums for reproducibility.
