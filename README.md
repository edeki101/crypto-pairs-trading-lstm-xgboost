
# Cryptocurrency Pairs Trading: LSTM–XGBoost

## WQU MScFE690 Capstone Project

**Research title:** A Hybrid LSTM–XGBoost Framework for Cryptocurrency Pairs Trading: Evaluating Predictive Value, Hedge-Ratio Stability and Transaction Costs.

## 1. Research Design

This project investigates whether an LSTM forecast of next-hour changes in a cointegrated cryptocurrency spread adds predictive and economic value to XGBoost trading decisions after transaction costs, borrowing costs and risk constraints.

### Primary candidate

- BTCUSDT–ETHUSDT on Binance Isolated Margin.

### Fallback asset universe

If BTC–ETH fails the pre-specified screening criteria, the following five USDT assets form the fallback universe:

- BTCUSDT
- ETHUSDT
- BNBUSDT
- XRPUSDT
- SOLUSDT

The five assets generate ten unique candidate pairs. The highest-liquidity pair that passes the statistical and stability requirements is selected. If no pair qualifies, the strategy remains flat.

## 2. Data

- Exchange: Binance.
- Data frequency: Hourly OHLCV.
- Period: 1 January 2024 – 31 December 2025 (UTC).
- Assets: BTC, ETH, BNB, XRP and SOL.
- Data location: `data/`.

The repository contains the five cleaned hourly CSV datasets. Data validation includes timestamp alignment, missing observations, duplicate timestamps and null values.

## 3. Walk-Forward Methodology

- Formation window: 90 days.
- Test window: 7 days.
- Advancement: 7 days.
- First formation window: 1 January – 30 March 2024.
- First test block begins: 31 March 2024.
- Final untouched holdout: 3 October – 31 December 2025.

All pair selection, hedge-ratio estimation, feature scaling and model fitting must use information available before each test block. The final holdout is not used for model selection or tuning.

## 4. Pair Screening

The screening procedure follows the approved research design:

1. Test BTC–ETH as the primary candidate.
2. Check that both log-price series are I(1).
3. Apply the Engle–Granger cointegration test at the 5% significance level.
4. Estimate the hedge ratio using formation data only.
5. Divide the formation period into three consecutive 30-day subwindows.
6. Check hedge-ratio sign consistency and the 20% stability tolerance.
7. Require a positive spread half-life not exceeding 168 hours.
8. If BTC–ETH fails, screen the ten fallback pairs.
9. Apply Benjamini–Hochberg false-discovery-rate adjustment at 5% across fallback tests.
10. Select the highest-liquidity qualifying pair, or remain flat if none qualifies.

## 5. Proposed Modelling Framework

The planned modelling components are:

- LSTM: forecast the next-hour change in the cointegrated spread.
- XGBoost: classify trading actions using the LSTM forecast and other available features.
- Hybrid model: combine the LSTM forecast with XGBoost trading decisions.

The hybrid strategy will be compared with:

- Cointegration z-score benchmark.
- XGBoost-only model.
- LSTM-only model.

All strategies will use common execution-cost assumptions and risk controls.

## 6. Transaction Costs and Risk Management

The research evaluates:

- Trading fees and slippage.
- Borrowing interest.
- Hedge-ratio instability and rebalancing costs.
- Maximum holding period of 24 hours.
- Spread stop at |z| = 3.
- Exit when |z| ≤ 0.5.
- Maximum equity drawdown circuit breaker of 10%.
- Gross exposure capped at 1.0 times equity.

Historical borrowing availability and rates may be incomplete. Where necessary, borrowing-cost scenarios will be disclosed.

## 7. Repository Structure

```text
crypto-pairs-trading-lstm-xgboost/
│
├── data/
│   ├── BTCUSDT_1h_2024-01-01_2025-12-31.csv
│   ├── ETHUSDT_1h_2024-01-01_2025-12-31.csv
│   ├── BNBUSDT_1h_2024-01-01_2025-12-31.csv
│   ├── XRPUSDT_1h_2024-01-01_2025-12-31.csv
│   ├── SOLUSDT_1h_2024-01-01_2025-12-31.csv
│   └── README.md
│
├── notebooks/
├── results/
├── src/
│   ├── data_loader.py
│   ├── pair_screening.py
│   ├── spread_construction.py
│   ├── lstm_model.py
│   ├── xgboost_model.py
│   ├── hybrid_model.py
│   ├── backtesting.py
│   └── performance_metrics.py
│
├── README.md
└── requirements.txt
```

## 8. Implementation Status

This repository is a research implementation in progress.

The five-asset datasets and initial pair-screening scripts are included. The complete rolling walk-forward evaluation, LSTM and XGBoost training, hybrid strategy, and final performance assessment remain to be implemented and validated.

No unverified trading performance or profitability claims are made.

## 9. Reproducibility

Python dependencies are listed in `requirements.txt`.

Research outputs, screening results, model configurations and performance metrics will be stored in `results/`.

The implementation will preserve chronological data separation and document the assumptions used in every experiment.
