"""Formation-sample pair screening utilities (not a trading signal)."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
from .data_loader import load_universe, SYMBOLS

PREDEFINED_PAIRS = [
    ("BTCUSDT", "ETHUSDT"),
    ("BTCUSDT", "BNBUSDT"),
    ("ETHUSDT", "BNBUSDT"),
    ("BTCUSDT", "SOLUSDT"),
    ("ETHUSDT", "SOLUSDT"),
]


def estimate_spread(log_y: pd.Series, log_x: pd.Series):
    """OLS hedge ratio for log prices; caller must pass formation data only."""
    aligned = pd.concat([log_y, log_x], axis=1).dropna()
    y, x = aligned.iloc[:, 0], aligned.iloc[:, 1]
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    alpha, beta = float(fit.params.iloc[0]), float(fit.params.iloc[1])
    spread = y - alpha - beta * x
    return alpha, beta, spread


def half_life(spread: pd.Series) -> float:
    """Estimate OU-style half-life from an AR(1) approximation; returns NaN if invalid."""
    s = spread.dropna()
    lagged = s.shift(1)
    delta = s.diff()
    reg = pd.concat([lagged.rename("lag"), delta.rename("delta")], axis=1).dropna()
    if len(reg) < 20:
        return float("nan")
    fit = sm.OLS(reg["delta"], sm.add_constant(reg["lag"])).fit()
    phi = float(fit.params.iloc[1])
    if not np.isfinite(phi) or phi >= 0:
        return float("nan")
    value = -np.log(2) / phi
    return float(value) if np.isfinite(value) and value > 0 else float("nan")


def rolling_beta_stability(log_y: pd.Series, log_x: pd.Series, window=24 * 14) -> float:
    """Coefficient of variation of rolling hedge ratios; descriptive stability metric."""
    aligned = pd.concat([log_y, log_x], axis=1).dropna()
    betas = []
    if len(aligned) < window:
        return float("nan")
    for end in range(window, len(aligned) + 1, max(1, window // 4)):
        sample = aligned.iloc[end-window:end]
        fit = sm.OLS(sample.iloc[:, 0], sm.add_constant(sample.iloc[:, 1])).fit()
        betas.append(float(fit.params.iloc[1]))
    arr = np.asarray(betas, dtype=float)
    mean = np.mean(np.abs(arr))
    if len(arr) < 2 or mean == 0:
        return float("nan")
    return float(np.std(arr, ddof=1) / mean)


def screen_pair(close_y: pd.Series, close_x: pd.Series) -> dict:
    """Screen a single pair on the supplied formation sample."""
    aligned = pd.concat([close_y.rename("y"), close_x.rename("x")], axis=1).dropna()
    log_y, log_x = np.log(aligned["y"]), np.log(aligned["x"])
    _, p_value, _ = coint(log_y, log_x, trend="c", autolag="aic")
    alpha, beta, spread = estimate_spread(log_y, log_x)
    return {
        "observations": len(aligned),
        "engle_granger_pvalue": float(p_value),
        "alpha": alpha,
        "hedge_ratio_beta": beta,
        "half_life_hours": half_life(spread),
        "hedge_ratio_cv": rolling_beta_stability(log_y, log_x),
    }


def screen_universe(close_prices: dict[str, pd.Series], pairs=PREDEFINED_PAIRS) -> pd.DataFrame:
    rows = []
    for y_symbol, x_symbol in pairs:
        metrics = screen_pair(close_prices[y_symbol], close_prices[x_symbol])
        rows.append({"pair": f"{y_symbol}-{x_symbol}", **metrics})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output", default="results/pair_screening.csv")
    parser.add_argument("--formation-end", default=None,
                        help="Optional exclusive UTC end timestamp for formation sample.")
    args = parser.parse_args()
    universe = load_universe(args.data_dir)
    closes = {s: df["close"] for s, df in universe.items()}
    if args.formation_end:
        end = pd.Timestamp(args.formation_end, tz="UTC")
        closes = {s: series.loc[series.index < end] for s, series in closes.items()}
    result = screen_universe(closes)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.to_string(index=False))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
