"""Spread and feature construction helpers."""
import numpy as np
import pandas as pd


def construct_log_spread(price_y: pd.Series, price_x: pd.Series, alpha: float, beta: float) -> pd.Series:
    aligned = pd.concat([price_y.rename("y"), price_x.rename("x")], axis=1).dropna()
    if (aligned <= 0).any().any():
        raise ValueError("Prices must be positive to construct log spread.")
    return np.log(aligned["y"]) - alpha - beta * np.log(aligned["x"])


def zscore(spread: pd.Series, lookback: int = 24 * 7) -> pd.Series:
    """Rolling Z-score; uses only current and prior observations."""
    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std(ddof=1)
    return (spread - mean) / std.replace(0, np.nan)


def supervised_spread_frame(spread: pd.Series, lags: int = 24) -> pd.DataFrame:
    """Create lag features and next-hour spread-change target."""
    frame = pd.DataFrame({"spread": spread, "spread_change": spread.diff()})
    for lag in range(1, lags + 1):
        frame[f"change_lag_{lag}"] = frame["spread_change"].shift(lag)
    frame["target_next_change"] = frame["spread"].shift(-1) - frame["spread"]
    return frame.dropna()
