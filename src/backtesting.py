"""Simple research backtest utilities; execution assumptions must be documented."""
import numpy as np
import pandas as pd


def position_from_actions(actions: pd.Series) -> pd.Series:
    """Convert class labels {short, flat, long} to positions {-1, 0, +1}."""
    mapping = {"short": -1, "flat": 0, "long": 1}
    if not set(actions.dropna().unique()).issubset(mapping):
        raise ValueError("Actions must be short, flat or long.")
    return actions.map(mapping).astype(float)


def apply_costs(position: pd.Series, asset_return: pd.Series,
                fee_rate: float = 0.001, slippage_rate: float = 0.0005):
    """Single-leg illustrative cost accounting based on position turnover.

    For a true pair trade, calculate both legs and their separate turnover/costs.
    This helper is not a complete pair-execution simulator.
    """
    aligned = pd.concat([position.rename("position"), asset_return.rename("return")], axis=1).dropna()
    held_position = aligned["position"].shift(1).fillna(0.0)
    turnover = aligned["position"].diff().abs()
    if len(turnover):
        turnover.iloc[0] = abs(aligned["position"].iloc[0])
    costs = turnover * (fee_rate + slippage_rate)
    gross = held_position * aligned["return"]
    net = gross - costs
    return pd.DataFrame({
        "position": aligned["position"],
        "asset_return": aligned["return"],
        "turnover": turnover,
        "cost": costs,
        "gross_return": gross,
        "net_return": net,
    })


def performance_summary(net_returns: pd.Series, periods_per_year=24 * 365) -> dict:
    r = net_returns.dropna()
    if r.empty:
        return {}
    equity = (1 + r).cumprod()
    drawdown = equity / equity.cummax() - 1
    vol = r.std(ddof=1)
    sharpe = np.sqrt(periods_per_year) * r.mean() / vol if vol and np.isfinite(vol) else np.nan
    downside = r[r < 0].std(ddof=1)
    sortino = np.sqrt(periods_per_year) * r.mean() / downside if downside and np.isfinite(downside) else np.nan
    years = len(r) / periods_per_year
    annualised = equity.iloc[-1] ** (1 / years) - 1 if years > 0 and equity.iloc[-1] > 0 else np.nan
    return {
        "observations": int(len(r)),
        "cumulative_return": float(equity.iloc[-1] - 1),
        "annualised_return": float(annualised),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(drawdown.min()),
    }
