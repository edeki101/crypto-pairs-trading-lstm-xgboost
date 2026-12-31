
"""Formation-window screening for the five-asset crypto pairs universe.

Primary candidate: BTCUSDT-ETHUSDT.
Fallback universe: all ten unique pairs from BTC, ETH, BNB, XRP and SOL.

This script screens one formation window only. It does not run the
full rolling walk-forward backtest.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint

try:
    from .data_loader import load_all_assets, SYMBOLS
except ImportError:
    from data_loader import load_all_assets, SYMBOLS


PRIMARY_PAIR = ("BTCUSDT", "ETHUSDT")
FALLBACK_PAIRS = list(combinations(SYMBOLS, 2))

ALPHA = 0.05
MAX_HALF_LIFE_HOURS = 168
STABILITY_TOLERANCE = 0.20
SUBWINDOW_DAYS = 30


def benjamini_hochberg(p_values):
    """Return Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)

    if n == 0:
        return np.array([], dtype=float)

    order = np.argsort(p)
    ranked = p[order]

    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n)
    result[order] = adjusted
    return result


def integration_check(series):
    """Check that log prices are I(1): level non-stationary,
    first difference stationary.
    """
    series = series.dropna()

    if len(series) < 100:
        return False

    try:
        level_p = adfuller(series, regression="c", autolag="AIC")[1]
        difference_p = adfuller(
            series.diff().dropna(),
            regression="c",
            autolag="AIC"
        )[1]

        return level_p >= ALPHA and difference_p < ALPHA

    except Exception:
        return False


def estimate_hedge_ratio(log_a, log_b):
    """Estimate OLS hedge ratio using formation data only."""
    aligned = pd.concat([log_a, log_b], axis=1).dropna()

    if len(aligned) < 100:
        return np.nan, None

    model = sm.OLS(
        aligned.iloc[:, 0],
        sm.add_constant(aligned.iloc[:, 1])
    ).fit()

    beta = float(model.params.iloc[1])
    spread = model.resid

    return beta, spread


def calculate_half_life(spread):
    """Estimate mean-reversion half-life in hourly observations."""
    spread = spread.dropna()

    lagged = spread.shift(1).dropna()
    changes = spread.diff().dropna()

    aligned = pd.concat([changes, lagged], axis=1).dropna()

    if len(aligned) < 100:
        return np.nan

    model = sm.OLS(
        aligned.iloc[:, 0],
        sm.add_constant(aligned.iloc[:, 1])
    ).fit()

    phi = float(model.params.iloc[1])

    if phi >= 0 or phi <= -1:
        return np.nan

    return float(-np.log(2) / phi)


def liquidity_score(data_a, data_b):
    """Use the lower of the two assets' average quote turnover."""
    turnover_a = (
        data_a["close"] * data_a["volume"]
    ).mean()

    turnover_b = (
        data_b["close"] * data_b["volume"]
    ).mean()

    return float(min(turnover_a, turnover_b))


def calculate_stability(aligned, full_beta):
    """Test beta sign and +/-20% deviation across three 30-day windows.

    The three subwindows are anchored to the start of the supplied
    90-day formation data. The small numerical allowance avoids
    floating-point boundary errors at exactly 20%.
    """
    subwindow_betas = []
    formation_start = aligned.index.min()

    for i in range(3):
        start = formation_start + pd.Timedelta(days=SUBWINDOW_DAYS * i)
        end = start + pd.Timedelta(days=SUBWINDOW_DAYS)

        sub = aligned.loc[
            (aligned.index >= start) &
            (aligned.index < end)
        ]

        if len(sub) < 100:
            return False

        sub_beta, _ = estimate_hedge_ratio(
            np.log(sub["price_a"]),
            np.log(sub["price_b"])
        )

        if not np.isfinite(sub_beta):
            return False

        subwindow_betas.append(float(sub_beta))

    if not np.isfinite(full_beta) or full_beta == 0:
        return False

    same_sign = all(
        np.sign(sub_beta) == np.sign(full_beta)
        for sub_beta in subwindow_betas
    )

    deviations = [
        abs(sub_beta - full_beta) / abs(full_beta)
        for sub_beta in subwindow_betas
    ]

    within_tolerance = all(
        deviation <= STABILITY_TOLERANCE + 1e-12
        for deviation in deviations
    )

    return bool(same_sign and within_tolerance)


def screen_pair(asset_a, asset_b, assets):
    """Screen one pair using a single formation window."""

    a = assets[asset_a]
    b = assets[asset_b]

    aligned = pd.concat(
        [
            a["close"].rename("price_a"),
            b["close"].rename("price_b")
        ],
        axis=1
    ).dropna()

    result = {
        "asset_a": asset_a,
        "asset_b": asset_b,
        "observations": len(aligned),
        "i1_both": False,
        "eg_p_value": np.nan,
        "bh_adjusted_p": np.nan,
        "hedge_ratio": np.nan,
        "half_life_hours": np.nan,
        "stability_pass": False,
        "liquidity_score": np.nan,
        "eligible": False,
        "reason": ""
    }

    if len(aligned) < 100:
        result["reason"] = "Insufficient aligned observations"
        return result

    log_a = np.log(aligned["price_a"])
    log_b = np.log(aligned["price_b"])

    i1_a = integration_check(log_a)
    i1_b = integration_check(log_b)

    result["i1_both"] = bool(i1_a and i1_b)

    if not result["i1_both"]:
        result["reason"] = "Both price series do not pass I(1) checks"
        return result

    try:
        _, eg_p, _ = coint(
            log_a,
            log_b,
            trend="c",
            autolag="aic"
        )
        result["eg_p_value"] = float(eg_p)

    except Exception:
        result["reason"] = "Engle-Granger test failed"
        return result

    beta, spread = estimate_hedge_ratio(log_a, log_b)

    result["hedge_ratio"] = beta

    if spread is None or not np.isfinite(beta):
        result["reason"] = "Hedge-ratio estimation failed"
        return result

    result["half_life_hours"] = calculate_half_life(spread)

    # Corrected hedge-ratio stability calculation.
    result["stability_pass"] = calculate_stability(aligned, beta)

    result["liquidity_score"] = liquidity_score(
        a.loc[aligned.index],
        b.loc[aligned.index]
    )

    return result


def run_screen(assets):
    """Test BTC-ETH first, then the ten-pair fallback universe."""

    print("\nPRIMARY SCREEN: BTCUSDT-ETHUSDT")

    primary = screen_pair(
        PRIMARY_PAIR[0],
        PRIMARY_PAIR[1],
        assets
    )

    primary["eligible"] = bool(
        primary["i1_both"]
        and np.isfinite(primary["eg_p_value"])
        and primary["eg_p_value"] < ALPHA
        and np.isfinite(primary["half_life_hours"])
        and 0 < primary["half_life_hours"] <= MAX_HALF_LIFE_HOURS
        and primary["stability_pass"]
    )

    if primary["eligible"]:
        primary["selection_status"] = "PRIMARY QUALIFIED"
        print("BTC-ETH qualifies. Fallback screening not required.")
        return pd.DataFrame([primary])

    primary["selection_status"] = "PRIMARY FAILED"
    print("BTC-ETH did not qualify. Running fallback screen.")

    rows = [
        screen_pair(a, b, assets)
        for a, b in FALLBACK_PAIRS
    ]

    # Apply Benjamini-Hochberg adjustment across valid fallback tests.
    valid_p = [
        i for i, row in enumerate(rows)
        if np.isfinite(row["eg_p_value"])
    ]

    if valid_p:
        adjusted = benjamini_hochberg(
            [rows[i]["eg_p_value"] for i in valid_p]
        )

        for i, adj_p in zip(valid_p, adjusted):
            rows[i]["bh_adjusted_p"] = float(adj_p)

    for row in rows:
        row["eligible"] = bool(
            row["i1_both"]
            and np.isfinite(row["bh_adjusted_p"])
            and row["bh_adjusted_p"] < ALPHA
            and np.isfinite(row["half_life_hours"])
            and 0 < row["half_life_hours"] <= MAX_HALF_LIFE_HOURS
            and row["stability_pass"]
        )

        row["selection_status"] = (
            "FALLBACK QUALIFIED" if row["eligible"]
            else "FALLBACK FAILED"
        )

    results = pd.DataFrame(rows)

    # Highest-liquidity qualifying pair is selected.
    qualified = results[results["eligible"]].sort_values(
        "liquidity_score",
        ascending=False
    )

    if not qualified.empty:
        selected = qualified.index[0]
        results.loc[selected, "selection_status"] = "SELECTED FALLBACK"
        print(
            "\nSelected fallback:",
            results.loc[selected, "asset_a"],
            "-",
            results.loc[selected, "asset_b"]
        )
    else:
        print("\nNo fallback pair qualified. Strategy remains flat.")

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--formation-start",
        default="2024-01-01"
    )

    parser.add_argument(
        "--formation-end",
        default="2024-03-31",
        help="Exclusive end date; default covers Jan 1 to Mar 30."
    )

    parser.add_argument(
        "--output",
        default="results/pair_screening.csv"
    )

    args = parser.parse_args()

    print("Loading five cryptocurrency datasets...")
    assets = load_all_assets()

    start = pd.Timestamp(args.formation_start, tz="UTC")
    end = pd.Timestamp(args.formation_end, tz="UTC")

    formation_assets = {}

    for symbol, df in assets.items():
        formation_assets[symbol] = df.loc[
            (df.index >= start) &
            (df.index < end)
        ].copy()

        print(
            symbol,
            len(formation_assets[symbol]),
            "formation observations"
        )

    results = run_screen(formation_assets)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)

    print("\nScreening results:")
    print(results.to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
