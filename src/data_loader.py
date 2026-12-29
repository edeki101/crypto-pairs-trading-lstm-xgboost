"""Load and validate hourly Binance OHLCV CSV files."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

BINANCE_KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "number_of_trades",
    "taker_buy_base_volume", "taker_buy_quote_volume", "ignore",
]
REQUIRED = ["open_time", "open", "high", "low", "close", "volume"]
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]


def read_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """Read a headered or standard headerless Binance kline CSV."""
    path = Path(path)
    frame = pd.read_csv(path)
    if "open_time" not in frame.columns:
        frame = pd.read_csv(path, header=None)
        if frame.shape[1] < 6:
            raise ValueError(f"{path} has fewer than six columns.")
        frame.columns = BINANCE_KLINE_COLUMNS[:frame.shape[1]]
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    # Binance portal CSV timestamps are commonly milliseconds since epoch.
    raw_time = frame["open_time"]
    if pd.api.types.is_numeric_dtype(raw_time):
        unit = "ms" if raw_time.dropna().median() > 10**11 else "s"
        frame["open_time"] = pd.to_datetime(raw_time, unit=unit, utc=True)
    else:
        frame["open_time"] = pd.to_datetime(raw_time, utc=True, errors="coerce")

    for col in ["open", "high", "low", "close", "volume"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    frame = frame.dropna(subset=["open_time", "open", "high", "low", "close", "volume"])
    frame = frame.sort_values("open_time").drop_duplicates("open_time")
    return frame.set_index("open_time")[["open", "high", "low", "close", "volume"]]


def load_universe(data_dir: str | Path, symbols=SYMBOLS) -> dict[str, pd.DataFrame]:
    """Load symbol files and return frames aligned on their common hourly index."""
    data_dir = Path(data_dir)
    loaded = {}
    for symbol in symbols:
        candidates = sorted(data_dir.glob(f"{symbol}*.csv"))
        if not candidates:
            raise FileNotFoundError(
                f"No CSV found for {symbol} in {data_dir}. "
                f"Expected a filename beginning with {symbol}."
            )
        loaded[symbol] = read_ohlcv_csv(candidates[0])

    common_index = loaded[symbols[0]].index
    for symbol in symbols[1:]:
        common_index = common_index.intersection(loaded[symbol].index)
    if len(common_index) == 0:
        raise ValueError("The four asset files have no common timestamps.")
    return {s: df.loc[common_index].copy() for s, df in loaded.items()}


def audit_frame(frame: pd.DataFrame, expected_start="2024-01-01", expected_end="2026-01-01") -> dict:
    """Return data-quality counts; end is exclusive."""
    expected = pd.date_range(
        pd.Timestamp(expected_start, tz="UTC"),
        pd.Timestamp(expected_end, tz="UTC"),
        freq="1h",
        inclusive="left",
    )
    observed = frame.index
    missing = expected.difference(observed)
    unexpected = observed.difference(expected)
    return {
        "observations": int(len(frame)),
        "expected_observations": int(len(expected)),
        "missing_hours": int(len(missing)),
        "unexpected_timestamps": int(len(unexpected)),
        "duplicate_timestamps": int(frame.index.duplicated().sum()),
        "null_cells": int(frame.isna().sum().sum()),
        "first_timestamp": str(observed.min()) if len(observed) else None,
        "last_timestamp": str(observed.max()) if len(observed) else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw")
    args = parser.parse_args()
    for symbol in SYMBOLS:
        matches = sorted(Path(args.data_dir).glob(f"{symbol}*.csv"))
        if not matches:
            print(f"{symbol}: FILE NOT FOUND")
            continue
        df = read_ohlcv_csv(matches[0])
        print(symbol, audit_frame(df))


if __name__ == "__main__":
    main()
