
"""Load the five cryptocurrency datasets."""

from pathlib import Path
import pandas as pd

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Five assets specified in the research proposal
SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "SOLUSDT",
]


def load_asset(symbol):
    """Load and clean one asset dataset."""

    files = list(DATA_DIR.glob(f"{symbol}_*.csv"))

    if not files:
        raise FileNotFoundError(
            f"Dataset not found for {symbol}"
        )

    df = pd.read_csv(files[0])

    df["open_time"] = pd.to_datetime(
        df["open_time"], utc=True
    )

    df = df.sort_values("open_time")
    df = df.drop_duplicates("open_time")

    df = df.set_index("open_time")

    return df[["open", "high", "low", "close", "volume"]]


def load_all_assets():
    """Load all five assets."""

    assets = {}

    for symbol in SYMBOLS:
        assets[symbol] = load_asset(symbol)

    return assets


if __name__ == "__main__":

    assets = load_all_assets()

    for symbol, data in assets.items():
        print(symbol, len(data), "observations")
