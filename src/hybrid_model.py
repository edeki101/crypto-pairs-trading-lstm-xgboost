"""Hybrid feature assembly: out-of-sample LSTM forecasts + contemporaneous features."""
import pandas as pd


def assemble_hybrid_features(contemporaneous: pd.DataFrame,
                             lstm_forecast: pd.Series) -> pd.DataFrame:
    """Align an already walk-forward-generated forecast with XGBoost features.

    The caller is responsible for ensuring each forecast was produced using
    information available strictly before its forecast timestamp.
    """
    frame = contemporaneous.copy()
    frame["lstm_next_spread_change_forecast"] = lstm_forecast.reindex(frame.index)
    return frame.dropna()
