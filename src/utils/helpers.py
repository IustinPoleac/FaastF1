"""Shared utility functions."""

import pandas as pd


def ensure_lap_time_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with LapTimeSeconds column guaranteed to exist.

    Converts from LapTime (timedelta) if needed. Raises KeyError when
    neither column is present so callers fail loudly instead of silently.
    """
    if "LapTimeSeconds" in df.columns:
        return df
    if "LapTime" not in df.columns:
        raise KeyError("DataFrame has neither 'LapTimeSeconds' nor 'LapTime' columns")
    df = df.copy()
    df["LapTimeSeconds"] = df["LapTime"].dt.total_seconds()
    return df
