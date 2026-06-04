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


def lap_time_to_seconds(td) -> float | None:
    """Convert a timedelta or None to seconds float."""
    if pd.isna(td):
        return None
    try:
        return td.total_seconds()
    except AttributeError:
        return float(td)


def format_lap_time(seconds: float) -> str:
    """Format seconds as M:SS.mmm string."""
    if seconds is None or pd.isna(seconds):
        return "—"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}:{secs:06.3f}"


def season_split(df: pd.DataFrame, test_years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame by Year into train/test sets."""
    test_mask = df["Year"].isin(test_years)
    return df[~test_mask].copy(), df[test_mask].copy()


