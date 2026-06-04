"""Tyre degradation model: per-compound linear regression of lap time vs tyre age."""

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.utils.helpers import ensure_lap_time_seconds

log = logging.getLogger(__name__)


def _race_scoped_keys(laps: pd.DataFrame, base_keys: list[str]) -> list[str]:
    """Prefix Year/EventName when present so groupbys never mix GPs."""
    prefix = [c for c in ("Year", "EventName") if c in laps.columns]
    return prefix + base_keys


def fit_degradation_rates(laps: pd.DataFrame) -> pd.DataFrame:
    """Fit a linear regression per (driver, compound, stint).

    Returns a DataFrame with degradation rate (s/lap) for each group. Groups by
    (Year, EventName, Driver, Compound, Stint) when those columns are present so
    multi-race frames never collapse stints across different GPs.
    """
    laps = ensure_lap_time_seconds(laps)
    tyre_age_col = "TyreLife" if "TyreLife" in laps.columns else "TyreAge"
    if tyre_age_col not in laps.columns:
        log.warning("Neither TyreLife nor TyreAge found in laps; returning empty degradation DataFrame.")
        return pd.DataFrame()
    records = []
    keys = _race_scoped_keys(laps, ["Driver", "Compound", "Stint"])
    has_race_cols = len(keys) > 3

    for key, group in laps.groupby(keys, sort=False):
        group = group.dropna(subset=["LapTimeSeconds", tyre_age_col])
        if len(group) < 5:
            continue
        x = group[tyre_age_col].values.reshape(-1, 1).astype(float)
        y = group["LapTimeSeconds"].values.astype(float)
        model = LinearRegression().fit(x, y)
        if has_race_cols:
            year, event_name, driver, compound, stint = key
        else:
            driver, compound, stint = key
            year, event_name = None, None
        record = {
            "Driver": driver,
            "Compound": compound,
            "Stint": stint,
            "DegRate": model.coef_[0],
            "BaseTime": model.intercept_,
            "StintLaps": len(group),
            "R2": model.score(x, y),
        }
        if has_race_cols:
            record["Year"] = year
            record["EventName"] = event_name
        records.append(record)

    return pd.DataFrame(records)


def get_compound_deg_summary(deg_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate degradation rates by compound across all drivers/races."""
    return (
        deg_df.groupby("Compound")["DegRate"]
        .agg(["mean", "median", "std", "count"])
        .rename(columns={"mean": "AvgDegRate", "median": "MedDegRate", "std": "StdDegRate", "count": "N"})
        .reset_index()
        .sort_values("AvgDegRate", ascending=False)
    )


def predict_lap_time(base_time: float, deg_rate: float, tyre_ages: np.ndarray) -> np.ndarray:
    """Project lap times given degradation rate and tyre age array."""
    return base_time + deg_rate * tyre_ages


def add_deg_rate_feature(laps: pd.DataFrame) -> pd.DataFrame:
    """Compute and attach 'DegRate' per lap row by fitting degradation per stint.

    Groups by (Year, EventName, Driver, Compound, Stint) when those columns
    exist so multi-race frames never collapse stints across different GPs.
    """
    laps = laps.copy()
    laps = ensure_lap_time_seconds(laps)
    tyre_age_col = "TyreLife" if "TyreLife" in laps.columns else "TyreAge"
    if tyre_age_col not in laps.columns:
        log.warning("Neither TyreLife nor TyreAge found; DegRate column will be all NaN.")
        laps["DegRate"] = np.nan
        return laps
    laps["DegRate"] = np.nan
    keys = _race_scoped_keys(laps, ["Driver", "Compound", "Stint"])

    for _, group in laps.groupby(keys, sort=False):
        group = group.dropna(subset=["LapTimeSeconds", tyre_age_col])
        if len(group) < 5:
            continue
        x = group[tyre_age_col].values.reshape(-1, 1).astype(float)
        y = group["LapTimeSeconds"].values.astype(float)
        model = LinearRegression().fit(x, y)
        laps.loc[group.index, "DegRate"] = model.coef_[0]

    return laps


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    logging.basicConfig(level=logging.INFO)
    from src.data.fetcher import load_session, get_laps

    log.info("Fitting degradation rates for 2023 Bahrain GP…")
    session = load_session(2023, "Bahrain Grand Prix")
    laps = get_laps(session)
    deg = fit_degradation_rates(laps)
    print(deg.head(10))
    print("\nCompound summary:")
    print(get_compound_deg_summary(deg))
