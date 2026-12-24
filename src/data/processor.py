"""Feature engineering for pit-stop prediction.

Rule for every feature: its value on lap N may only use information that was
available when that car finished lap N (other cars: 25 seconds later, see
field.py). Anything computed over the whole race (a best lap, a mean), or over
everybody's lap N, leaks the future into training and makes the model look
better in testing than it is in use.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import (
    FUEL_START_KG,
    PIT_WINDOW,
    UNDERCUT_GAP_S,
    UNDERCUT_MIN_LAP,
)
from src.data.field import FIELD_FILL, GAP_CAP_S, add_field_features
from src.utils.helpers import ensure_lap_time_seconds

log = logging.getLogger(__name__)

COMPOUND_ORDER = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
COMPOUND_TO_IDX = {"SOFT": 1, "MEDIUM": 2, "HARD": 3}

# Fixed fill values. Filling with the median of whatever rows were passed in
# made the same lap score differently for one driver than for the full field.
FEATURE_FILL: dict[str, float] = {
    "TyreAge": 1.0,
    "Compound_SOFT": 0.0,
    "Compound_MEDIUM": 0.0,
    "Compound_HARD": 0.0,
    "Compound_INTERMEDIATE": 0.0,
    "Compound_WET": 0.0,
    "LapTimeDelta": 0.0,
    "DegRate": 0.0,
    "KF_DegRate": 0.05,
    "KF_Residual": 0.0,
    "KF_DegCliff": 0.0,
    "PaceNormChange": 0.0,
    "OwnTrend": 0.0,
    "TrackTemp": 35.0,
    "LapNumber": 1.0,
    "LapsRemaining": 50.0,
    "RaceProgress": 0.0,
    "Position": 10.0,
    "PositionChange3": 0.0,
    "SafetyCar": 0.0,
    "VSC": 0.0,
    "GapAhead": GAP_CAP_S,
    "GapAheadChange": 0.0,
    "UndercutOpportunity": 0.0,
    "StintPosition": 0.0,
    "StopsMade": 0.0,
    "NeedsCompoundChange": 0.0,
    **FIELD_FILL,
}


def get_feature_columns() -> list[str]:
    """Model inputs, in the order the models expect them."""
    return list(FEATURE_FILL)


def get_target_column() -> str:
    """Binary target: will pit in the next PIT_WINDOW laps."""
    return "WillPitInN"


def get_multiclass_target_column() -> str:
    """Multi-class target: 0=no pit, 1=SOFT, 2=MEDIUM, 3=HARD."""
    return "NextCompound"


def _race_keys(df: pd.DataFrame, base: list[str]) -> list[str]:
    """Prefix race identity so a group never spans two Grands Prix."""
    return [c for c in ("Year", "EventName") if c in df.columns] + base


def _col(df: pd.DataFrame, name: str, default: float) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series(default, index=df.index)


def build_feature_matrix(laps: pd.DataFrame, use_kalman: bool = True) -> pd.DataFrame:
    """Turn race laps (see fetcher.build_race_laps) into one feature row per lap."""
    df = ensure_lap_time_seconds(laps.copy())
    df = df.sort_values(_race_keys(df, ["Driver", "LapNumber"])).reset_index(drop=True)
    df = _add_tyre_age(df)
    for compound in COMPOUND_ORDER:
        df[f"Compound_{compound}"] = (df["Compound"] == compound).astype(int)
    df = _add_pace_features(df)
    df = _add_race_context(df)
    df = add_field_features(df)
    df = _add_trends(df)
    df = _add_targets(df)
    if use_kalman:
        df = _add_kalman_features(df)
    return df.dropna(subset=["TyreAge"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------

def _add_tyre_age(df: pd.DataFrame) -> pd.DataFrame:
    lap_in_stint = df.groupby(_race_keys(df, ["Driver", "Stint"]), dropna=False).cumcount() + 1
    df["TyreAge"] = df["TyreLife"].fillna(lap_in_stint) if "TyreLife" in df.columns else lap_in_stint
    return df


def _add_pace_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pace trend from representative laps only, carried forward between them."""
    accurate = _col(df, "IsAccurate", True).fillna(False).astype(bool)
    pace = df["LapTimeSeconds"].where(accurate).astype(float)
    stint = [df[k] for k in _race_keys(df, ["Driver", "Stint"])]

    # Loss against the best lap of this stint so far.
    best_so_far = pace.groupby(stint, dropna=False).cummin()
    df["LapTimeDelta"] = (pace - best_so_far).groupby(stint, dropna=False).ffill()

    # OLS slope of lap time on tyre age over the last 5 laps of the stint.
    x = df["TyreAge"].astype(float).where(pace.notna())
    parts = pd.DataFrame({"x": x, "y": pace, "xy": x * pace, "x2": x * x})

    def roll(col: str, how: str) -> pd.Series:
        g = parts[col].groupby(stint, dropna=False)
        return g.transform(lambda v: getattr(v.rolling(5, min_periods=3), how)())

    n, sx, sy = roll("y", "count"), roll("x", "sum"), roll("y", "sum")
    denom = (n * roll("x2", "sum") - sx * sx)
    slope = (n * roll("xy", "sum") - sx * sy) / denom.where(denom.abs() > 1e-9)
    df["DegRate"] = slope.groupby(stint, dropna=False).ffill().clip(-3, 3).fillna(0.0)
    return df


def _add_race_context(df: pd.DataFrame) -> pd.DataFrame:
    total = _col(df, "TotalLaps", np.nan).astype(float)
    if total.isna().any():
        keys = _race_keys(df, [])
        longest = df.groupby(keys)["LapNumber"].transform("max") if keys else df["LapNumber"].max()
        total = total.fillna(longest)
    df["TotalLaps"] = total
    df["LapsRemaining"] = (total - df["LapNumber"]).clip(lower=0)
    df["RaceProgress"] = (df["LapNumber"] / total).clip(0, 1)
    # Cars start near the limit and finish near empty whatever the circuit.
    df["FuelLoad"] = FUEL_START_KG * (1 - df["RaceProgress"])
    stint_start = (df["LapNumber"] - df["TyreAge"] + 1).clip(lower=1)
    df["StintPosition"] = (stint_start / total).clip(0, 1)

    # The race file marks a safety car lap for everybody as soon as one driver met it. A car that had
    # already finished that lap could not know, and half of those cars stopped soon after: a strong
    # hint from the future. So each driver only gets what they met themselves.
    if "TrackStatus" in df.columns:
        status = df["TrackStatus"].fillna("").astype(str)
        df["SafetyCar"] = status.str.contains("4").astype(int)
        df["VSC"] = status.str.contains("6|7").astype(int)
    for col in ("SafetyCar", "VSC"):
        df[col] = _col(df, col, 0).fillna(0).astype(int)
    for col in ("Position", "TrackTemp"):
        df[col] = pd.to_numeric(_col(df, col, np.nan), errors="coerce")
    for col in ("StopsMade", "NeedsCompoundChange"):
        df[col] = _col(df, col, 0).fillna(0)
    df["CircuitDegMultiplier"] = _col(df, "CircuitDegMultiplier", 1.0).fillna(1.0)

    df["GapAhead"] = pd.to_numeric(_col(df, "GapAhead", np.nan), errors="coerce").clip(0, GAP_CAP_S)
    df["UndercutOpportunity"] = (
        (df["GapAhead"] < UNDERCUT_GAP_S) & (df["LapNumber"] >= UNDERCUT_MIN_LAP)
    ).astype(int)
    return df


def _add_trends(df: pd.DataFrame) -> pd.DataFrame:
    """How the last few laps went for this driver."""
    stint = [df[k] for k in _race_keys(df, ["Driver", "Stint"])]
    df["PaceNorm"] = df["PaceNorm"].groupby(stint, dropna=False).ffill()
    g = df.groupby(_race_keys(df, ["Driver"]), sort=False)
    df["PositionChange3"] = df["Position"] - g["Position"].shift(3)
    df["GapAheadChange"] = df["GapAhead"] - g["GapAhead"].shift(3)
    df["PaceNormChange"] = df["PaceNorm"] - g["PaceNorm"].shift(4)
    df["OwnTrend"] = (df["LapTimeSeconds"] / g["LapTimeSeconds"].shift(2) - 1).clip(-1, 1)
    return df


def _add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Labels. These look forward on purpose and are never model inputs."""
    if "LapsUntilPit" not in df.columns:
        raise KeyError("LapsUntilPit missing: build laps with fetcher.build_race_laps()")
    due = df["LapsUntilPit"].between(1, PIT_WINDOW)
    df["WillPitInN"] = due.astype(int)
    green = (df["SafetyCar"] == 0) & (df["VSC"] == 0)
    df["WillPitStrategic"] = (due & green).astype(int)
    df["NextCompound"] = (
        df["NextStintCompound"].map(COMPOUND_TO_IDX).where(due, 0).fillna(0).astype(int)
    )
    return df


def _add_kalman_features(df: pd.DataFrame) -> pd.DataFrame:
    from src.models.degradation_kalman import fit_kalman_per_stint

    kf = fit_kalman_per_stint(df)
    cols = ["KF_BasePace", "KF_DegRate", "KF_Residual", "KF_DegCliff"]
    return df.drop(columns=[c for c in cols if c in df.columns]).join(kf[cols])


# ---------------------------------------------------------------------------
# Model-ready matrices
# ---------------------------------------------------------------------------

def modelling_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that pose a real question to the model.

    On the in-lap the decision has already been taken, and without a known tyre
    there is nothing to go on.
    """
    keep = (_col(df, "PitStop", 0) == 0) & df["Compound"].isin(COMPOUND_ORDER)
    return df[keep]


def prepare_X_y(df: pd.DataFrame, target: str = "binary"):
    """Return (X, y, feature_cols) for sklearn/XGBoost.

    target: 'binary' uses WillPitInN, 'multiclass' uses NextCompound.
    """
    cols = get_feature_columns()
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature frame is missing {missing}; rebuild it with build_feature_matrix().")
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(FEATURE_FILL).to_numpy(dtype=float)
    y_col = get_multiclass_target_column() if target == "multiclass" else get_target_column()
    y = df[y_col].to_numpy() if y_col in df.columns else np.zeros(len(df), dtype=int)
    return X, y, cols


def prepare_X_y_multiclass(df: pd.DataFrame):
    return prepare_X_y(df, target="multiclass")
