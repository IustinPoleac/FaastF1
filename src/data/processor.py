"""Feature engineering pipeline for pit stop prediction."""

import numpy as np
import pandas as pd

from src.config import (
    FUEL_BURN_PER_LAP,
    FUEL_START_KG,
    PIT_WINDOW,
    UNDERCUT_GAP_S,
    UNDERCUT_MIN_LAP,
)
from src.utils.helpers import ensure_lap_time_seconds

COMPOUND_ORDER = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
COMPOUND_TO_IDX = {"SOFT": 1, "MEDIUM": 2, "HARD": 3, "INTERMEDIATE": 4, "WET": 5}


def _race_scoped_keys(df: pd.DataFrame, base_keys: list[str]) -> list[str]:
    """Prefix race-identity columns when present so groupbys never mix GPs.

    When called on multi-race training frames, returns
    ["Year", "EventName", *base_keys]; on single-race dashboard frames where
    those columns are missing, falls back to base_keys.
    """
    prefix = [c for c in ("Year", "EventName") if c in df.columns]
    return prefix + base_keys


def build_feature_matrix(laps: pd.DataFrame, use_kalman: bool = True) -> pd.DataFrame:
    df = laps.copy()
    df = ensure_lap_time_seconds(df)
    df = _add_tyre_age(df)
    df = _add_compound_encoding(df)
    df = _add_lap_time_delta(df)
    df = _add_deg_rate(df)
    df = _add_fuel_load(df)
    df = _ensure_gap_columns(df)
    df = _add_gap_flags(df)          # cap gaps + add GapAheadKnown/GapBehindKnown
    df = _add_undercut_opportunity(df)
    df = _add_stint_position(df)
    df = _add_driver_pace_norm(df)
    df = _add_pit_target_binary(df)
    df = _add_pit_target_strategic(df)  # clean target excluding SC pits
    df = _add_pit_target_multiclass(df)
    if use_kalman:
        df = _add_kalman_features(df)
    df = df.dropna(subset=["LapTimeSeconds", "TyreAge"]).reset_index(drop=True)
    return df


def get_feature_columns() -> list[str]:
    """All features used by both XGBoost and BiLSTM models."""
    return [
        # Tyre state
        "TyreAge",
        "Compound_SOFT",
        "Compound_MEDIUM",
        "Compound_HARD",
        "LapTimeDelta",
        "DegRate",
        # Kalman-filtered tyre state (use if available)
        "KF_DegRate",
        "KF_Residual",
        "KF_DegCliff",
        # Race context
        "FuelLoad",
        "TrackTemp",
        "LapNumber",
        "Position",
        "CircuitDegMultiplier",
        # Track conditions
        "SafetyCar",
        "VSC",
        # Strategic context — capped at 10s; >10s is strategically equivalent to clean air
        "GapAhead",
        "GapBehind",
        # Missingness flags: 1 = gap was measured, 0 = no timing data available
        "GapAheadKnown",
        "GapBehindKnown",
        "TeammateAge",
        "UndercutOpportunity",
        # Stint / pace context
        "StintPosition",
        "PaceNorm",
    ]


def get_target_column() -> str:
    """Binary target: will pit in next N laps."""
    return "WillPitInN"


def get_multiclass_target_column() -> str:
    """Multi-class target: 0=no pit, 1=SOFT, 2=MEDIUM, 3=HARD."""
    return "NextCompound"


# ---------------------------------------------------------------------------
# Internal feature builders
# ---------------------------------------------------------------------------

def _add_tyre_age(df: pd.DataFrame) -> pd.DataFrame:
    if "TyreLife" in df.columns:
        df["TyreAge"] = df["TyreLife"]
    else:
        df = df.sort_values(["Driver", "LapNumber"])
        df["TyreAge"] = (
            df.groupby(["Driver", "Stint"])["LapNumber"]
            .transform(lambda x: x - x.min() + 1)
        )
    return df


def _add_compound_encoding(df: pd.DataFrame) -> pd.DataFrame:
    for compound in ["SOFT", "MEDIUM", "HARD"]:
        df[f"Compound_{compound}"] = (df["Compound"] == compound).astype(int)
    return df


def _add_lap_time_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Lap time minus driver's best on same compound — isolates degradation from track evolution.

    Groups by (Year, EventName, Driver, Compound) so multi-race training frames do
    not collapse different GPs into the same group.
    """
    keys = _race_scoped_keys(df, ["Driver", "Compound"])
    df["LapTimeDelta"] = (
        df.groupby(keys, group_keys=False)["LapTimeSeconds"]
        .transform(lambda s: s - s.min())
    )
    return df


def _add_deg_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling OLS slope of LapTimeSeconds vs TyreAge over the last 5 laps per stint.

    Groups by (Year, EventName, Driver, Stint) so different GPs never share state.
    Fully vectorised via the closed-form OLS formula applied with pandas rolling
    windows — no Python loop over individual rows.

    β₁ = (n·Σxy − Σx·Σy) / (n·Σx² − (Σx)²)   where x=TyreAge, y=LapTimeSeconds
    """
    sort_keys = _race_scoped_keys(df, ["Driver", "LapNumber"])
    df = df.sort_values(sort_keys)
    keys = _race_scoped_keys(df, ["Driver", "Stint"])

    win = 5

    def _slope(group: pd.DataFrame) -> pd.Series:
        x = group["TyreAge"].astype(float)
        y = group["LapTimeSeconds"].astype(float)
        n   = y.rolling(win, min_periods=2).count()
        sx  = x.rolling(win, min_periods=2).sum()
        sy  = y.rolling(win, min_periods=2).sum()
        sxy = (x * y).rolling(win, min_periods=2).sum()
        sx2 = (x * x).rolling(win, min_periods=2).sum()
        denom = n * sx2 - sx * sx
        slope = (n * sxy - sx * sy) / denom.replace(0, np.nan)
        return slope.fillna(0.0)

    df["DegRate"] = (
        df.groupby(keys, group_keys=False).apply(_slope).reindex(df.index)
    )
    return df


def _add_fuel_load(df: pd.DataFrame) -> pd.DataFrame:
    """Remaining fuel estimate; scales burn rate by circuit multiplier when available.

    High-downforce circuits (e.g. Monaco) burn less fuel per lap; power circuits
    (Bahrain, Qatar) burn more. Uses CircuitDegMultiplier as a proxy if explicit
    circuit fuel rates are not configured.
    """
    multiplier = df.get("CircuitDegMultiplier", pd.Series(1.0, index=df.index)).fillna(1.0)
    burn = FUEL_BURN_PER_LAP * multiplier
    df["FuelLoad"] = (FUEL_START_KG - burn * df["LapNumber"]).clip(lower=0)
    return df


_GAP_CAP_S = 10.0  # gaps beyond 10s are strategically irrelevant; cap to avoid sentinel leakage


def _ensure_gap_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure gap/context columns exist (may already be set by fetcher.enrich_laps)."""
    for col in ["GapAhead", "GapBehind", "TeammateAge", "SafetyCar", "VSC",
                "CircuitDegMultiplier", "Position"]:
        if col not in df.columns:
            df[col] = np.nan
    for col in ["SafetyCar", "VSC"]:
        df[col] = df[col].fillna(0)
    df["CircuitDegMultiplier"] = df["CircuitDegMultiplier"].fillna(1.0)
    return df


def _add_gap_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add gap knowledge flags and cap gap values at _GAP_CAP_S.

    GapAheadKnown / GapBehindKnown: 1 if timing data existed for this lap, 0 if
    the gap had to be inferred or is absent. Separates "clean air" from "unknown".

    GapAhead / GapBehind are clipped to _GAP_CAP_S (10s) — anything beyond that
    is strategically equivalent to "no car nearby" and the exact value adds noise.
    """
    for base in ("GapAhead", "GapBehind"):
        known_col = f"{base}Known"
        if base in df.columns:
            df[known_col] = df[base].notna().astype(int)
            df[base] = df[base].clip(upper=_GAP_CAP_S)
        else:
            df[known_col] = 0
    return df


def _add_stint_position(df: pd.DataFrame) -> pd.DataFrame:
    """Race lap number at the start of the current stint, normalised to [0, 1].

    Captures how deep into the race each stint was initiated, independent of
    tyre age. Stint started on lap 30 of 60 → StintPosition = 0.5.
    """
    if "LapNumber" not in df.columns or "TyreAge" not in df.columns:
        df["StintPosition"] = 0.0
        return df
    max_lap = df["LapNumber"].max() or 1
    stint_start_lap = (df["LapNumber"] - df["TyreAge"] + 1).clip(lower=1)
    df["StintPosition"] = (stint_start_lap / max_lap).clip(0.0, 1.0)
    return df


def _add_driver_pace_norm(df: pd.DataFrame) -> pd.DataFrame:
    """Per-driver pace normalisation: z-score of LapTimeSeconds within driver.

    Removes between-car pace differences so the model focuses on degradation
    and strategic state rather than absolute car speed.
    """
    if "LapTimeSeconds" not in df.columns:
        df["PaceNorm"] = 0.0
        return df

    def _zscore(series: pd.Series) -> pd.Series:
        std = series.std()
        if std < 1e-9:
            return pd.Series(0.0, index=series.index)
        return (series - series.mean()) / std

    df["PaceNorm"] = (
        df.groupby("Driver", group_keys=False)["LapTimeSeconds"]
        .transform(_zscore)
        .fillna(0.0)
    )
    return df


def _add_pit_target_strategic(df: pd.DataFrame) -> pd.DataFrame:
    """Clean binary target excluding SC/VSC-driven pit stops.

    WillPitStrategic=1 only when the driver will pit within PIT_WINDOW laps AND
    neither SC nor VSC is active on the current lap. SC pits are opportunistic,
    not strategic — training on them teaches the model the wrong signal.
    Training scripts should prefer this over WillPitInN when SC columns are present.
    """
    if "WillPitInN" not in df.columns:
        df["WillPitStrategic"] = 0
        return df
    sc = df.get("SafetyCar", pd.Series(0, index=df.index)).fillna(0)
    vsc = df.get("VSC", pd.Series(0, index=df.index)).fillna(0)
    df["WillPitStrategic"] = (
        (df["WillPitInN"] == 1) & (sc == 0) & (vsc == 0)
    ).astype(int)
    return df


def _add_undercut_opportunity(df: pd.DataFrame) -> pd.DataFrame:
    """Flag laps where gap ahead is small enough that an undercut is strategically viable."""
    if "GapAhead" in df.columns:
        df["UndercutOpportunity"] = (
            (df["GapAhead"].abs() < UNDERCUT_GAP_S) & (df["LapNumber"] >= UNDERCUT_MIN_LAP)
        ).astype(int)
    else:
        df["UndercutOpportunity"] = 0
    return df


def _infer_is_pit(group: pd.DataFrame, pit_col: str | None) -> pd.Series:
    """Return a boolean Series marking which laps are pit laps.

    Prefers PitInTime columns; falls back to detecting stint increments when
    those columns are all-NaN (common in parquet exports from FastF1).
    """
    group = group.sort_values("LapNumber")
    if pit_col is not None and group[pit_col].notna().any():
        return group[pit_col].notna().astype(int)
    if "Stint" in group.columns:
        is_pit = (group["Stint"].diff() > 0).astype(int)
        is_pit.iloc[0] = 0
        return is_pit
    return pd.Series(0, index=group.index)


def _add_pit_target_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Binary: 1 if driver pits within the next PIT_WINDOW laps."""
    df = df.sort_values(["Driver", "LapNumber"])
    pit_col = next(
        (c for c in ("PitInTime", "PitInTimeSeconds") if c in df.columns), None
    )

    def label(group):
        is_pit = _infer_is_pit(group, pit_col)
        will_pit = is_pit[::-1].rolling(window=PIT_WINDOW, min_periods=1).max()[::-1]
        return will_pit.shift(-1).fillna(0).astype(int)

    df["WillPitInN"] = df.groupby(
        _race_scoped_keys(df, ["Driver"]), group_keys=False
    ).apply(label)
    return df


def _add_pit_target_multiclass(df: pd.DataFrame) -> pd.DataFrame:
    """Multi-class target: what compound does the driver fit at the NEXT pit stop?

    0 = no pit in next PIT_WINDOW laps
    1 = SOFT  /  2 = MEDIUM  /  3 = HARD

    Fully vectorised: searchsorted locates the first pit in the window per lap
    without any inner Python loop over rows.
    """
    df = df.sort_values(["Driver", "LapNumber"])
    pit_col = next(
        (c for c in ("PitInTime", "PitInTimeSeconds") if c in df.columns), None
    )

    if "Compound" not in df.columns:
        df["NextCompound"] = 0
        return df

    def label_multiclass(group):
        sorted_group  = group.sort_values("LapNumber")
        original_idx  = sorted_group.index          # preserve before reset
        work          = sorted_group.reset_index(drop=True)
        n = len(work)
        is_pit    = _infer_is_pit(work, pit_col).to_numpy(dtype=float)
        compounds = work["Compound"].to_numpy()

        pit_positions = np.where(is_pit == 1)[0]
        if len(pit_positions) == 0:
            return pd.Series(np.zeros(n, dtype=int), index=original_idx)

        # For each row i, find the index of the first pit at position > i.
        fp_idx      = np.searchsorted(pit_positions, np.arange(n) + 1, side="left")
        fp_idx_safe = np.minimum(fp_idx, len(pit_positions) - 1)
        first_pit   = pit_positions[fp_idx_safe]
        compound_lap = first_pit + 1  # compound is on the lap AFTER the pit

        has_pit   = fp_idx < len(pit_positions)
        in_window = first_pit <= (np.arange(n) + PIT_WINDOW)
        in_bounds = compound_lap < n
        mask = has_pit & in_window & in_bounds

        compound_idx_arr = np.array([COMPOUND_TO_IDX.get(c, 0) for c in compounds])
        safe_compound_lap = np.minimum(compound_lap, n - 1)
        labels = np.where(mask, compound_idx_arr[safe_compound_lap], 0)
        # Return with the original (non-reset) index so groupby.apply produces
        # a unique-index result that reindex(df.index) can resolve without error.
        return pd.Series(labels.astype(int), index=original_idx)

    result = df.groupby(
        _race_scoped_keys(df, ["Driver"]), group_keys=False
    ).apply(label_multiclass)
    df["NextCompound"] = result.reindex(df.index).fillna(0).astype(int)
    return df


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

_FLAG_COLS = frozenset({
    "SafetyCar", "VSC", "UndercutOpportunity",
    "GapAheadKnown", "GapBehindKnown",  # binary flags: fill with 0 (unknown) not median
})
_LARGE_GAP_SENTINEL = _GAP_CAP_S  # 10.0s — NaN gaps treated as "no car nearby"


def prepare_X_y(df: pd.DataFrame, target: str = "binary"):
    """Return (X, y, feature_cols) ready for sklearn/XGBoost.

    target: 'binary' uses WillPitInN, 'multiclass' uses NextCompound.

    Uses per-column fill rules so semantic flags (SC/VSC/UndercutOpportunity)
    keep their meaning, gaps fall back to a large-gap sentinel rather than
    "0 gap", and continuous features impute via column median.
    """
    feature_cols = get_feature_columns()
    available = [c for c in feature_cols if c in df.columns]
    X_df = df[available].copy()

    for col in available:
        if col in _FLAG_COLS:
            X_df[col] = X_df[col].fillna(0)
        elif col in ("GapAhead", "GapBehind"):
            X_df[col] = X_df[col].fillna(_LARGE_GAP_SENTINEL)
        else:
            median = X_df[col].median()
            X_df[col] = X_df[col].fillna(0.0 if pd.isna(median) else median)

    X = X_df.values
    if target == "multiclass":
        y = df[get_multiclass_target_column()].values
    else:
        y = df[get_target_column()].values

    return X, y, available


def prepare_X_y_multiclass(df: pd.DataFrame):
    return prepare_X_y(df, target="multiclass")


def _add_kalman_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run Kalman filter and attach KF_DegRate, KF_Residual, KF_DegCliff.

    Aligns Kalman output to df by index (NOT row position) so internal sorting
    inside `fit_kalman_per_stint` cannot misalign features.
    """
    import logging
    log = logging.getLogger(__name__)
    try:
        from src.models.degradation_kalman import fit_kalman_per_stint
        kf_df = fit_kalman_per_stint(df)
        cols = [c for c in ("KF_BasePace", "KF_DegRate", "KF_Residual", "KF_DegCliff")
                if c in kf_df.columns]
        if cols:
            df = df.join(kf_df[cols].reindex(df.index), how="left")
    except (ImportError, ValueError, KeyError) as exc:
        log.warning("Kalman feature build failed (%s); KF_* columns set to NaN.", exc)
        for col in ("KF_DegRate", "KF_Residual", "KF_DegCliff"):
            df[col] = np.nan
    return df
