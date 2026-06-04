"""
Smarter pit stop target labeling.

The naive binary label (WillPitInN) just marks laps before any pit.
This module adds richer labels that capture WHY a pit happened:
  - UnderPressure: driver pitted because gap behind < 1.5s (forced stop)
  - Undercut:      driver pitted proactively while gap ahead < 2.5s
  - Overcut:       driver stayed out while others pitted (track position play)
  - DegCliff:      driver pitted after deg rate spiked above circuit threshold
  - SafetyCarPit:  pit stop taken under SC/VSC (opportunistic, not strategy-driven)

These labels can be used as:
  1. Extra features feeding the classifier
  2. Filtering: exclude SafetyCarPits from training to teach the model
     real-strategy patterns only
  3. A separate multi-label classification task
"""

import numpy as np
import pandas as pd

from src.config import DEG_CLIFF_MULT, OVERCUT_GAP_JUMP_S, PRESSURE_GAP_S, UNDERCUT_GAP_S


def add_strategic_labels(
    df: pd.DataFrame,
    compound_median_deg: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Add strategic pit context columns to a feature DataFrame.
    Expects columns: GapAhead, GapBehind, DegRate, SafetyCar, VSC, Compound, WillPitInN.

    compound_median_deg: optional dict of {compound: median_deg_rate}
                         if None, cliff detection is skipped.
    """
    df = df.copy()

    df["UnderPressure"] = _label_under_pressure(df)
    df["UndercutLap"] = _label_undercut(df)
    df["OvercutLap"] = _label_overcut(df)
    df["SafetyCarPit"] = _label_sc_pit(df)
    df["DegCliff"] = _label_deg_cliff(df, compound_median_deg)

    # Composite: strategically meaningful pit (exclude SC pits and forced pits)
    df["StrategicPit"] = (
        (df["WillPitInN"] == 1)
        & (df["SafetyCarPit"] == 0)
    ).astype(int)

    return df


def filter_strategic_only(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove laps where the upcoming pit stop was safety-car-driven.
    These are noise for pure strategy learning.
    """
    if "SafetyCarPit" not in df.columns:
        return df
    return df[df["SafetyCarPit"] == 0].copy()


# ---------------------------------------------------------------------------
# Internal labelers
# ---------------------------------------------------------------------------

def _label_under_pressure(df: pd.DataFrame) -> pd.Series:
    """1 if gap behind is dangerously close AND driver will pit soon."""
    if "GapBehind" not in df.columns:
        return pd.Series(0, index=df.index)
    return (
        (df.get("GapBehind", pd.Series(np.nan, index=df.index)).abs() < PRESSURE_GAP_S)
        & (df.get("WillPitInN", pd.Series(0, index=df.index)) == 1)
    ).astype(int)


def _label_undercut(df: pd.DataFrame) -> pd.Series:
    """
    1 on laps where driver pits proactively with a small gap to the car ahead.
    Classic undercut: pit early to get clean air on fresher rubber.
    """
    if "GapAhead" not in df.columns or "WillPitInN" not in df.columns:
        return pd.Series(0, index=df.index)
    return (
        (df["GapAhead"].abs() < UNDERCUT_GAP_S)
        & (df["WillPitInN"] == 1)
        & (df.get("SafetyCar", pd.Series(0, index=df.index)) == 0)
    ).astype(int)


def _label_overcut(df: pd.DataFrame) -> pd.Series:
    """
    1 on laps where the driver STAYS OUT while a competitor (gap ahead) pits.
    We detect this as: gap ahead suddenly increases by > 20s next lap
    (car ahead went into the pits, driver stayed on track).
    """
    if "GapAhead" not in df.columns:
        return pd.Series(0, index=df.index)

    df = df.sort_values(["Driver", "LapNumber"])
    gap_diff = df.groupby("Driver")["GapAhead"].diff().shift(-1)

    # Gap ahead jumps up sharply → car ahead pitted
    return (gap_diff > OVERCUT_GAP_JUMP_S).fillna(False).astype(int)


def _label_sc_pit(df: pd.DataFrame) -> pd.Series:
    """1 if driver pits on a lap where SC or VSC was active."""
    sc = df.get("SafetyCar", pd.Series(0, index=df.index))
    vsc = df.get("VSC", pd.Series(0, index=df.index))
    will_pit = df.get("WillPitInN", pd.Series(0, index=df.index))
    return (((sc == 1) | (vsc == 1)) & (will_pit == 1)).astype(int)


def _label_deg_cliff(
    df: pd.DataFrame,
    compound_median_deg: dict[str, float] | None,
) -> pd.Series:
    """
    1 if current DegRate is more than DEG_CLIFF_MULT × compound median.
    Indicates the tyre has hit its performance cliff.
    """
    if "DegRate" not in df.columns or compound_median_deg is None:
        return pd.Series(0, index=df.index)

    cliff = pd.Series(0, index=df.index)
    for compound, median_rate in compound_median_deg.items():
        if median_rate <= 0:
            continue
        mask = df["Compound"] == compound
        cliff[mask] = (df.loc[mask, "DegRate"] > DEG_CLIFF_MULT * median_rate).astype(int)
    return cliff


# ---------------------------------------------------------------------------
# Summary helper
# ---------------------------------------------------------------------------

def label_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Print counts of each strategic label."""
    cols = ["WillPitInN", "StrategicPit", "UndercutLap", "OvercutLap",
            "SafetyCarPit", "UnderPressure", "DegCliff"]
    available = [c for c in cols if c in df.columns]
    summary = {c: int(df[c].sum()) for c in available}
    return pd.DataFrame.from_dict(summary, orient="index", columns=["Count"])
