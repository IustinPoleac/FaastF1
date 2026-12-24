"""Shared race-level KPI helpers used across multiple tabs.

Centralises math like total_pits / avg_pit_lap / stints_count so the same
formula doesn't drift between Overview, Strategy, and Head-to-Head tabs.
"""

from __future__ import annotations

import pandas as pd


def total_pits(laps: pd.DataFrame) -> int:
    """Total pit stops across the field, robust to schema differences.

    Prefers `Stint`-derived counts (max(Stint)-1 per driver) since FastF1's
    `PitInTime` is sometimes NaN-only on cached parquet exports.
    """
    if laps is None or laps.empty:
        return 0
    if "PitStop" in laps.columns:
        return int(laps["PitStop"].sum())
    if "Stint" in laps.columns:
        return int(
            laps.groupby("Driver")["Stint"].max().sub(1).clip(lower=0).sum()
        )
    for col in ("PitInTimeSeconds", "PitInTime"):
        if col in laps.columns:
            return int(laps[col].notna().sum())
    return 0


def avg_pit_lap(laps: pd.DataFrame) -> float | None:
    """Average lap number at which pit stops occur, or None if unknown."""
    if laps is None or laps.empty or "LapNumber" not in laps.columns:
        return None
    if "PitStop" in laps.columns:
        pit_laps = laps.loc[laps["PitStop"] == 1, "LapNumber"]
    elif "PitInTime" in laps.columns and laps["PitInTime"].notna().any():
        pit_laps = laps.loc[laps["PitInTime"].notna(), "LapNumber"]
    elif "Stint" in laps.columns:
        pit_laps = laps.loc[
            laps.groupby("Driver")["Stint"].diff().fillna(0) > 0, "LapNumber"
        ]
    else:
        return None
    pit_laps = pit_laps.dropna()
    if pit_laps.empty:
        return None
    return float(pit_laps.mean())


def total_stints(laps: pd.DataFrame) -> int:
    if laps is None or laps.empty or "Stint" not in laps.columns:
        return 0
    return int(laps.groupby(["Driver", "Stint"]).ngroups)


def driver_pits(laps: pd.DataFrame, driver: str) -> int:
    if laps is None or laps.empty:
        return 0
    drv = laps[laps["Driver"] == driver]
    if drv.empty:
        return 0
    if "PitStop" in drv.columns:
        return int(drv["PitStop"].sum())
    if "Stint" in drv.columns:
        return int(max(0, int(drv["Stint"].max()) - 1))
    if "PitInTime" in drv.columns:
        return int(drv["PitInTime"].notna().sum())
    return 0
