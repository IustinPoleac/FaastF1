"""SessionData dataclass + race loader."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import streamlit as st


@dataclass(frozen=True)
class SessionData:
    """Bundle of all DataFrames + scalars derived from one race load.

    The required fields (laps … vsc_laps) must be provided at construction.
    The optional weekend-context fields (quali_df, sprint_laps, …) default to
    None / False so existing construction call-sites need no changes.
    """

    laps:        pd.DataFrame
    kf_df:       pd.DataFrame
    feat_df:     pd.DataFrame
    deg_df:      pd.DataFrame
    label_df:    pd.DataFrame | None
    drivers:     list[str]
    total_laps:  int
    sc_active:   bool
    vsc_active:  bool
    sc_laps:     list[int]
    vsc_laps:    list[int]

    # ── Weekend context (auto-loaded alongside race, None if unavailable) ────
    quali_df:         pd.DataFrame | None = field(default=None)   # one row per driver
    sprint_laps:      pd.DataFrame | None = field(default=None)   # sprint race laps w/ KF
    is_sprint_weekend: bool               = field(default=False)


def _sc_lap_numbers(laps: pd.DataFrame, col: str) -> list[int]:
    if col not in laps.columns:
        return []
    sub = laps[laps[col].fillna(0).astype(int) == 1]
    return sorted(sub["LapNumber"].dropna().astype(int).unique().tolist())


def _sc_lap_numbers_from_track_status(track_status_laps: pd.DataFrame) -> tuple[list[int], list[int]]:
    """Return (SC laps, VSC laps) from LapNumber + TrackStatus rows.

    Uses unfiltered session lap rows when available so SC-period laps that are
    inaccurate are still counted in race-level SC/VSC banners and KPI cards.
    """
    from src.data.fetcher import _compute_lap_sc_flags

    required = {"LapNumber", "TrackStatus"}
    if track_status_laps is None or track_status_laps.empty:
        return [], []
    if not required.issubset(track_status_laps.columns):
        return [], []

    ts = track_status_laps[["LapNumber", "TrackStatus"]].dropna(subset=["LapNumber"]).copy()
    if ts.empty:
        return [], []
    ts["LapNumber"] = ts["LapNumber"].astype(int)

    by_lap = _compute_lap_sc_flags(ts)
    sc_laps  = by_lap.loc[by_lap["_sc"]  == 1, "LapNumber"].astype(int).tolist()
    vsc_laps = by_lap.loc[by_lap["_vsc"] == 1, "LapNumber"].astype(int).tolist()
    return sorted(sc_laps), sorted(vsc_laps)


@st.cache_data(show_spinner=False, ttl=86400)
def get_race_schedule(year: int) -> list[str]:
    """Race names for the given F1 season; falls back to 2024 calendar."""
    fallback = [
        "Bahrain Grand Prix", "Saudi Arabian Grand Prix", "Australian Grand Prix",
        "Japanese Grand Prix", "Chinese Grand Prix", "Miami Grand Prix",
        "Emilia Romagna Grand Prix", "Monaco Grand Prix", "Canadian Grand Prix",
        "Spanish Grand Prix", "Austrian Grand Prix", "British Grand Prix",
        "Hungarian Grand Prix", "Belgian Grand Prix", "Dutch Grand Prix",
        "Italian Grand Prix", "Azerbaijan Grand Prix", "Singapore Grand Prix",
        "United States Grand Prix", "Mexico City Grand Prix", "São Paulo Grand Prix",
        "Las Vegas Grand Prix", "Qatar Grand Prix", "Abu Dhabi Grand Prix",
    ]
    try:
        import fastf1
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        return schedule["EventName"].dropna().tolist()
    except (ImportError, OSError, KeyError, ValueError) as exc:
        import logging as _log
        _log.getLogger(__name__).warning(
            "FastF1 schedule for %s unavailable (%s); using built-in fallback.",
            year, exc,
        )
        return fallback
