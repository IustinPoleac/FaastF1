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
    all_laps:    pd.DataFrame = field(default_factory=pd.DataFrame)  # in-laps and SC laps too
    results:     pd.DataFrame = field(default_factory=pd.DataFrame)  # official classification

    # ── Weekend context (auto-loaded alongside race, None if unavailable) ────
    quali_df:         pd.DataFrame | None = field(default=None)   # one row per driver
    sprint_laps:      pd.DataFrame | None = field(default=None)   # sprint race laps w/ KF
    is_sprint_weekend: bool               = field(default=False)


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

        from src.data.fetcher import init_cache
        init_cache()
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        return schedule["EventName"].dropna().tolist()
    except (ImportError, OSError, KeyError, ValueError) as exc:
        import logging as _log
        _log.getLogger(__name__).warning(
            "FastF1 schedule for %s unavailable (%s); using built-in fallback.",
            year, exc,
        )
        return fallback
