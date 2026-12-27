"""Tab-shared utilities."""

from __future__ import annotations

import numpy as np

from src.config import KF_CLIFF_THRESHOLD

from ..session import SessionData


def fmt_lap(seconds: float | None) -> str:
    if seconds is None or (isinstance(seconds, float) and np.isnan(seconds)):
        return "–"
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m}:{s:06.3f}"


def laps_to_cliff(data: SessionData, driver: str) -> str | None:
    """Estimate laps remaining before the tyre hits the deg cliff."""
    kf = data.kf_df.copy()
    if driver != "All":
        kf = kf[kf["Driver"] == driver]
    kf = kf.dropna(subset=["KF_DegRate"])
    if kf.empty or "Stint" not in kf.columns:
        return None

    last_stint = kf["Stint"].max()
    stint_kf = kf[kf["Stint"] == last_stint].sort_values("LapNumber")
    rates = stint_kf["KF_DegRate"].dropna().values
    if len(rates) < 3:
        return None

    median_rate = np.median(rates)
    threshold = median_rate + KF_CLIFF_THRESHOLD
    current_rate = rates[-1]

    if current_rate >= threshold:
        return "NOW"

    cliff_indices = np.where(rates > threshold)[0]
    if len(cliff_indices) > 0:
        laps_remaining = cliff_indices[0] - (len(rates) - 1)
        return str(max(0, laps_remaining))

    window = rates[-min(5, len(rates)):]
    trend = float(np.polyfit(np.arange(len(window)), window, 1)[0])
    if trend <= 0:
        return ">20"
    est = int((threshold - current_rate) / trend)
    return f"~{max(0, est)}"
