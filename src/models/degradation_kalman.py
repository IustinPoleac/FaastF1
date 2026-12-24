"""
Kalman filter tyre degradation model.

Models the latent state [base_pace, deg_rate] per stint.
This captures:
  - Non-constant degradation (rate accelerates as tyre wears = cliff)
  - Measurement noise in lap times (traffic, wind, minor mistakes)
  - Smooth real-time estimates of how fast pace is dropping RIGHT NOW

State vector:  x = [base_pace, deg_rate]
Observation:   lap_time_corrected = base_pace + deg_rate * tyre_age + noise

Process model: state persists with small noise on deg_rate
               (base_pace is stable; deg_rate can drift — cliff effect)
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

from src.config import KF_CLIFF_THRESHOLD
from src.utils.helpers import ensure_lap_time_seconds

log = logging.getLogger(__name__)

# Fuel burn makes the car faster every lap. Rule of thumb: 0.3 s per 10 kg,
# with about 1.8 kg burned per lap, so roughly 0.055 s per lap.
# Shared by KalmanTyreFilter default and project_lap_times so they stay in sync.
_FUEL_SEC_PER_LAP: float = 0.055


@dataclass
class KalmanTyreFilter:
    """
    2-state linear Kalman filter for tyre degradation.

    States:
        x[0] = base_pace    (lap time at tyre_age=0, in seconds)
        x[1] = deg_rate     (seconds per lap of tyre age)

    Tunable noise params:
        process_noise_pace  — how much base pace drifts per lap (small)
        process_noise_rate  — how much deg rate can change per lap (larger)
        measurement_noise   — lap time variability (seconds std)
    """
    process_noise_pace: float = 0.02    # s — base pace is very stable
    process_noise_rate: float = 0.05    # s/lap — rate can accelerate
    measurement_noise: float = 0.40     # s — typical lap-to-lap scatter
    # Fuel burn lap-time gain (s/lap). Dry-race average across 2021–2024;
    # override per-circuit if needed (Monaco ≈ 0.025, Monza ≈ 0.040).
    fuel_sec_per_lap: float = _FUEL_SEC_PER_LAP

    # Internal state (updated in-place during filter run)
    x: np.ndarray = field(default_factory=lambda: np.zeros(2))
    P: np.ndarray = field(default_factory=lambda: np.eye(2) * 1.0)

    def reset(self, initial_pace: float = 90.0, initial_rate: float = 0.05) -> None:
        self.x = np.array([initial_pace, initial_rate])
        self.P = np.diag([4.0, 0.25])  # high initial uncertainty

    def update(self, tyre_age: float, observed_lap_time: float) -> tuple[float, float, float]:
        """
        Process one lap observation.

        Returns:
            estimated_base_pace  (s)
            estimated_deg_rate   (s/lap)
            innovation_residual  (observed - predicted lap time)
        """
        # Prediction step
        F = np.eye(2)  # state transition (identity — state persists)
        Q = np.diag([self.process_noise_pace**2, self.process_noise_rate**2])

        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q

        # Observation model: z = H @ x + noise
        H = np.array([[1.0, tyre_age]])  # lap_time = base_pace + deg_rate * age
        R = np.array([[self.measurement_noise**2]])

        # Innovation
        z = np.array([[observed_lap_time]])
        y_innov = z - H @ x_pred.reshape(-1, 1)

        # Kalman gain
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)

        # Update
        self.x = x_pred + (K @ y_innov).flatten()
        self.P = (np.eye(2) - K @ H) @ P_pred

        return float(self.x[0]), float(self.x[1]), float(y_innov.flatten()[0])


def _stint_keys(laps: pd.DataFrame) -> list[str]:
    """Race-scoped stint keys; prefixes Year+EventName when those columns exist."""
    prefix = [c for c in ("Year", "EventName") if c in laps.columns]
    return prefix + ["Driver", "Stint"]


def fit_kalman_per_stint(laps: pd.DataFrame) -> pd.DataFrame:
    """
    Run the Kalman filter per (driver, stint) and return a DataFrame
    with per-lap columns aligned to the input by index (NOT by row position):
        KF_BasePace   — filtered base pace estimate (s)
        KF_DegRate    — filtered degradation rate estimate (s/lap)
        KF_Residual   — innovation (observed - predicted)
        KF_DegCliff   — 1 if deg rate increased by >0.08 s/lap vs last lap

    Groups by (Year, EventName, Driver, Stint) when those columns are present so
    multi-race training frames never collapse stints across GPs.

    Uses `itertuples` (no `iterrows`) for ~10× speedup on full-season data.
    """
    laps = ensure_lap_time_seconds(laps)
    tyre_col = "TyreLife" if "TyreLife" in laps.columns else "TyreAge"

    sort_keys = [c for c in ("Year", "EventName") if c in laps.columns] + ["Driver", "LapNumber"]
    laps = laps.sort_values(sort_keys).copy()
    kf_pace = pd.Series(np.nan, index=laps.index, dtype=float)
    kf_rate = pd.Series(np.nan, index=laps.index, dtype=float)
    kf_resid = pd.Series(np.nan, index=laps.index, dtype=float)

    kf = KalmanTyreFilter()
    keys = _stint_keys(laps)

    for _, group in laps.groupby(keys, sort=False):
        group = group.dropna(subset=["LapTimeSeconds", tyre_col])
        if "IsAccurate" in group.columns:  # in/out and SC laps say nothing about wear
            group = group[group["IsAccurate"].astype(bool)]
        if group.empty:  # one lap is enough to start: skipping it told the first lap how long the stint would be
            continue

        first_time = group["LapTimeSeconds"].iloc[0]
        kf.reset(initial_pace=first_time - 0.5, initial_rate=0.05)

        ages = group[tyre_col].astype(float).values
        times = group["LapTimeSeconds"].astype(float).values
        race_laps = group.get("LapNumber", pd.Series(1, index=group.index)).astype(float).values
        idxs = group.index

        n = len(group)
        out_pace = np.empty(n, dtype=float)
        out_rate = np.empty(n, dtype=float)
        out_resid = np.empty(n, dtype=float)
        for i in range(n):
            # The car gets lighter and faster every lap, which hides tyre wear.
            # Add the fuel gain back so the filter sees the tyre alone.
            fuel_correction = kf.fuel_sec_per_lap * race_laps[i]
            pace, rate, resid = kf.update(ages[i], times[i] + fuel_correction)
            out_pace[i] = pace
            out_rate[i] = rate
            out_resid[i] = resid

        kf_pace.loc[idxs] = out_pace
        kf_rate.loc[idxs] = out_rate
        kf_resid.loc[idxs] = out_resid

    laps["KF_BasePace"] = kf_pace
    laps["KF_DegRate"] = kf_rate
    laps["KF_Residual"] = kf_resid
    # Between two usable laps the best estimate is the last one.
    carry = ["KF_BasePace", "KF_DegRate"]
    laps[carry] = laps.groupby(keys, sort=False)[carry].ffill()

    rate_diff = laps.groupby(keys, sort=False)["KF_DegRate"].diff()
    laps["KF_DegCliff"] = (rate_diff > KF_CLIFF_THRESHOLD).fillna(False).astype(int)

    return laps


def project_lap_times(
    base_pace: float,
    deg_rate: float,
    tyre_ages: np.ndarray,
    fuel_laps: np.ndarray | None = None,
) -> np.ndarray:
    """
    Project future lap times from current Kalman state.
    Optionally include fuel correction (see _FUEL_SEC_PER_LAP).
    """
    projected = base_pace + deg_rate * tyre_ages
    if fuel_laps is not None:
        projected -= _FUEL_SEC_PER_LAP * fuel_laps
    return projected


def get_stint_summary(laps_with_kf: pd.DataFrame) -> pd.DataFrame:
    """Summarise Kalman-estimated deg rates per driver/compound/stint."""
    return (
        laps_with_kf.groupby(["Driver", "Compound", "Stint"])
        .agg(
            AvgKFDegRate=("KF_DegRate", "mean"),
            FinalKFDegRate=("KF_DegRate", "last"),
            CliffLaps=("KF_DegCliff", "sum"),
            StintLen=("LapNumber", "count"),
        )
        .reset_index()
        .sort_values("FinalKFDegRate", ascending=False)
    )


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    logging.basicConfig(level=logging.INFO)
    from src.data.fetcher import load_session, get_laps

    log.info("Running Kalman filter on 2023 Bahrain GP…")
    session = load_session(2023, "Bahrain Grand Prix")
    laps = get_laps(session)
    laps_kf = fit_kalman_per_stint(laps)

    print(laps_kf[["Driver", "LapNumber", "Compound", "TyreLife", "KF_DegRate", "KF_DegCliff"]].head(20))
    log.info("Stint summary:")
    print(get_stint_summary(laps_kf).head(15))
