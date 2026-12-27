"""Qualifying and sprint data extraction.

Provides:
  - Weekend format detection (conventional vs sprint_qualifying)
  - Q2 start-tyre rule for the top ten (applied up to 2021 only)
  - Grid positions + Q1/Q2/Q3 times + Q3 pace delta (deg proxy)
  - Pre-race strategy preview (expected pit windows from quali data alone)
  - Sprint calibration: real-weekend KF deg rates vs config baseline

Parquet outputs (written by precache_races.py, read by the dashboard):
  {year}_{event}_quali.parquet   — one row per driver, quali features
  {year}_{event}_sprint.parquet  — sprint lap rows with KF columns (sprint weekends only)
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from src.config import COMPOUND_MAX_STINT_LAPS
from src.data.cache import RACE_DIR, safe_event_name

log = logging.getLogger(__name__)

PARQUET_DIR = RACE_DIR

# Expected base deg rate (s/lap) per compound at circuit_multiplier = 1.0.
# Used to convert sprint KF rates into a calibration factor.
_COMPOUND_BASE_RATE: dict[str, float] = {
    "SOFT":         0.060,
    "MEDIUM":       0.040,
    "HARD":         0.025,
    "INTERMEDIATE": 0.035,
    "WET":          0.030,
}


# ---------------------------------------------------------------------------
# Weekend format helpers
# ---------------------------------------------------------------------------

def get_weekend_format(year: int, event_name: str) -> str:
    """Return the FastF1 EventFormat string for this race weekend.

    Caches the schedule lookup so repeated calls within a session are free.
    """
    try:
        import fastf1
        sched = fastf1.get_event_schedule(year, include_testing=False)
        row = sched[sched["EventName"] == event_name]
        if row.empty:
            return "conventional"
        return str(row["EventFormat"].iloc[0])
    except Exception as exc:
        log.warning("Could not fetch event format for %s %s: %s", year, event_name, exc)
        return "conventional"


def is_sprint_weekend(year: int, event_name: str) -> bool:
    # FastF1 renamed the format twice: sprint (2021-22), sprint_shootout (2023),
    # sprint_qualifying (2024 on).
    return get_weekend_format(year, event_name).startswith("sprint")


# ---------------------------------------------------------------------------
# Q1/Q2/Q3 segment detection
# ---------------------------------------------------------------------------

def _assign_q_segments(session) -> pd.DataFrame:
    """Bucket qualifying laps into Q1, Q2, Q3 using session_status timestamps.

    FastF1 session_status gives the clock-time boundaries of each started/
    inactive window. Three 'Started' events → three segments.
    Returns laps DataFrame with a 'QSegment' column added.
    """
    laps = session.laps.copy()
    laps["LapTimeSeconds"] = laps["LapTime"].dt.total_seconds()

    try:
        status = session.session_status.copy()
        started = status[status["Status"] == "Started"]["Time"].tolist()
        ends = status[status["Status"].isin(["Inactive", "Finalised", "Ends"])]["Time"].tolist()

        segments: list[dict] = []
        for i, s_time in enumerate(started):
            later_ends = [t for t in ends if t > s_time]
            e_time = later_ends[0] if later_ends else None
            segments.append({"name": f"Q{i + 1}", "start": s_time, "end": e_time})
    except (AttributeError, KeyError, TypeError):
        laps["QSegment"] = "Q1"
        return laps

    def _bucket(t):
        if pd.isna(t):
            return "Unknown"
        for seg in segments:
            if seg["end"] is None or (t >= seg["start"] and t < seg["end"]):
                return seg["name"]
        return "Unknown"

    laps["QSegment"] = laps["LapStartTime"].apply(_bucket)
    return laps


# ---------------------------------------------------------------------------
# Core extraction functions
# ---------------------------------------------------------------------------

def _official_times(year: int, event_name: str) -> pd.DataFrame:
    """The same table from the published times, for seasons whose laps are behind a login. Tyres are not published."""
    import fastf1

    from src.data import jolpica

    try:
        calendar = fastf1.get_event_schedule(year, include_testing=False).set_index("EventName")["RoundNumber"]
        rows = jolpica.qualifying(year).get(int(calendar[event_name]), [])  # names differ between the two sources
    except Exception as exc:
        log.warning("Could not load qualifying for %s %s: %s", year, event_name, exc)
        return pd.DataFrame()
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame({
        "Driver": [r["code"] for r in rows], "GridPos": [r["position"] for r in rows],
        **{f"Q{n}Seconds": pd.array([r[f"q{n}"] for r in rows], dtype="float64") for n in (1, 2, 3)},
        "Q2Compound": "UNKNOWN", "IsMandatoryStart": False, "Q3Delta": np.nan,
    })
    return _add_scores(table)


def extract_quali_df(year: int, event_name: str) -> pd.DataFrame:
    """Load the qualifying session and extract per-driver features.

    Returns a DataFrame with one row per driver:
      Driver, GridPos, Q2Compound, IsMandatoryStart,
      Q1Seconds, Q2Seconds, Q3Seconds, Q3Delta,
      GapToP1, MomentumScore
    """
    from src.data.fetcher import init_cache, load_session
    init_cache()

    try:
        session = load_session(year, event_name, "Q")
        laps = _assign_q_segments(session)
    except Exception as exc:
        log.warning("No qualifying laps for %s %s (%s), using the official times", year, event_name, exc)
        return _official_times(year, event_name)

    # ── Results table: grid positions + official Q1/Q2/Q3 times ────────────
    try:
        results = session.results[["Abbreviation", "Position", "Q1", "Q2", "Q3"]].copy()
        results.columns = ["Driver", "GridPos", "Q1Time", "Q2Time", "Q3Time"]
        results["Q1Seconds"] = results["Q1Time"].dt.total_seconds()
        results["Q2Seconds"] = results["Q2Time"].dt.total_seconds()
        results["Q3Seconds"] = results["Q3Time"].dt.total_seconds()
        results["GridPos"] = results["GridPos"].fillna(len(results)).astype(int)
        results = results.drop(columns=["Q1Time", "Q2Time", "Q3Time"])
    except (AttributeError, KeyError) as exc:
        log.warning("Qualifying results unavailable: %s", exc)
        return pd.DataFrame()

    # ── Q2 compound: which compound did each driver use for their best Q2 lap ──
    # Up to 2021 the top ten had to start the race on this compound.
    q2_laps = laps[laps["QSegment"] == "Q2"].copy()
    q2_laps = q2_laps[q2_laps["IsAccurate"]].dropna(subset=["LapTimeSeconds"])

    q2_compound: dict[str, str] = {}
    for drv, grp in q2_laps.groupby("Driver"):
        if grp.empty:
            continue
        best_row = grp.loc[grp["LapTimeSeconds"].idxmin()]
        q2_compound[str(drv)] = str(best_row.get("Compound", "UNKNOWN"))

    results["Q2Compound"] = results["Driver"].map(q2_compound).fillna("UNKNOWN")
    # The rule tying the top ten to their Q2 tyre was dropped after 2021.
    results["IsMandatoryStart"] = (results["GridPos"] <= 10) & (int(year) <= 2021)

    # ── Q3 pace delta: last flying lap − first flying lap (deg proxy) ────────
    # Filter out installation laps: keep only laps within 15% of the segment best.
    q3_laps = laps[laps["QSegment"] == "Q3"].dropna(subset=["LapTimeSeconds"])
    q3_deltas: dict[str, float] = {}

    if not q3_laps.empty:
        seg_best = q3_laps["LapTimeSeconds"].min()
        flying = q3_laps[q3_laps["LapTimeSeconds"] <= seg_best * 1.15].copy()
        flying = flying.sort_values("LapStartTime")

        for drv, grp in flying.groupby("Driver"):
            if len(grp) < 2:
                continue
            delta = float(grp["LapTimeSeconds"].iloc[-1] - grp["LapTimeSeconds"].iloc[0])
            q3_deltas[str(drv)] = round(delta, 3)

    results["Q3Delta"] = results["Driver"].map(q3_deltas)

    return _add_scores(results)


def _add_scores(results: pd.DataFrame) -> pd.DataFrame:
    """Gap to pole and how much each driver improved over the session."""
    # ── Gap to P1: Q3 if available, else Q2, else Q1 ────────────────────────
    pole_q3 = results.loc[results["GridPos"] == 1, "Q3Seconds"].values
    pole_q2 = results.loc[results["GridPos"] == 1, "Q2Seconds"].values
    pole_q1 = results.loc[results["GridPos"] == 1, "Q1Seconds"].values

    def _gap(row):
        for col, pole_val in [("Q3Seconds", pole_q3), ("Q2Seconds", pole_q2), ("Q1Seconds", pole_q1)]:
            if pd.notna(row[col]) and len(pole_val) > 0 and np.isfinite(pole_val[0]):
                return round(float(row[col]) - float(pole_val[0]), 3)
        return np.nan

    results["GapToP1"] = results.apply(_gap, axis=1)

    # ── Momentum score: consistent improvement across Q1→Q2→Q3 + Q3 run 2 ──
    # Positive = driver improving throughout, negative = dropped off.
    def _momentum(row):
        scores = []
        if pd.notna(row["Q1Seconds"]) and pd.notna(row["Q2Seconds"]):
            scores.append(float(row["Q1Seconds"]) - float(row["Q2Seconds"]))
        if pd.notna(row["Q2Seconds"]) and pd.notna(row["Q3Seconds"]):
            scores.append(float(row["Q2Seconds"]) - float(row["Q3Seconds"]))
        if pd.notna(row.get("Q3Delta")):
            scores.append(-float(row["Q3Delta"]))  # negative delta = improved on run 2
        return round(sum(scores), 3) if scores else np.nan

    results["MomentumScore"] = results.apply(_momentum, axis=1)

    return results.reset_index(drop=True)


def extract_sprint_laps(year: int, event_name: str) -> pd.DataFrame:
    """Load the sprint race session and run the Kalman filter on it.

    Returns the enriched sprint laps DataFrame with KF columns, or empty
    DataFrame if the weekend has no sprint.
    """
    from src.data.fetcher import build_race_laps, init_cache
    from src.data.fetcher import load_session as _load
    from src.models.degradation_kalman import fit_kalman_per_stint
    from src.utils.helpers import ensure_lap_time_seconds

    if not is_sprint_weekend(year, event_name):
        return pd.DataFrame()

    init_cache()
    try:
        session = _load(year, event_name, "S")
    except Exception as exc:
        log.warning("Could not load sprint for %s %s: %s", year, event_name, exc)
        return pd.DataFrame()

    try:
        laps = ensure_lap_time_seconds(build_race_laps(session, year, event_name))
        laps = fit_kalman_per_stint(laps)
        return laps
    except Exception as exc:
        log.warning("Sprint lap processing failed for %s %s: %s", year, event_name, exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Pre-race strategy preview
# ---------------------------------------------------------------------------

def compute_strategy_preview(
    quali_df: pd.DataFrame,
    total_race_laps: int,
    circuit_mult: float = 1.0,
) -> pd.DataFrame:
    """Generate expected pit window + strategy call per driver from qualifying data alone.

    Runs entirely from quali_df — no race data needed.  This is what a strategy
    engineer computes Friday night before the race.

    Returns quali_df with added columns:
      MandatoryCompound  — Q2Compound for top-10, best-case for P11+
      MaxStintLaps       — viable laps on mandatory compound (circuit-adjusted)
      ExpectedPit1       — expected first pit lap (80% of max stint)
      ExpectedPit1Lo/Hi  — ±3 lap uncertainty band
      StrategyPrediction — "1-stop" | "2-stop" | "3-stop"
      UndercutRisk       — True if qualifying gap to car ahead < 0.5s
    """
    if quali_df.empty:
        return quali_df

    df = quali_df.copy().sort_values("GridPos")

    def _max_stint(compound: str) -> int:
        base = COMPOUND_MAX_STINT_LAPS.get(str(compound).upper(), 30)
        return max(5, int(base / max(circuit_mult, 0.5)))

    df["MandatoryCompound"] = df["Q2Compound"].where(df["IsMandatoryStart"], "FREE")
    df["MaxStintLaps"] = df.apply(
        lambda r: _max_stint(r["Q2Compound"] if r["IsMandatoryStart"] else "MEDIUM"),
        axis=1,
    )
    df["ExpectedPit1"] = (df["MaxStintLaps"] * 0.80).astype(int).clip(lower=5)
    df["ExpectedPit1Lo"] = (df["ExpectedPit1"] - 3).clip(lower=1)
    df["ExpectedPit1Hi"] = (df["ExpectedPit1"] + 3).clip(upper=total_race_laps)

    def _strategy(row) -> str:
        laps_after = total_race_laps - int(row["ExpectedPit1"])
        best_remaining = _max_stint("HARD")
        if laps_after <= best_remaining:
            return "1-stop"
        elif laps_after <= best_remaining * 1.8:
            return "2-stop"
        return "3-stop"

    df["StrategyPrediction"] = df.apply(_strategy, axis=1)

    # Undercut risk: gap to car directly ahead < 0.5s in qualifying
    df["GapToCarAhead"] = df["GapToP1"].diff().fillna(df["GapToP1"])
    df["UndercutRisk"] = df["GapToCarAhead"].abs() < 0.5

    return df


# ---------------------------------------------------------------------------
# Sprint calibration
# ---------------------------------------------------------------------------

def compute_sprint_calibration(
    sprint_laps: pd.DataFrame,
    circuit_mult: float = 1.0,
) -> pd.DataFrame:
    """Compare sprint KF deg rates to expected baseline.

    Returns a DataFrame with columns:
      Compound, SprintKFRate, BaselineRate, CalibrationFactor,
      AdjustedMaxStint, Delta_pct
    """
    if sprint_laps.empty or "KF_DegRate" not in sprint_laps.columns:
        return pd.DataFrame()

    records = []
    for compound, grp in sprint_laps.groupby("Compound"):
        sprint_rate = float(grp["KF_DegRate"].median())
        if not np.isfinite(sprint_rate) or sprint_rate <= 0:
            continue
        base_rate = _COMPOUND_BASE_RATE.get(str(compound).upper(), 0.040)
        expected = base_rate * circuit_mult
        factor = sprint_rate / expected if expected > 0 else 1.0
        max_stint = COMPOUND_MAX_STINT_LAPS.get(str(compound).upper(), 30)
        adjusted = max(3, int(max_stint / factor))
        records.append({
            "Compound": compound,
            "SprintKFRate": round(sprint_rate, 4),
            "BaselineRate": round(expected, 4),
            "CalibrationFactor": round(factor, 3),
            "AdjustedMaxStint": adjusted,
            "Delta_pct": round((factor - 1.0) * 100, 1),
        })

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values("Compound")


# ---------------------------------------------------------------------------
# Parquet cache helpers
# ---------------------------------------------------------------------------

def quali_parquet_path(year: int, event_name: str) -> str:
    return os.path.join(PARQUET_DIR, f"{year}_{safe_event_name(event_name)}_quali.parquet")


def sprint_parquet_path(year: int, event_name: str) -> str:
    return os.path.join(PARQUET_DIR, f"{year}_{safe_event_name(event_name)}_sprint.parquet")


def load_quali_df(year: int, event_name: str) -> pd.DataFrame:
    path = quali_parquet_path(year, event_name)
    if os.path.exists(path):
        try:
            return pd.read_parquet(path)
        except Exception as exc:
            log.warning("Failed to read quali parquet %s: %s", path, exc)
    return pd.DataFrame()


def load_sprint_laps(year: int, event_name: str) -> pd.DataFrame:
    path = sprint_parquet_path(year, event_name)
    if os.path.exists(path):
        try:
            return pd.read_parquet(path)
        except Exception as exc:
            log.warning("Failed to read sprint parquet %s: %s", path, exc)
    return pd.DataFrame()


def save_weekend_data(year: int, event_name: str) -> dict[str, bool]:
    """Extract and cache qualifying + sprint data. Called by precache_races.py."""
    os.makedirs(PARQUET_DIR, exist_ok=True)
    results = {"quali": False, "sprint": False}

    # ── Qualifying ───────────────────────────────────────────────────────────
    q_path = quali_parquet_path(year, event_name)
    if not os.path.exists(q_path):
        try:
            q_df = extract_quali_df(year, event_name)
            if not q_df.empty:
                q_df.to_parquet(q_path, index=False, compression="snappy")
                log.info("Saved quali data: %s %s → %s", year, event_name, q_path)
                results["quali"] = True
        except Exception as exc:
            log.warning("Quali save failed for %s %s: %s", year, event_name, exc)
    else:
        results["quali"] = True

    # ── Sprint (sprint weekends only) ────────────────────────────────────────
    s_path = sprint_parquet_path(year, event_name)
    if not os.path.exists(s_path) and is_sprint_weekend(year, event_name):
        try:
            s_df = extract_sprint_laps(year, event_name)
            if not s_df.empty:
                # Convert timedelta columns before writing
                for col in s_df.select_dtypes(include=["timedelta64[ns]"]).columns:
                    s_df[col + "Seconds"] = s_df[col].dt.total_seconds()
                    s_df = s_df.drop(columns=[col])
                s_df.to_parquet(s_path, index=False, compression="snappy")
                log.info("Saved sprint data: %s %s → %s", year, event_name, s_path)
                results["sprint"] = True
        except Exception as exc:
            log.warning("Sprint save failed for %s %s: %s", year, event_name, exc)
    elif os.path.exists(s_path):
        results["sprint"] = True

    return results
