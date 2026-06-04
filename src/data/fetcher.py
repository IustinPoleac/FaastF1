"""FastF1 session loading with local cache support."""

import logging
import os

import fastf1
import numpy as np
import pandas as pd

from src.config import CIRCUIT_DEG_MULTIPLIERS
from src.utils.helpers import ensure_lap_time_seconds

log = logging.getLogger(__name__)

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
RACES_TO_SKIP: set[str] = set()
_CACHE_INITIALISED: bool = False


def init_cache(cache_dir: str | None = None) -> str:
    """Enable the FastF1 disk cache.

    Idempotent — safe to call multiple times. Was previously a module-level
    side effect on import; now an explicit call so tests / notebooks can
    opt out or point to a different directory.
    """
    global _CACHE_INITIALISED
    target = cache_dir or CACHE_DIR
    if not _CACHE_INITIALISED:
        os.makedirs(target, exist_ok=True)
        fastf1.Cache.enable_cache(target)
        _CACHE_INITIALISED = True
        log.debug("FastF1 cache enabled at %s", target)
    return target


def load_session(year: int, gp: str | int, session_type: str = "R") -> fastf1.core.Session:
    if not _CACHE_INITIALISED:
        init_cache()
    session = fastf1.get_session(year, gp, session_type)
    session.load(telemetry=False, weather=True, messages=True)
    return session


def get_laps(session: fastf1.core.Session) -> pd.DataFrame:
    laps = session.laps.copy()
    laps = laps[laps["IsAccurate"]].reset_index(drop=True)
    return laps


def get_weather(session: fastf1.core.Session) -> pd.DataFrame:
    return session.weather_data.copy()


def get_track_status(session: fastf1.core.Session) -> pd.DataFrame:
    """Return track status over the session.

    Status codes: 1=Clear, 2=Yellow, 4=SafetyCar, 5=Red, 6=VSC, 7=VSCEnding
    """
    try:
        return session.track_status.copy()
    except AttributeError:
        return pd.DataFrame(columns=["Time", "Status"])


def get_pit_stops(session: fastf1.core.Session) -> pd.DataFrame:
    laps = session.laps.copy()
    pit_laps = laps[laps["PitInTime"].notna()][["Driver", "LapNumber", "PitInTime"]].copy()
    pit_laps = pit_laps.rename(columns={"LapNumber": "PitLapNumber"})
    return pit_laps.reset_index(drop=True)


def normalize_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Ensure a consistent schema on any laps DataFrame before enrichment.

    Guarantees LapTimeSeconds exists as a float column so downstream code
    never has to check for LapTime vs LapTimeSeconds.
    """
    return ensure_lap_time_seconds(laps)


def enrich_laps(
    laps: pd.DataFrame,
    session: fastf1.core.Session,
    event_name: str,
) -> pd.DataFrame:
    """Add contextual columns to a laps DataFrame for a single session.

    Adds: TrackTemp, SafetyCar, VSC, GapAhead, GapBehind,
          TeammateAge, CircuitDegMultiplier, LapTimeSeconds.
    """
    laps = normalize_laps(laps)
    weather = get_weather(session)

    laps["TrackTemp"] = _merge_track_temp(laps, weather)

    # Use per-lap TrackStatus from the UNFILTERED session laps (more reliable
    # than merging the track_status timeline — SC laps are often IsAccurate=False
    # and get dropped before this point, so the timeline merge misses them).
    laps["SafetyCar"], laps["VSC"] = _sc_from_lap_track_status(laps, session)

    laps["GapAhead"], laps["GapBehind"] = _compute_gaps(laps)
    laps["TeammateAge"] = _compute_teammate_tyre_age(laps)
    laps["CircuitDegMultiplier"] = CIRCUIT_DEG_MULTIPLIERS.get(event_name, 1.0)
    return laps


def load_multiple_races(years: list[int], exclude_wet: bool = True) -> pd.DataFrame:
    all_laps = []
    for year in years:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, event in schedule.iterrows():
            event_name = event["EventName"]
            if event_name in RACES_TO_SKIP:
                continue
            try:
                session = load_session(year, event_name)
                laps = get_laps(session)
                weather = get_weather(session)

                if exclude_wet and _is_wet_race(weather):
                    log.info("Skipping wet race: %s %s", year, event_name)
                    continue

                laps["Year"] = year
                laps["EventName"] = event_name
                laps = enrich_laps(laps, session, event_name)
                all_laps.append(laps)
                log.info("Loaded: %s %s (%d laps)", year, event_name, len(laps))
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                log.warning("Failed: %s %s — %s", year, event_name, exc)

    return pd.concat(all_laps, ignore_index=True) if all_laps else pd.DataFrame()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_wet_race(weather: pd.DataFrame) -> bool:
    if weather.empty or "Rainfall" not in weather.columns:
        return False
    return weather["Rainfall"].sum() > 0


def _merge_track_temp(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.Series:
    if weather.empty or "TrackTemp" not in weather.columns:
        return pd.Series([None] * len(laps), index=laps.index, dtype=object)
    weather = weather.sort_values("Time").reset_index(drop=True)
    lap_times = laps["LapStartTime"]
    valid = lap_times.notna()
    result = pd.Series([None] * len(laps), index=laps.index, dtype=object)
    if not valid.any():
        return result
    # For each lap with a valid start time, find the nearest weather timestamp
    # via searchsorted (O(n log m) instead of O(n*m)).
    w_times = weather["Time"].values
    lt_vals = lap_times[valid].values
    idxs = weather["Time"].searchsorted(lt_vals, side="left").clip(0, len(w_times) - 1)
    # Also check the preceding index and pick whichever is closer.
    prev_idxs = (idxs - 1).clip(0)
    # FastF1 session times are timedelta64[ns]; view as int64 for arithmetic.
    lt_ns = lt_vals.astype("timedelta64[ns]").view(np.int64)
    w_ns  = w_times.astype("timedelta64[ns]").view(np.int64)
    closer = abs(w_ns[idxs] - lt_ns) > abs(w_ns[prev_idxs] - lt_ns)
    best = idxs.copy()
    best[closer] = prev_idxs[closer]
    result[valid] = weather.loc[best, "TrackTemp"].values
    return result


def _compute_lap_sc_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Parse a TrackStatus column into per-lap SC/VSC max flags.

    Args:
        df: DataFrame with 'LapNumber' and 'TrackStatus' columns.
    Returns:
        DataFrame with columns [LapNumber, _sc, _vsc], one row per lap,
        aggregated by max (1 if ANY driver saw SC/VSC on that lap).
    """
    tmp = df[["LapNumber", "TrackStatus"]].copy()
    tmp["TrackStatus"] = tmp["TrackStatus"].fillna("").astype(str)
    tmp["_sc"]  = tmp["TrackStatus"].str.contains("4").astype(int)
    tmp["_vsc"] = tmp["TrackStatus"].str.contains("6|7").astype(int)
    return tmp.groupby("LapNumber")[["_sc", "_vsc"]].max().reset_index()


def _sc_from_lap_track_status(
    laps: pd.DataFrame, session: fastf1.core.Session
) -> tuple[pd.Series, pd.Series]:
    """Derive SafetyCar / VSC flags from FastF1's per-lap TrackStatus column.

    FastF1 stores a TrackStatus string on every lap (including inaccurate ones).
    "4" in the string → Safety Car active during that lap.
    "6" or "7" in the string → VSC active/ending during that lap.
    We join from the unfiltered session laps so SC laps that were marked
    IsAccurate=False are still captured.
    """
    try:
        all_laps = session.laps[["Driver", "LapNumber", "TrackStatus"]].copy()
    except (AttributeError, KeyError):
        return _merge_track_status(laps, get_track_status(session))

    if "TrackStatus" not in all_laps.columns or all_laps.empty:
        return _merge_track_status(laps, get_track_status(session))

    # Group by LapNumber only (not Driver): if any driver had SC on lap N, the
    # entire field was under SC on that lap. Grouping on (Driver, LapNumber)
    # fails when SC-period laps are all IsAccurate=False and get filtered out
    # before reaching this merge — those lap numbers never appear in `laps` so
    # the driver-keyed flags have nowhere to land.
    lap_flags = _compute_lap_sc_flags(all_laps)
    merged = laps[["LapNumber"]].merge(lap_flags, on="LapNumber", how="left")
    sc  = merged["_sc"].fillna(0).astype(int).values
    vsc = merged["_vsc"].fillna(0).astype(int).values
    return pd.Series(sc, index=laps.index), pd.Series(vsc, index=laps.index)


def _merge_track_status(
    laps: pd.DataFrame, track_status: pd.DataFrame
) -> tuple[pd.Series, pd.Series]:
    """For each lap, check whether a SC or VSC was active.

    Vectorised: uses merge_asof for O(n log n) instead of O(n*m) row iteration.
    Returns two integer Series: (SafetyCar, VSC).
    """
    if track_status.empty:
        na = pd.Series(0, index=laps.index, dtype=int)
        return na, na.copy()

    ts = track_status.sort_values("Time")[["Time", "Status"]].copy()
    ts["Status"] = ts["Status"].astype(str)

    # Mark the status flags we care about.
    ts["_sc"]  = ts["Status"].isin({"4"}).astype(int)
    ts["_vsc"] = ts["Status"].isin({"6", "7"}).astype(int)

    def _status_at(time_col: str) -> pd.DataFrame:
        """merge_asof at a given lap time column; returns df with _sc/_vsc."""
        ref = laps[[time_col]].rename(columns={time_col: "Time"}).copy()
        ref["_orig_idx"] = laps.index
        ref = ref.dropna(subset=["Time"]).sort_values("Time")
        m = pd.merge_asof(ref, ts[["Time", "_sc", "_vsc"]],
                          on="Time", direction="backward")
        return m.set_index("_orig_idx")

    # Check status at lap START and lap END so mid-lap SC deployments are caught.
    at_start = _status_at("LapStartTime")
    sc_start  = at_start["_sc"].reindex(laps.index).fillna(0).astype(int)
    vsc_start = at_start["_vsc"].reindex(laps.index).fillna(0).astype(int)

    lap_end_col = None
    if "LapStartTime" in laps.columns and "LapTimeSeconds" in laps.columns:
        laps = laps.copy()
        laps["_LapEndTime"] = laps["LapStartTime"] + pd.to_timedelta(
            laps["LapTimeSeconds"].fillna(0), unit="s"
        )
        lap_end_col = "_LapEndTime"
    elif "LapStartTime" in laps.columns and "LapTime" in laps.columns:
        laps = laps.copy()
        laps["_LapEndTime"] = laps["LapStartTime"] + laps["LapTime"].fillna(pd.Timedelta(0))
        lap_end_col = "_LapEndTime"

    if lap_end_col:
        at_end = _status_at(lap_end_col)
        sc_end  = at_end["_sc"].reindex(laps.index).fillna(0).astype(int)
        vsc_end = at_end["_vsc"].reindex(laps.index).fillna(0).astype(int)
        sc_series  = sc_start.combine(sc_end, max)
        vsc_series = vsc_start.combine(vsc_end, max)
    else:
        sc_series  = sc_start
        vsc_series = vsc_start

    return sc_series, vsc_series


def _compute_gaps(laps: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Estimate gap ahead/behind using cumulative lap time differences.

    Vectorised: no per-row or per-lap-group Python loops.
    Note: assumes no retirements — gaps will be incorrect if a driver
    leaves the race mid-session.
    """
    if "LapTimeSeconds" not in laps.columns:
        if "LapTime" in laps.columns:
            laps = laps.copy()
            laps["LapTimeSeconds"] = laps["LapTime"].dt.total_seconds()
        else:
            na = pd.Series([float("nan")] * len(laps), index=laps.index)
            return na, na.copy()

    if "Position" not in laps.columns:
        na = pd.Series([float("nan")] * len(laps), index=laps.index)
        return na, na.copy()

    laps = laps.copy()
    laps["CumTime"] = laps.groupby("Driver")["LapTimeSeconds"].cumsum()

    # Sort by lap then position so shift(-1)/shift(1) give adjacent cars.
    valid = laps.dropna(subset=["Position", "CumTime"]).sort_values(
        ["LapNumber", "Position"]
    )
    grp = valid.groupby("LapNumber")["CumTime"]
    # diff()  = current - previous (= gap to car directly ahead)
    # diff(-1)= current - next     (= -(gap from car directly behind))
    valid = valid.copy()
    valid["GapAhead"]  = grp.diff()
    valid["GapBehind"] = grp.diff(-1)

    return (
        valid["GapAhead"].reindex(laps.index),
        valid["GapBehind"].reindex(laps.index),
    )


def _compute_teammate_tyre_age(laps: pd.DataFrame) -> pd.Series:
    """For each lap, return the mean tyre age of all teammates (same team, same lap).

    Fully vectorised: no Python loops over (team, lap) groups.
    For a standard 2-driver team this equals the single teammate's age.
    For 3+ drivers (rare) it returns the mean of all others.
    """
    tyre_col = (
        "TyreLife" if "TyreLife" in laps.columns
        else "TyreAge" if "TyreAge" in laps.columns
        else None
    )
    if tyre_col is None or "Team" not in laps.columns:
        return pd.Series([float("nan")] * len(laps), index=laps.index)

    # team-lap sum and count from all drivers (including self)
    team_sum   = laps.groupby(["Team", "LapNumber"])[tyre_col].transform("sum")
    team_count = laps.groupby(["Team", "LapNumber"])[tyre_col].transform("count")

    # teammate mean = (total - self) / (n_teammates)
    others_sum   = team_sum   - laps[tyre_col].fillna(0)
    others_count = team_count - laps[tyre_col].notna().astype(int)

    teammate_age = others_sum / others_count.replace(0, float("nan"))
    # Solo drivers (no teammates on that lap) → NaN
    teammate_age[team_count <= 1] = float("nan")
    return teammate_age


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    log.info("Loading 2023 Bahrain GP as smoke test…")
    s = load_session(2023, "Bahrain Grand Prix")
    laps = get_laps(s)
    laps["Year"] = 2023
    laps["EventName"] = "Bahrain Grand Prix"
    laps = enrich_laps(laps, s, "Bahrain Grand Prix")
    log.info("Laps: %d", len(laps))
    print(laps[["Driver", "LapNumber", "Compound", "TyreLife", "GapAhead", "SafetyCar", "TeammateAge"]].head(15))
