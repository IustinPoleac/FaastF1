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
DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
WET_COMPOUNDS = ["INTERMEDIATE", "WET"]
PIT_LOSS_S = 22.0  # typical time lost to a stop under green, seconds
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


def load_race_session(year: int, event_name: str):
    """A finished Grand Prix from FastF1, or from OpenF1 when FastF1 has no laps.

    Formula 1 closed its timing archive to visitors without an F1TV login on
    15 October 2026, so FastF1 alone no longer returns new races. Both sources
    give the same laps, tyres and stops; tests/test_openf1.py compares them.
    """
    from src.data import openf1

    try:
        session = load_session(year, event_name)
        if len(session.laps) > 100:
            return session
        reason = "no laps"
    except Exception as exc:
        reason = type(exc).__name__
    log.info("FastF1 has no data for %s %s (%s); using OpenF1", year, event_name, reason)
    event = fastf1.get_event(year, event_name)
    return openf1.load_session(year, int(event["RoundNumber"]), pd.Timestamp(event["EventDate"]))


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
    """Add contextual columns to the laps of a single session.

    Pass the UNFILTERED laps; see `_compute_gaps` and `_add_pit_context`.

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
    laps["PositionsLostIfPit"] = _positions_lost_if_pit(laps)
    laps = _add_pit_context(laps)
    laps["TeammateAge"] = _compute_teammate_tyre_age(laps)
    laps["CircuitDegMultiplier"] = CIRCUIT_DEG_MULTIPLIERS.get(event_name, 1.0)
    return laps


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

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
    """Gap in seconds to the cars directly ahead and behind at the finish line.

    Uses ``Time`` (the session clock when the lap was completed), so the gap is
    the real on-track interval. Both values are positive; the leader has no gap
    ahead and the last car has no gap behind (NaN).

    Must be called on the UNFILTERED laps: a neighbour whose lap was dropped
    would otherwise make the gap jump to the next car along. Summing lap times
    instead of reading the clock is not equivalent, because every dropped
    in-lap, out-lap or safety-car lap silently shifts the driver's total.
    """
    na = pd.Series(np.nan, index=laps.index, dtype=float)
    clock = _session_clock_seconds(laps)
    if clock is None or "LapNumber" not in laps.columns:
        return na, na.copy()

    df = pd.DataFrame({"LapNumber": laps["LapNumber"], "Clock": clock}).dropna()
    df = df.sort_values(["LapNumber", "Clock"])
    grp = df.groupby("LapNumber")["Clock"]
    ahead = grp.diff()
    behind = -grp.diff(-1)
    return ahead.reindex(laps.index), behind.reindex(laps.index)


def _session_clock_seconds(laps: pd.DataFrame) -> pd.Series | None:
    """Session time at lap completion in seconds, from raw or cached laps."""
    if "TimeSeconds" in laps.columns:
        return laps["TimeSeconds"].astype(float)
    if "Time" in laps.columns:
        return laps["Time"].dt.total_seconds()
    return None


def _positions_lost_if_pit(laps: pd.DataFrame, pit_loss: float = PIT_LOSS_S) -> pd.Series:
    """How many cars would get past if the driver stopped at the end of this lap."""
    out = pd.Series(np.nan, index=laps.index, dtype=float)
    clock = _session_clock_seconds(laps)
    if clock is None:
        return out
    for _, idx in laps.groupby("LapNumber").groups.items():
        t = clock.loc[idx].dropna().sort_values()
        v = t.to_numpy()
        lost = np.searchsorted(v, v + pit_loss, side="right") - np.arange(len(v)) - 1
        out.loc[t.index] = lost
    return out


def _add_pit_context(laps: pd.DataFrame) -> pd.DataFrame:
    """Label real pit stops and what happens next, from the UNFILTERED laps.

    In-laps are never marked accurate by FastF1, so doing this after filtering
    loses the exact lap of every stop. Pit entries that are not tyre stops are
    excluded: driving in to retire (no later lap), the queue under a red flag
    (track status 5), and passes without a tyre change, such as a drive-through
    penalty or a safety car leading the field through the pit lane.

    Adds: PitStop, LapsUntilPit, NextStintCompound, StopsMade,
          NeedsCompoundChange, FieldPitsLast3.
    """
    laps = laps.sort_values(["Driver", "LapNumber"]).copy()
    pit_col = "PitInTime" if "PitInTime" in laps.columns else "PitInTimeSeconds"
    entered = laps[pit_col].notna() if pit_col in laps.columns else pd.Series(False, index=laps.index)
    red = laps.get("TrackStatus", pd.Series("", index=laps.index)).fillna("").astype(str).str.contains("5")

    grp = laps.groupby("Driver", sort=False)
    has_next = grp["LapNumber"].shift(-1).notna()
    same_tyres = (grp["Compound"].shift(-1) == laps["Compound"]) & (
        grp["TyreLife"].shift(-1) > laps["TyreLife"]
    )
    laps["PitStop"] = (entered & has_next & ~red & ~same_tyres).astype(int)
    laps["StopsMade"] = laps.groupby("Driver", sort=False)["PitStop"].cumsum()

    # Lap number and new compound of the next stop, looking strictly forward.
    pit_lap = laps["LapNumber"].where(laps["PitStop"] == 1)
    next_compound = laps.groupby("Driver", sort=False)["Compound"].shift(-1).where(laps["PitStop"] == 1)
    fut_lap = pit_lap.groupby(laps["Driver"], sort=False).shift(-1)
    fut_cmp = next_compound.groupby(laps["Driver"], sort=False).shift(-1)
    laps["LapsUntilPit"] = (
        fut_lap.groupby(laps["Driver"], sort=False).bfill() - laps["LapNumber"]
    )
    laps["NextStintCompound"] = fut_cmp.groupby(laps["Driver"], sort=False).bfill()

    # Two-compound rule: a driver who has only used one dry compound still owes
    # a stop. Using a wet-weather tyre lifts the obligation.
    dry = {c: (laps["Compound"] == c).groupby(laps["Driver"], sort=False).cummax()
           for c in DRY_COMPOUNDS}
    n_dry = sum(v.astype(int) for v in dry.values())
    wet = laps["Compound"].isin(WET_COMPOUNDS).groupby(laps["Driver"], sort=False).cummax()
    laps["NeedsCompoundChange"] = ((n_dry < 2) & ~wet).astype(int)

    # Share of the field that stopped on this lap or the two before it.
    per_lap = laps.groupby("LapNumber").agg(p=("PitStop", "sum"), n=("Driver", "nunique")).sort_index()
    roll = per_lap["p"].rolling(3, min_periods=1).sum() / per_lap["n"].clip(lower=1)
    laps["FieldPitsLast3"] = laps["LapNumber"].map(roll).astype(float)
    return laps


def is_wet_race(laps: pd.DataFrame, min_share: float = 0.05) -> bool:
    """True when a meaningful share of the race was run on wet-weather tyres.

    A few drops recorded by the weather station used to discard whole dry races.
    """
    if laps.empty or "Compound" not in laps.columns:
        return False
    return bool(laps["Compound"].isin(WET_COMPOUNDS).mean() > min_share)


def has_tyre_data(laps: pd.DataFrame, max_unknown: float = 0.05) -> bool:
    """False when the timing feed lost the tyre information for this race.

    Happens now and then (Miami 2025 has no compound for almost half the laps).
    Such a race can be shown but must not be learned from or scored.
    """
    return bool((~laps["Compound"].isin(DRY_COMPOUNDS + WET_COMPOUNDS)).mean() <= max_unknown)


def build_race_laps(session: fastf1.core.Session, year: int, event_name: str) -> pd.DataFrame:
    """Every lap of one race with context columns, in-laps and SC laps included.

    This is the single source for features and charts. Callers that want only
    representative pace laps filter on ``IsAccurate``.
    """
    laps = session.laps.copy().reset_index(drop=True)
    laps["Year"] = year
    laps["EventName"] = event_name
    laps = enrich_laps(laps, session, event_name)
    try:
        total = int(session.total_laps)
    except Exception:
        total = 0
    laps["TotalLaps"] = max(total, int(laps["LapNumber"].max()))
    laps["WetRace"] = is_wet_race(laps)
    laps["TyreDataOk"] = has_tyre_data(laps)
    return laps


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
    laps = build_race_laps(load_session(2023, "Bahrain Grand Prix"), 2023, "Bahrain Grand Prix")
    print(laps[["Driver", "LapNumber", "Compound", "TyreLife", "GapAhead", "PitStop", "LapsUntilPit"]].head(15))
