"""
Data ingestion tasks — FastF1 (lap/telemetry) + Jolpica API (race results).

FastF1 is the primary source for lap-level data.
Jolpica (Ergast-compatible) fills in championship context: grid positions,
final results, points, constructor data, and fastest-lap info that FastF1
doesn't surface cleanly.
"""

import logging
import time
from typing import Optional

import pandas as pd
import requests

log = logging.getLogger(__name__)

JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "FaastF1/1.0 (student research project)"})


# ---------------------------------------------------------------------------
# FastF1 ingestion
# ---------------------------------------------------------------------------

def fetch_fastf1_laps(year: int, gp: str) -> pd.DataFrame:
    """Load the laps of one Grand Prix (FastF1, else OpenF1), normalised for the warehouse."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from src.data.fetcher import build_race_laps, init_cache, load_race_session
    from src.utils.helpers import ensure_lap_time_seconds

    init_cache()
    log.info("Fetching FastF1 laps — %d %s", year, gp)
    session = load_race_session(year, gp)
    # All laps, in-laps included: dbt needs them to see the pit stops.
    laps = ensure_lap_time_seconds(build_race_laps(session, year, gp))

    # Map to warehouse column names (snake_case)
    rename = {
        "Year": "year",
        "EventName": "event_name",
        "Driver": "driver",
        "DriverNumber": "driver_number",
        "Team": "team",
        "LapNumber": "lap_number",
        "LapTimeSeconds": "lap_time_seconds",
        "TyreLife": "tyre_age",
        "PitStop": "pit_stop",
        "Compound": "compound",
        "Position": "position",
        "TrackTemp": "track_temp",
        "AirTemp": "air_temp",
        "SafetyCar": "safety_car",
        "VSC": "vsc",
        "GapAhead": "gap_ahead",
        "GapBehind": "gap_behind",
        "IsAccurate": "is_accurate",
    }
    cols = {k: v for k, v in rename.items() if k in laps.columns}
    out = laps.rename(columns=cols)[list(cols.values())].copy()
    out["year"] = int(year)
    out["event_name"] = str(gp)
    log.info("FastF1: %d laps loaded for %d %s", len(out), year, gp)
    return out


# ---------------------------------------------------------------------------
# Jolpica (Ergast-compatible) ingestion
# ---------------------------------------------------------------------------

def _jolpica_get(path: str, retries: int = 3, backoff: float = 2.0) -> dict:
    url = f"{JOLPICA_BASE}/{path}"
    for attempt in range(retries):
        try:
            resp = _SESSION.get(url, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise
            wait = backoff ** attempt
            log.warning("Jolpica request failed (%s), retrying in %.0fs…", exc, wait)
            time.sleep(wait)
    return {}


def fetch_jolpica_results(year: int, round_num: int) -> pd.DataFrame:
    """Fetch race results from Jolpica for a single round, normalised for the warehouse."""
    log.info("Fetching Jolpica results — %d round %d", year, round_num)
    data = _jolpica_get(f"{year}/{round_num}/results.json")

    try:
        race = data["MRData"]["RaceTable"]["Races"][0]
    except (KeyError, IndexError):
        log.warning("No Jolpica results found for %d round %d", year, round_num)
        return pd.DataFrame()

    rows = []
    for result in race.get("Results", []):
        driver = result.get("Driver", {})
        constructor = result.get("Constructor", {})
        fastest = result.get("FastestLap", {})
        rows.append({
            "year": int(year),
            "round_number": int(round_num),
            "race_name": race.get("raceName"),
            "driver_code": driver.get("code"),
            "driver_name": f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip(),
            "constructor": constructor.get("name"),
            "grid_position": _safe_int(result.get("grid")),
            "finish_position": _safe_int(result.get("position")),
            "points": float(result.get("points", 0)),
            "status": result.get("status"),
            "fastest_lap_rank": _safe_int(fastest.get("rank")),
        })

    df = pd.DataFrame(rows)
    log.info("Jolpica: %d results loaded for %d round %d", len(df), year, round_num)
    return df


def fetch_jolpica_schedule(year: int) -> list[dict]:
    """Return all rounds for a season as a list of {round, raceName, date} dicts."""
    data = _jolpica_get(f"{year}.json")
    races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])
    return [
        {"round": int(r["round"]), "race_name": r["raceName"], "date": r["date"]}
        for r in races
    ]


# ---------------------------------------------------------------------------
# Warehouse loader
# ---------------------------------------------------------------------------

def load_laps_to_warehouse(laps: pd.DataFrame) -> int:
    """Append laps to raw.laps, skipping rows already present (year + event_name + driver + lap_number)."""
    from pipelines.warehouse import get_connection, init_schema

    if laps.empty:
        return 0

    con = get_connection()
    init_schema(con)

    # Dedup: delete existing rows for this year+event before re-inserting
    year = int(laps["year"].iloc[0])
    event = str(laps["event_name"].iloc[0])
    con.execute("DELETE FROM raw.laps WHERE year = ? AND event_name = ?", [year, event])
    con.register("_laps_df", laps)
    # BY NAME matches the DataFrame's columns to the table by name, so columns the
    # FastF1 path doesn't produce (round_number, and the DEFAULTed ingested_at) are
    # filled rather than triggering a column-count mismatch.
    con.execute("INSERT INTO raw.laps BY NAME SELECT * FROM _laps_df")
    con.close()
    log.info("Loaded %d laps → raw.laps (%d %s)", len(laps), year, event)
    return len(laps)


def load_results_to_warehouse(results: pd.DataFrame) -> int:
    """Append race results to raw.race_results."""
    from pipelines.warehouse import get_connection, init_schema

    if results.empty:
        return 0

    con = get_connection()
    init_schema(con)

    year = int(results["year"].iloc[0])
    round_num = int(results["round_number"].iloc[0])
    con.execute(
        "DELETE FROM raw.race_results WHERE year = ? AND round_number = ?",
        [year, round_num],
    )
    con.register("_results_df", results)
    # BY NAME so the DEFAULTed ingested_at column is auto-filled instead of
    # causing a column-count mismatch against the 11-column results frame.
    con.execute("INSERT INTO raw.race_results BY NAME SELECT * FROM _results_df")
    con.close()
    log.info("Loaded %d results → raw.race_results (%d round %d)", len(results), year, round_num)
    return len(results)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_int(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
