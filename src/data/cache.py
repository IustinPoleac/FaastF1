"""On-disk race cache.

Files live in ``data/parquet/v{SCHEMA_VERSION}/``. Bump SCHEMA_VERSION whenever
a column is added, removed or changes meaning: the old folder is then ignored
and races are rebuilt, so a model can never be fed features from an older
version of the code.
"""

from __future__ import annotations

import logging
import os
import re

import pandas as pd

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
RACE_DIR = os.path.join(DATA_DIR, "parquet", f"v{SCHEMA_VERSION}")
DERIVED = ("kf", "deg", "label", "results")
# Raise the number when the code that computes the table changes. Unlike SCHEMA_VERSION this keeps
# the downloaded laps, which can no longer be fetched again for every season.
REVISION = {"kf": 2, "label": 2}


def safe_event_name(event_name: str) -> str:
    """Keep only characters that cannot escape the cache folder."""
    cleaned = re.sub(r"[^\w \-]", "", str(event_name), flags=re.UNICODE)
    cleaned = cleaned.replace(" ", "_").strip("._-")
    if not cleaned:
        raise ValueError(f"Event name {event_name!r} has no path-safe characters")
    return cleaned


def race_path(year: int, event_name: str, kind: str | None = None) -> str:
    suffix = f"_{kind}{REVISION.get(kind, '')}" if kind else ""
    path = os.path.abspath(os.path.join(RACE_DIR, f"{int(year)}_{safe_event_name(event_name)}{suffix}.parquet"))
    if os.path.commonpath([path, RACE_DIR]) != RACE_DIR:
        raise ValueError(f"Refusing path outside cache dir: {path}")
    return path


def to_storable(df: pd.DataFrame) -> pd.DataFrame:
    """Turn timedelta columns into float seconds; Parquet readers disagree on them."""
    df = df.copy()
    for col in df.select_dtypes(include=["timedelta64[ns]"]).columns:
        df[col + "Seconds"] = df[col].dt.total_seconds()
        df = df.drop(columns=[col])
    return df


def _write(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False, compression="snappy")
    os.replace(tmp, path)  # never leave a half-written file behind


def save_race_laps(year: int, event_name: str, laps: pd.DataFrame) -> pd.DataFrame:
    laps = to_storable(laps)
    try:
        _write(laps, race_path(year, event_name))
    except OSError as exc:  # read-only deployment: the app still works, just slower
        log.warning("Race cache not writable: %s", exc)
    return laps


def save_derived(year: int, event_name: str, kind: str, df: pd.DataFrame) -> None:
    try:
        _write(to_storable(df), race_path(year, event_name, kind))
    except OSError as exc:
        log.warning("Race cache not writable: %s", exc)


def _read(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    try:
        return pd.read_parquet(path)
    except Exception as exc:
        log.warning("Unreadable cache file %s: %s", path, exc)
        return None


def read_race(year: int, event_name: str) -> pd.DataFrame | None:
    return _read(race_path(year, event_name))


def read_derived(year: int, event_name: str) -> dict[str, pd.DataFrame | None]:
    return {kind: _read(race_path(year, event_name, kind)) for kind in DERIVED}
