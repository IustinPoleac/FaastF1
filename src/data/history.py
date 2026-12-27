"""Model inputs of every race, one small file per race in ``training/``.

These files are part of the repository on purpose. The model is retrained before every race on all
races before it, and downloading five seasons first would take hours and depend on archives that can
close: Formula 1 already put part of its own behind a login. A race is about 110 kB, and only new
races add a file.
"""

from __future__ import annotations

import logging
import os

import pandas as pd

from src.data.cache import safe_event_name
from src.data.processor import build_feature_matrix, get_feature_columns

log = logging.getLogger(__name__)

FOLDER = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "training"))
KEYS = ["Year", "EventName", "Date", "WetRace", "Driver", "Stint", "LapNumber", "Compound", "PitStop"]
LABELS = ["LapsUntilPit", "WillPitInN", "NextCompound"]


def _columns() -> list[str]:
    return list(dict.fromkeys([*KEYS, *LABELS, *get_feature_columns()]))


def _path(year: int, event_name: str) -> str:
    return os.path.join(FOLDER, f"{int(year)}_{safe_event_name(event_name)}.parquet")


def add_race(year: int, event_name: str, date: pd.Timestamp, laps: pd.DataFrame) -> None:
    """Write the file of one race. A race without tyre data gets an empty one: there is nothing to learn."""
    features = build_feature_matrix(laps).assign(Date=pd.Timestamp(date))
    if not bool(laps["TyreDataOk"].iloc[0]):
        features = features.iloc[:0]
    features = features[_columns()].copy()
    small = features.select_dtypes("number").columns
    features[small] = features[small].astype("float32")
    os.makedirs(FOLDER, exist_ok=True)
    features.to_parquet(_path(year, event_name), index=False, compression="zstd")


def _usable(path: str) -> bool:
    """False for a missing file and for one written before the inputs changed."""
    import pyarrow.parquet as pq

    return os.path.exists(path) and pq.read_schema(path).names == _columns()


def update_history(years: list[int]) -> None:
    """Add the races of these seasons that have no usable file yet."""
    import fastf1

    from src.data.cache import read_race, save_race_laps
    from src.data.fetcher import build_race_laps, init_cache, load_race_session

    init_cache()
    for year in years:
        for event in fastf1.get_event_schedule(year, include_testing=False).itertuples():
            if event.EventDate > pd.Timestamp.now():
                break
            if _usable(_path(year, event.EventName)):
                continue
            try:
                laps = read_race(year, event.EventName)
                if laps is None:
                    laps = build_race_laps(load_race_session(year, event.EventName), year, event.EventName)
                    laps = save_race_laps(year, event.EventName, laps)
                add_race(year, event.EventName, event.EventDate, laps)
                log.info("Training file: %s %s", year, event.EventName)
            except Exception as exc:  # one unavailable race must not stop a season
                log.warning("No training file for %s %s: %s", year, event.EventName, type(exc).__name__)


def load_history(years: list[int]) -> pd.DataFrame:
    """All races of these seasons in the order they were run."""
    files = sorted(os.listdir(FOLDER)) if os.path.isdir(FOLDER) else []
    paths = [os.path.join(FOLDER, f) for f in files if f.endswith(".parquet") and int(f[:4]) in years]
    stale = [os.path.basename(p) for p in paths if not _usable(p)]
    if stale:
        raise ValueError(f"The model inputs changed since {stale[0]} was written: run update_history() first.")
    races = [r for r in (pd.read_parquet(p) for p in paths) if len(r)]
    if not races:
        return pd.DataFrame(columns=_columns())
    df = pd.concat(races, ignore_index=True)
    df["WetRace"] = df["WetRace"].astype(bool)
    df[["Year", "WillPitInN", "NextCompound", "PitStop"]] = df[["Year", "WillPitInN", "NextCompound", "PitStop"]].astype(int)
    return df.sort_values(["Date", "Driver", "LapNumber"], kind="stable").reset_index(drop=True)
