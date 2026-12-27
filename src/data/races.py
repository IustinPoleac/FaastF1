"""Load one race with everything derived from it, using the disk cache."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data.cache import read_derived, read_race, save_derived, save_race_laps
from src.data.fetcher import build_race_laps, load_race_session
from src.data.processor import build_feature_matrix
from src.models.degradation_kalman import fit_kalman_per_stint

_RESULT_COLUMNS = [
    "Abbreviation", "FullName", "TeamName", "TeamColor", "GridPosition",
    "Position", "ClassifiedPosition", "Status", "Points",
]


@dataclass(frozen=True)
class RaceFrames:
    all_laps: pd.DataFrame   # every lap, in-laps and SC laps included
    kf: pd.DataFrame
    features: pd.DataFrame   # one row per lap, with what happened next
    results: pd.DataFrame    # official classification; empty if unavailable
    source: str              # "cache" or "live"

    @property
    def pace_laps(self) -> pd.DataFrame:
        """Representative laps only, for pace and tyre-wear charts."""
        return self.all_laps[self.all_laps["IsAccurate"].astype(bool)].reset_index(drop=True)


def load_race(year: int, event_name: str) -> RaceFrames:
    laps = read_race(year, event_name)
    cached = read_derived(year, event_name) if laps is not None else {}
    source = "cache"
    if laps is None:
        source = "live"
        session = load_race_session(year, event_name)
        laps = save_race_laps(year, event_name, build_race_laps(session, year, event_name))
        official = session.results
        cached["results"] = (
            official[[c for c in _RESULT_COLUMNS if c in official.columns]]
            .rename(columns={"Abbreviation": "Driver", "TeamName": "Team"})
            .reset_index(drop=True)
        )
        save_derived(year, event_name, "results", cached["results"])

    def get(kind: str, build):
        frame = cached.get(kind)
        if frame is None:
            frame = build()
            save_derived(year, event_name, kind, frame)
        return frame

    kf = get("kf", lambda: fit_kalman_per_stint(laps))
    features = get("features", lambda: build_feature_matrix(laps))
    results = cached.get("results")
    return RaceFrames(laps, kf, features, pd.DataFrame() if results is None else results, source)
