"""What a pit stop costs at each circuit, measured from the stops made there.

Pit lanes differ a lot: a normal stop costs about 19 s in Monaco and 27 s in Qatar. The measured
stops are kept in ``training/pit_times.json``. The pit model itself does not use them: in tests on
2023 to 2026 its predictions got no better. They only decide where a car would rejoin.

The results were compared with the "Pit stop time loss" that formula1.com prints before each race.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from src.data.fetcher import DRY_COMPOUNDS, PIT_LOSS_S
from src.data.history import FOLDER

FILE = "pit_times.json"
MIN_STOPS = 5
# These two put the most cars in the right place after 2,743 normal stops from 2021 to 2026. Slow
# stops only ever make a stop longer, so a value just under the middle is the more typical one.
QUANTILE = 0.4
YEAR_WEIGHT = 0.5  # each year further away counts half: speed limits and pit exits change
# Everybody else is slow behind a safety car or a virtual one, so a stop costs less.
NEUTRAL_SHARE = 0.65


def _neutral(laps: pd.DataFrame) -> pd.Series:
    if "TrackStatus" not in laps.columns:
        return pd.Series(False, index=laps.index)
    return laps["TrackStatus"].astype(str).str.contains("[4567]")


def measure(laps: pd.DataFrame) -> list[float]:
    """Seconds lost by each normal stop of a dry race.

    A stop costs time on the lap into the pits and on the lap out, so both are compared with what
    the cars that stayed out needed for the same two laps.
    """
    if bool(laps["WetRace"].iloc[0]):  # changing to the right tyre wins time and hides the cost
        return []
    d = laps.sort_values(["Driver", "LapNumber"])
    by = d.groupby("Driver")
    two = by["TimeSeconds"].shift(-1) - by["TimeSeconds"].shift(1)
    whole = (by["LapNumber"].shift(-1) - by["LapNumber"].shift(1)) == 2
    dry = d["Compound"].isin(DRY_COMPOUNDS) & by["Compound"].shift(-1).isin(DRY_COMPOUNDS)
    pit = d["PitStop"] == 1
    near = (by["PitStop"].shift(1) == 1) | (by["PitStop"].shift(-1) == 1)
    slow = _neutral(d)
    normal = whole & dry & ~near & ~slow & (slow.groupby(d["Driver"]).shift(-1) == False)  # noqa: E712
    stayed_out = two[normal & ~pit].groupby(d["LapNumber"]).median()
    cost = two[normal & pit] - d.loc[normal & pit, "LapNumber"].map(stayed_out)
    cost = cost[cost.between(10, 45)]  # beyond that something else happened: damage, a penalty
    return sorted(round(float(c), 1) for c in cost)


def _read() -> dict[str, dict]:
    path = os.path.join(FOLDER, FILE)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def remember(year: int, event: str, circuit: str, laps: pd.DataFrame) -> None:
    """Add or replace the stops of one race."""
    known = _read()
    known[f"{year} {event}"] = {"circuit": circuit, "stops": measure(laps)}
    lines = (f"{json.dumps(k, ensure_ascii=False)}: {json.dumps(v)}" for k, v in sorted(known.items()))
    with open(os.path.join(FOLDER, FILE), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("{\n" + ",\n".join(lines) + "\n}\n")


def typical(year: int, event: str) -> float:
    """Seconds lost by a normal stop at the circuit of this race, around that year."""
    known = _read()
    own = known.get(f"{year} {event}")
    if own is None:
        return PIT_LOSS_S
    stops = sorted((s, YEAR_WEIGHT ** abs(int(k[:4]) - year))
                   for k, v in known.items() if v["circuit"] == own["circuit"] for s in v["stops"])
    if len(stops) < MIN_STOPS:
        return PIT_LOSS_S
    seconds, weight = np.array(stops).T
    reached = np.cumsum(weight)
    return float(seconds[np.searchsorted(reached, QUANTILE * reached[-1])])


def cost_per_lap(laps: pd.DataFrame, seconds: float) -> np.ndarray:
    """The cost of stopping at the end of each lap, less behind a safety car."""
    return np.where(_neutral(laps), seconds * NEUTRAL_SHARE, seconds)
