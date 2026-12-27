"""How much time a stop costs, per circuit. No network."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data import pit_times
from src.data.fetcher import PIT_LOSS_S


def _race(cost: float, wet: bool = False, neutral_from: int = 99, n_stop: int = 8) -> pd.DataFrame:
    """Twenty cars, 90 s a lap; the first n_stop cars stop on different laps."""
    rows = []
    for car in range(20):
        stop = 8 + car if car < n_stop else None
        clock = car * 2.0
        for lap in range(1, 41):
            # 5 s of the cost fall on the lap into the pits, the rest on the lap out.
            clock += 90 + (5 if lap == stop else cost - 5 if stop and lap == stop + 1 else 0)
            rows.append({"Driver": f"D{car}", "LapNumber": float(lap), "TimeSeconds": clock, "PitStop": int(lap == stop),
                         "TrackStatus": "4" if lap >= neutral_from else "1", "WetRace": wet, "Compound": "HARD"})
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def _folder(tmp_path, monkeypatch):
    monkeypatch.setattr(pit_times, "FOLDER", str(tmp_path))


def test_measures_the_whole_cost_of_a_stop():
    assert pit_times.measure(_race(27.0)) == [27.0] * 8


def test_leaves_out_rain_and_safety_cars():
    assert pit_times.measure(_race(27.0, wet=True)) == []
    assert pit_times.measure(_race(27.0, neutral_from=5)) == []
    damp = _race(27.0)  # a dry race that started on intermediates
    damp.loc[damp["LapNumber"] <= 10, "Compound"] = "INTERMEDIATE"
    assert len(pit_times.measure(damp)) == 5  # the stops of laps 8, 9 and 10 do not count


def test_nearest_year_of_the_same_circuit_counts_most():
    pit_times.remember(2022, "Test Grand Prix", "here", _race(30.0))
    pit_times.remember(2024, "Test Grand Prix", "here", _race(24.0))
    pit_times.remember(2025, "Test Grand Prix", "here", _race(24.0, wet=True))
    pit_times.remember(2025, "Other Grand Prix", "elsewhere", _race(18.0))
    assert pit_times.typical(2025, "Test Grand Prix") == 24.0
    assert pit_times.typical(2022, "Test Grand Prix") == 30.0
    assert pit_times.typical(2025, "Other Grand Prix") == 18.0


def test_unknown_or_hardly_used_circuits_get_the_usual_time():
    pit_times.remember(2025, "Test Grand Prix", "here", _race(30.0, n_stop=4))
    assert pit_times.typical(2025, "Test Grand Prix") == PIT_LOSS_S
    assert pit_times.typical(2027, "New Grand Prix") == PIT_LOSS_S


def test_file_is_plain_json_and_stays_sorted(tmp_path):
    pit_times.remember(2024, "São Paulo Grand Prix", "interlagos", _race(22.0))
    pit_times.remember(2023, "São Paulo Grand Prix", "interlagos", _race(22.0))
    known = json.loads((tmp_path / pit_times.FILE).read_text(encoding="utf-8"))
    assert list(known) == ["2023 São Paulo Grand Prix", "2024 São Paulo Grand Prix"]


def test_a_stop_costs_less_behind_a_safety_car():
    laps = pd.DataFrame({"TrackStatus": ["1", "4", "16", "2"]})
    np.testing.assert_allclose(pit_times.cost_per_lap(laps, 20.0), [20, 13, 13, 20])
