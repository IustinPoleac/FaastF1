"""Finding where one car passed another, on a made-up circuit. No network."""

import numpy as np
import pandas as pd
import pytest

from src.data import openf1, overtakes

START = pd.Timestamp("2026-05-03T13:00:00Z")
LENGTH, LAPS = 5000.0, 8
stamp = lambda s: (START + pd.Timedelta(seconds=float(s))).isoformat()  # noqa: E731


def _point(metres):
    """A stadium: two straights of 1500 m joined by two half circles, climbing 20 m on one side."""
    m = np.asarray(metres) % LENGTH
    r = (LENGTH - 3000) / (2 * np.pi)
    turn1, turn2 = (m - 1500) / r, (m - 1500 - np.pi * r - 1500) / r
    x = np.select([m < 1500, m < 1500 + np.pi * r, m < 3000 + np.pi * r], [m, 1500 + r * np.sin(turn1), 3000 + np.pi * r - m], -r * np.sin(turn2))
    y = np.select([m < 1500, m < 1500 + np.pi * r, m < 3000 + np.pi * r], [0 * m, r - r * np.cos(turn1), 2 * r + 0 * m], r + r * np.cos(turn2))
    return x, y, 10 - 10 * np.cos(2 * np.pi * m / LENGTH)


def _feed(at=3000, pit=False, slow=False, swap_back=False, safety_car=False):
    """Car 2 starts 1 s behind car 1 and goes by at `at` metres of lap 4."""
    t = np.arange(0, 90 * LAPS + 5, 0.27)
    lead = LENGTH / 90 * t
    pass_at = 90 * 3 + at / LENGTH * 90
    gap = np.interp(t, [0, pass_at - 10, pass_at + 10, 1e4], [-55, -55, 55, 55])
    if swap_back:
        gap = np.interp(t, [0, pass_at - 3, pass_at, pass_at + 2, pass_at + 5, 1e4], [-25, -25, 12, 12, -25, -25])
    one, two = lead.copy(), lead + gap
    if slow:  # car 1 crawls from the passing point on
        one = np.where(t < pass_at - 1, lead, LENGTH / 90 * (pass_at - 1) + (t - pass_at + 1) * 8)
        two = lead - 55
    others = {n: lead - 400 * n for n in (3, 4, 5)}
    cars = {1: one, 2: two, **others}
    location = [{"date": stamp(a), "driver_number": n, "x": 10 * x, "y": 10 * y, "z": 10 * z}
                for n, d in cars.items() for a, x, y, z in zip(t, *_point(d))]
    laps = []
    for n, d in cars.items():  # a lap starts when the car crosses the line; the grid sits behind it
        line = [np.interp(LENGTH * k, d, t) if d[-1] > LENGTH * k else np.nan for k in range(LAPS + 1)]
        laps += [{"driver_number": n, "lap_number": k + 1, "date_start": stamp(line[k]), "lap_duration": line[k + 1] - line[k],
                  "is_pit_out_lap": pit == "out lap" and n == 1 and k == 4}
                 for k in range(LAPS) if np.isfinite(line[k + 1])]
    events = [{"date": stamp(pass_at + 2), "overtaking_driver_number": 2, "overtaken_driver_number": 1, "position": 1}]
    if swap_back:
        events.append({"date": stamp(pass_at + 6), "overtaking_driver_number": 1, "overtaken_driver_number": 2, "position": 1})
    events.append({"date": stamp(30), "overtaking_driver_number": 3, "overtaken_driver_number": 4, "position": 3})
    control = [{"date": stamp(0), "category": "Flag", "flag": "GREEN", "scope": "Track", "message": "GREEN LIGHT"}]
    if safety_car:
        control += [{"date": stamp(pass_at - 60), "category": "SafetyCar", "flag": None, "scope": None, "message": "SAFETY CAR DEPLOYED"},
                    {"date": stamp(pass_at + 60), "category": "Flag", "flag": "CLEAR", "scope": "Track", "message": "TRACK CLEAR"}]
    return {
        "location": location, "laps": laps, "overtakes": events, "race_control": control,
        "pit": [{"driver_number": 1, "date": stamp(pass_at + 5), "lane_duration": 22.0, "pit_duration": 22.0}] if pit is True else [],
        "drivers": [{"driver_number": n, "name_acronym": c} for n, c in zip(cars, ("AAA", "BBB", "CCC", "DDD", "EEE"))],
    }


def _build(monkeypatch, cut=False, **faults):
    feed = _feed(**faults)
    asked = []

    def get(endpoint, **_):
        if endpoint.startswith("location"):
            asked.append(endpoint)
            if cut:  # the race feed stops after two minutes, qualifying is complete
                return feed["location"] if len(asked) == 2 else [r for r in feed["location"] if r["date"] < stamp(120)]
            return feed["location"] if len(asked) == 1 else []
        return feed[endpoint]

    monkeypatch.setattr(openf1, "_get", get)
    monkeypatch.setattr(openf1, "find_session", lambda *_: {"session_key": 1, "circuit_key": 1})
    x, y, _ = _point(np.array([1500.0, 3000.0]))
    monkeypatch.setattr(overtakes, "published_map", lambda *_: {"rotation": 90, "corners": [["1", x[0], y[0]], ["2", x[1], y[1]]]})
    return overtakes.build(2026, pd.Timestamp("2026-05-03"))


def test_pass_is_found_where_it_happened(monkeypatch):
    data = _build(monkeypatch)
    (at, lap, who, whom, place, held), = data["passes"]
    assert (lap, who, whom, place, held) == (4, "BBB", "AAA", 1, 1)
    assert at == pytest.approx(3000, abs=40)
    assert data["skipped"] == {"start": 1, "swaps": 0}


def test_track_shape_height_and_corners(monkeypatch):
    data = _build(monkeypatch)
    assert data["length"] == pytest.approx(LENGTH, rel=0.01)
    heights = [p[2] for p in data["track"]]
    assert min(heights) == 0 and max(heights) == pytest.approx(20, abs=1)
    assert data["rotation"] == 90
    assert [c[0] for c in data["corners"]] == ["1", "2"]
    assert [c[1] for c in data["corners"]] == pytest.approx([1500, 3000], abs=30)


def test_out_lap_stands_in_for_a_missing_pit_time(monkeypatch):
    data = _build(monkeypatch, at=4500, pit="out lap")
    assert len(_build(monkeypatch, at=4500)["passes"]) == 1
    assert data["passes"] == [] and data["skipped"]["pits"] == 1


@pytest.mark.parametrize("fault, reason", [("pit", "pits"), ("slow", "slow"), ("safety_car", "neutral")])
def test_places_not_won_on_track_do_not_count(monkeypatch, fault, reason):
    data = _build(monkeypatch, **{fault: True})
    assert data["passes"] == [] and data["skipped"][reason] == 1


def test_swap_undone_within_seconds_is_no_pass(monkeypatch):
    data = _build(monkeypatch, swap_back=True)
    assert data["passes"] == [] and data["skipped"]["swaps"] == 2


def test_race_without_positions_still_gets_its_track(monkeypatch):
    data = _build(monkeypatch, cut=True)
    assert data["passes"] == [] and data["covered"] < 0.3
    assert data["length"] == pytest.approx(LENGTH, rel=0.01)
    assert "covered" not in _build(monkeypatch)
