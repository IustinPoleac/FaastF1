"""OpenF1 laps must look like FastF1 laps, whatever holes the feed has. No network."""

import pandas as pd
import pytest

from src.data import openf1
from src.data.fetcher import build_race_laps

START = pd.Timestamp("2026-06-07T13:00:00Z")
LAPS, STOP = 30, 12


def _feed(stint_error: int = 0, split_first_stint: bool = False, lose_lap: int | None = None) -> dict[str, list[dict]]:
    """Four cars. Car 1 changes from medium to hard at the end of lap 12, the others on lap 15."""
    laps, stints, pits = [], [], []
    for car, stop in ((1, STOP), (2, STOP + 3), (3, STOP + 3), (4, STOP + 3)):
        clock = START + pd.Timedelta(seconds=car)
        for lap in range(1, LAPS + 1):
            seconds = 90.0 + (20 if lap in (stop, stop + 1) else 0)
            if lap != lose_lap or car != 1:
                laps.append({"driver_number": car, "lap_number": lap, "date_start": clock.isoformat(),
                             "lap_duration": seconds, "is_pit_out_lap": lap == stop + 1})
            clock += pd.Timedelta(seconds=seconds)
        first_end = 1 if split_first_stint and car == 1 else stop + stint_error
        stints += [
            {"driver_number": car, "stint_number": 1, "lap_start": 1, "lap_end": first_end, "compound": "MEDIUM", "tyre_age_at_start": 3},
            {"driver_number": car, "stint_number": 2, "lap_start": first_end + 1, "lap_end": LAPS, "compound": "HARD", "tyre_age_at_start": 0},
        ]
        pits.append({"driver_number": car, "lap_number": stop, "stop_duration": 2.4})
    at = lambda lap: (START + pd.Timedelta(seconds=90 * (lap - 1) + 30)).isoformat()  # noqa: E731
    return {
        "laps": laps, "stints": stints, "pit": pits,
        "drivers": [{"driver_number": n, "name_acronym": c, "team_name": c, "team_colour": "112233"} for n, c in ((1, "AAA"), (2, "BBB"), (3, "CCC"), (4, "DDD"))],
        "race_control": [
            {"date": at(5), "category": "SafetyCar", "flag": None, "scope": None, "message": "SAFETY CAR DEPLOYED"},
            {"date": at(8), "category": "Flag", "flag": "CLEAR", "scope": "Track", "message": "TRACK CLEAR"},
        ],
        "weather": [{"date": at(1), "track_temperature": 0, "rainfall": 0}, {"date": at(1), "track_temperature": 31.5, "rainfall": 0}],
    }


def _race(monkeypatch, **faults) -> pd.DataFrame:
    feed = _feed(**faults)
    monkeypatch.setattr(openf1, "_get", lambda endpoint, **_: feed[endpoint])
    laps, weather = openf1.load_laps(1)
    return build_race_laps(openf1.OpenF1Session(laps, weather, pd.DataFrame()), 2026, "Test Grand Prix")


@pytest.mark.parametrize("faults", [
    {},
    {"stint_error": -1},          # Canada and Monaco 2026: tyre table one lap early
    {"split_first_stint": True},  # Abu Dhabi 2026: first stint cut after lap 1
])
def test_tyres_change_where_the_car_stopped(monkeypatch, faults):
    if "stint_error" in faults:  # the shift is only trusted when several cars agree
        monkeypatch.setattr(openf1, "_stint_shift", lambda *_: 1)
    laps = _race(monkeypatch, **faults)
    car = laps[laps["Driver"] == "AAA"].set_index("LapNumber")
    assert car.index[car["PitStop"] == 1].tolist() == [STOP]
    assert (car.loc[:STOP, "Compound"] == "MEDIUM").all()
    assert (car.loc[STOP + 1:, "Compound"] == "HARD").all()
    assert car.loc[1, "TyreLife"] == 4 and car.loc[STOP + 1, "TyreLife"] == 1


def test_shift_needs_agreement():
    stints = pd.DataFrame([{"driver_number": d, "stint_number": n, "lap_end": e}
                           for d in range(6) for n, e in ((1, 10 + d), (2, 50))])
    assert openf1._stint_shift(stints, {(d, 11 + d) for d in range(6)}) == 1
    assert openf1._stint_shift(stints, {(d, 10 + d) for d in range(6)}) == 0
    assert openf1._stint_shift(stints, {(0, 11)}) == 0


def test_safety_car_covers_the_right_laps(monkeypatch):
    laps = _race(monkeypatch)
    assert sorted(laps.loc[laps["SafetyCar"] == 1, "LapNumber"].unique()) == [5, 6, 7, 8]
    assert not laps.loc[laps["LapNumber"].between(5, 8), "IsAccurate"].any()


def test_lost_lap_is_filled_but_never_clean(monkeypatch):
    laps = _race(monkeypatch, lose_lap=20)
    lost = laps[(laps["Driver"] == "AAA") & (laps["LapNumber"] == 20)]
    assert len(lost) == 1 and not lost["IsAccurate"].iloc[0]
    assert lost["LapTimeSeconds"].iloc[0] == pytest.approx(90)


def test_dead_temperature_sensor_is_ignored(monkeypatch):
    assert _race(monkeypatch)["TrackTemp"].astype(float).min() == 31.5


@pytest.mark.parametrize("red", [
    [{"category": "Flag", "flag": "RED", "message": "RED FLAG"}],                      # up to 2025
    [{"category": "SessionStatus", "flag": None, "message": "SESSION ABORTED"},        # 2026
     {"category": "Other", "flag": None, "message": "RED FLAG - RACE SUSPENDED"}],
])
def test_tyre_change_under_a_red_flag_is_not_a_stop(monkeypatch, red):
    feed = _feed()
    start = START + pd.Timedelta(seconds=90 * (STOP - 1) + 40)  # during the lap on which car 1 comes in
    at = lambda minutes: (start + pd.Timedelta(minutes=minutes)).isoformat()  # noqa: E731
    feed["race_control"] = [{"date": at(0), "scope": "Track", **m} for m in red] + [
        {"date": at(0.4), "category": "Flag", "flag": "CLEAR", "scope": "Track", "message": "TRACK CLEAR"},
        {"date": at(3), "category": "SessionStatus", "flag": None, "scope": None, "message": "SESSION STARTED"},
    ]
    monkeypatch.setattr(openf1, "_get", lambda endpoint, **_: feed[endpoint])
    laps, weather = openf1.load_laps(1)
    laps = build_race_laps(openf1.OpenF1Session(laps, weather, pd.DataFrame()), 2026, "Test Grand Prix")
    car = laps[laps["Driver"] == "AAA"].set_index("LapNumber")
    assert car["PitStop"].sum() == 0
    assert car.loc[STOP + 1, "Compound"] == "HARD"
    assert not car.loc[STOP:STOP + 1, "IsAccurate"].any()
    assert laps.loc[laps["Driver"] == "BBB", "PitStop"].sum() == 1  # stopped later, under green


def test_slow_laps_to_a_restart_are_not_clean(monkeypatch):
    feed = _feed()
    lap = next(r for r in feed["laps"] if r["driver_number"] == 1 and r["lap_number"] == 25)
    lap["lap_duration"] = 150.0
    monkeypatch.setattr(openf1, "_get", lambda endpoint, **_: feed[endpoint])
    laps, _ = openf1.load_laps(1)
    assert not laps.loc[(laps["Driver"] == "AAA") & (laps["LapNumber"] == 25), "IsAccurate"].iloc[0]
