"""What the model is told about the other cars, and when. No network."""

import numpy as np
import pandas as pd
import pytest

from src.data import history
from src.data.field import FIELD_FILL, KNOWN_AFTER_S
from src.data.processor import build_feature_matrix, get_feature_columns, modelling_rows, prepare_X_y

GAPS = {"AAA": 0.0, "BBB": 4.0, "CCC": 12.0, "DDD": 40.0, "EEE": 55.0, "FFF": 70.0}


def _race(n_laps: int = 24, stops: dict | None = None, wet: dict | None = None, safety_car_at: float | None = None) -> pd.DataFrame:
    """Six cars, 90 s a lap. stops: {driver: lap}. wet: {driver: lap from which it is on intermediates}."""
    stops, wet = stops or {}, wet or {}
    rows = []
    for d, (driver, gap) in enumerate(GAPS.items()):
        for lap in range(1, n_laps + 1):
            stop = stops.get(driver)
            after = stop is not None and lap > stop
            crossed = 90.0 * lap + gap + (22.0 if after else 0.0)
            on_inter = lap >= wet.get(driver, 999)
            rows.append({
                "Year": 2026, "EventName": "Test Grand Prix", "Driver": driver, "Team": f"T{d // 2}", "LapNumber": float(lap),
                "Stint": 2.0 if after else 1.0, "Compound": "INTERMEDIATE" if on_inter else "HARD" if after else "MEDIUM",
                "TyreLife": float(lap - stop if after else lap), "TimeSeconds": crossed,
                "LapTimeSeconds": 92.0 if wet and not on_inter else 90.0, "IsAccurate": True, "TotalLaps": n_laps,
                "TrackStatus": "4" if safety_car_at is not None and crossed - 90 < safety_car_at + 300 and crossed > safety_car_at else "1",
                "SafetyCar": 0, "VSC": 0, "Position": float(d + 1), "TrackTemp": 30.0, "GapAhead": 4.0,
                "PitStop": int(lap == stop), "StopsMade": int(stop is not None and lap >= stop),
                "NeedsCompoundChange": int(not after), "LapsUntilPit": float(stop - lap) if stop and lap < stop else np.nan,
                "NextStintCompound": "HARD" if stop and lap < stop else None, "WetRace": bool(wet), "TyreDataOk": True,
            })
    return pd.DataFrame(rows)


def _at(df, driver, lap):
    return df[(df["Driver"] == driver) & (df["LapNumber"] == lap)].iloc[0]


def test_leader_is_not_told_about_a_safety_car_that_comes_after_the_line():
    """It comes out 30 s after the leader finished lap 10, while the last cars are still on lap 10."""
    laps = _race(safety_car_at=930.0)
    laps["SafetyCar"] = laps.groupby("LapNumber")["TrackStatus"].transform(lambda s: int((s == "4").any()))
    assert _at(laps, "AAA", 10)["SafetyCar"] == 1  # the race file marks the lap for everybody
    f = build_feature_matrix(laps)
    leader, last = _at(f, "AAA", 10), _at(f, "FFF", 10)
    assert leader["SafetyCar"] == 0 and leader["NeutralLaps"] == 0 and leader["SinceNeutral"] == FIELD_FILL["SinceNeutral"]
    assert last["SafetyCar"] == 1 and last["NeutralLaps"] == 1
    assert _at(f, "AAA", 11)["NeutralLaps"] == 2  # now it knows, and that it came out during lap 10


@pytest.mark.parametrize("lap", [7, 12, 18])
def test_nothing_changes_when_the_race_is_cut_off_after_the_prediction(lap):
    """The strict version of the rule: drop every line crossing more than 25 s later."""
    laps = _race(stops={"BBB": 7, "CCC": 12, "EEE": 6, "AAA": 15}, wet={"DDD": 11, "EEE": 12, "AAA": 16}, safety_car_at=1000.0)
    cols = get_feature_columns()
    whole = build_feature_matrix(laps)
    for driver in GAPS:
        now = _at(laps, driver, lap)["TimeSeconds"]
        cut = build_feature_matrix(laps[laps["TimeSeconds"] <= now + KNOWN_AFTER_S])
        a, b = (_at(f, driver, lap)[cols].astype(float) for f in (whole, cut))
        pd.testing.assert_series_equal(a, b, check_names=False)


def test_rivals_and_their_stops():
    f = build_feature_matrix(_race(stops={"BBB": 7, "EEE": 6}))
    me = _at(f, "AAA", 8)
    assert me["BehindStops"] == 0 and me["StopsOffCompound"] == 2  # BBB dropped behind CCC
    assert me["ExpectedAge"] == 6.5 and me["StopAgeGap"] == 1.5
    assert me["TeamJustPitted"] == 1 and me["TeamStopsDiff"] == 1
    assert me["PositionsLostIfPit"] == 1  # CCC at 12 s; BBB is now 26 s behind


def test_tyres_of_the_field_in_the_rain():
    f = build_feature_matrix(_race(wet={"BBB": 10, "CCC": 11, "DDD": 11}))
    before, later = _at(f, "AAA", 9), _at(f, "AAA", 13)
    assert before["WetShare"] == 0 and before["OtherTypeGain"] != before["OtherTypeGain"]  # nobody to compare with
    assert later["WetShare"] == pytest.approx(0.5) and later["WetShareChange3"] > 0
    assert later["OtherTypeGain"] == pytest.approx(2 / 91, abs=0.003)  # intermediates are 2 s faster
    assert len(modelling_rows(f)) == len(f)  # laps on intermediates count too
    assert np.isfinite(prepare_X_y(f)[0]).all()


def test_training_files_keep_the_model_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "FOLDER", str(tmp_path))
    laps = _race(stops={"BBB": 7})
    history.add_race(2026, "Test Grand Prix", pd.Timestamp("2026-05-03"), laps)
    history.add_race(2026, "Lost Grand Prix", pd.Timestamp("2026-05-10"), laps.assign(TyreDataOk=False))
    back = history.load_history([2026])
    assert back["EventName"].unique().tolist() == ["Test Grand Prix"]
    direct = build_feature_matrix(laps).sort_values(["Driver", "LapNumber"])
    np.testing.assert_allclose(prepare_X_y(back)[0], prepare_X_y(direct)[0], rtol=1e-5)
    # Files from before a change of the inputs must not be used silently.
    monkeypatch.setattr(history, "get_feature_columns", lambda: [*get_feature_columns(), "SomethingNew"])
    with pytest.raises(ValueError, match="model inputs changed"):
        history.load_history([2026])
