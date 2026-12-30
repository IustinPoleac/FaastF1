"""Numbers shown on the public site: undercuts, tyre wear, standings, teammates."""

import numpy as np
import pandas as pd
import pytest

from src.data import jolpica
from src.data.analysis import rejoin_behind, stop_battles, tyre_wear
from src.data.season import build_season


def _car(driver: str, start: float, stop: int, pace_old: float, pace_new: float, laps: int = 20) -> pd.DataFrame:
    n = np.arange(1, laps + 1)
    times = np.where(n <= stop, pace_old, pace_new) + np.where(n == stop + 1, 22.0, 0.0)
    return pd.DataFrame({
        "Driver": driver, "LapNumber": n.astype(float), "TimeSeconds": start + np.cumsum(times),
        "PitStop": (n == stop).astype(int), "SafetyCar": 0, "VSC": 0,
    })


def _field(*cars: pd.DataFrame) -> pd.DataFrame:
    laps = pd.concat(cars, ignore_index=True)
    laps["Position"] = laps.groupby("LapNumber")["TimeSeconds"].rank()
    return laps


def test_undercut_that_works():
    laps = _field(_car("LEAD", 0.0, 13, 90, 88), _car("CHASE", 1.5, 10, 90, 88))
    battle, = stop_battles(laps)
    assert battle["kind"] == "undercut" and battle["chaser"] == "CHASE" and battle["place"] == 1
    assert battle["before"] == 1.5 and battle["worked"]
    assert battle["after"] == pytest.approx(3 * 2 - 1.5)


def test_overcut_that_fails():
    laps = _field(_car("LEAD", 0.0, 10, 90, 88), _car("CHASE", 1.5, 12, 90, 88))
    battle, = stop_battles(laps)
    assert battle["kind"] == "overcut" and battle["chaser"] == "CHASE" and not battle["worked"]


def test_stops_under_safety_car_are_not_battles():
    laps = _field(_car("LEAD", 0.0, 13, 90, 88), _car("CHASE", 1.5, 10, 90, 88))
    laps.loc[laps["LapNumber"] == 10, "SafetyCar"] = 1
    assert stop_battles(laps) == []


def test_rejoin_behind():
    lap = pd.DataFrame({"Driver": ["A", "B", "C", "D"], "LapNumber": 5.0, "TimeSeconds": [100.0, 110.0, 121.0, 140.0]})
    out = rejoin_behind(lap)
    assert out["RejoinBehind"].tolist() == ["C", "C", "D", "C"]
    assert out["RejoinGap"].tolist() == pytest.approx([1.0, 11.0, 3.0, 41.0])
    assert out["RejoinPlaces"].tolist() == [2, 1, 1, 0]
    assert rejoin_behind(lap, 18.5)["RejoinPlaces"].tolist() == [1, 1, 0, 0]  # a short pit lane
    # Behind a safety car 18.5 s become 12 s.
    assert rejoin_behind(lap.assign(TrackStatus="4"), 18.5)["RejoinPlaces"].tolist() == [1, 1, 0, 0]
    assert rejoin_behind(lap.assign(TrackStatus="4"), 15.0)["RejoinPlaces"].tolist() == [0, 0, 0, 0]


def test_tyre_wear_adds_the_fuel_effect_back():
    rows = [{"Driver": f"D{d}", "Stint": 1.0, "Compound": "HARD", "LapNumber": float(n), "TyreLife": float(n),
             "LapTimeSeconds": 90 + d * 0.3 + 0.08 * n - 0.055 * n, "IsAccurate": True}
            for d in range(5) for n in range(1, 26)]
    hard = tyre_wear(pd.DataFrame(rows))["HARD"]
    assert hard["loss"] == pytest.approx(0.08, abs=1e-3)
    assert hard["stints"] == 5 and hard["longest"] == 25
    assert dict(map(tuple, hard["curve"]))[20] == pytest.approx(1.6, abs=0.06)


def _result(rnd, code, team, position, points, session="Race", classified=None):
    return {"round": rnd, "session": session, "code": code, "name": code, "team": team, "grid": position,
            "position": position, "classified": classified or str(position), "points": points, "status": "", "fastest_lap": False}


def test_season_countback_sprints_and_team_moves(monkeypatch):
    rows = []
    for rnd in (1, 2, 3, 4):
        partner = "NEW" if rnd == 4 else "OLD"
        rows += [_result(rnd, "ACE", "Red", 2, 18), _result(rnd, partner, "Red", 3, 15)]
    # Level on points with ACE, but with a win.
    rows += [_result(1, "WIN", "Blue", 1, 25), _result(2, "WIN", "Blue", 1, 25), _result(3, "WIN", "Blue", 4, 12), _result(4, "WIN", "Blue", 5, 10)]
    rows.append(_result(4, "NEW", "Red", 1, 8, session="Sprint"))
    monkeypatch.setattr(jolpica, "race_results", lambda _: rows)
    monkeypatch.setattr(jolpica, "qualifying", lambda _: {})
    monkeypatch.setattr(jolpica, "schedule", lambda _: [{"round": n, "name": f"R{n}", "date": f"2026-0{n}-01"} for n in (1, 2, 3, 4)])
    season = build_season(2026)
    assert [(d["code"], d["points"]) for d in season["drivers"]] == [("WIN", 72), ("ACE", 72), ("OLD", 45), ("NEW", 23)]
    assert season["complete"] and season["rounds"][3]["sprint"]
    assert season["drivers"][3]["finishes"] == [None, None, None, 3]
    duel, = season["duels"]  # one shared weekend with NEW is too few to compare
    assert duel["drivers"] == ["ACE", "OLD"] and duel["race"] == [3, 0] and duel["points"] == [54, 45]


def test_names_keep_their_accents():
    assert jolpica.driver_name({"givenName": "Rafael", "familyName": "Camara"}) == "Rafael Câmara"
    assert jolpica.driver_name({"givenName": "Sergio", "familyName": "Pérez"}) == "Sergio Pérez"
