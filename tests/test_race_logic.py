"""Regression tests for the bugs fixed in December 2026."""

import numpy as np
import pandas as pd
import pytest

from src.data.fetcher import _add_pit_context, _compute_gaps, _positions_lost_if_pit
from src.data.processor import build_feature_matrix, get_feature_columns, prepare_X_y
from src.data.standings import compute_final_summary, is_dnf


def _race(n_laps: int = 20) -> pd.DataFrame:
    """Three cars. AAA stops on lap 8, CCC retires in the pits on lap 12."""
    rows = []
    for d, (driver, offset) in enumerate({"AAA": 0.0, "BBB": 3.0, "CCC": 30.0}.items()):
        for lap in range(1, n_laps + 1):
            if driver == "CCC" and lap > 12:
                break
            stopped = driver == "AAA" and lap > 8
            pit_in = (driver == "AAA" and lap == 8) or (driver == "CCC" and lap == 12)
            rows.append({
                "Year": 2025, "EventName": "Test Grand Prix", "Driver": driver, "Team": f"T{d}",
                "LapNumber": float(lap), "Stint": 2.0 if stopped else 1.0,
                "Compound": "HARD" if stopped else "MEDIUM",
                "TyreLife": float(lap - 8 if stopped else lap),
                "LapTimeSeconds": 90.0 + 0.05 * lap + d * 0.1,
                "TimeSeconds": 90.0 * lap + offset + (22.0 if stopped else 0.0),
                "PitInTimeSeconds": 1.0 if pit_in else np.nan,
                "TrackStatus": "1", "Position": float(d + 1), "TrackTemp": 30.0,
                "IsAccurate": not pit_in, "TotalLaps": n_laps, "SafetyCar": 0, "VSC": 0,
                "TeammateAge": np.nan,
            })
    laps = pd.DataFrame(rows)
    laps["GapAhead"], laps["GapBehind"] = _compute_gaps(laps)
    laps["PositionsLostIfPit"] = _positions_lost_if_pit(laps)
    return _add_pit_context(laps)


def _at(df, driver, lap):
    return df[(df["Driver"] == driver) & (df["LapNumber"] == lap)].iloc[0]


def test_gaps_are_real_and_positive():
    laps = _race()
    assert _at(laps, "BBB", 5)["GapAhead"] == pytest.approx(3.0)
    assert _at(laps, "AAA", 5)["GapBehind"] == pytest.approx(3.0)
    assert np.isnan(_at(laps, "AAA", 5)["GapAhead"])
    assert (laps["GapBehind"].dropna() >= 0).all()


def test_positions_lost_counts_cars_inside_the_pit_window():
    laps = _race()
    assert _at(laps, "AAA", 5)["PositionsLostIfPit"] == 1  # BBB at 3 s, CCC at 30 s


def test_stop_is_labelled_on_the_right_lap():
    laps = _race()
    assert _at(laps, "AAA", 8)["PitStop"] == 1
    assert _at(laps, "AAA", 5)["LapsUntilPit"] == 3
    assert _at(laps, "AAA", 5)["NextStintCompound"] == "HARD"


def test_retiring_in_the_pits_is_not_a_stop():
    assert _race().query("Driver == 'CCC'")["PitStop"].sum() == 0


def test_pit_lane_pass_without_new_tyres_is_not_a_stop():
    laps = _race().drop(columns=["PitStop", "LapsUntilPit", "NextStintCompound", "StopsMade"])
    drive_through = (laps["Driver"] == "BBB") & (laps["LapNumber"] == 6)
    laps.loc[drive_through, "PitInTimeSeconds"] = 1.0
    assert _add_pit_context(laps).query("Driver == 'BBB'")["PitStop"].sum() == 0


def test_two_compound_rule_flag():
    laps = _race()
    assert _at(laps, "AAA", 8)["NeedsCompoundChange"] == 1
    assert _at(laps, "AAA", 9)["NeedsCompoundChange"] == 0


def test_features_never_use_the_future():
    """Features on lap 10 must be identical whether or not laps 11+ exist."""
    laps = _race()
    cols = get_feature_columns()
    full = build_feature_matrix(laps).query("LapNumber <= 10")[["Driver", "LapNumber", *cols]]
    cut = build_feature_matrix(laps[laps["LapNumber"] <= 10])[["Driver", "LapNumber", *cols]]
    pd.testing.assert_frame_equal(full.reset_index(drop=True), cut.reset_index(drop=True), check_dtype=False)


def test_same_lap_scores_the_same_alone_or_with_the_field():
    feat = build_feature_matrix(_race())
    alone, _, _ = prepare_X_y(feat[feat["Driver"] == "BBB"])
    field, _, _ = prepare_X_y(feat)
    np.testing.assert_allclose(alone, field[(feat["Driver"] == "BBB").to_numpy()])


def test_kalman_removes_the_fuel_effect():
    """Wear of 0.10 s/lap hidden by 0.055 s/lap of fuel burn must come out near 0.10."""
    from src.models.degradation_kalman import _FUEL_SEC_PER_LAP, fit_kalman_per_stint

    lap = np.arange(1, 31, dtype=float)
    laps = pd.DataFrame({"Driver": "AAA", "Stint": 1, "LapNumber": lap, "TyreLife": lap,
                         "LapTimeSeconds": 90 + 0.10 * lap - _FUEL_SEC_PER_LAP * lap})
    assert fit_kalman_per_stint(laps)["KF_DegRate"].iloc[-1] == pytest.approx(0.10, abs=0.03)


@pytest.mark.parametrize("status,expected", [
    ("Finished", False), ("Lapped", False), ("+1 Lap", False), ("+2 Laps", False),
    ("Retired", True), ("Collision", True), ("Disqualified", True), ("Did not start", True),
])
def test_lapped_cars_did_finish(status, expected):
    assert is_dnf(status) is expected


def test_standings_include_sprints_and_merge_team_changes():
    row = dict(FullName="A Driver", Position=1, GridPosition=1, DNF=0, FastestLap=0, PositionsGained=0)
    df = pd.DataFrame([
        dict(row, Driver="AAA", Constructor="Old", Round=1, Points=25, SessionType="Race"),
        dict(row, Driver="AAA", Constructor="New", Round=2, Points=8, SessionType="Sprint"),
        dict(row, Driver="AAA", Constructor="New", Round=2, Points=25, SessionType="Race"),
    ])
    table = compute_final_summary(df)
    assert len(table) == 1
    assert table.loc[0, "TotalPoints"] == 58
    assert table.loc[0, "Constructor"] == "New"
    assert table.loc[0, "Wins"] == 2


def test_conformal_sets_cover_both_classes():
    from src.models.pitstop import conformal_scores, predict_with_uncertainty

    rng = np.random.default_rng(1)

    class Noisy:
        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    y = (rng.random(8000) < 0.08).astype(int)
    p = np.clip(rng.normal(0.08 + 0.25 * y, 0.12), 0.001, 0.999).reshape(-1, 1)
    scores = conformal_scores(Noisy(), p[:4000], y[:4000])
    sets = predict_with_uncertainty(Noisy(), p[4000:], alpha=0.1, scores=scores)["pred_set"]
    hit = np.array([t in s for t, s in zip(y[4000:], sets)])
    assert hit[y[4000:] == 1].mean() > 0.85
    assert hit[y[4000:] == 0].mean() > 0.85


@pytest.mark.parametrize("p, call", [(0.10, "stay out"), (0.249, "stay out"), (0.25, "stop likely"), (0.499, "stop likely"), (0.5, "box"), (0.9, "box")])
def test_two_calls(p, call):
    from src.config import pit_call

    assert pit_call(p) == call


def test_box_calls_are_scored_apart():
    from src.models.pitstop import score_laps

    # One car stops on lap 6. Laps 3 to 5 are right to call, laps 1 and 2 are too early.
    laps = pd.DataFrame({"Year": 2026, "EventName": "Test", "Driver": "AAA", "Stint": 1.0, "LapNumber": range(1, 7),
                         "LapsUntilPit": [5, 4, 3, 2, 1, np.nan], "PitStop": [0, 0, 0, 0, 0, 1], "WillPitInN": [0, 0, 1, 1, 1, 0]})
    result = score_laps(laps, np.array([0.3, 0.6, 0.3, 0.7, 0.8, 0.1]), 0.25)
    assert result["precision"] == pytest.approx(3 / 5) and result["stops_flagged"] == 1
    assert result["box"] == {"alerts": 3, "precision": pytest.approx(2 / 3), "stops_flagged": 1}
