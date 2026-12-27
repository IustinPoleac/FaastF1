"""One race as the website reads it: the replay, the charts below it and one line for the index."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import PIT_BOX_THRESHOLD, PIT_DECISION_THRESHOLD
from src.data.analysis import rejoin_behind, stop_battles, tyre_wear
from src.data.processor import get_feature_columns, modelling_rows, prepare_X_y
from src.data.races import RaceFrames
from src.models.pitstop import StrategyModel, get_shap_values, stop_recall

# Features that say the same thing to a reader are explained as one reason.
REASONS: dict[str, list[str]] = {
    "tyre age": ["TyreAge", "AgeVsField", "AgeRankCompound"],
    "tyre compound": ["Compound_SOFT", "Compound_MEDIUM", "Compound_HARD", "Compound_INTERMEDIATE", "Compound_WET", "SameCompoundShare"],
    "pace loss": ["LapTimeDelta", "DegRate", "KF_DegRate", "KF_Residual", "KF_DegCliff", "PaceNorm", "PaceNormChange", "OwnTrend"],
    "laps left": ["LapNumber", "LapsRemaining", "RaceProgress"],
    "stops made so far": ["StopsMade", "StintPosition", "StopsVsField", "MoreStopsShare"],
    "the two-compound rule": ["NeedsCompoundChange"],
    "when others gave up this tyre": ["ExpectedAge", "StopAgeGap", "StopsOffCompound"],
    "rivals stopping": ["FieldPitsLast3", "PitShareLastLap", "AheadAge", "AheadStops", "AheadJustPitted", "BehindAge", "BehindStops",
                        "BehindJustPitted", "ThreatBehind", "TeammateAge", "TeamJustPitted", "TeamStopsDiff"],
    "traffic around the car": ["GapAhead", "GapAheadChange", "GapBehind", "PositionsLostIfPit", "RejoinGap", "UndercutOpportunity"],
    "safety car": ["SafetyCar", "VSC", "NeutralLaps", "SinceNeutral", "NeutralPitShare"],
    "changing weather": ["WetShare", "WetShareChange3", "SameTypeShare", "OtherTypeGain", "FieldSlow", "FieldTrend3"],
    "track position": ["Position", "PositionChange3"],
    "track temperature": ["TrackTemp"],
}
MAX_GAP_S = 180  # seconds; anything larger is a car that sat in the garage
NEAR_S = 10  # a car further ahead than this does not hold you up after a stop
COMPOUND_CODE = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}
NO_TEAM_COLOR = "#8a939b"


def _num(value, digits: int | None = None):
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits) if digits else int(round(float(value)))


def by_reason(model: StrategyModel, X: np.ndarray) -> np.ndarray:
    """How much each group of facts in REASONS moved the pit chance, one row per lap."""
    shap, cols = get_shap_values(model.pit, X), get_feature_columns()
    return np.column_stack([shap[:, [cols.index(c) for c in group]].sum(axis=1) for group in REASONS.values()])


@dataclass
class Predictions:
    """What the model said after each lap. Laps nobody predicts, like the last ones, are not `used`."""

    used: np.ndarray
    chance: np.ndarray
    mix: np.ndarray
    reasons: np.ndarray

    @classmethod
    def of(cls, laps: pd.DataFrame, model: StrategyModel | None) -> Predictions:
        n = len(laps)
        if model is None:
            return cls(np.zeros(n, bool), np.zeros(n), np.zeros((n, 3)), np.zeros((n, len(REASONS))))
        X, _, _ = prepare_X_y(laps)
        used = laps.index.isin(modelling_rows(laps).index)
        return cls(used, model.pit.predict_proba(X)[:, 1], model.compound.predict_proba(X), by_reason(model, X))


def _lap_facts(race: RaceFrames, laps: pd.DataFrame, pit_time: float) -> pd.DataFrame:
    """Times, tyre wear and the place after a stop, row for row with `laps`."""
    raw = race.all_laps.join(rejoin_behind(race.all_laps, pit_time))
    raw = raw.merge(race.kf[["Driver", "LapNumber", "KF_DegRate"]], on=["Driver", "LapNumber"], how="left")
    return laps[["Driver", "LapNumber"]].merge(raw, on=["Driver", "LapNumber"], how="left")


def _stint_plan(d: pd.DataFrame) -> list[list]:
    """[[compound, laps], ...] in the order used, changes under a red flag included."""
    changed = (d["Compound"] != d["Compound"].shift()) | (d["TyreAge"].diff() <= 0)
    fitted = changed.cumsum()
    return [[COMPOUND_CODE.get(g["Compound"].iloc[-1], "?"), int(len(g))] for _, g in d.groupby(fitted)]


def _top_reasons(row: np.ndarray) -> list[list[int]]:
    """The three strongest reasons as [number in REASONS, push in tenths]."""
    return [[int(g), int(round(row[g] * 10))] for g in np.argsort(-np.abs(row))[:3]]


def _who(code: str, d: pd.DataFrame, info: dict, paint: str, colors: dict[str, str]) -> dict:
    """Name, team and result. `colors` remembers the first valid colour of every team this season."""
    team = info.get("team") or str(d["Team"].dropna().iloc[-1])
    if re.fullmatch(r"[0-9A-Fa-f]{6}", paint):
        colors.setdefault(team, f"#{paint.lower()}")
    return {
        "code": code,
        "name": info.get("name", code),
        "team": team,
        "color": colors.get(team, NO_TEAM_COLOR),
        "grid": info.get("grid"),
        "finish": info.get("position"),
        "classified": info.get("classified", ""),
        "status": info.get("status", ""),
    }


def _replay(d: pd.DataFrame, facts: pd.DataFrame, said: Predictions, wet: bool, place: dict[str, int]) -> dict:
    """Everything the replay shows about one car, one value per lap."""
    rows = [(i, said.used[i]) for i in d.index]
    return {
        "lap": d["LapNumber"].astype(int).tolist(),
        "pos": [_num(v) for v in d["Position"]],
        # A car many laps down has no meaningful gap to the one "ahead".
        "gap": [_num(v, 1) if v < MAX_GAP_S else None for v in d["GapAhead"].where(d["Position"] != 1)],
        "tyre": "".join(d["Compound"].map(COMPOUND_CODE).fillna("?")),
        "age": d["TyreAge"].astype(int).tolist(),
        "chance": [_num(said.chance[i] * 100) if use else None for i, use in rows],
        "mix": [[_num(v * 100) for v in said.mix[i]] if use and not wet else None for i, use in rows],
        "drop": [_num(v) for v in facts["RejoinPlaces"]],
        "behind": [[place[c], _num(g, 1)] if isinstance(c, str) and g < NEAR_S else None
                   for c, g in zip(facts["RejoinBehind"], facts["RejoinGap"])],
        "why": [_top_reasons(said.reasons[i]) if use else None for i, use in rows],
        "stops": d.loc[d["PitStop"] == 1, "LapNumber"].astype(int).tolist(),
        "plan": _stint_plan(d),
    }


def _charts(code: str, facts: pd.DataFrame, start: float) -> dict:
    """Lap times and tyre wear of one car, for the charts below the replay."""
    return {
        "code": code,
        "time": [_num(v, 3) for v in facts["LapTimeSeconds"]],
        "clean": "".join("1" if v else "0" for v in facts["IsAccurate"].fillna(False).astype(bool)),
        "clock": [_num(v - start, 1) for v in facts["TimeSeconds"]],
        "wear": [_num(v * 1000) for v in facts["KF_DegRate"]],
    }


def _summary(race: RaceFrames, laps: pd.DataFrame, said: Predictions, meta: dict, drivers: list[dict]) -> dict:
    """The race in the list of races: result, stops and how the model did."""
    winner = drivers[0] if drivers else None
    finished = [len(d["stops"]) for d in drivers if d["classified"].isdigit()]
    neutral = race.all_laps.groupby("LapNumber")[["SafetyCar", "VSC"]].max().max(axis=1) == 1
    flagged = stops = boxed = None
    if meta["scored"]:
        rows = modelling_rows(laps)
        flagged, stops = stop_recall(rows, said.chance[rows.index], PIT_DECISION_THRESHOLD)
        boxed, _ = stop_recall(rows, said.chance[rows.index], PIT_BOX_THRESHOLD)
    return {
        **meta,
        "laps": int(race.all_laps["LapNumber"].max()),  # run, not planned: rain cut some races short
        "winner": winner["name"] if winner and winner["finish"] == 1 else None,
        "winnerPlan": winner["plan"] if winner and meta["tyreData"] else None,
        "stops": int(race.all_laps["PitStop"].sum()),
        "perCar": round(float(np.mean(finished)), 1) if finished else None,
        "neutral": int(neutral.sum()),
        "flagged": flagged,
        "boxed": boxed,
        "scoredStops": stops,
    }


def _race_facts(race: RaceFrames, weekend: dict, usable: bool) -> dict:
    """Track temperature, fastest lap, tyre wear, undercuts and the other sessions of the weekend."""
    temps = race.all_laps["TrackTemp"].dropna().astype(float)
    best = race.pace_laps.dropna(subset=["LapTimeSeconds"]).nsmallest(1, "LapTimeSeconds")
    fastest = [{"code": r.Driver, "lap": int(r.LapNumber), "time": _num(r.LapTimeSeconds, 3)} for r in best.itertuples()]
    return {
        "temp": [_num(temps.min()), _num(temps.max())] if len(temps) else None,
        "best": fastest[0] if fastest else None,
        "wear": tyre_wear(race.all_laps) if usable else {},
        "battles": stop_battles(race.all_laps) if usable else [],
        "quali": weekend["quali"],
        "sprint": weekend["sprint"],
    }


def export_race(race: RaceFrames, model: StrategyModel | None, meta: dict, weekend: dict, colors: dict) -> tuple[dict, dict, dict]:
    """(replay file, detail file for the charts below it, one-line summary for the index)."""
    laps = race.features.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    said = Predictions.of(laps, model if meta["scored"] else None)
    facts = _lap_facts(race, laps, meta["pitTime"])
    start = facts["LapStartTimeSeconds"].min()
    official = weekend["results"]
    paint = race.results.set_index("Driver")["TeamColor"].to_dict() if not race.results.empty else {}
    order = sorted(laps["Driver"].unique(), key=lambda c: official[c]["position"] if c in official else 99)
    place = {code: i for i, code in enumerate(order)}

    drivers, charts = [], []
    for code in order:
        d = laps[laps["Driver"] == code]
        drivers.append({**_who(code, d, official.get(code, {}), str(paint.get(code) or ""), colors),
                        **_replay(d, facts.loc[d.index], said, meta["wet"], place)})
        charts.append(_charts(code, facts.loc[d.index], start))

    summary = _summary(race, laps, said, meta, drivers)
    flags = race.all_laps.groupby("LapNumber")[["SafetyCar", "VSC"]].max()
    full = {
        **summary,
        "sc": flags.index[flags["SafetyCar"] == 1].astype(int).tolist(),
        "vsc": flags.index[flags["VSC"] == 1].astype(int).tolist(),
        "reasons": list(REASONS),
        "drivers": drivers,
    }
    return full, {**_race_facts(race, weekend, meta["tyreData"] and not meta["wet"]), "drivers": charts}, summary
