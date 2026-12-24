"""What was known about the other cars at the moment of each prediction.

A prediction for lap N is made KNOWN_AFTER_S seconds after the car crosses the line: long enough to
see who is behind, and at least half a lap before the earliest stop it can warn about. Cars finish
the same lap up to a minute apart, so "everybody's lap N" would tell the leader things that happen
later. This module therefore replays the race on the clock instead of lap by lap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KNOWN_AFTER_S = 25.0
PIT_LOSS_S = 22.0
GAP_CAP_S = 40.0
RECENT_LAPS = 3
LONG_AGO = 30           # laps since the last safety car: more makes no difference
WET_TYRES = ("INTERMEDIATE", "WET")

# Value used when there is nothing to say yet (first laps, race leader, nobody on wet tyres).
FIELD_FILL: dict[str, float] = {
    # safety car
    "NeutralLaps": 0.0,          # laps the current one has been out; 0 = none out
    "SinceNeutral": LONG_AGO,    # laps since the last one ended
    "NeutralPitShare": 0.0,      # share of the field that already used it to stop
    # everybody else's tyres and stops
    "PitShareLastLap": 0.0,
    "FieldPitsLast3": 0.0,
    "AgeVsField": 0.0,
    "StopsVsField": 0.0,
    "MoreStopsShare": 0.0,
    "AgeRankCompound": 0.5,
    "SameCompoundShare": 1.0,
    "ExpectedAge": 0.0,          # typical age at which others gave up this compound today; 0 = nobody has
    "StopAgeGap": 0.0,
    "StopsOffCompound": 0.0,
    # the cars around this one
    "GapBehind": GAP_CAP_S,
    "PositionsLostIfPit": 0.0,
    "RejoinGap": GAP_CAP_S,      # clear road in front after a stop, in seconds
    "AheadAge": 10.0,
    "AheadStops": 0.0,
    "AheadJustPitted": 0.0,
    "BehindAge": 10.0,
    "BehindStops": 0.0,
    "BehindJustPitted": 0.0,
    "ThreatBehind": 0.0,         # cars on fresh tyres close enough behind to undercut
    "TeammateAge": 10.0,
    "TeamJustPitted": 0.0,
    "TeamStopsDiff": 0.0,
    # pace against the field, and slicks against wet tyres
    "PaceNorm": 0.0,
    "FieldSlow": 0.0,            # field pace against the best it has been today
    "FieldTrend3": 0.0,          # and against three laps ago
    "WetShare": 0.0,             # share of the field on intermediates or wets
    "WetShareChange3": 0.0,
    "SameTypeShare": 1.0,
    "OtherTypeGain": 0.0,        # how much faster the other kind of tyre is; 0 = cannot tell
}


def _num(d: pd.DataFrame, name: str, default: float) -> np.ndarray:
    return pd.to_numeric(d[name], errors="coerce").to_numpy(float) if name in d else np.full(len(d), default)


def _median(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else np.nan


def _one_race(d: pd.DataFrame) -> pd.DataFrame:
    n = len(d)
    out = {name: np.full(n, np.nan) for name in FIELD_FILL}
    clock = _num(d, "TimeSeconds", np.nan)
    car, codes = pd.factorize(d["Driver"])
    m = len(codes)
    team = np.zeros(m, int)
    team[car] = pd.factorize(d["Team"])[0] if "Team" in d else np.arange(n) % m
    lap, age = _num(d, "LapNumber", 0), _num(d, "TyreAge", 1)
    stops, pit = _num(d, "StopsMade", 0), _num(d, "PitStop", 0) == 1
    tyre = pd.factorize(d["Compound"])[0]
    wet = d["Compound"].isin(WET_TYRES).to_numpy()
    neutral = (_num(d, "SafetyCar", 0) == 1) | (_num(d, "VSC", 0) == 1)
    lap_s = _num(d, "LapTimeSeconds", np.nan)
    accurate = d["IsAccurate"].fillna(False).to_numpy(bool) if "IsAccurate" in d else np.ones(n, bool)
    fresh_out = d.groupby("Driver", sort=False)["StopsMade"].diff().fillna(0).to_numpy() > 0
    usual = np.where(pit | fresh_out, np.nan, lap_s)      # laps that say something about the track
    clean = np.where(accurate, lap_s, np.nan)

    # The latest completed lap of every car, as far as it is known.
    seen = np.zeros(m, bool)
    s_lap, s_clock, s_age, s_stops = (np.full(m, np.nan) for _ in range(4))
    s_usual, s_clean = np.full(m, np.nan), np.full(m, np.nan)
    s_tyre, s_wet, s_last_pit = np.full(m, -1), np.zeros(m, bool), np.full(m, -99.0)
    given_up: dict[int, list[float]] = {}                 # compound -> tyre ages at the stops so far
    pits: list[tuple[float, int]] = []                    # (clock, car)
    neutral_on: dict[int, bool] = {}                      # lap -> somebody met a safety car on it
    pace: list[tuple[float, float, float]] = []           # (clock, field pace, share on wet tyres)

    order = np.argsort(clock, kind="stable")
    order = order[np.isfinite(clock[order])]
    k = 0
    for i in order:
        now, c, me = clock[i], lap[i], car[i]
        while k < len(order) and clock[order[k]] <= now + KNOWN_AFTER_S:
            j = order[k]
            x = car[j]
            seen[x], s_lap[x], s_clock[x], s_age[x], s_stops[x] = True, lap[j], clock[j], age[j], stops[j]
            s_tyre[x], s_wet[x], s_usual[x], s_clean[x] = tyre[j], wet[j], usual[j], clean[j]
            if pit[j]:
                s_last_pit[x] = lap[j]
                given_up.setdefault(tyre[j], []).append(age[j])
                pits.append((clock[j], x))
            neutral_on[int(lap[j])] = neutral_on.get(int(lap[j]), False) or bool(neutral[j])
            k += 1

        field_pace = _median(s_usual[seen])
        one_lap = field_pace if np.isfinite(field_pace) else 90.0
        running = seen & (s_clock > now - 2.5 * one_lap)  # a car that stopped sending laps is out
        others = running.copy()
        others[me] = False
        size = max(int(running.sum()), 1)

        def pitted_within(seconds: float) -> float:
            return len({x for t, x in pits if t > now - seconds}) / size

        # Safety car. Whether it is out now is only what this driver met by the line.
        behind_it, x = 0, int(c)
        while x > 0 and (neutral[i] if x == int(c) else neutral_on.get(x, False)):
            behind_it, x = behind_it + 1, x - 1
        since, x = 0, int(c)
        while not behind_it and x > 0 and since < LONG_AGO and not neutral_on.get(x, False):
            since, x = since + 1, x - 1
        out["NeutralLaps"][i] = behind_it
        out["SinceNeutral"][i] = 0 if behind_it else since if x > 0 else LONG_AGO
        out["NeutralPitShare"][i] = pitted_within(behind_it * one_lap + KNOWN_AFTER_S) if behind_it else 0

        out["PitShareLastLap"][i] = pitted_within(0.7 * one_lap)
        out["FieldPitsLast3"][i] = pitted_within((RECENT_LAPS - 0.3) * one_lap)
        out["AgeVsField"][i] = age[i] - np.median(s_age[running]) if running.any() else np.nan
        out["StopsVsField"][i] = stops[i] - s_stops[running].mean() if running.any() else np.nan
        out["MoreStopsShare"][i] = (s_stops[running] > stops[i]).sum() / size
        same = running & (s_tyre == tyre[i])
        out["AgeRankCompound"][i] = (s_age[same] <= age[i]).sum() / max(int(same.sum()), 1)
        out["SameCompoundShare"][i] = same.sum() / size
        ages = given_up.get(tyre[i], [])
        out["StopsOffCompound"][i] = len(ages)
        if ages:
            out["ExpectedAge"][i] = np.median(ages)
            out["StopAgeGap"][i] = age[i] - np.median(ages)

        rivals = others & (s_lap == c)
        ahead, behind = rivals & (s_clock <= now), rivals & (s_clock > now)
        if ahead.any():
            x = np.flatnonzero(ahead)[np.argmax(s_clock[ahead])]
            out["AheadAge"][i], out["AheadStops"][i] = s_age[x], s_stops[x] - stops[i]
            out["AheadJustPitted"][i] = s_last_pit[x] >= c - 1
        if behind.any():
            x = np.flatnonzero(behind)[np.argmin(s_clock[behind])]
            out["GapBehind"][i] = min(s_clock[x] - now, GAP_CAP_S)
            out["BehindAge"][i], out["BehindStops"][i] = s_age[x], s_stops[x] - stops[i]
            out["BehindJustPitted"][i] = s_last_pit[x] >= c - 1
        out["PositionsLostIfPit"][i] = (behind & (s_clock <= now + PIT_LOSS_S)).sum()
        out["ThreatBehind"][i] = (behind & (s_last_pit >= c - RECENT_LAPS + 1)).sum()
        traffic = others & (s_clock > now) & (s_clock < now + PIT_LOSS_S)
        out["RejoinGap"][i] = min(now + PIT_LOSS_S - s_clock[traffic].max(), GAP_CAP_S) if traffic.any() else GAP_CAP_S
        mates = others & (team == team[me])
        if mates.any():
            out["TeammateAge"][i] = s_age[mates].mean()
            out["TeamJustPitted"][i] = (s_last_pit[mates] >= s_lap[mates] - RECENT_LAPS + 1).any()
            out["TeamStopsDiff"][i] = s_stops[mates].mean() - stops[i]

        out["PaceNorm"][i] = np.clip(clean[i] - _median(s_clean[running]), -5, 5)
        share = float(s_wet[running].mean()) if running.any() else 0.0
        if np.isfinite(field_pace):
            pace.append((now, field_pace, share))
        out["WetShare"][i] = share
        out["SameTypeShare"][i] = share if wet[i] else 1 - share
        if pace:
            earlier = next((p for p in reversed(pace) if p[0] <= now - (RECENT_LAPS - 0.1) * one_lap), pace[0])
            out["FieldSlow"][i] = one_lap / min(p[1] for p in pace) - 1
            out["FieldTrend3"][i] = one_lap / earlier[1] - 1
            out["WetShareChange3"][i] = share - earlier[2]
        on_wet, on_slick = _median(s_usual[running & s_wet]), _median(s_usual[running & ~s_wet])
        if np.isfinite(on_wet) and np.isfinite(on_slick):
            gain = (on_wet - on_slick) / one_lap
            out["OtherTypeGain"][i] = gain if wet[i] else -gain
    return pd.DataFrame(out, index=d.index)


def add_field_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add (or replace) every column of FIELD_FILL. Unknown values stay NaN; see processor.FEATURE_FILL."""
    keys = [k for k in ("Year", "EventName") if k in df.columns]
    races = df.groupby(keys, sort=False) if keys else [(None, df)]
    new = pd.concat([_one_race(d) for _, d in races])
    return df.drop(columns=[c for c in FIELD_FILL if c in df.columns]).join(new)
