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


class _Laps:
    """One race as arrays, one entry per car and lap."""

    def __init__(self, d: pd.DataFrame) -> None:
        n = len(d)
        self.clock = _num(d, "TimeSeconds", np.nan)
        self.car, codes = pd.factorize(d["Driver"])
        self.cars = len(codes)
        self.team = np.zeros(self.cars, int)
        self.team[self.car] = pd.factorize(d["Team"])[0] if "Team" in d else np.arange(n) % self.cars
        self.lap, self.age = _num(d, "LapNumber", 0), _num(d, "TyreAge", 1)
        self.stops, self.pit = _num(d, "StopsMade", 0), _num(d, "PitStop", 0) == 1
        self.tyre = pd.factorize(d["Compound"])[0]
        self.wet = d["Compound"].isin(WET_TYRES).to_numpy()
        self.neutral = (_num(d, "SafetyCar", 0) == 1) | (_num(d, "VSC", 0) == 1)
        lap_s = _num(d, "LapTimeSeconds", np.nan)
        accurate = d["IsAccurate"].fillna(False).to_numpy(bool) if "IsAccurate" in d else np.ones(n, bool)
        fresh_out = d.groupby("Driver", sort=False)["StopsMade"].diff().fillna(0).to_numpy() > 0
        self.usual = np.where(self.pit | fresh_out, np.nan, lap_s)  # laps that say something about the track
        self.clean = np.where(accurate, lap_s, np.nan)
        order = np.argsort(self.clock, kind="stable")
        self.order = order[np.isfinite(self.clock[order])]


class _Replay:
    """The race on the clock: the latest completed lap of every car, as far as it is known."""

    def __init__(self, laps: _Laps) -> None:
        self.laps, m = laps, laps.cars
        self.seen = np.zeros(m, bool)
        self.lap, self.clock, self.age, self.stops, self.usual, self.clean = (np.full(m, np.nan) for _ in range(6))
        self.tyre, self.wet, self.last_pit = np.full(m, -1), np.zeros(m, bool), np.full(m, -99.0)
        self.given_up: dict[int, list[float]] = {}        # compound -> tyre ages at the stops so far
        self.pits: list[tuple[float, int]] = []           # (clock, car)
        self.neutral_on: dict[int, bool] = {}             # lap -> somebody met a safety car on it
        self.pace: list[tuple[float, float, float]] = []  # (clock, field pace, share on wet tyres)
        self.read = 0

    def move_to(self, i: int) -> None:
        """Take in everything known KNOWN_AFTER_S after car lap i was completed."""
        laps, order = self.laps, self.laps.order
        self.now, self.me = laps.clock[i], laps.car[i]
        while self.read < len(order) and laps.clock[order[self.read]] <= self.now + KNOWN_AFTER_S:
            self._take_in(order[self.read])
            self.read += 1
        self.field_pace = _median(self.usual[self.seen])
        self.one_lap = self.field_pace if np.isfinite(self.field_pace) else 90.0
        self.running = self.seen & (self.clock > self.now - 2.5 * self.one_lap)  # a car that stopped sending laps is out
        self.others = self.running.copy()
        self.others[self.me] = False
        self.size = max(int(self.running.sum()), 1)

    def _take_in(self, j: int) -> None:
        laps, x, lap = self.laps, self.laps.car[j], int(self.laps.lap[j])
        self.seen[x], self.lap[x], self.clock[x] = True, laps.lap[j], laps.clock[j]
        self.age[x], self.stops[x], self.tyre[x], self.wet[x] = laps.age[j], laps.stops[j], laps.tyre[j], laps.wet[j]
        self.usual[x], self.clean[x] = laps.usual[j], laps.clean[j]
        if laps.pit[j]:
            self.last_pit[x] = laps.lap[j]
            self.given_up.setdefault(laps.tyre[j], []).append(laps.age[j])
            self.pits.append((laps.clock[j], x))
        self.neutral_on[lap] = self.neutral_on.get(lap, False) or bool(laps.neutral[j])

    def pitted_within(self, seconds: float) -> float:
        """Share of the field that stopped in the last so many seconds."""
        return len({x for t, x in self.pits if t > self.now - seconds}) / self.size

    def safety_car(self, i: int) -> dict[str, float]:
        """Whether one is out now is only what this driver met by the line."""
        c = int(self.laps.lap[i])
        behind_it, x = 0, c
        while x > 0 and (self.laps.neutral[i] if x == c else self.neutral_on.get(x, False)):
            behind_it, x = behind_it + 1, x - 1
        if behind_it:
            stopped = self.pitted_within(behind_it * self.one_lap + KNOWN_AFTER_S)
            return {"NeutralLaps": behind_it, "SinceNeutral": 0, "NeutralPitShare": stopped}
        since, x = 0, c
        while x > 0 and since < LONG_AGO and not self.neutral_on.get(x, False):
            since, x = since + 1, x - 1
        return {"NeutralLaps": 0, "SinceNeutral": since if x > 0 else LONG_AGO, "NeutralPitShare": 0}

    def tyres(self, i: int) -> dict[str, float]:
        """This car's tyres and stops against everybody else's."""
        laps, running = self.laps, self.running
        same = running & (self.tyre == laps.tyre[i])
        ages = self.given_up.get(laps.tyre[i], [])
        out = {
            "PitShareLastLap": self.pitted_within(0.7 * self.one_lap),
            "FieldPitsLast3": self.pitted_within((RECENT_LAPS - 0.3) * self.one_lap),
            "MoreStopsShare": (self.stops[running] > laps.stops[i]).sum() / self.size,
            "AgeRankCompound": (self.age[same] <= laps.age[i]).sum() / max(int(same.sum()), 1),
            "SameCompoundShare": same.sum() / self.size,
            "StopsOffCompound": len(ages),
        }
        if running.any():
            out["AgeVsField"] = laps.age[i] - np.median(self.age[running])
            out["StopsVsField"] = laps.stops[i] - self.stops[running].mean()
        if ages:
            out["ExpectedAge"], out["StopAgeGap"] = np.median(ages), laps.age[i] - np.median(ages)
        return out

    def rivals(self, i: int) -> dict[str, float]:
        """The cars directly ahead and behind, and the traffic a stop would drop this car into."""
        now, c, mine = self.now, self.laps.lap[i], self.laps.stops[i]
        rivals = self.others & (self.lap == c)
        ahead, behind = rivals & (self.clock <= now), rivals & (self.clock > now)
        traffic = self.others & (self.clock > now) & (self.clock < now + PIT_LOSS_S)
        out = {
            "PositionsLostIfPit": (behind & (self.clock <= now + PIT_LOSS_S)).sum(),
            "ThreatBehind": (behind & (self.last_pit >= c - RECENT_LAPS + 1)).sum(),
            "RejoinGap": min(now + PIT_LOSS_S - self.clock[traffic].max(), GAP_CAP_S) if traffic.any() else GAP_CAP_S,
        }
        if ahead.any():
            x = np.flatnonzero(ahead)[np.argmax(self.clock[ahead])]
            out |= {"AheadAge": self.age[x], "AheadStops": self.stops[x] - mine, "AheadJustPitted": self.last_pit[x] >= c - 1}
        if behind.any():
            x = np.flatnonzero(behind)[np.argmin(self.clock[behind])]
            out |= {"GapBehind": min(self.clock[x] - now, GAP_CAP_S), "BehindAge": self.age[x],
                    "BehindStops": self.stops[x] - mine, "BehindJustPitted": self.last_pit[x] >= c - 1}
        return out

    def teammate(self, i: int) -> dict[str, float]:
        mates = self.others & (self.laps.team == self.laps.team[self.me])
        if not mates.any():
            return {}
        return {
            "TeammateAge": self.age[mates].mean(),
            "TeamJustPitted": (self.last_pit[mates] >= self.lap[mates] - RECENT_LAPS + 1).any(),
            "TeamStopsDiff": self.stops[mates].mean() - self.laps.stops[i],
        }

    def speed(self, i: int) -> dict[str, float]:
        """Pace against the field, the field against its own best, and slicks against wet tyres."""
        now, one_lap, running, on_wet = self.now, self.one_lap, self.running, self.laps.wet[i]
        share = float(self.wet[running].mean()) if running.any() else 0.0
        if np.isfinite(self.field_pace):
            self.pace.append((now, self.field_pace, share))
        out = {
            "PaceNorm": np.clip(self.laps.clean[i] - _median(self.clean[running]), -5, 5),
            "WetShare": share, "SameTypeShare": share if on_wet else 1 - share,
        }
        if self.pace:
            earlier = next((p for p in reversed(self.pace) if p[0] <= now - (RECENT_LAPS - 0.1) * one_lap), self.pace[0])
            out |= {"FieldSlow": one_lap / min(p[1] for p in self.pace) - 1, "FieldTrend3": one_lap / earlier[1] - 1,
                    "WetShareChange3": share - earlier[2]}
        wets, slicks = _median(self.usual[running & self.wet]), _median(self.usual[running & ~self.wet])
        if np.isfinite(wets) and np.isfinite(slicks):
            gain = (wets - slicks) / one_lap
            out["OtherTypeGain"] = gain if on_wet else -gain
        return out


def _one_race(d: pd.DataFrame) -> pd.DataFrame:
    laps = _Laps(d)
    replay = _Replay(laps)
    out = {name: np.full(len(d), np.nan) for name in FIELD_FILL}
    for i in laps.order:
        replay.move_to(i)
        for part in (replay.safety_car, replay.tyres, replay.rivals, replay.teammate, replay.speed):
            for name, value in part(i).items():
                out[name][i] = value
    return pd.DataFrame(out, index=d.index)


def add_field_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add (or replace) every column of FIELD_FILL. Unknown values stay NaN; see processor.FEATURE_FILL."""
    keys = [k for k in ("Year", "EventName") if k in df.columns]
    races = df.groupby(keys, sort=False) if keys else [(None, df)]
    new = pd.concat([_one_race(d) for _, d in races])
    return df.drop(columns=[c for c in FIELD_FILL if c in df.columns]).join(new)
