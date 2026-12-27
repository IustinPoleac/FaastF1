"""Race facts worked out from the laps: tyre wear, undercuts, where a stop drops you."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.fetcher import DRY_COMPOUNDS, PIT_LOSS_S
from src.data.pit_times import cost_per_lap
from src.models.degradation_kalman import _FUEL_SEC_PER_LAP

BATTLE_GAP_S = 3.0      # "right behind" when the first of the two stops
BATTLE_MAX_LAPS = 4     # the other car answers within this many laps
MIN_STINT_LAPS = 8      # shorter stints say little about wear
MIN_STINTS_PER_AGE = 4  # do not draw a point from one or two cars...
MIN_SHARE_PER_AGE = 0.3  # ...or once most stints have ended: only the kind ones last


def tyre_wear(laps: pd.DataFrame) -> dict[str, dict]:
    """Per dry compound: seconds lost per lap, and the loss at each tyre age.

    Fuel burn hides wear (the car gets lighter and faster), so the usual
    0.055 s per lap is added back. Only clean laps count.
    """
    clean = laps[laps["IsAccurate"].astype(bool) & laps["Compound"].isin(DRY_COMPOUNDS)]
    clean = clean.dropna(subset=["LapTimeSeconds", "TyreLife", "Stint"])
    slopes: dict[str, list[float]] = {c: [] for c in DRY_COMPOUNDS}
    curves: dict[str, list[pd.Series]] = {c: [] for c in DRY_COMPOUNDS}
    for (_, _, compound), stint in clean.groupby(["Driver", "Stint", "Compound"], sort=False):
        pace = stint["LapTimeSeconds"] + _FUEL_SEC_PER_LAP * (stint["LapNumber"] - stint["LapNumber"].min())
        keep = pace < pace.median() + 3  # a lap stuck in traffic or with a mistake is not wear
        stint, pace = stint[keep], pace[keep]
        if len(stint) < MIN_STINT_LAPS:
            continue
        slope, start = np.polyfit(stint["TyreLife"], pace, 1)
        slopes[compound].append(slope)
        # Measured against the stint's own fitted pace on new tyres.
        curves[compound].append(pd.Series((pace - start).to_numpy(), index=stint["TyreLife"].astype(int)))

    out = {}
    for compound in DRY_COMPOUNDS:
        stints = laps[laps["Compound"] == compound].groupby(["Driver", "Stint"]).size()
        if stints.empty:
            continue
        curve = []
        if curves[compound]:
            by_age = pd.concat(curves[compound]).groupby(level=0).agg(["median", "size"])
            enough = max(MIN_STINTS_PER_AGE, MIN_SHARE_PER_AGE * len(slopes[compound]))
            curve = [[int(age), round(float(r["median"]), 2)]
                     for age, r in by_age.iterrows() if r["size"] >= enough]
        out[compound] = {
            "stints": int(len(stints)),
            "average": round(float(stints.mean()), 1),
            "longest": int(stints.max()),
            "measured": len(slopes[compound]),
            "loss": round(float(np.median(slopes[compound])), 3) if len(slopes[compound]) >= 3 else None,
            "curve": curve,
        }
    return out


def _battle(first: str, lap: int, other: str, by_driver: dict, stops: dict, neutral: set) -> dict | None:
    """What `first` stopping on `lap` meant for the fight with `other`; None when there was no fight."""
    mine, theirs, before = by_driver[first], by_driver[other], lap - 1
    answer = next((s for s in stops[other] if lap < s <= lap + BATTLE_MAX_LAPS), None)
    if answer is None or before not in theirs.index:
        return None
    me, them, after = mine.loc[before], theirs.loc[before], answer + 2
    gap = float(abs(me["TimeSeconds"] - them["TimeSeconds"]))
    if abs(me["Position"] - them["Position"]) != 1 or gap > BATTLE_GAP_S or {lap, answer} & neutral:
        return None
    if after not in mine.index or after not in theirs.index:
        return None
    if any(lap < s <= after for s in stops[first]):
        return None  # stopped again straight away, so nothing was decided
    undercut = me["Position"] > them["Position"]
    chaser, target = (first, other) if undercut else (other, first)
    lead = float(by_driver[target].loc[after, "TimeSeconds"] - by_driver[chaser].loc[after, "TimeSeconds"])
    return {
        "kind": "undercut" if undercut else "overcut", "chaser": chaser, "target": target,
        "chaserLap": int(lap if undercut else answer), "targetLap": int(answer if undercut else lap),
        "place": int(min(me["Position"], them["Position"])),
        "before": round(gap, 1), "after": round(lead, 1), "worked": lead > 0,
    }


def stop_battles(laps: pd.DataFrame) -> list[dict]:
    """Pairs that ran nose to tail and stopped within a few laps of each other.

    An undercut is the car behind stopping first, an overcut the car behind
    stopping last. Either worked if that car is ahead once both have stopped.
    Stops under a safety car, and cars that retire straight after, are left out.
    """
    by_driver = {d: g.set_index("LapNumber").sort_index() for d, g in laps.groupby("Driver")}
    neutral = set(laps.loc[(laps["SafetyCar"] == 1) | (laps["VSC"] == 1), "LapNumber"])
    stops = {d: g.index[g["PitStop"] == 1].tolist() for d, g in by_driver.items()}
    pairs = [(first, lap, other) for first, own in stops.items() for lap in own if lap - 1 in by_driver[first].index
             for other in stops if other != first]
    found = [b for b in (_battle(*pair, by_driver, stops, neutral) for pair in pairs) if b]
    return sorted(found, key=lambda b: (min(b["chaserLap"], b["targetLap"]), b["place"]))


def rejoin_behind(laps: pd.DataFrame, pit_time: float = PIT_LOSS_S) -> pd.DataFrame:
    """For a stop at the end of each lap: places lost, the car you would come out behind, and by how much."""
    out = pd.DataFrame({"RejoinPlaces": np.nan, "RejoinBehind": None, "RejoinGap": np.nan}, index=laps.index)
    cost = pd.Series(cost_per_lap(laps, pit_time), index=laps.index)
    for _, lap in laps.dropna(subset=["TimeSeconds"]).groupby("LapNumber"):
        lap = lap.sort_values("TimeSeconds")
        clock, codes, lost = lap["TimeSeconds"].to_numpy(), lap["Driver"].to_numpy(), cost[lap.index].to_numpy()
        slot = np.searchsorted(clock, clock + lost, side="right") - 1
        for i, s in enumerate(slot):
            out.loc[lap.index[i], "RejoinPlaces"] = s - i
            front = s if s > i else i - 1  # nobody inside the window: still behind the car already ahead
            if front >= 0:
                out.loc[lap.index[i], "RejoinBehind"] = codes[front]
                out.loc[lap.index[i], "RejoinGap"] = clock[i] + lost[i] - clock[front]
    return out
