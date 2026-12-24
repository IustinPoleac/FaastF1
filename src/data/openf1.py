"""Race laps from OpenF1 (https://openf1.org), shaped like FastF1's laps.

Why it exists: on 15 October 2026 Formula 1 put its timing archive, which
FastF1 reads, behind an F1TV login. OpenF1 offers past sessions since 2023
without one, so new races come from here. Older races stay in the local cache.
"""

from __future__ import annotations

import json
import logging
import os
import time

import numpy as np
import pandas as pd
import requests

from src.data.cache import DATA_DIR

log = logging.getLogger(__name__)

BASE_URL = "https://api.openf1.org/v1"
FIRST_YEAR = 2023
SLOW_LAP = 1.2  # times the driver's median lap
_MIN_INTERVAL_S = 2.1  # the free tier allows 30 requests a minute
_last_call = 0.0
_http = requests.Session()


class NotAvailable(RuntimeError):
    """OpenF1 has no usable data for this session."""


def _get(endpoint: str, keep: bool = True, **params) -> list[dict]:
    """GET with a polite pace, retries and a disk cache for finished sessions."""
    global _last_call
    key = "_".join([endpoint, *(f"{k}-{v}" for k, v in sorted(params.items()))]).replace(" ", "+")
    path = os.path.join(DATA_DIR, "openf1", f"{key}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    for attempt in range(6):
        time.sleep(max(0.0, _MIN_INTERVAL_S - (time.monotonic() - _last_call)))
        _last_call = time.monotonic()
        try:
            res = _http.get(f"{BASE_URL}/{endpoint}", params=params, timeout=90)
        except requests.RequestException as exc:
            log.info("OpenF1 %s: %s, trying again", endpoint, type(exc).__name__)
            time.sleep(3 * (attempt + 1))
            continue
        if res.status_code == 404:  # OpenF1's way of saying "no rows"
            return []
        if res.status_code == 429 or res.status_code >= 500:
            time.sleep(8 * (attempt + 1))
            continue
        res.raise_for_status()
        rows = res.json()
        if keep and "session_key" in params and rows:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(rows, fh)
        return rows
    raise NotAvailable(f"OpenF1 did not answer for {endpoint}")


def find_session(year: int, date: pd.Timestamp, name: str = "Race") -> dict:
    """The session called `name` in the race weekend that ends around `date`."""
    rows = [r for r in _get("sessions", year=year, session_name=name) if not r.get("is_cancelled")]
    for row in rows:
        gap = abs((pd.Timestamp(row["date_start"][:10]) - pd.Timestamp(date.date())).days)
        if gap <= (1 if name == "Race" else 3):
            return row
    raise NotAvailable(f"No {name} session on OpenF1 near {date:%Y-%m-%d}")


def _frame(rows: list[dict], *dates: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in dates:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601")
    return df


def _fill_missing_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Add rows for laps OpenF1 lost; their start is the end of the lap before.

    They stay without a lap time of their own, so they never count as clean laps.
    """
    previous = laps.groupby("driver_number").shift(1)
    after_hole = laps[laps["lap_number"] - previous["lap_number"] == 2].copy()
    before = previous.loc[after_hole.index]
    missing = after_hole.assign(
        lap_number=after_hole["lap_number"] - 1,
        date_start=before["date_start"] + pd.to_timedelta(before["lap_duration"], unit="s"),
        lap_duration=np.nan, is_pit_out_lap=False,
    ).dropna(subset=["date_start"])
    return pd.concat([laps, missing]).sort_values(["driver_number", "lap_number"])


def load_laps(session_key: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(laps, weather) with the columns the rest of the project expects."""
    laps = _frame(_get("laps", session_key=session_key), "date_start")
    if laps.empty or len(laps) < 100:
        raise NotAvailable(f"No laps on OpenF1 for session {session_key}")
    drivers = pd.DataFrame(_get("drivers", session_key=session_key)).drop_duplicates("driver_number")
    names = drivers.set_index("driver_number")

    laps = _fill_missing_laps(
        laps.drop_duplicates(["driver_number", "lap_number"]).sort_values(["driver_number", "lap_number"])
    )
    grp = laps.groupby("driver_number", sort=False)
    contiguous = grp["lap_number"].shift(-1) == laps["lap_number"] + 1
    own_end = laps["date_start"] + pd.to_timedelta(laps["lap_duration"], unit="s")
    # A lap ends when the next one starts; the last lap has only its own time.
    end = grp["date_start"].shift(-1).where(contiguous)
    end = end.fillna(own_end)
    start = laps["date_start"].min()

    out = pd.DataFrame({
        "Driver": laps["driver_number"].map(names["name_acronym"]),
        "DriverNumber": laps["driver_number"].astype(str),
        "Team": laps["driver_number"].map(names["team_name"]),
        "LapNumber": laps["lap_number"].astype(float),
        "LapStartTime": laps["date_start"] - start,
        "Time": end - start,
        "LapTime": pd.to_timedelta(laps["lap_duration"].fillna((end - laps["date_start"]).dt.total_seconds()), unit="s"),
    }).reset_index(drop=True)
    number = laps["driver_number"].to_numpy()
    timed = laps["lap_duration"].notna().to_numpy()
    out_lap = laps["is_pit_out_lap"].fillna(False).astype(bool).to_numpy() & (laps["lap_number"].to_numpy() > 1)

    # A car that never completed the lap has no finish-line time.
    keep = out["Time"].notna().to_numpy() & out["Driver"].notna().to_numpy()
    out, number, timed, out_lap = out[keep].reset_index(drop=True), number[keep], timed[keep], out_lap[keep]

    _add_pits(out, number, out_lap, pd.DataFrame(_get("pit", session_key=session_key)))
    _add_tyres(out, number, pd.DataFrame(_get("stints", session_key=session_key)))
    out["Position"] = out.groupby("LapNumber")["Time"].rank(method="first")
    out["TrackStatus"] = _track_status(out, _frame(_get("race_control", session_key=session_key), "date"), start)
    # Laps behind the safety car to a restart are timed but say nothing about pace.
    # FastF1 marks almost none this slow as accurate (32 of 60,820 in 2023-2025).
    seconds = out["LapTime"].dt.total_seconds()
    normal = seconds <= SLOW_LAP * seconds.groupby(out["Driver"]).transform("median")
    out["IsAccurate"] = (
        normal & timed & ~out["PitInTime"].notna() & ~out["PitOutTime"].notna()
        & (out["LapNumber"] > 1) & (out["TrackStatus"].str.contains("[4567]") == False)  # noqa: E712
    )

    weather = _frame(_get("weather", session_key=session_key), "date")
    if not weather.empty:
        weather = pd.DataFrame({
            "Time": weather["date"] - start,
            "TrackTemp": weather["track_temperature"],
            "Rainfall": weather["rainfall"].astype(float) > 0,
        })
        weather = weather[weather["TrackTemp"] > 0].sort_values("Time")  # 0 is a dead sensor
    return out, weather


def _stint_shift(stints: pd.DataFrame, pit_laps: set[tuple[int, int]]) -> int:
    """Laps by which the stint table is out of step with the pit stops.

    After an aborted start OpenF1 numbers stints without the extra lap (Canada
    2026: every tyre change one lap early). Tyre changes should fall on laps
    where the car came in, so take the shift that agrees with the pit log most.
    """
    last = stints.groupby("driver_number")["stint_number"].transform("max")
    ends = [(d, int(e)) for d, e in stints.loc[stints["stint_number"] < last, ["driver_number", "lap_end"]].itertuples(index=False)]
    agree = {k: sum((d, e + k) in pit_laps for d, e in ends) for k in (0, 1, -1, 2)}
    best = max(agree, key=agree.get)  # ties go to 0, the first key
    return best if agree[best] > agree[0] + 2 else 0


def _add_tyres(out: pd.DataFrame, number: np.ndarray, stints: pd.DataFrame) -> None:
    out["Stint"], out["Compound"], out["TyreLife"] = np.nan, None, np.nan
    if stints.empty:
        return
    stints = stints.dropna(subset=["lap_start", "lap_end"]).sort_values(["driver_number", "stint_number"])
    came_in = out["PitInTime"].notna().to_numpy()
    in_laps = out.loc[came_in, "LapNumber"].astype(int)
    shift = _stint_shift(stints, set(zip(number[came_in], in_laps)))
    moved = 0
    for car, sets in stints.groupby("driver_number"):
        sets = sets.assign(end=sets["lap_end"].astype(int) + shift)
        sets = sets[(sets["end"] >= sets["lap_start"]) | (sets["stint_number"] == 1)]
        ends = sets["end"].tolist()[:-1]
        pits = sorted(in_laps[number[came_in] == car])
        # The feed sometimes splits the first stint after lap 1 and misses a
        # later stop. With as many stops as tyre changes, the pit log decides.
        if ends != pits and len(ends) == len(pits):
            ends, moved = pits, moved + 1
        for s, first in zip(sets.itertuples(), [1, *(e + 1 for e in ends)]):
            rows = (number == car) & (out["LapNumber"] >= first)  # until the next set overwrites it
            out.loc[rows, "Stint"] = float(s.stint_number)
            out.loc[rows, "Compound"] = s.compound
            age = 0 if pd.isna(s.tyre_age_at_start) else s.tyre_age_at_start
            out.loc[rows, "TyreLife"] = out.loc[rows, "LapNumber"] - first + 1 + age
    if shift or moved:
        log.info("Tyre changes moved to match the pit stops: %+d laps for the race, %d cars one by one", shift, moved)


def _add_pits(out: pd.DataFrame, number: np.ndarray, out_lap: np.ndarray, pits: pd.DataFrame) -> None:
    if not pits.empty:  # leaving the garage for the grid can show up as a stop on lap 1
        pits = pits[(pits["lap_number"] > 1) | pits["stop_duration"].notna()]
    keys = list(zip(number, out["LapNumber"].astype(int)))
    entered = set(zip(pits["driver_number"], pits["lap_number"])) if not pits.empty else set()
    entered |= {(n, lap - 1) for (n, lap), left in zip(keys, out_lap) if left}
    is_in = pd.Series([k in entered for k in keys], index=out.index)
    is_out = pd.Series([(n, lap - 1) in entered for n, lap in keys], index=out.index)
    out["PitInTime"] = out["Time"].where(is_in)
    out["PitOutTime"] = out["LapStartTime"].where(is_out)


def _track_status(out: pd.DataFrame, control: pd.DataFrame, start: pd.Timestamp) -> pd.Series:
    """FastF1-style codes per lap: 4 safety car, 5 red flag, 6 virtual safety car."""
    status = pd.Series("1", index=out.index)
    if control.empty:
        return status
    control = control.sort_values("date")
    text = control["message"].fillna("").str.upper()
    category = control["category"].fillna("")
    flag = control["flag"].fillna("")
    when = control["date"] - start
    clear = when[(flag == "CLEAR") & (control["scope"] == "Track") | flag.isin(["GREEN"]) | text.str.contains("RESTART|RESUMED")]
    starts = {
        "4": when[(category == "SafetyCar") & text.str.match(r"SAFETY CAR DEPLOYED")],
        "6": when[(category == "SafetyCar") & text.str.contains("VSC DEPLOYED|VIRTUAL SAFETY CAR DEPLOYED")],
        # Up to 2025 a red flag is a flag; in 2026 it is only a message.
        "5": when[(flag == "RED") | text.str.match(r"RED FLAG|SESSION ABORTED")],
    }
    # The track is declared clear minutes into a stoppage, so wait for the restart.
    restart = when[text.str.match(r"SESSION STARTED") | (flag == "GREEN")]
    finish = out["Time"].max()
    for code, begins in starts.items():
        for begin in begins:
            ends = restart if code == "5" else clear
            after = ends[ends > begin]
            end = after.iloc[0] if len(after) else finish
            hit = (out["LapStartTime"].fillna(out["Time"]) < end) & (out["Time"] > begin)
            status[hit] = status[hit] + code
    return status


class OpenF1Session:
    """The few attributes of a loaded FastF1 session that this project uses."""

    def __init__(self, laps: pd.DataFrame, weather: pd.DataFrame, results: pd.DataFrame) -> None:
        self.laps = laps
        self.weather_data = weather
        self.results = results
        self.total_laps = int(laps["LapNumber"].max())


def load_session(year: int, round_number: int, date: pd.Timestamp) -> OpenF1Session:
    """A finished Grand Prix as a FastF1-like session."""
    if year < FIRST_YEAR:
        raise NotAvailable(f"OpenF1 starts in {FIRST_YEAR}")
    key = find_session(year, date)["session_key"]
    laps, weather = load_laps(key)
    colors = {d["name_acronym"]: d.get("team_colour") for d in _get("drivers", session_key=key)}
    return OpenF1Session(laps, weather, official_results(year, round_number, colors))


def official_results(year: int, round_number: int, colors: dict[str, str | None]) -> pd.DataFrame:
    """Classification from Jolpica, named like FastF1's session.results."""
    from src.data.jolpica import race_results

    rows = [r for r in race_results(year) if r["round"] == round_number and r["session"] == "Race"]
    return pd.DataFrame([{
        "Abbreviation": r["code"], "FullName": r["name"], "TeamName": r["team"],
        "TeamColor": colors.get(r["code"]) or "", "GridPosition": float(r["grid"]),
        "Position": float(r["position"]), "ClassifiedPosition": r["classified"],
        "Status": r["status"], "Points": r["points"],
    } for r in rows])
