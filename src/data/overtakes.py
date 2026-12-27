"""Track shape and the place of every overtake, from the cars' own positions.

OpenF1 logs each change of position with a time, but not where it happened, and
it mixes real passes with places won in the pits. So: draw the lap from clean
laps, follow both cars along it, and find the point where one goes by the other.
Positions arrive about four times a second, good enough to say which corner.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from src.data import openf1
from src.data.cache import DATA_DIR, safe_event_name

log = logging.getLogger(__name__)

VERSION = 1
POINTS = 480            # points round the lap
WINDOW_MIN = 25         # minutes of positions per request; much more is refused
HEADING_M = 60          # a car pointing the other way counts as this much further off
OFF_LINE_M = 18         # further from the line than this: pit lane, run-off or garage
SLOW = 0.6              # passing a car at under 60% of your speed is not an overtake
COVERED = 0.9           # with good positions for fewer of the laps than this, a race's passes are not listed
SWAP_S = 8              # trading places within this time is one fight, not several
HEADERS = {"User-Agent": "FaastF1 (student portfolio project)"}
# Circuits MultiViewer has no map for: metres round the lap, read from the bends in
# the cars' line and matched to the published order of left and right turns.
OWN_CORNERS: dict[int, dict[str, int]] = {
    12: {"1": 587, "2": 711, "3": 993, "4": 1490, "5": 1873, "6": 2077, "7": 2430, "8": 2540, "9": 3036, "10": 3330,
         "11": 3450, "12": 3702, "13": 3920, "14": 4050, "15": 4988},  # Sepang
    153: {"1": 385, "2": 473, "3": 640, "4": 1200, "5": 1400, "6": 1470, "7": 1562, "8": 1826, "9": 1950, "10": 2156,
          "11": 2266, "12": 2475, "13": 3189, "14": 3365, "15": 3618, "16": 3783, "17": 3871, "18": 4102, "19": 4289,
          "20": 4630, "21": 4784, "22": 5081},  # Madrid
}
# MultiViewer's numbers for the circuits of the races before OpenF1 started.
OLD_CIRCUITS = {
    "Bahrain Grand Prix": 63, "Emilia Romagna Grand Prix": 6, "Portuguese Grand Prix": 147, "Spanish Grand Prix": 15,
    "Monaco Grand Prix": 22, "Azerbaijan Grand Prix": 144, "French Grand Prix": 28, "Styrian Grand Prix": 19,
    "Austrian Grand Prix": 19, "British Grand Prix": 2, "Hungarian Grand Prix": 4, "Belgian Grand Prix": 7,
    "Dutch Grand Prix": 55, "Italian Grand Prix": 39, "Russian Grand Prix": 79, "Turkish Grand Prix": 59,
    "United States Grand Prix": 9, "Mexico City Grand Prix": 65, "São Paulo Grand Prix": 14, "Qatar Grand Prix": 150,
    "Saudi Arabian Grand Prix": 149, "Abu Dhabi Grand Prix": 70, "Australian Grand Prix": 10, "Miami Grand Prix": 151,
    "Canadian Grand Prix": 23, "Singapore Grand Prix": 61, "Japanese Grand Prix": 46,
}
CORNER_URL = "https://api.multiviewer.app/api/v1/circuits/{key}/{year}"


def _seconds(column: pd.Series) -> np.ndarray:
    return pd.to_datetime(column, utc=True, format="ISO8601").dt.as_unit("ns").astype("int64").to_numpy() / 1e9


def _positions(session_key: int, start: float, end: float, cars: set[int]) -> dict[int, np.ndarray]:
    """{car: rows of time, x, y, z in metres}. Not cached: one race is 90 MB."""
    parts = []
    while start < end:
        stop = min(start + WINDOW_MIN * 60, end)
        stamp = [pd.Timestamp(t, unit="s").strftime("%Y-%m-%dT%H:%M:%S") for t in (start, stop)]
        rows = openf1._get(f"location?session_key={session_key}&date>{stamp[0]}&date<{stamp[1]}", keep=False)
        if rows:
            parts.append(pd.DataFrame(rows)[["date", "driver_number", "x", "y", "z"]])
        start = stop
    if not parts:
        raise openf1.NotAvailable(f"No car positions on OpenF1 for session {session_key}")
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["x"] != 0) | (df["y"] != 0)]
    df["t"] = _seconds(df["date"])
    out = {}
    for car, d in df.sort_values("t").drop_duplicates(["driver_number", "t"]).groupby("driver_number"):
        if car in cars:
            out[int(car)] = d[["t", "x", "y", "z"]].to_numpy(float) / [1, 10, 10, 10]
    return out


def _loop(points: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    """The same closed curve as n points at equal distances, and its length."""
    closed = np.vstack([points, points[:1]])
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(closed[:, :2], axis=0).T))]
    keep = np.r_[True, np.diff(along) > 0]
    at = np.linspace(0, along[-1], n, endpoint=False)
    return np.column_stack([np.interp(at, along[keep], closed[keep, i]) for i in range(closed.shape[1])]), float(along[-1])


class Lap:
    """The line round the circuit, able to say how far along it a car is."""

    def __init__(self, laps: pd.DataFrame, positions: dict[int, np.ndarray]) -> None:
        timed = laps.dropna(subset=["lap_duration", "start"])
        timed = timed[timed["lap_number"] > 1].sort_values("lap_duration").groupby("driver_number").head(3)
        shapes = []
        for lap in timed.head(24).itertuples():
            p = _during(positions.get(lap.driver_number), lap)
            if _good(p, lap.lap_duration):
                shapes.append(_loop(p[:, 1:], POINTS))
        if len(shapes) < 3:
            raise openf1.NotAvailable("Too few complete laps to draw the track")
        typical = np.median([s[1] for s in shapes])
        shapes = [s[0] for s in shapes if abs(s[1] / typical - 1) < 0.01]
        line = np.median(shapes, axis=0)
        ring = np.arange(-2, 3)
        line = np.mean([np.roll(line, k, axis=0) for k in ring], axis=0)
        self.line, self.length = _loop(line, POINTS)
        self.step = self.length / POINTS
        self.ahead = np.roll(self.line[:, :2], -1, axis=0) - self.line[:, :2]
        unit = self.ahead / np.hypot(*self.ahead.T)[:, None]
        self.tree = cKDTree(np.column_stack([self.line[:, :2], unit * HEADING_M]))

    def locate(self, xy: np.ndarray, heading: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(metres round the lap, metres off the line) for each position."""
        if heading is None:
            far, i = cKDTree(self.line[:, :2]).query(xy)
        else:
            _, i = self.tree.query(np.column_stack([xy, heading * HEADING_M]))
            far = np.hypot(*(xy - self.line[i, :2]).T)
        seg = self.ahead[i]
        rel = xy - self.line[i, :2]
        size = np.hypot(*seg.T)
        part = (rel * seg).sum(1) / size**2
        side = np.abs(seg[:, 0] * rel[:, 1] - seg[:, 1] * rel[:, 0]) / size
        return (i + np.clip(part, -1, 1)) * self.step, np.where(far > 3 * self.step, far, side)

    def follow(self, p: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Distance covered (growing over laps) and distance off the line at times t."""
        p = p[(p[:, 0] > t[0] - 2) & (p[:, 0] < t[-1] + 2)]
        if len(p) < 20 or np.diff(p[:, 0]).max() > 3:
            return None
        move = np.gradient(p[:, 1:3], axis=0)
        speed = np.hypot(*move.T)
        heading = move / np.maximum(speed, 0.5)[:, None]
        at, off = self.locate(p[:, 1:3], heading)
        return np.interp(t, p[:, 0], np.unwrap(at, period=self.length)), np.interp(t, p[:, 0], off)


def _good(p: np.ndarray, seconds: float) -> bool:
    """Are these the real positions of one lap? The feed can stop, or fall back to a few fixed points."""
    return len(p) >= 3 * seconds and np.diff(p[:, 0]).max() <= 1.5 and len(np.unique(p[:, 1:3], axis=0)) >= seconds


def _covered(laps: pd.DataFrame, positions: dict[int, np.ndarray]) -> float:
    """Share of the laps for which OpenF1 has good positions. Laps interrupted by a red flag do not count."""
    timed = laps.dropna(subset=["lap_duration"])
    timed = timed[timed["lap_duration"] < 1.5 * timed["lap_duration"].median()]
    good = [_good(_during(positions.get(lap.driver_number), lap), lap.lap_duration) for lap in timed.itertuples()]
    return float(np.mean(good)) if good else 0.0


def _during(p: np.ndarray | None, lap) -> np.ndarray:
    if p is None:
        return np.empty((0, 4))
    return p[np.searchsorted(p[:, 0], lap.start):np.searchsorted(p[:, 0], lap.start + lap.lap_duration, side="right")]


def _qualifying_lap(year: int, date: pd.Timestamp) -> Lap:
    """The circuit from qualifying, for races whose own positions are missing."""
    key = openf1.find_session(year, date, "Qualifying")["session_key"]
    laps = pd.DataFrame(openf1._get("laps", session_key=key)).dropna(subset=["date_start"])
    laps["start"] = _seconds(laps["date_start"])
    end = (laps["start"] + laps["lap_duration"].fillna(0)).max()
    return Lap(laps, _positions(key, laps["start"].min() - 5, end + 5, set(laps["driver_number"])))


def published_map(circuit_key: int, year: int) -> dict:
    """Corner positions and the usual map direction, from MultiViewer; {} when it has neither."""
    path = os.path.join(DATA_DIR, "circuits", f"{circuit_key}_{year}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    for y in (year, year - 1, year + 1, year - 2, year + 2, year - 3, year + 3):
        try:
            res = requests.get(CORNER_URL.format(key=circuit_key, year=y), timeout=30, headers=HEADERS)
            if res.status_code != 200:
                continue
            raw = res.json()
            found = {
                "rotation": raw["rotation"],
                "corners": [[f"{c['number']}{c.get('letter') or ''}", c["trackPosition"]["x"] / 10, c["trackPosition"]["y"] / 10]
                            for c in raw["corners"]],
            }
        except (requests.RequestException, ValueError, KeyError):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(found, fh)
        return found
    return {}


def outline_only(year: int, event_name: str) -> dict | None:
    """The circuit without overtakes, for races before OpenF1 recorded positions."""
    key = OLD_CIRCUITS.get(event_name)
    maps = []
    for y in (year, year - 1) if key else ():
        res = requests.get(CORNER_URL.format(key=key, year=y), timeout=30, headers=HEADERS)
        if res.status_code == 200:
            maps.append(res.json())
    if not maps:
        return None
    # Circuits get rebuilt: a map from before the race is right, one from after it may not be.
    best = max(maps, key=lambda m: (m["year"] <= year, m["year"] if m["year"] <= year else -m["year"]))
    line, length = _loop(np.column_stack([best["x"], best["y"], np.zeros(len(best["x"]))]) / 10, POINTS)
    line = line - [*((line[:, :2].max(0) + line[:, :2].min(0)) / 2), 0]
    return {
        "version": VERSION, "length": int(round(length)), "track": [[round(float(v), 1) for v in p] for p in line],
        "rotation": best["rotation"], "corners": [], "passes": [], "skipped": {}, "circuit_key": key, "covered": 0,
    }


def _corners(published: dict, lap: Lap) -> list[list]:
    """[[number, metres round the lap], ...]; empty when nobody publishes them."""
    if not published.get("corners"):
        return []
    xy = np.array([c[1:] for c in published["corners"]], float)
    at, _ = lap.locate(xy)
    off = np.hypot(*(xy - lap.line[(at / lap.step).astype(int) % POINTS, :2]).T)
    if np.median(off) > 60:  # another layout
        return []
    return [[c[0], int(round(a))] for c, a in zip(published["corners"], at)]


def _quiet(control: pd.DataFrame, laps: pd.DataFrame, finish: float) -> list[tuple[float, float]]:
    """Times when passing is not allowed or not racing: safety cars, stoppages, restarts from the grid."""
    if control.empty:
        return []
    text, t = control["message"].fillna("").str.upper(), control["t"]
    green = t[((control["flag"] == "CLEAR") & (control["scope"] == "Track")) | (control["flag"] == "GREEN")]
    out = []
    for begin in t[text.str.contains(r"SAFETY CAR DEPLOYED|VSC DEPLOYED")]:
        after = green[green > begin]
        out.append((begin, after.iloc[0] if len(after) else finish))
    normal = laps["lap_duration"].median() * 1.15
    restart = t[text.str.match(r"SESSION STARTED") | (control["flag"] == "GREEN")]
    for begin in t[(control["flag"] == "RED") | text.str.match(r"RED FLAG|SESSION ABORTED")]:
        after = restart[restart > begin]
        # Racing resumes with a standing start, so wait for the first lap at normal speed.
        racing = laps.loc[(laps["start"] > (after.iloc[0] if len(after) else finish)) & (laps["lap_duration"] < normal), "start"]
        out.append((begin, racing.min() if len(racing) else finish))
    return out


class _Session:
    """The timing data of one race that the search for overtakes needs."""

    def __init__(self, year: int, date: pd.Timestamp) -> None:
        self.info = openf1.find_session(year, date)
        self.drivers = self._get("drivers").drop_duplicates("driver_number").set_index("driver_number")["name_acronym"]
        laps = self._get("laps")
        laps = laps[laps["driver_number"].isin(self.drivers.index)].dropna(subset=["date_start"]).copy()
        laps["start"] = _seconds(laps["date_start"])
        self.laps = laps
        self.begin, self.finish = laps["start"].min(), (laps["start"] + laps["lap_duration"].fillna(0)).max()
        self.starts = {car: d.sort_values("start")[["start", "lap_number"]].to_numpy() for car, d in laps.groupby("driver_number")}
        self.lane = self._in_the_pits()
        control = self._get("race_control")
        control["t"] = _seconds(control["date"])
        for col in ("flag", "scope"):
            control[col] = control.get(col)
        self.quiet = _quiet(control, laps, self.finish)

    def _get(self, name: str) -> pd.DataFrame:
        return pd.DataFrame(openf1._get(name, session_key=self.info["session_key"]))

    def _in_the_pits(self) -> dict[int, list]:
        """{car: [(in, out), ...]} in seconds."""
        pits, lane = self._get("pit"), defaultdict(list)
        if not pits.empty:
            took = pits["lane_duration"].fillna(pits.get("pit_duration")).fillna(30)
            for car, out_at, seconds in zip(pits["driver_number"], _seconds(pits["date"]), took):
                lane[car].append((out_at - min(seconds, 60) - 3, out_at + 1))
        # Early 2023 has no pit times: there, a lap marked as leaving the pits says when the car was in.
        left = self.laps[(self.laps["is_pit_out_lap"] == True) & (self.laps["lap_number"] > 1)]  # noqa: E712
        for car, at in zip(left["driver_number"], left["start"]):
            if not any(s - 60 < at < f + 60 for s, f in lane[car]):
                lane[car].append((at - 30, at + 30))
        return lane

    def lap_at(self, car: int, t: float) -> int:
        d = self.starts[car]
        i = np.searchsorted(d[:, 0], t, side="right") - 1
        return int(d[i, 1]) if i >= 0 else 0

    def next_line(self, car: int, t: float) -> float:
        """When the car next crosses the line."""
        d = self.starts[car][:, 0]
        i = np.searchsorted(d, t + 1)
        return d[i] if i < len(d) else np.inf

    def events(self) -> pd.DataFrame:
        """Every change of position OpenF1 logged between two cars that took part."""
        found = self._get("overtakes")
        if found.empty:
            return found
        found["t"] = _seconds(found["date"])
        known = found["overtaking_driver_number"].isin(list(self.starts)) & found["overtaken_driver_number"].isin(list(self.starts))
        return found[known & (found["t"] <= self.finish)].sort_values("t")


def _not_racing(race: _Session, a: int, b: int, t: float) -> str | None:
    """Why a change of position at this moment cannot be an overtake."""
    if min(race.lap_at(a, t), race.lap_at(b, t)) <= 1:
        return "start"
    if any(s <= t <= f for s, f in race.quiet):
        return "neutral"
    if any(s <= t <= f + 6 for car in (a, b) for s, f in race.lane[car]):
        return "pits"
    return None


def _place(race: _Session, lap: Lap, positions: dict[int, np.ndarray], e) -> dict | str:
    """Where one car went by the other, or the reason why it does not count."""
    a, b = e.overtaking_driver_number, e.overtaken_driver_number
    reason = _not_racing(race, a, b, e.t)
    if reason:
        return reason
    t = np.arange(e.t - 25, e.t + 10, 0.1)
    one, two = (lap.follow(positions[car], t) if car in positions else None for car in (a, b))
    if one is None or two is None:
        return "unclear"
    lead = one[0] - two[0]
    lead -= lap.length * np.round(np.median(lead) / lap.length)
    cross = np.flatnonzero((lead[:-1] < 0) & (lead[1:] >= 0))
    if not len(cross):
        return "unclear"
    i = cross[np.argmin(np.abs(t[cross] - e.t + 2))]
    near = slice(max(0, i - 10), i + 10)
    speed = [np.ptp(d[0][near]) / 2 for d in (one, two)]
    if min(race.lap_at(a, t[i]), race.lap_at(b, t[i])) <= 1:
        return "start"
    if max(one[1][i], two[1][i]) > OFF_LINE_M:
        return "pits"
    if speed[1] < SLOW * speed[0]:
        return "slow"
    return {"t": t[i], "at": one[0][i] % lap.length, "lap": race.lap_at(a, t[i]), "a": a, "b": b, "place": int(e.position)}


def build(year: int, date: pd.Timestamp) -> dict:
    """Everything the site needs to draw one race's track and overtakes."""
    race = _Session(year, date)
    positions = _positions(race.info["session_key"], race.begin - 5, race.finish + 20, set(race.drivers.index))
    covered = _covered(race.laps, positions)
    lap = Lap(race.laps, positions) if covered >= COVERED else _qualifying_lap(year, date)
    found = [_place(race, lap, positions, e) for e in race.events().itertuples()] if covered >= COVERED else []
    skipped = Counter(f for f in found if isinstance(f, str))
    located = [f for f in found if isinstance(f, dict)]
    passes = _settle(located)
    skipped["swaps"] = len(located) - len(passes)

    circuit = race.info["circuit_key"]
    published = published_map(circuit, year)
    line = lap.line - [*((lap.line[:, :2].max(0) + lap.line[:, :2].min(0)) / 2), lap.line[:, 2].min()]
    name = race.drivers
    return {
        "version": VERSION,
        "length": int(round(lap.length)),
        "track": [[round(float(v), 1) for v in p] for p in line],
        "rotation": published.get("rotation", 0),
        "corners": _corners(published, lap) or [[n, at] for n, at in OWN_CORNERS.get(circuit, {}).items()],
        "passes": [[int(p["at"]), p["lap"], name[p["a"]], name[p["b"]], p["place"],
                    int(race.next_line(p["a"], p["t"]) <= race.next_line(p["b"], p["t"]))] for p in passes],
        "skipped": dict(skipped),
        "circuit_key": circuit,
        **({"covered": round(covered, 2)} if covered < COVERED else {}),
    }


def _settle(passes: list[dict]) -> list[dict]:
    """Two cars side by side can swap several times in seconds: keep only the outcome."""
    kept: list[dict] = []
    last: dict[frozenset, dict] = {}
    for p in sorted(passes, key=lambda p: p["t"]):
        pair = frozenset((p["a"], p["b"]))
        before = last.get(pair)
        if before is not None and p["t"] - before["t"] < SWAP_S:
            if before["a"] == p["a"]:  # the same pass logged twice
                continue
            kept.remove(before)        # undone straight away: no pass at all
            del last[pair]
            continue
        kept.append(p)
        last[pair] = p
    return kept


def load(year: int, event_name: str, date: pd.Timestamp) -> dict | None:
    """Track and overtakes of one race from the cache, or built once."""
    path = os.path.join(DATA_DIR, "overtakes", f"{year}_{safe_event_name(event_name)}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("version") == VERSION:
            return data
    try:
        data = build(year, pd.Timestamp(date)) if year >= openf1.FIRST_YEAR else outline_only(year, event_name)
    except (openf1.NotAvailable, requests.RequestException) as exc:
        log.warning("No track for %s %s: %s", year, event_name, exc)
        return None
    if data is None:
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"))
    return data
